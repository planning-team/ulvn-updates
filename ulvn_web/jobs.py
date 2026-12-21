"""Persistent SQLite-backed JobManager with detached worker subprocesses."""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_pid_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class JobManager:
    """Manages queued, running, and historical mapping jobs across server restarts."""

    def __init__(
        self,
        jobs_dir: Optional[Path] = None,
        max_concurrent_jobs: Optional[int] = None,
    ) -> None:
        env_dir = os.environ.get("ULVN_JOBS_DIR")
        self.jobs_dir = Path(jobs_dir or env_dir or (REPO_ROOT / "outputs" / "web_jobs")).resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.jobs_dir / "jobs.sqlite"

        env_conc = os.environ.get("ULVN_MAX_CONCURRENT_JOBS", "1")
        self.max_concurrent_jobs = max(1, int(max_concurrent_jobs or env_conc))

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()
        self._recover_interrupted_jobs()

        self._queue: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._requeue_pending_jobs()

        self._workers: List[threading.Thread] = []
        for idx in range(self.max_concurrent_jobs):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"ulvn-job-worker-{idx}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

    def _init_db(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id                TEXT PRIMARY KEY,
                    status                TEXT NOT NULL,
                    created_at            TEXT NOT NULL,
                    started_at            TEXT,
                    finished_at           TEXT,
                    stage                 TEXT NOT NULL DEFAULT 'queued',
                    stage_progress        REAL NOT NULL DEFAULT 0.0,
                    overall_progress      REAL NOT NULL DEFAULT 0.0,
                    message               TEXT NOT NULL DEFAULT 'Queued',
                    last_heartbeat_at     TEXT,
                    params_json           TEXT NOT NULL,
                    output_topograph_path TEXT,
                    validation_json       TEXT,
                    error                 TEXT,
                    pid                   INTEGER
                );
                """
            )
            self._conn.commit()

    def _recover_interrupted_jobs(self) -> None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id, pid FROM jobs WHERE status = 'running'"
            ).fetchall()
            now = _utc_now()
            for row in rows:
                pid = row["pid"]
                if not _is_pid_alive(pid):
                    self._conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'failed',
                            finished_at = ?,
                            error = 'Server restarted during execution',
                            message = 'Failed: Server restarted during execution',
                            pid = NULL
                        WHERE job_id = ?
                        """,
                        (now, row["job_id"]),
                    )
            self._conn.commit()

    def _requeue_pending_jobs(self) -> None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY created_at ASC"
            ).fetchall()
            for row in rows:
                self._queue.put(str(row["job_id"]))

    def close(self) -> None:
        self._stop_event.set()
        for _ in self._workers:
            self._queue.put("")
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def job_workspace(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def create_job(
        self,
        job_id: str,
        input_paths: List[Path],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        ws = self.job_workspace(job_id)
        ws.mkdir(parents=True, exist_ok=True)
        out_name = params.get("output_name") or f"{job_id[:8]}.topograph"
        if not str(out_name).endswith(".topograph"):
            out_name = f"{out_name}.topograph"
        output_topograph = ws / Path(out_name).name

        stored_params = dict(params)
        stored_params["input_paths"] = [str(p) for p in input_paths]
        stored_params["output_topograph_path"] = str(output_topograph)

        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, created_at, stage, stage_progress,
                    overall_progress, message, last_heartbeat_at, params_json,
                    output_topograph_path
                ) VALUES (?, 'queued', ?, 'queued', 0.0, 0.0, 'Queued', ?, ?, ?)
                """,
                (job_id, now, now, json.dumps(stored_params), str(output_topograph)),
            )
            self._conn.commit()

        self._queue.put(job_id)
        job = self.get_job(job_id)
        assert job is not None
        return job

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["params"] = json.loads(d.pop("params_json") or "{}")
        val_raw = d.pop("validation_json", None)
        d["validation"] = json.loads(val_raw) if val_raw else None
        return d

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def _update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [job_id]
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {cols} WHERE job_id = ?", vals)
            self._conn.commit()

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self.get_job(job_id)
        if job is None:
            return None

        status = job["status"]
        if status in ("completed", "failed", "cancelled"):
            return job

        if status == "queued":
            self._update_job(
                job_id,
                status="cancelled",
                finished_at=_utc_now(),
                message="Cancelled while queued",
            )
            return self.get_job(job_id)

        pid = job.get("pid")
        self._update_job(
            job_id,
            status="cancelled",
            finished_at=_utc_now(),
            message="Cancelled by user",
        )
        if pid and _is_pid_alive(pid):
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and _is_pid_alive(pid):
                time.sleep(0.1)
            if _is_pid_alive(pid):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        return self.get_job(job_id)

    def delete_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if job is None:
            return False
        if job["status"] in ("queued", "running"):
            raise RuntimeError("Cannot delete a queued or running job; cancel it first.")
        ws = self.job_workspace(job_id)
        if ws.exists():
            shutil.rmtree(ws, ignore_errors=True)
        with self._lock:
            self._conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            self._conn.commit()
        return True

    def _build_worker_cmd(self, job_id: str, params: Dict[str, Any]) -> List[str]:
        ws = self.job_workspace(job_id)
        progress_file = ws / "progress.json"
        work_dir = ws / "work"
        out_path = Path(params["output_topograph_path"])

        cmd = [
            sys.executable,
            "-m",
            "ulvn_mapping.pipeline",
            "--input",
            *[str(p) for p in params["input_paths"]],
            "--output",
            str(out_path),
            "--work-dir",
            str(work_dir),
            "--progress-file",
            str(progress_file),
            "--arch",
            str(params.get("arch", "megaloc")),
            "--img-size",
            str(params.get("img_width", 320)),
            str(params.get("img_height", 320)),
            "--batch-size",
            str(params.get("batch_size", 128)),
            "--device",
            str(params.get("device", "auto")),
            "--num-workers",
            str(params.get("num_workers", 4)),
            "--index-type",
            str(params.get("index_type", "flat")),
            "--index-metric",
            str(params.get("index_metric", "l2")),
            "--lightglue-weights",
            str(params.get("lightglue_weights", "outdoor")),
            "--num-threads",
            str(params.get("num_threads", 1)),
            "--add-back-threshold",
            str(params.get("add_back_threshold", 300)),
            "--video-fps",
            str(params.get("video_fps", 1.0)),
            "--video-frame-step",
            str(params.get("video_frame_step", 1)),
            "--video-max-frames",
            str(params.get("video_max_frames", 0)),
        ]
        if params.get("binary_matrix"):
            cmd.append("--binary-matrix")
        if params.get("skip_prune"):
            cmd.append("--skip-prune")
        return cmd

    def _sync_progress_file(self, job_id: str, progress_file: Path) -> None:
        if not progress_file.is_file():
            return
        try:
            data = json.loads(progress_file.read_text(encoding="utf-8"))
        except Exception:
            return
        updates: Dict[str, Any] = {
            "stage": data.get("stage", "running"),
            "stage_progress": float(data.get("stage_progress", 0.0)),
            "overall_progress": float(data.get("overall_progress", 0.0)),
            "message": str(data.get("message", "")),
            "last_heartbeat_at": data.get("last_heartbeat_at") or _utc_now(),
        }
        extra = data.get("extra") or {}
        if "validation" in extra:
            updates["validation_json"] = json.dumps(extra["validation"])
        self._update_job(job_id, **updates)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not job_id:
                self._queue.task_done()
                continue

            try:
                job = self.get_job(job_id)
                if job is None or job["status"] == "cancelled":
                    continue

                ws = self.job_workspace(job_id)
                log_path = ws / "pipeline.log"
                progress_file = ws / "progress.json"
                cmd = self._build_worker_cmd(job_id, job["params"])

                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"

                with log_path.open("w", encoding="utf-8") as log_f:
                    log_f.write("+ " + " ".join(cmd) + "\n")
                    log_f.flush()
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        env=env,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    self._update_job(
                        job_id,
                        status="running",
                        started_at=_utc_now(),
                        stage="ingest",
                        message="Starting mapping pipeline...",
                        pid=proc.pid,
                    )

                    while proc.poll() is None:
                        self._sync_progress_file(job_id, progress_file)
                        time.sleep(0.3)

                    self._sync_progress_file(job_id, progress_file)
                    rc = proc.returncode

                current = self.get_job(job_id)
                if current and current["status"] == "cancelled":
                    self._update_job(job_id, pid=None)
                elif rc == 0:
                    self._update_job(
                        job_id,
                        status="completed",
                        finished_at=_utc_now(),
                        stage="package",
                        stage_progress=1.0,
                        overall_progress=100.0,
                        message="Completed",
                        pid=None,
                    )
                else:
                    self._update_job(
                        job_id,
                        status="failed",
                        finished_at=_utc_now(),
                        error=f"Pipeline exited with code {rc}",
                        message=f"Failed (exit code {rc})",
                        pid=None,
                    )
            except Exception as exc:
                self._update_job(
                    job_id,
                    status="failed",
                    finished_at=_utc_now(),
                    error=str(exc),
                    message=f"Failed: {exc}",
                    pid=None,
                )
            finally:
                self._queue.task_done()


def new_job_id() -> str:
    return uuid.uuid4().hex
