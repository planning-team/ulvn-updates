from __future__ import annotations

import io
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from ulvn_core.topograph import TopographReader, TopographWriter
from ulvn_web.app import create_app
from ulvn_web.jobs import JobManager


def _make_png_bytes(color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_web_jobs_upload_progress_reconnect_download_preview_delete(
    tmp_path: Path, monkeypatch
) -> None:
    jobs_dir = tmp_path / "jobs"
    helper_script = tmp_path / "mock_worker.py"
    helper_script.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import io
from ulvn_core.topograph import TopographWriter

out_path = Path(sys.argv[1])
progress_path = Path(sys.argv[2])

progress_path.write_text(json.dumps({
    "stage": "matrix",
    "stage_progress": 0.5,
    "overall_progress": 65.0,
    "message": "Mock matrix stage",
}))
print("Mock pipeline running...", flush=True)

buf = io.BytesIO()
Image.new("RGB", (16, 16), color=(10, 20, 30)).save(buf, format="JPEG")
img_bytes = buf.getvalue()

viz_buf = io.BytesIO()
Image.new("RGB", (32, 32), color=(200, 50, 50)).save(viz_buf, format="PNG")
viz_bytes = viz_buf.getvalue()

desc = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
adj = np.array([[0, 50], [50, 0]], dtype=np.int32)
TopographWriter(out_path).write(
    desc, adj, [("0.jpg", img_bytes), ("1.jpg", img_bytes)],
    artifacts={"pruned_graph_viz.png": (viz_bytes, "image/png")},
)
progress_path.write_text(json.dumps({
    "stage": "package",
    "stage_progress": 1.0,
    "overall_progress": 100.0,
    "message": "Mock complete",
    "extra": {"validation": {"nodes": 2, "errors": []}},
}))
print("Mock pipeline done.", flush=True)
""",
        encoding="utf-8",
    )

    def fake_build_cmd(self: JobManager, job_id: str, params: Dict[str, Any]) -> List[str]:
        ws = self.job_workspace(job_id)
        return [
            sys.executable,
            str(helper_script),
            params["output_topograph_path"],
            str(ws / "progress.json"),
        ]

    monkeypatch.setattr(JobManager, "_build_worker_cmd", fake_build_cmd)

    app = create_app(jobs_dir=jobs_dir, max_concurrent_jobs=1)
    with TestClient(app) as client:
        defaults = client.get("/api/defaults").json()["defaults"]
        assert defaults["index_type"] == "flat"
        assert defaults["num_threads"] == 1

        resp = client.post(
            "/api/jobs",
            files=[
                ("files", ("0.png", _make_png_bytes((255, 0, 0)), "image/png")),
                ("files", ("1.png", _make_png_bytes((0, 255, 0)), "image/png")),
            ],
            data={"output_name": "demo.topograph", "index_type": "flat", "num_threads": "1"},
        )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]

        deadline = time.monotonic() + 10.0
        state = None
        while time.monotonic() < deadline:
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            state = r.json()
            if state["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert state is not None
        assert state["status"] == "completed", state

    # Simulate client disconnect/reconnect (new app instance reading persisted SQLite)
    app2 = create_app(jobs_dir=jobs_dir, max_concurrent_jobs=1)
    with TestClient(app2) as client2:
        jobs = client2.get("/api/jobs").json()
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == job_id
        assert jobs[0]["status"] == "completed"

        dl = client2.get(f"/api/jobs/{job_id}/download")
        assert dl.status_code == 200
        dl_path = tmp_path / "downloaded.topograph"
        dl_path.write_bytes(dl.content)
        with TopographReader(dl_path) as reader:
            assert reader.node_count == 2

        prev = client2.get(f"/api/jobs/{job_id}/preview")
        assert prev.status_code == 200
        assert prev.headers["content-type"] == "image/png"

        log_res = client2.get(f"/api/jobs/{job_id}/log")
        assert log_res.status_code == 200
        assert "Mock pipeline done." in log_res.text

        del_res = client2.delete(f"/api/jobs/{job_id}")
        assert del_res.status_code == 200
        assert client2.get(f"/api/jobs/{job_id}").status_code == 404


def test_web_jobs_cancel_and_crash_recovery(tmp_path: Path, monkeypatch) -> None:
    jobs_dir = tmp_path / "jobs_cancel"

    def slow_cmd(self: JobManager, job_id: str, params: Dict[str, Any]) -> List[str]:
        return [sys.executable, "-c", "import time; time.sleep(30)"]

    monkeypatch.setattr(JobManager, "_build_worker_cmd", slow_cmd)

    app = create_app(jobs_dir=jobs_dir, max_concurrent_jobs=1)
    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs",
            files=[("files", ("0.png", _make_png_bytes(), "image/png"))],
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        # Wait until running
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = client.get(f"/api/jobs/{job_id}").json()
            if st["status"] == "running":
                break
            time.sleep(0.1)

        cancel_res = client.post(f"/api/jobs/{job_id}/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json()["status"] == "cancelled"

    # Simulate stale running job with dead PID in SQLite
    conn = sqlite3.connect(str(jobs_dir / "jobs.sqlite"))
    conn.execute(
        """
        INSERT INTO jobs (job_id, status, created_at, stage, params_json, pid)
        VALUES ('deadjob123', 'running', '2026-01-01T00:00:00Z', 'matrix', '{}', 999999)
        """
    )
    conn.commit()
    conn.close()

    jm = JobManager(jobs_dir=jobs_dir)
    try:
        recovered = jm.get_job("deadjob123")
        assert recovered is not None
        assert recovered["status"] == "failed"
        assert "Server restarted" in (recovered["error"] or "")
    finally:
        jm.close()
