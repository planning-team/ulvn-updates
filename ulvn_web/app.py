"""FastAPI application for the ULVN Mapping Web UI."""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

import aiofiles
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ulvn_core.topograph import TopographReader
from ulvn_web.jobs import JobManager, new_job_id

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _detect_device_info() -> Dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "device_count": torch.cuda.device_count(),
            }
        return {"cuda_available": False, "device_name": "CPU", "device_count": 0}
    except Exception as exc:
        return {"cuda_available": False, "device_name": f"Unknown ({exc})", "device_count": 0}


def _safe_upload_relpath(filename: str) -> Path:
    clean = (filename or "upload.bin").replace("\\", "/").lstrip("/")
    parts = [p for p in PurePosixPath(clean).parts if p not in ("", ".", "..")]
    if not parts:
        return Path("upload.bin")
    return Path(*parts)


def create_app(
    jobs_dir: Optional[Path] = None,
    max_concurrent_jobs: Optional[int] = None,
) -> FastAPI:
    """Create a configured FastAPI instance with a persistent JobManager."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if getattr(app_instance.state, "job_manager", None) is None:
            app_instance.state.job_manager = JobManager(
                jobs_dir=jobs_dir, max_concurrent_jobs=max_concurrent_jobs
            )
        try:
            yield
        finally:
            jm: Optional[JobManager] = getattr(app_instance.state, "job_manager", None)
            if jm is not None:
                jm.close()

    app = FastAPI(title="ULVN Mapping Studio", version="0.2.0", lifespan=lifespan)
    # Initialize eagerly as well so TestClient without lifespan or direct inspection works
    app.state.job_manager = JobManager(
        jobs_dir=jobs_dir, max_concurrent_jobs=max_concurrent_jobs
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _jm(request: Request) -> JobManager:
        return request.app.state.job_manager

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/defaults")
    async def get_defaults() -> Dict[str, Any]:
        return {
            "defaults": {
                "arch": "megaloc",
                "img_width": 320,
                "img_height": 320,
                "batch_size": 128,
                "device": "auto",
                "num_workers": 4,
                "index_type": "flat",
                "index_metric": "l2",
                "lightglue_weights": "outdoor",
                "num_threads": 1,
                "add_back_threshold": 300,
                "binary_matrix": False,
                "skip_prune": False,
                "video_fps": 1.0,
                "video_frame_step": 1,
                "video_max_frames": 0,
            },
            "device_info": _detect_device_info(),
        }

    @app.post("/api/jobs")
    async def create_job(
        request: Request,
        files: List[UploadFile] = File(...),
        output_name: str = Form(""),
        arch: str = Form("megaloc"),
        img_width: int = Form(320),
        img_height: int = Form(320),
        batch_size: int = Form(128),
        device: str = Form("auto"),
        num_workers: int = Form(4),
        index_type: str = Form("flat"),
        index_metric: str = Form("l2"),
        lightglue_weights: str = Form("outdoor"),
        num_threads: int = Form(1),
        add_back_threshold: int = Form(300),
        binary_matrix: bool = Form(False),
        skip_prune: bool = Form(False),
        video_fps: float = Form(1.0),
        video_frame_step: int = Form(1),
        video_max_frames: int = Form(0),
    ) -> JSONResponse:
        if not files:
            raise HTTPException(status_code=400, detail="At least one file must be uploaded.")

        jm = _jm(request)
        job_id = new_job_id()
        ws = jm.job_workspace(job_id)
        uploads_dir = ws / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: List[Path] = []
        for up in files:
            rel = _safe_upload_relpath(up.filename or "upload.bin")
            dest = (uploads_dir / rel).resolve()
            if not str(dest).startswith(str(uploads_dir.resolve())):
                raise HTTPException(status_code=400, detail="Invalid upload filename.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            async with aiofiles.open(dest, "wb") as out_f:
                while True:
                    chunk = await up.read(1024 * 1024)
                    if not chunk:
                        break
                    await out_f.write(chunk)
            await up.close()
            saved_paths.append(dest)

        if not output_name.strip():
            first_stem = saved_paths[0].stem or job_id[:8]
            output_name = f"{first_stem}.topograph"

        params = {
            "output_name": output_name.strip(),
            "arch": arch,
            "img_width": img_width,
            "img_height": img_height,
            "batch_size": batch_size,
            "device": device,
            "num_workers": num_workers,
            "index_type": index_type,
            "index_metric": index_metric,
            "lightglue_weights": lightglue_weights,
            "num_threads": num_threads,
            "add_back_threshold": add_back_threshold,
            "binary_matrix": binary_matrix,
            "skip_prune": skip_prune,
            "video_fps": video_fps,
            "video_frame_step": video_frame_step,
            "video_max_frames": video_max_frames,
        }
        job = jm.create_job(job_id=job_id, input_paths=saved_paths, params=params)
        return JSONResponse({"job_id": job["job_id"], "status": job["status"]}, status_code=202)

    @app.get("/api/jobs")
    async def list_jobs(request: Request) -> List[Dict[str, Any]]:
        return _jm(request).list_jobs()

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, request: Request) -> Dict[str, Any]:
        job = _jm(request).get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
        jm = _jm(request)
        if jm.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")

        log_path = jm.job_workspace(job_id) / "pipeline.log"

        async def event_generator():
            log_offset = 0
            last_state_sig: Optional[str] = None
            while True:
                if await request.is_disconnected():
                    break

                job = jm.get_job(job_id)
                if job is None:
                    break

                log_chunk = ""
                if log_path.is_file():
                    with log_path.open("r", encoding="utf-8", errors="replace") as f:
                        f.seek(log_offset)
                        log_chunk = f.read()
                        log_offset = f.tell()

                state_sig = json.dumps(
                    [
                        job["status"],
                        job["stage"],
                        job["stage_progress"],
                        job["overall_progress"],
                        job["message"],
                        job["last_heartbeat_at"],
                    ]
                )
                if state_sig != last_state_sig or log_chunk:
                    last_state_sig = state_sig
                    payload = {"job": job, "log_chunk": log_chunk}
                    yield f"event: update\ndata: {json.dumps(payload)}\n\n"

                if job["status"] in ("completed", "failed", "cancelled"):
                    yield f"event: done\ndata: {json.dumps(job)}\n\n"
                    break

                await asyncio.sleep(0.4)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}/log")
    async def get_job_log(job_id: str, request: Request) -> PlainTextResponse:
        jm = _jm(request)
        if jm.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        log_path = jm.job_workspace(job_id) / "pipeline.log"
        if not log_path.is_file():
            return PlainTextResponse("")
        return PlainTextResponse(log_path.read_text(encoding="utf-8", errors="replace"))

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, request: Request) -> Dict[str, Any]:
        job = _jm(request).cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/jobs/{job_id}/download")
    async def download_topograph(job_id: str, request: Request) -> FileResponse:
        job = _jm(request).get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] != "completed":
            raise HTTPException(status_code=409, detail="Job is not completed yet")
        out_path = Path(job["output_topograph_path"])
        if not out_path.is_file():
            raise HTTPException(status_code=404, detail="Output .topograph file not found")
        return FileResponse(
            path=out_path,
            media_type="application/octet-stream",
            filename=out_path.name,
        )

    @app.get("/api/jobs/{job_id}/preview")
    async def preview_topograph(job_id: str, request: Request) -> Response:
        job = _jm(request).get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] != "completed":
            raise HTTPException(status_code=409, detail="Job is not completed yet")
        out_path = Path(job["output_topograph_path"])
        if not out_path.is_file():
            raise HTTPException(status_code=404, detail="Output .topograph file not found")

        with TopographReader(out_path) as reader:
            art = reader.get_artifact("pruned_graph_viz.png") or reader.get_artifact(
                "raw_graph_viz.png"
            )
        if art is None:
            raise HTTPException(status_code=404, detail="No graph visualization artifact stored")
        return Response(content=art[0], media_type=art[1])

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str, request: Request) -> Dict[str, Any]:
        jm = _jm(request)
        try:
            deleted = jm.delete_job(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"deleted": True, "job_id": job_id}

    return app


app = create_app()


def cli_main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the ULVN Mapping Web UI server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("ulvn_web.app:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
