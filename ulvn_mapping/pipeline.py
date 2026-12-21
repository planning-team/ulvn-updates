"""Mapping pipeline wrapper around RAVEL scripts producing `.topograph`."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from ulvn_core.io import read_image_paths
from ulvn_core.topograph import NodeImageInput, TopographReader, TopographWriter
from ulvn_mapping.ingest import ingest_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
RAVEL_SCRIPTS = REPO_ROOT / "RAVEL" / "scripts"

_TQDM_PCT_RE = re.compile(r"(\d{1,3})%\|")
_TAU_RE = re.compile(
    r"(?:Dynamic LightGlue Threshold \(tau\)|Using LightGlue Threshold \(tau\)):\s*([0-9]+(?:\.[0-9]+)?)"
)
_VPR_THRESH_RE = re.compile(
    r"(?:Dynamic VPR Distance Threshold \(vpr_dist_thresh\)|Using VPR Distance Threshold):\s*([0-9]+(?:\.[0-9]+)?)"
)


@dataclass
class ProgressEvent:
    """Structured progress update emitted across the 7 deterministic pipeline stages."""

    stage: str
    stage_progress: float  # 0.0 .. 1.0
    overall_progress: float  # 0.0 .. 100.0
    message: str
    last_heartbeat_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MappingConfig:
    """Configuration for the ULVN topological mapping pipeline."""

    inputs: Union[str, Path, Sequence[Union[str, Path]]]
    output_path: Optional[Path] = None
    work_dir: Optional[Path] = None
    arch: str = "megaloc"
    img_size: List[int] = field(default_factory=lambda: [320, 320])
    batch_size: int = 128
    device: str = "auto"
    num_workers: int = 4
    index_type: str = "flat"
    index_metric: str = "l2"
    lightglue_weights: str = "outdoor"
    num_threads: int = 1
    add_back_threshold: int = 300
    binary_matrix: bool = False
    skip_encode: bool = False
    skip_prune: bool = False
    video_fps: float = 1.0
    video_frame_step: int = 1
    video_max_frames: int = 0
    keep_work_dir: bool = False
    dry_run: bool = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_TRUSTED_TORCH_HUB_REPOS = (
    "gmberton_MegaLoc",
    "facebookresearch_dinov2",
)


def _ensure_torch_hub_trusted_repos() -> None:
    """Pre-populate PyTorch Hub's `trusted_list` so headless CLI/Web UI jobs never prompt."""

    try:
        import torch.hub

        hub_dir = Path(torch.hub.get_dir())
    except Exception:
        torch_home = os.environ.get("TORCH_HOME")
        if torch_home:
            hub_dir = Path(torch_home) / "hub"
        else:
            xdg = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
            hub_dir = Path(xdg) / "torch" / "hub"

    hub_dir.mkdir(parents=True, exist_ok=True)
    trusted_file = hub_dir / "trusted_list"
    existing: List[str] = []
    if trusted_file.is_file():
        existing = [
            line.strip()
            for line in trusted_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    missing = [repo for repo in _TRUSTED_TORCH_HUB_REPOS if repo not in existing]
    if missing:
        with trusted_file.open("a", encoding="utf-8") as f:
            if trusted_file.stat().st_size > 0:
                f.write("\n")
            for repo in missing:
                f.write(f"{repo}\n")


def _resolve_device(requested: str) -> str:
    req = requested.lower()
    if req == "cpu":
        print("[ULVN Mapping] Device: cpu (explicitly requested)", flush=True)
        return "cpu"
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            name = torch.cuda.get_device_name(0)
            print(f"[ULVN Mapping] Device: cuda ({name})", flush=True)
            return "cuda"
        if req == "cuda":
            raise RuntimeError("CUDA was explicitly requested (--device cuda), but torch.cuda.is_available() is False.")
        print(
            "[ULVN Mapping] WARNING: CUDA unavailable (torch.cuda.is_available() is False); falling back to CPU.",
            file=sys.stderr,
            flush=True,
        )
        return "cpu"
    except ImportError:
        print(
            "[ULVN Mapping] WARNING: PyTorch not importable in wrapper process; passing --device "
            f"{requested} to RAVEL scripts.",
            file=sys.stderr,
            flush=True,
        )
        return requested


def _default_output_path(inputs: Union[str, Path, Sequence[Union[str, Path]]]) -> Path:
    if isinstance(inputs, (str, Path)):
        stem = Path(inputs).stem or "topomap"
    else:
        first = Path(inputs[0]) if inputs else Path("topomap")
        stem = first.stem or "topomap"
    return (REPO_ROOT / "outputs" / f"{stem}.topograph").resolve()


def _emit_progress(
    event: ProgressEvent,
    on_progress: Optional[Callable[[ProgressEvent], None]],
    progress_file: Optional[Path],
) -> None:
    if progress_file is not None:
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = progress_file.with_name(f"{progress_file.name}.tmp")
        tmp.write_text(json.dumps(asdict(event), indent=2), encoding="utf-8")
        os.replace(tmp, progress_file)
    if on_progress is not None:
        on_progress(event)


def _run_streaming_subprocess(
    cmd: List[str],
    *,
    dry_run: bool,
    on_line: Optional[Callable[[str], None]] = None,
    on_heartbeat: Optional[Callable[[], None]] = None,
) -> None:
    print("+ " + " ".join(cmd), flush=True)
    if dry_run:
        return

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )
    assert proc.stdout is not None

    buf = b""
    last_hb = time.monotonic()
    while True:
        chunk = proc.stdout.read(256)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        buf += chunk
        while b"\n" in buf or b"\r" in buf:
            idx_n = buf.find(b"\n")
            idx_r = buf.find(b"\r")
            if idx_n == -1:
                idx = idx_r
            elif idx_r == -1:
                idx = idx_n
            else:
                idx = min(idx_n, idx_r)
            line_bytes = buf[:idx]
            buf = buf[idx + 1 :]
            text = line_bytes.decode("utf-8", errors="replace").strip()
            if text and on_line is not None:
                on_line(text)
        now = time.monotonic()
        if on_heartbeat is not None and (now - last_hb) >= 2.0:
            last_hb = now
            on_heartbeat()

    if buf:
        text = buf.decode("utf-8", errors="replace").strip()
        if text and on_line is not None:
            on_line(text)

    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def run_mapping_pipeline(
    config: MappingConfig,
    *,
    on_progress: Optional[Callable[[ProgressEvent], None]] = None,
    progress_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute the 7-stage ULVN mapping pipeline and produce a `.topograph` file."""

    out_path = (
        config.output_path.resolve()
        if config.output_path is not None
        else _default_output_path(config.inputs)
    )
    if config.work_dir is not None:
        work_dir = config.work_dir.resolve()
        cleanup_work_dir = False
    else:
        work_dir = (
            REPO_ROOT / "outputs" / f"_work_{out_path.stem}_{os.getpid()}"
        ).resolve()
        cleanup_work_dir = not config.keep_work_dir

    staging_dir = work_dir / "staging_images"
    result_dir = work_dir / "results"
    if not config.dry_run:
        work_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = _resolve_device(config.device)

    def emit(
        stage: str,
        stage_prog: float,
        overall_prog: float,
        msg: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        _emit_progress(
            ProgressEvent(
                stage=stage,
                stage_progress=max(0.0, min(1.0, stage_prog)),
                overall_progress=max(0.0, min(100.0, overall_prog)),
                message=msg,
                last_heartbeat_at=_utc_now(),
                extra=extra or {},
            ),
            on_progress,
            progress_file,
        )

    try:
        # Stage 1: Ingest (0-5%)
        emit("ingest", 0.0, 0.0, "Discovering and normalizing input images...")
        if config.dry_run:
            img_dir = Path(config.inputs) if isinstance(config.inputs, (str, Path)) else work_dir / "staging_images"
            ingest_meta: Dict[str, Any] = {"input_type": "dry_run"}
            canonical_names: Dict[str, str] = {}
        else:
            ingest_res = ingest_inputs(
                config.inputs,
                staging_dir,
                video_fps=config.video_fps,
                video_frame_step=config.video_frame_step,
                video_max_frames=config.video_max_frames,
            )
            img_dir = ingest_res.staging_img_dir
            ingest_meta = ingest_res.source_metadata
            canonical_names = ingest_res.canonical_names_by_path
        emit("ingest", 1.0, 5.0, f"Ingest complete ({ingest_meta.get('image_count', ingest_meta.get('frame_count', '?'))} images).")

        features_npy = work_dir / "data_features.npy"
        paths_txt = work_dir / "data_paths.txt"
        index_faiss = work_dir / "index.faiss"
        param_plot = work_dir / "param_analysis_plot.png"
        raw_adj_npy = result_dir / "adjacency_matrix.npy"
        raw_viz_png = result_dir / "topological_map_visualization.png"
        pruned_adj_npy = result_dir / "pruned_adjacency_matrix.npy"
        pruned_viz_png = result_dir / "pruned_topological_map.png"

        # Stage 2: Encode (5-25%)
        if not config.skip_encode:
            if not config.dry_run:
                _ensure_torch_hub_trusted_repos()
            emit("encode", 0.0, 5.0, f"Encoding images with {config.arch} on {resolved_device}...")

            def _on_encode_line(line: str) -> None:
                m = _TQDM_PCT_RE.search(line)
                if m and ("[Encode]" in line or "it/s" in line or "s/it" in line):
                    pct = int(m.group(1)) / 100.0
                    emit("encode", pct, 5.0 + 20.0 * pct, f"Encoding images ({int(pct*100)}%)...")

            _run_streaming_subprocess(
                [
                    sys.executable,
                    str(RAVEL_SCRIPTS / "encode_images.py"),
                    "--img_dir", str(img_dir),
                    "--arch", config.arch,
                    "--img_size", str(config.img_size[0]), str(config.img_size[1]),
                    "--batch_size", str(config.batch_size),
                    "--device", resolved_device,
                    "--num_workers", str(config.num_workers),
                    "--out_features", str(features_npy),
                    "--out_paths", str(paths_txt),
                ],
                dry_run=config.dry_run,
                on_line=_on_encode_line,
            )
        emit("encode", 1.0, 25.0, "Feature encoding complete.")

        # Stage 3: Index (25-30%)
        emit("index", 0.0, 25.0, f"Building FAISS {config.index_type} ({config.index_metric}) index...")
        _run_streaming_subprocess(
            [
                sys.executable,
                str(RAVEL_SCRIPTS / "build_index.py"),
                "--features", str(features_npy),
                "--out", str(index_faiss),
                "--type", config.index_type,
                "--metric", config.index_metric,
            ],
            dry_run=config.dry_run,
        )
        emit("index", 1.0, 30.0, "FAISS index built.")

        # Stage 4 & 5: Analyze (30-45%) + Matrix (45-85%)
        emit("analyze", 0.0, 30.0, "Analyzing LightGlue & VPR thresholds...")
        build_cmd = [
            sys.executable,
            str(RAVEL_SCRIPTS / "build_matrix.py"),
            "--features_path", str(features_npy),
            "--index_path", str(index_faiss),
            "--paths_txt", str(paths_txt),
            "--result_dir", str(result_dir),
            "--out_plot_path", str(param_plot),
            "--lightglue_weights", config.lightglue_weights,
            "--num_threads", str(config.num_threads),
        ]
        if config.binary_matrix:
            build_cmd.append("--binary_matrix")

        captured_thresholds: Dict[str, Optional[float]] = {
            "threshold_tau": None,
            "vpr_dist_thresh": None,
        }
        in_matrix_stage = False
        matrix_pct = 0.0

        def _on_build_line(line: str) -> None:
            nonlocal in_matrix_stage, matrix_pct
            tau_m = _TAU_RE.search(line)
            if tau_m:
                captured_thresholds["threshold_tau"] = float(tau_m.group(1))
            vpr_m = _VPR_THRESH_RE.search(line)
            if vpr_m:
                captured_thresholds["vpr_dist_thresh"] = float(vpr_m.group(1))

            if "Step 2: Building Adjacency Matrix" in line or "Building Adjacency Matrix" in line:
                if not in_matrix_stage:
                    in_matrix_stage = True
                    emit(
                        "matrix",
                        0.0,
                        45.0,
                        "Building adjacency matrix (active — processing node 0, largest batch)...",
                    )

            pct_m = _TQDM_PCT_RE.search(line)
            if pct_m:
                pct = int(pct_m.group(1)) / 100.0
                if in_matrix_stage:
                    matrix_pct = pct
                    msg = (
                        "Building adjacency matrix (active — processing node 0, largest batch)..."
                        if pct == 0.0
                        else f"Building adjacency matrix ({int(pct * 100)}%)..."
                    )
                    emit("matrix", pct, 45.0 + 40.0 * pct, msg)
                elif "Matching Query" in line:
                    emit("analyze", pct, 30.0 + 15.0 * pct, f"Analyzing parameters ({int(pct * 100)}%)...")

        def _on_build_heartbeat() -> None:
            if in_matrix_stage:
                msg = (
                    "Building adjacency matrix (active — processing node 0, largest batch)..."
                    if matrix_pct == 0.0
                    else f"Building adjacency matrix ({int(matrix_pct * 100)}%)..."
                )
                emit("matrix", matrix_pct, 45.0 + 40.0 * matrix_pct, msg)
            else:
                emit("analyze", 0.5, 37.5, "Analyzing LightGlue & VPR thresholds (active)...")

        _run_streaming_subprocess(
            build_cmd,
            dry_run=config.dry_run,
            on_line=_on_build_line,
            on_heartbeat=_on_build_heartbeat,
        )
        emit("matrix", 1.0, 85.0, "Adjacency matrix built.")

        # Stage 6: Prune (85-92%)
        if not config.skip_prune:
            emit("prune", 0.0, 85.0, "Pruning topological graph (MSF + add-back)...")
            _run_streaming_subprocess(
                [
                    sys.executable,
                    str(RAVEL_SCRIPTS / "prune_topomap_nx.py"),
                    "--weighted_matrix", str(raw_adj_npy),
                    "--paths_txt", str(paths_txt),
                    "--out_matrix_path", str(pruned_adj_npy),
                    "--out_viz_path", str(pruned_viz_png),
                    "--add_back_threshold", str(config.add_back_threshold),
                ],
                dry_run=config.dry_run,
            )
            emit("prune", 1.0, 92.0, "Graph pruning complete.")
        else:
            emit("prune", 1.0, 92.0, "Graph pruning skipped (--skip-prune).")

        # Stage 7: Package into .topograph (92-100%)
        emit("package", 0.0, 92.0, f"Packaging self-contained {out_path.name}...")
        if config.dry_run:
            emit("package", 1.0, 100.0, "Dry run complete.")
            return {"dry_run": True, "output_path": str(out_path)}

        descriptors = np.load(features_npy).astype(np.float32)
        raw_adj = np.load(raw_adj_npy)
        final_adj = np.load(pruned_adj_npy) if not config.skip_prune else raw_adj
        encoded_paths = read_image_paths(paths_txt)

        nodes: List[NodeImageInput] = []
        img_dir_resolved = img_dir.resolve()
        for raw_p in encoded_paths:
            p = Path(raw_p).resolve()
            canon = canonical_names.get(str(p))
            if canon is None:
                try:
                    canon = p.relative_to(img_dir_resolved).as_posix()
                except ValueError:
                    canon = p.name
            nodes.append(NodeImageInput(image_name=canon, image_bytes=p.read_bytes()))

        artifacts: Dict[str, tuple[bytes, str]] = {}
        if pruned_viz_png.is_file():
            artifacts["pruned_graph_viz.png"] = (pruned_viz_png.read_bytes(), "image/png")
        if raw_viz_png.is_file():
            artifacts["raw_graph_viz.png"] = (raw_viz_png.read_bytes(), "image/png")
        if param_plot.is_file():
            artifacts["param_analysis_plot.png"] = (param_plot.read_bytes(), "image/png")

        mapping_params: Dict[str, Any] = {
            "arch": config.arch,
            "img_size": list(config.img_size),
            "batch_size": config.batch_size,
            "device_requested": config.device,
            "device_resolved": resolved_device,
            "num_workers": config.num_workers,
            "index_type": config.index_type,
            "index_metric": config.index_metric,
            "lightglue_weights": config.lightglue_weights,
            "num_threads": config.num_threads,
            "add_back_threshold": config.add_back_threshold,
            "binary_matrix": config.binary_matrix,
            "skip_prune": config.skip_prune,
            "threshold_tau": captured_thresholds["threshold_tau"],
            "vpr_dist_thresh": captured_thresholds["vpr_dist_thresh"],
            "ingest": ingest_meta,
        }

        TopographWriter(out_path).write(
            descriptors=descriptors,
            adjacency_matrix=final_adj,
            nodes=nodes,
            vpr_arch=config.arch,
            vpr_img_size=config.img_size,
            pruned=not config.skip_prune,
            mapping_params=mapping_params,
            raw_adjacency_matrix=raw_adj if not config.skip_prune else None,
            artifacts=artifacts,
        )

        with TopographReader(out_path) as reader:
            validation = reader.validate()

        if validation["errors"]:
            raise RuntimeError(f".topograph validation failed: {validation['errors']}")

        emit(
            "package",
            1.0,
            100.0,
            f"Completed {out_path.name} ({validation['nodes']} nodes, dim={validation['descriptor_dim']}).",
            extra={"validation": validation, "output_path": str(out_path)},
        )
        return {"output_path": str(out_path), "validation": validation}
    finally:
        if cleanup_work_dir and work_dir.exists() and not config.dry_run:
            shutil.rmtree(work_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the ULVN/RAVEL visual topological map construction pipeline and output .topograph."
    )
    parser.add_argument(
        "--input",
        "--img-dir",
        dest="inputs",
        nargs="+",
        required=True,
        help="Input image directory, image file(s), .mp4 video, or .zip/.tar* archive.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .topograph path (default: outputs/<input_stem>.topograph).",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Optional working directory for intermediate files.",
    )
    parser.add_argument(
        "--arch",
        default="megaloc",
        choices=["resnet18", "resnet50", "dinov2_vits14", "dinov2_vitb14", "megaloc"],
    )
    parser.add_argument("--img-size", type=int, nargs=2, default=[320, 320], metavar=("W", "H"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--index-type", default="flat", choices=["flat", "hnsw", "ivfpq"])
    parser.add_argument("--index-metric", default="l2", choices=["l2", "cos"])
    parser.add_argument("--lightglue-weights", default="outdoor", choices=["indoor", "outdoor"])
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--add-back-threshold", type=int, default=300)
    parser.add_argument("--binary-matrix", action="store_true")
    parser.add_argument("--skip-encode", action="store_true")
    parser.add_argument("--skip-prune", action="store_true")
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--video-frame-step", type=int, default=1)
    parser.add_argument("--video-max-frames", type=int, default=0)
    parser.add_argument("--keep-work-dir", action="store_true")
    parser.add_argument("--progress-file", default=None, help="Optional JSON progress snapshot path.")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    inputs_arg: Union[str, List[str]] = args.inputs[0] if len(args.inputs) == 1 else list(args.inputs)
    cfg = MappingConfig(
        inputs=inputs_arg,
        output_path=Path(args.output) if args.output else None,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        arch=args.arch,
        img_size=list(args.img_size),
        batch_size=args.batch_size,
        device=args.device,
        num_workers=args.num_workers,
        index_type=args.index_type,
        index_metric=args.index_metric,
        lightglue_weights=args.lightglue_weights,
        num_threads=args.num_threads,
        add_back_threshold=args.add_back_threshold,
        binary_matrix=args.binary_matrix,
        skip_encode=args.skip_encode,
        skip_prune=args.skip_prune,
        video_fps=args.video_fps,
        video_frame_step=args.video_frame_step,
        video_max_frames=args.video_max_frames,
        keep_work_dir=args.keep_work_dir,
        dry_run=args.dry_run,
    )
    progress_file = Path(args.progress_file) if args.progress_file else None
    result = run_mapping_pipeline(cfg, progress_file=progress_file)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
