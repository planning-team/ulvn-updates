# ULVN Deployment & Modernization Guide

This guide documents the modernized deployment infrastructure added on top of the original ULVN research codebase (`RAVEL/`, `BPL & BASS/`, `isaacsim_pipeline/`, `vint_train/`, `diffusion_policy/` remain intact for paper reproducibility).

## What Changed

| Area | Legacy Research Workflow | Modernized Deployment Stack |
| :--- | :--- | :--- |
| **Dependency management** | Unpinned Conda `environment.yml` (prone to CPU-only PyTorch fallback) | **`uv`** (`pyproject.toml` + `uv.lock`, Python 3.12, explicit CUDA 12.8 PyTorch supporting `sm_75`/`sm_80`/`sm_120`) for mapping/web/export; **`pixi`** (`ros2/pixi.toml`, RoboStack Lyrical default, Kilted/Jazzy ready) for ROS 2 |
| **Map artifact** | Loose files (`data_features.npy`, `adjacency_matrix.npy`, `data_paths.txt`, source image folder, `index.faiss`) | Single self-contained SQLite3 **`.topograph`** file (`ulvn_core/topograph.py`) bundling metadata, descriptors, pruned/raw adjacency matrices, original node images, and visualization PNGs |
| **Mapping inputs & UI** | CLI directory-only (`--index-type hnsw`, `--num-threads 10`) | Safe defaults (`--index-type flat`, `--num-threads 1`), multi-format ingestion (image folder, multi-image list, `.mp4` video, `.zip`/`.tar*` archives), and a **FastAPI Web UI** (`ulvn_web/`) with persistent SQLite jobs & reconnectable SSE logs |
| **Online VPR inference** | PyTorch `torch.hub` at runtime inside ROS | PyTorch-free **`OnnxVPRRuntime`** (`ulvn_core/vpr_runtime.py`) running exported ONNX models via **ONNX Runtime + TensorRT** (with persistent `.engine` caching) |
| **ROS 2 online planner** | ROS 1 `BPL & BASS/bass.py` | Native **ROS 2 `ament_python`** package (`ros2/src/ulvn_ros2/`) using `ulvn_core/navigation.py` (BPL & BASS), pure-NumPy image conversion (no `cv_bridge`), 3 goal modes (ID / name / external image), configurable subgoal publishing, and strictly lazy debug thumbnails |
| **ROS 2 local planner (ViNT / NoMaD / FlowNav / LoGoNav)** | ROS 1 `BPL & BASS/local_planner.py` (PyTorch + `diffusers` + disk path `/goal_path`, ViNT/NoMaD only) | Dual-mode **`ulvn_local_planner`**, **`ulvn_flownav_planner`** (image-goal), and **`ulvn_logonav_planner`** (TF2 `PointStamped` metric local-goal) ROS 2 nodes supporting **both** PyTorch-free **ONNX Runtime + TensorRT FP32** **and** lazy **vanilla PyTorch FP32** (`inference_backend: "pytorch"`) |
| **ROS 2 PD velocity controller** | Missing in legacy release | Pure-NumPy **`PDController`** (`ulvn_core/pd_controller.py`) and ROS 2 **`ulvn_pd_controller`** node (`ulvn_ros2/pd_controller_node.py`) converting `/ulvn/waypoint` into `/cmd_vel` `geometry_msgs/Twist` with curvature-preserving clamping, `/ulvn/reached_goal` zero-stop, and watchdog timeout |
| **Containerization** | None | Rootless (`USER ${UID}:${GID}`) NVIDIA GPU Dockerfiles and Compose stacks for both Mapping (`docker-compose.mapping.yml`) and ROS 2 (`docker-compose.yml`) |

---

## Architecture & Repository Additions

```text
ulvn-updates/
├── pyproject.toml                   # uv project (Python 3.12, CUDA PyTorch, extras: mapping/web/export/dev)
├── uv.lock                          # Locked non-ROS dependencies
├── .env.example                     # Default environment variables for Docker Compose & ROS 2
├── docker-compose.yml               # Rootless ROS 2 global planner + local planner + PD controller + replay stack
├── docker-compose.mapping.yml       # Rootless Mapping Web UI + CLI stack
├── docker/
│   ├── Dockerfile.mapping           # Rootless CUDA + uv + ffmpeg image
│   └── Dockerfile.ros2              # Rootless CUDA 12 + Pixi + ROS 2 + ORT/TensorRT image
├── ulvn_core/
│   ├── topograph.py                 # SQLite3 .topograph writer/reader/validator
│   ├── vpr_runtime.py               # Pure NumPy + Pillow + ONNX Runtime (TensorRT/CUDA/CPU)
│   ├── local_planner_runtime.py     # ViNT/NoMaD/FlowNav runtime (ONNX/TensorRT + lazy vanilla PyTorch)
│   ├── pd_controller.py             # Pure NumPy/math waypoint-to-Twist PD controller + watchdog
│   ├── io.py                        # Supports both .topograph and legacy 3-file topomaps
│   └── navigation.py                # Single-source-of-truth ROS-free BPL & BASS
├── vint_train/models/flownav/       # FlowNav vision + frozen DINOv2 ViT-S monocular depth-prior encoder
├── vint_train/models/logonav/       # LoGoNav (IL_gps / MBRA) metric local-goal visual navigation model
├── ulvn_mapping/
│   ├── ingest.py                    # Image dir / multi-image / .mp4 / .zip / .tar* ingestion
│   └── pipeline.py                  # 7-stage RAVEL wrapper outputting .topograph
├── ulvn_web/
│   ├── app.py                       # FastAPI REST + SSE server
│   ├── jobs.py                      # Persistent SQLite JobManager + detached worker runner
│   └── static/                      # Zero-build vanilla HTML/CSS/JS frontend
├── scripts/
│   ├── run_mapping_pipeline.py      # Delegates to ulvn_mapping.pipeline
│   ├── validate_topomap.py          # Validates .topograph or legacy loose files
│   ├── export_vpr_onnx.py           # Exports MegaLoc/DINOv2/ResNet to ONNX + .onnx.json sidecar
│   └── export_local_planner_onnx.py # Exports ViNT, NoMaD & FlowNav checkpoints to ONNX + TensorRT verification
└── ros2/
    ├── pixi.toml                    # Multi-distro RoboStack workspace (lyrical default, kilted, jazzy)
    ├── pixi.lock                    # Locked ROS 2 workspace (ORT/TensorRT + CUDA 12.8 PyTorch + TF2)
    ├── scripts/setup_trt_env.sh     # Pixi activation hook for CUDA/TensorRT shared libraries
    └── src/ulvn_ros2/               # ROS 2 package (ulvn_planner, ulvn_local_planner, ulvn_flownav_planner, ulvn_logonav_planner, ulvn_pd_controller, ulvn_replay)
```

---

## Prerequisites

- **Linux (`linux-64`)** with an NVIDIA GPU and driver supporting CUDA 12.x+
- **Local workflows:**
  - [`uv`](https://docs.astral.sh/uv/) (installs Python 3.12 automatically)
  - [`pixi`](https://pixi.sh/) (for the ROS 2 environment)
  - `ffmpeg` (optional, recommended for fast `.mp4` frame extraction; falls back to OpenCV if absent)
- **Containerized workflows:**
  - Docker + Docker Compose v2 + NVIDIA Container Toolkit

---

## 1. Setup

### Non-ROS Environment (`uv` — Mapping, Web UI, ONNX Export)

```bash
uv sync --extra mapping --extra web --extra export --extra dev

# Verify CUDA PyTorch is active
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### ROS 2 Environment (`pixi` — Online Localization & Planning)

```bash
cd ros2
pixi install
pixi run build
```

Verify `rclpy` and ONNX Runtime execution providers:

```bash
cd ros2
pixi run python -c "import rclpy, onnxruntime as ort; print(ort.get_available_providers())"
```

To target a different ROS 2 distribution (zero code changes):

```bash
cd ros2
pixi install -e jazzy && pixi run -e jazzy build
# or: pixi install -e kilted && pixi run -e kilted build
```

---

## 2. Building a `.topograph` Map

### Option A: Mapping CLI (`uv`)

`ulvn-map` accepts an image directory, multiple image files, an `.mp4` video, or a `.zip`/`.tar*` archive, and outputs a single self-contained `.topograph` file:

```bash
# From an image directory
uv run ulvn-map \
  --input /path/to/images \
  --output outputs/my_scene.topograph

# From an MP4 video (extract at 1.0 FPS, cap at 300 frames)
uv run ulvn-map \
  --input /path/to/walkthrough.mp4 \
  --video-fps 1.0 \
  --video-max-frames 300 \
  --output outputs/walkthrough.topograph

# From a ZIP or TAR archive
uv run ulvn-map \
  --input /path/to/frames.zip \
  --output outputs/archive_scene.topograph
```

Key flags & safe defaults:
- `--arch megaloc` (choices: `megaloc`, `dinov2_vits14`, `dinov2_vitb14`, `resnet18`, `resnet50`)
- `--img-size 320 320`
- `--index-type flat` (avoids FAISS `IndexHNSWFlat` `range_search` crash)
- `--num-threads 1` (avoids GPU cuDNN races and CPU OpenMP deadlocks)
- `--add-back-threshold 300` (MSF redundant edge add-back threshold)
- `--skip-prune` (keep raw adjacency matrix without MSF pruning)
- `--keep-work-dir` (preserve intermediate RAVEL `.npy`/`.faiss` files)

Validate any `.topograph` file:

```bash
uv run ulvn-validate --topograph outputs/my_scene.topograph
```

### Option B: Mapping Web UI (`uv`)

Launch the FastAPI Web UI on port `8000`:

```bash
uv run ulvn-map-web --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in a browser to:
- Drag and drop multiple images, an `.mp4` video, or a `.zip`/`.tar*` archive.
- Configure mapping and video extraction parameters (safe defaults pre-filled, with inline warnings for unsafe overrides).
- Monitor 7-stage progress (`ingest → encode → index → analyze → matrix → prune → package`) and live logs via SSE.
- Safely close or refresh the browser tab: jobs execute in detached subprocesses tracked in `outputs/web_jobs/jobs.sqlite` and automatically reconnect when the page reopens.
- Cancel active jobs, preview the pruned graph PNG, and download the resulting `.topograph` file.

REST & SSE API endpoints:
- `GET /api/defaults` — default parameters and detected GPU info
- `POST /api/jobs` — multipart streaming upload (`files` + parameter form fields)
- `GET /api/jobs` / `GET /api/jobs/{job_id}` — job list and detailed state
- `GET /api/jobs/{job_id}/events` — SSE live progress + incremental log stream
- `GET /api/jobs/{job_id}/log` — full pipeline log
- `POST /api/jobs/{job_id}/cancel` — terminate queued/running job
- `GET /api/jobs/{job_id}/download` — download `.topograph`
- `GET /api/jobs/{job_id}/preview` — graph visualization PNG read from `.topograph`
- `DELETE /api/jobs/{job_id}` — remove completed/failed/cancelled job workspace

### Option C: Rootless Docker (`docker-compose.mapping.yml`)

```bash
cp .env.example .env

# Start Mapping Web UI on http://localhost:8000
docker compose -f docker-compose.mapping.yml up --build mapping-web

# Or run a one-shot CLI mapping job
docker compose -f docker-compose.mapping.yml run --rm mapping-cli \
  ulvn-map --input /data/my_images --output /outputs/my_scene.topograph
```

---

## 3. ONNX Export & TensorRT Conversion (Plus Vanilla PyTorch Mode)

Online ROS 2 localization (`ulvn_planner`) runs exported ONNX models via ONNX Runtime's **`TensorrtExecutionProvider`**. The ROS 2 local planners (`ulvn_local_planner`, `ulvn_flownav_planner`, and `ulvn_logonav_planner`) support **two inference modes** for **ViNT, NoMaD, FlowNav, and LoGoNav**:

1. **ONNX Runtime / TensorRT mode (`inference_backend: "auto"` | `"tensorrt"` | `"cuda"` | `"cpu"`, default):** Runs exported `.onnx` + `.onnx.json` manifests in FP32 (`trt_fp16: false`) with **zero PyTorch or `diffusers` imports** at runtime (`OnnxViNTRuntime`, `OnnxNoMaDRuntime`, `OnnxFlowNavRuntime`, `OnnxLoGoNavRuntime`).
2. **Vanilla PyTorch mode (`inference_backend: "pytorch"` | `"pytorch_cuda"` | `"pytorch_cpu"`):** Lazily imports PyTorch (`PytorchLocalPlannerRuntime`) and runs native PyTorch FP32 inference (`InferenceViNTTrainer`, `InferenceNoMaDTrainer`, `InferenceFlowNavTrainer`, `InferenceLoGoNavTrainer`) directly from `.pth` checkpoints under `checkpoints/` without requiring ONNX export.

### Checkpoint Layout (ULVN Retrained vs. Original Authors)

Place PyTorch checkpoints under `checkpoints/` in two subfolders:

```text
checkpoints/
├── ulvn/                    # ULVN authors' retrained checkpoints
│   ├── nomad_ulvn.pth
│   └── vint_ulvn.pth
└── original/                # Original ViNT / NoMaD / FlowNav / LoGoNav authors' checkpoints
    ├── nomad.pth            # robodhruv/visualnav-transformer
    ├── vint.pth             # robodhruv/visualnav-transformer
    ├── flownav.pth          # FlowNav flownav_weights.pth (includes frozen DINOv2 ViT-S weights)
    └── logonav.pth          # NHirose/Learning-to-Drive-Anywhere-with-MBRA (IL_gps metric local-goal policy)
```

Model configs live in `config/model_configs/` (`nomad_ulvn.yaml`, `vint_ulvn.yaml`, `nomad_original.yaml`, `vint_original.yaml`, `flownav_original.yaml`, `logonav_original.yaml`). Note that:
- `flownav_weights.pth` (placed at `checkpoints/original/flownav.pth` or `flownav_weights.pth`) already bundles all 175 frozen Depth-Anything-V2 `DINOv2` (`vits`) weights inside `vision_encoder.depth_encoder.*`, so no separate `depth_anything_v2_vits.pth` file is needed at inference or export time.
- The original `vint.pth` training checkpoint pickles `warmup_scheduler.GradualWarmupScheduler` in its unused `scheduler` field; `inference_utils/vint_nomad.py` automatically stubs out missing training-only classes during `torch.load` so no legacy `warmup_scheduler` package is needed.

---

### 3.1 Exporting VPR Encoders (MegaLoc / DINOv2 / ResNet)

Export MegaLoc (`320×320` logical size → `322×322` ViT multiple-of-14 model input, `8448`-dim descriptor):

```bash
uv run ulvn-export-onnx \
  --arch megaloc \
  --img-size 320 320 \
  --output models/megaloc_320x320.onnx
```

To also verify numerical accuracy against PyTorch on real frames (CUDA FP32 + TensorRT):

```bash
uv run ulvn-export-onnx \
  --arch megaloc \
  --img-size 320 320 \
  --output models/megaloc_320x320.onnx \
  --verify-dir /path/to/sample_images
```

Notes:
- By default, models are exported with static batch size `1` for minimal TensorRT latency (pass `--dynamic-batch` if dynamic batching is required).
- The generated `models/megaloc_320x320.onnx.json` sidecar records `arch`, `logical_img_size`, `model_input_size`, `output_dim`, normalization constants, and `sha256`, which `OnnxVPRRuntime` validates against `.topograph` metadata at startup.
- **FP32 default (`trt_fp16: false`) for MegaLoc:** `OnnxVPRRuntime` and `ulvn_planner` default to **TensorRT FP32 (`trt_fp16: false` / `ULVN_TRT_FP16=false`)**, achieving **`0.999997`** cosine similarity to PyTorch at **`3.57 ms/infer` (`~280 Hz` pure GPU, `~58 Hz` including 640×480 PIL preprocessing + BPL/BASS on A100)** while staying accurate across pre-Ampere (Turing `sm_75`, e.g. RTX 2070) and Ampere+ GPUs. Optional FP16 (`trt_fp16: true`) drops MegaLoc cosine similarity to ~`0.9789` due to DINOv2 + Sinkhorn `logsumexp`/`exp` dynamic range.

---

### 3.2 Exporting ViNT, NoMaD, FlowNav & LoGoNav Local Planners (ULVN & Original)

Export **all 6 checkpoints** (`vint_ulvn`, `nomad_ulvn`, `vint_original`, `nomad_original`, `flownav_original`, `logonav_original`) and run automated CUDA ORT FP32 + TensorRT FP32 (and optional `--verify-fp16`) numerical verification:

```bash
# Export and verify all 6 models (ULVN retrained + original ViNT/NoMaD/FlowNav/LoGoNav)
uv run ulvn-export-local-planner \
  --model all \
  --output-dir models \
  --verify-dir /path/to/sample_images

# Or export FlowNav or LoGoNav specifically:
uv run ulvn-export-local-planner --model flownav --output-dir models
uv run ulvn-export-local-planner --model logonav --output-dir models

# Or export a specific group or single model:
#   --model ulvn | original | vint | nomad | flownav | logonav | vint_ulvn | nomad_ulvn | vint_original | nomad_original | flownav_original | logonav_original
# Pass --skip-missing if only a subset of checkpoints is present on disk.
uv run ulvn-export-local-planner --model original --skip-missing --output-dir models
```

Generated artifacts in `models/`:

| Model Name | ROS 2 Alias | Goal Input | Checkpoint Source | ONNX + Manifest Files |
| :--- | :--- | :--- | :--- | :--- |
| `nomad_ulvn` *(default)* | — | Image | `checkpoints/ulvn/nomad_ulvn.pth` | `nomad_ulvn.onnx.json`, `nomad_ulvn_vision.onnx`, `nomad_ulvn_noise_pred.onnx` |
| `vint_ulvn` | — | Image | `checkpoints/ulvn/vint_ulvn.pth` | `vint_ulvn.onnx.json`, `vint_ulvn.onnx` |
| `nomad_original` | `nomad` | Image | `checkpoints/original/nomad.pth` | `nomad_original.onnx.json`, `nomad_original_vision.onnx`, `nomad_original_noise_pred.onnx` |
| `vint_original` | `vint` | Image | `checkpoints/original/vint.pth` | `vint_original.onnx.json`, `vint_original.onnx` |
| `flownav_original` | `flownav` | Image | `checkpoints/original/flownav.pth` | `flownav_original.onnx.json`, `flownav_original_vision.onnx`, `flownav_original_noise_pred.onnx` |
| `logonav_original` | `logonav` | Metric `PointStamped` | `checkpoints/original/logonav.pth` | `logonav_original.onnx.json`, `logonav_original.onnx` |

### 3.3 How TensorRT Conversion & Caching Works

You do **not** run a separate `trtexec` step — ONNX Runtime's `TensorrtExecutionProvider` compiles the `.onnx` graphs into GPU-specific TensorRT `.engine` binaries automatically during the first warmup (either during `ulvn-export-local-planner` verification or on first ROS 2 node startup) and caches them persistently in `ULVN_TRT_CACHE_DIR` (`./cache/trt` by default):

1. **ONNX Graph Cleanups for TensorRT:**
   - **EfficientNet Swish:** `efficientnet_pytorch`'s custom autograd `MemoryEfficientSwish` is replaced with standard `x * sigmoid(x)` (`set_swish(memory_efficient=False)`) so ONNX/TRT fuse it cleanly.
   - **ViNT:** In-place slice assignments (`action_pred[:, :, :2] = ...`) are rewritten out-of-place (`torch.cat`) to avoid `ScatterND` nodes.
   - **NoMaD / FlowNav Vision Encoders:** Boolean `src_key_padding_mask` is replaced with explicit float additive attention masks (`0.0` / `-1e4`) so both goal-conditioned (`goal_mask=0`) and goal-masked (`goal_mask=1`) modes run natively on TensorRT, and `dist_pred_net` is fused as a second output. For **FlowNav**, DINOv2's fractional-scale bicubic `interpolate_pos_encoding` is precomputed into a static `[1, 50, 384]` positional embedding buffer for `98×98` (`7×7` patches) and `AdaptiveAvgPool1d(64)` (`49 → 64` upsampling) is lowered into its exact `[49, 64]` linear pooling matrix (`0.0` discrepancy vs PyTorch).
   - **NoMaD Diffusion / FlowNav Velocity UNet (`noise_pred_net`):** Exported with a dynamic `num_samples` batch axis (`sample`, `timestep`, `global_cond`) and configured with an explicit TensorRT optimization profile (`min=1`, `opt=num_samples`, `max=16`) so one cached engine serves any `num_samples` in `[1, 16]` without recompilation.
   - **Schedulers / Integrators:** NoMaD uses pure-NumPy `NumpyDiffusionScheduler` (`squaredcos_cap_v2` DDPM/DDIM matching `diffusers` to `< 1e-5`); FlowNav uses fixed-step Euler ODE integration over `linspace(0.0, 1.0, k_steps)` (matching `torchdiffeq.odeint(..., method="euler")` without `torchdiffeq`, including `k_steps=1` single-step `0 → 1` mode).
2. **Engine & Timing Cache Behavior:**
   - **Cold build (first time on a GPU architecture, e.g. `sm80`):** TensorRT profiles tactics across EfficientNet's conv layers and saves `TensorrtExecutionProvider_TRTKernel_*.engine` + `TensorrtExecutionProvider_cache_sm*.timing` into `ULVN_TRT_CACHE_DIR`. The very first EfficientNet model takes ~2–3 minutes; subsequent models sharing the same timing cache compile much faster.
   - **Warm startup (cached):** Subsequent startups (including inside Docker when `./cache/trt` is bind-mounted to `/var/cache/ulvn/trt`) load the cached `.engine` in **~1–2 seconds**.
   - **GPU portability:** `.engine` files are tied to the GPU SM architecture and TensorRT version. If you move to a different GPU (e.g. Jetson Orin / RTX 4090 / RTX 5090), simply mount an empty `cache/trt` directory and TensorRT will rebuild engines for that GPU automatically from the same `.onnx` files.
3. **Verified TensorRT & Vanilla PyTorch FP32 Precision & Throughput (A100 80GB PCIe):**
   - **`trt_fp16: false` (TensorRT FP32) is enforced by default across ALL modules (`ulvn_planner`, `ulvn_local_planner`, and `ulvn_flownav_planner`)** so every node maintains near-exact PyTorch parity across **all** GPU generations (including Turing `sm_75` RTX 2070, Ampere `sm_80`, Ada, and Blackwell) while running many times faster than the 10 Hz VPR and 4 Hz local-planner control loops:
     - **MegaLoc `320×320` Global VPR (`ulvn_planner`, target 10 Hz):** `3.57 ms` (**`280.2 Hz`** pure TensorRT FP32; **`17.25 ms` / `58.0 Hz`** full 640×480 PIL + TensorRT FP32 + 200-node BPL & BASS), cosine similarity `0.999997` vs. PyTorch (`14.98 ms` / `66.8 Hz` pure PyTorch GPU).
     - **ViNT (`vint_ulvn` & `vint_original`, target 4 Hz):** `2.20 ms` (**`454.7 Hz`** pure TensorRT FP32; `15.36 ms` / `65.1 Hz` with 7-frame 640×480 PIL resize) vs. `16.50 ms` (`60.6 Hz` pure; `29.83 ms` / `33.5 Hz` with PIL) in vanilla PyTorch FP32 (`max_xy_err <= 1e-4`).
     - **NoMaD (`nomad_ulvn` & `nomad_original`, vision + 10 DDPM steps × 8 samples, target 4 Hz):** `12.93–13.55 ms` (**`73.8–77.3 Hz`** pure TensorRT FP32; `22.9–23.1 ms` / `43.2–43.6 Hz` with 5-frame 640×480 PIL resize; ~15.8 ms / 63 Hz on Turing) vs. `69.3–71.1 ms` (`14.1–14.4 Hz` pure; `79.8–81.4 ms` / `12.3–12.5 Hz` with PIL) in vanilla PyTorch FP32 (`obs_cond` cosine similarity `1.000000`, mean rollout error `<= 0.001`).
     - **FlowNav (`flownav_original`, EfficientNet-B0 + DINOv2 ViT-S depth prior + Euler ODE × 8 samples, target 4 Hz):**
       - `k_steps=10` (default, 9 Euler steps): `12.67 ms` (**`78.9 Hz`** pure TensorRT FP32; `22.63 ms` / `44.2 Hz` with PIL) vs. `66.03 ms` (`15.1 Hz` pure; `76.44 ms` / `13.1 Hz` with PIL) in vanilla PyTorch FP32 (`obs_cond` cosine similarity `1.000000`, mean Euler rollout error `<= 0.001`).
       - `k_steps=5` (4 Euler steps): `7.95 ms` (**`125.8 Hz`** pure TensorRT FP32; `17.99 ms` / `55.6 Hz` with PIL) vs. `41.76 ms` (`23.9 Hz` pure) in vanilla PyTorch FP32.
       - `k_steps=2` (1-step Euler): `5.11 ms` (**`195.5 Hz`** pure TensorRT FP32; `15.18 ms` / `65.9 Hz` with PIL) vs. `27.34 ms` (`36.6 Hz` pure) in vanilla PyTorch FP32.
     - **LoGoNav (`logonav_original`, 6-frame `96×96` EfficientNet-B0 + 4D local goal pose, target 4 Hz):** `1.60 ms` (**`625.4 Hz`** pure TensorRT FP32; `13.53 ms` / `73.9 Hz` with 6-frame 640×480 PIL resize) vs. `8.94 ms` (`111.9 Hz` pure; `20.93 ms` / `47.8 Hz` with PIL) in vanilla PyTorch FP32 (`max_action_err ~ 0.002`, ~`0.15 mm`).
   - **Pre-Ampere (Turing `sm_75`) FP16 caveat:** On pre-Ampere GPUs, `trt_fp16: true` degrades EfficientNet-GroupNorm vision encoders (early GroupNorm layers reduce `x^2` over 36,864 elements in FP16 and saturate `65504`) and MegaLoc Sinkhorn `logsumexp`. Keep `trt_fp16=false` (the default) on Turing; on Ampere+ (`sm_80+`), FP16 can optionally be enabled for local planners via `trt_fp16:=true` or `ULVN_TRT_FP16=true`.
4. **Preventing Silent CPU Fallback:**
   - Pass `ULVN_INFERENCE_BACKEND=tensorrt` (or `inference_backend:=tensorrt`) in production so the node fails fast if `TensorrtExecutionProvider` cannot initialize (e.g. missing GPU passthrough or CUDA/TensorRT shared libraries). `auto` falls back `TensorRT → CUDA → CPU` and logs the active provider at startup.

---

## 4. Running ROS 2 Localization & Graph Planning

The ROS 2 planner requires **only** the `.topograph` file and the exported `.onnx` (+ `.onnx.json`) model — no source image directory, `.npy` files, `data_paths.txt`, or FAISS index.

### Option A: Local Launch (`pixi`)

```bash
cd ros2
ULVN_TOPOGRAPH_PATH=$(realpath ../outputs/my_scene.topograph) \
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_INFERENCE_BACKEND=tensorrt \
pixi run run-planner
```

You can also pass launch arguments directly:

```bash
cd ros2
pixi run bash -c 'source install/setup.bash && ros2 launch ulvn_ros2 ulvn_planner.launch.py \
  topograph_path:=/abs/path/to/my_scene.topograph \
  inference_backend:=auto \
  subgoal_publish_mode:=name'
```

To stream a folder of images onto `/camera/image_raw` for testing without a robot or simulator:

```bash
cd ros2
ULVN_REPLAY_DIR=/path/to/images pixi run run-replay
```

To launch the **ViNT / NoMaD ROS 2 local planner** standalone (defaulting to reading subgoal images from `.topograph`):

```bash
cd ros2
ULVN_TOPOGRAPH_PATH=$(realpath ../outputs/my_scene.topograph) \
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_LOCAL_PLANNER_MODEL=nomad_ulvn \
ULVN_SUBGOAL_INPUT_MODE=topograph \
ULVN_INFERENCE_BACKEND=tensorrt \
pixi run run-local-planner
```

Or launch the **full global + local + PD controller navigation stack** together (publishing `/cmd_vel`):

```bash
cd ros2
ULVN_TOPOGRAPH_PATH=$(realpath ../outputs/my_scene.topograph) \
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_LOCAL_PLANNER_MODEL=nomad_ulvn \
ULVN_IMAGE_TOPIC=/camera/image_raw \
ULVN_CMD_VEL_TOPIC=/cmd_vel \
ULVN_MAX_V=0.3 \
ULVN_MAX_W=0.4 \
pixi run run-navigation
```

To launch the **FlowNav ROS 2 local planner** standalone (`ulvn_flownav_planner`) or the **full ULVN + FlowNav + PD controller stack** (`ulvn_flownav_navigation.launch.py`) in **TensorRT mode**:

```bash
cd ros2
# Standalone FlowNav local planner (TensorRT FP32)
ULVN_TOPOGRAPH_PATH=$(realpath ../outputs/my_scene.topograph) \
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_INFERENCE_BACKEND=tensorrt \
ULVN_FLOWNAV_K_STEPS=10 \
pixi run run-flownav-planner

# Or full 3-node stack (ulvn_planner + ulvn_flownav_planner + ulvn_pd_controller -> /cmd_vel)
ULVN_TOPOGRAPH_PATH=$(realpath ../outputs/my_scene.topograph) \
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_INFERENCE_BACKEND=tensorrt \
ULVN_FLOWNAV_K_STEPS=10 \
ULVN_MAX_V=0.3 \
ULVN_MAX_W=0.4 \
pixi run run-flownav-navigation
```

To run **ViNT, NoMaD, or FlowNav in vanilla PyTorch inference mode** (`inference_backend=pytorch`, loading `.pth` checkpoints directly from `checkpoints/` while keeping `ulvn_planner` global VPR on TensorRT via `ULVN_LOCAL_INFERENCE_BACKEND=pytorch`):

```bash
cd ros2
# Full 3-node stack with FlowNav in vanilla PyTorch mode (global VPR stays on TensorRT)
ULVN_TOPOGRAPH_PATH=$(realpath ../outputs/my_scene.topograph) \
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_CHECKPOINTS_DIR=$(realpath ../checkpoints) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_INFERENCE_BACKEND=tensorrt \
ULVN_LOCAL_INFERENCE_BACKEND=pytorch \
pixi run run-flownav-navigation

# Or run ViNT / NoMaD / FlowNav in vanilla PyTorch via ulvn_navigation.launch.py:
#   ULVN_LOCAL_PLANNER_MODEL=nomad_ulvn | vint_ulvn | nomad | vint | flownav
ULVN_TOPOGRAPH_PATH=$(realpath ../outputs/my_scene.topograph) \
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_CHECKPOINTS_DIR=$(realpath ../checkpoints) \
ULVN_INFERENCE_BACKEND=tensorrt \
ULVN_LOCAL_INFERENCE_BACKEND=pytorch \
ULVN_LOCAL_PLANNER_MODEL=nomad_ulvn \
pixi run run-navigation
```

> **Synchronized speed tuning (`ULVN_MAX_V` & `ULVN_MAX_W`):** Setting `ULVN_MAX_V` / `ULVN_MAX_W` (or `max_v:=... max_w:=...` on `ulvn_navigation.launch.py` / `ulvn_flownav_navigation.launch.py`) updates **both** the local planner (metric waypoint scaling `max_v / frame_rate`) and `ulvn_pd_controller` (velocity & curvature clamping) together so they never drift out of sync. Pass `enable_pd_controller:=false` if you only want `/ulvn/waypoint` without `/cmd_vel`.

You can also run the **PD velocity controller** standalone:

```bash
cd ros2
ULVN_CMD_VEL_TOPIC=/cmd_vel ULVN_MAX_V=0.3 ULVN_MAX_W=0.4 pixi run run-pd-controller
```

To pass subgoal images directly over ROS 2 topics instead of loading from `.topograph`:

```bash
cd ros2
pixi run bash -c 'source install/setup.bash && ros2 launch ulvn_ros2 ulvn_navigation.launch.py \
  topograph_path:=/abs/path/to/my_scene.topograph \
  subgoal_publish_mode:=image \
  subgoal_input_mode:=topic \
  local_planner_model:=vint_ulvn'
```

### Option B: Rootless Docker Compose (`docker-compose.yml`)

`docker-compose.yml` starts the three online ROS 2 services (`ulvn-planner`, `ulvn-local-planner`, and CPU-only `ulvn-pd-controller`) sharing host DDS networking and environment variables from `.env` (`ULVN_IMAGE_TOPIC`, `ULVN_LOCAL_PLANNER_MODEL`, `ULVN_CMD_VEL_TOPIC`, `ULVN_MAX_V`, `ULVN_MAX_W`):

```bash
cp .env.example .env

ULVN_TOPOGRAPH_PATH=$(pwd)/outputs/my_scene.topograph \
ULVN_MODELS_DIR=$(pwd)/models \
ULVN_TRT_CACHE_DIR=$(pwd)/cache/trt \
docker compose up --build
```

To also run the bundled image-folder replay node for self-contained testing:

```bash
ULVN_TOPOGRAPH_PATH=$(pwd)/outputs/my_scene.topograph \
ULVN_REPLAY_DIR=/path/to/images \
docker compose --profile test up --build
```

To build with a different ROS 2 distro (`jazzy` or `kilted`):

```bash
ROS_DISTRO=jazzy ULVN_TOPOGRAPH_PATH=$(pwd)/outputs/my_scene.topograph docker compose up --build
```

> **First startup warmup:** When `TensorrtExecutionProvider` runs for the first time on a GPU, TensorRT compiles and writes `.engine` / `.timing` cache files into `ULVN_TRT_CACHE_DIR` (~30–60s). Subsequent startups reuse the cached engine (~1–2s).

---

## 5. Working with the ROS 2 Planner Node

### Topics

| Direction | Topic | Type | Description |
| :--- | :--- | :--- | :--- |
| **Sub** | `/camera/image_raw` | `sensor_msgs/msg/Image` | Live RGB/BGR/RGBA/BGRA/mono8 camera stream (`depth=1`, drops stale frames) |
| **Sub** | `/ulvn/set_goal_id` | `std_msgs/msg/Int32` | Set global goal by node index (`0..N-1`) |
| **Sub** | `/ulvn/set_goal_name` | `std_msgs/msg/String` | Set global goal by canonical image name or unambiguous basename in `.topograph` |
| **Sub** | `/ulvn/set_goal_image` | `sensor_msgs/msg/Image` | Set global goal using an external third-party image (localized via VPR cosine similarity) |
| **Pub** | `/ulvn/subgoal_name` | `std_msgs/msg/String` | Subgoal canonical image name (published when `subgoal_publish_mode` is `name` or `both`) |
| **Pub** | `/ulvn/subgoal_image` | `sensor_msgs/msg/Image` | Full-resolution subgoal image from `.topograph` (published when `subgoal_publish_mode` is `image` or `both`) |
| **Pub** | `/ulvn/reached_goal` | `std_msgs/msg/Bool` | `true` when `current_node_id == goal_idx` and `subgoal_node_id == goal_idx` |
| **Pub** | `/ulvn/current_node_id` | `std_msgs/msg/Int32` | Current BPL localized node index |
| **Pub** | `/ulvn/subgoal_node_id` | `std_msgs/msg/Int32` | Current BASS subgoal node index |
| **Pub** | `/ulvn/localization_confidence` | `std_msgs/msg/Float32` | BPL posterior confidence at current node |
| **Pub** | `/ulvn/planned_path` | `std_msgs/msg/Int32MultiArray` | Current planned node sequence |
| **Pub (lazy)** | `/ulvn/debug/subgoal_thumbnail` | `sensor_msgs/msg/Image` | Resized `<= thumbnail_max_size` subgoal preview; zero work when subscriber count is `0` |
| **Pub (lazy)** | `/ulvn/debug/global_goal_thumbnail` | `sensor_msgs/msg/Image` | Resized global goal preview; zero work when subscriber count is `0` |

### Setting Goals at Runtime

```bash
# By node index
ros2 topic pub --once /ulvn/set_goal_id std_msgs/msg/Int32 "{data: 42}"

# By image name inside .topograph
ros2 topic pub --once /ulvn/set_goal_name std_msgs/msg/String "{data: '000100.jpg'}"
```

Goals can also be set at startup via `ros2/src/ulvn_ros2/config/ulvn_planner.yaml` (`goal_node_id`, `goal_image_name`, or `goal_image_path`) or environment variables (`ULVN_GOAL_NODE_ID`, `ULVN_GOAL_IMAGE_NAME`).

### Key Parameters (`ros2/src/ulvn_ros2/config/ulvn_planner.yaml`)

- `topograph_path` / `ULVN_TOPOGRAPH_PATH`: path to `.topograph` file (required)
- `onnx_model_path` / `ULVN_ONNX_MODEL_PATH`: explicit ONNX path (otherwise auto-resolved from `models_dir/<vpr_arch>_<W>x<H>.onnx`)
- `inference_backend` / `ULVN_INFERENCE_BACKEND`: `auto` | `tensorrt` | `cuda` | `cpu` (`tensorrt` fails fast if TensorRT EP is unavailable — no silent CPU fallback)
- `image_topic` / `ULVN_IMAGE_TOPIC`: live camera topic (default `/camera/image_raw`)
- `trt_fp16` / `ULVN_TRT_FP16`: `false` (default, near-bit-exact MegaLoc FP32 descriptors across Turing/Ampere+) | `true` (optional FP16)
- `subgoal_publish_mode` / `ULVN_SUBGOAL_PUBLISH_MODE`: `name` (default) | `image` | `both`
- `n_ahead`: number of hops ahead on the planned path (`2`)
- `edge_cost`: `unweighted` | `inverse_weight`
- `bpl_max_steps` (`3`), `bpl_delta` (`5.0`), `replan_if_offpath` (`true`)
- `thumbnail_max_size` (`256`), `global_goal_thumbnail_source` (`input` | `matched_node`)

---

## 6. Working with the ROS 2 Local Planner Nodes (`ulvn_local_planner` & `ulvn_flownav_planner`)

`ulvn_local_planner` (`ulvn_local_planner_node`) runs any of the 5 supported local planners (`nomad_ulvn`, `vint_ulvn`, `nomad_original`/`nomad`, `vint_original`/`vint`, `flownav_original`/`flownav`). `ulvn_flownav_planner` (`ulvn_flownav_planner_node`, configured by `config/ulvn_flownav_planner.yaml` and launched by `ulvn_flownav_planner.launch.py` / `ulvn_flownav_navigation.launch.py`) is a dedicated FlowNav entry point defaulting to `flownav_original` and `k_steps: 10`.

### Subgoal Input Modes (`subgoal_input_mode`)

- **`topograph` (default):** Opens `.topograph` read-only (`TopographReader`) with an LRU image cache and listens to `/ulvn/subgoal_name` (`std_msgs/msg/String`) and `/ulvn/subgoal_node_id` (`std_msgs/msg/Int32`). Pairs directly with `ulvn_planner`'s default `subgoal_publish_mode: "name"` for zero-overhead image transport.
- **`topic`:** Does not require a `.topograph` file; subscribes directly to `/ulvn/subgoal_image` (`sensor_msgs/msg/Image`). Pairs with `ulvn_planner`'s `subgoal_publish_mode: "image"` or `"both"`.

### Topics

| Direction | Topic | Type | Description |
| :--- | :--- | :--- | :--- |
| **Sub** | `/camera/image_raw` | `sensor_msgs/msg/Image` | Live RGB/BGR camera feed (buffered into `context_size + 1` rolling window at `rate_hz`) |
| **Sub** | `/ulvn/subgoal_name` | `std_msgs/msg/String` | Subgoal canonical name in `.topograph` (`subgoal_input_mode=topograph`) |
| **Sub** | `/ulvn/subgoal_node_id` | `std_msgs/msg/Int32` | Subgoal node index in `.topograph` (`subgoal_input_mode=topograph`) |
| **Sub** | `/ulvn/subgoal_image` | `sensor_msgs/msg/Image` | Subgoal image directly over ROS 2 (`subgoal_input_mode=topic`) |
| **Sub** | `/ulvn/reached_goal` | `std_msgs/msg/Bool` | Stops publishing active motion (publishes `[0.0, 0.0]`) when `stop_on_goal_reached=true` |
| **Pub** | `/ulvn/waypoint` | `std_msgs/msg/Float32MultiArray` | Chosen 2D metric waypoint `[x, y]` scaled by `max_v / frame_rate` |
| **Pub** | `/ulvn/sampled_actions` | `std_msgs/msg/Float32MultiArray` | Full predicted trajectory (`[0.0, x0, y0, ...]`) |
| **Pub** | `/ulvn/predicted_distance` | `std_msgs/msg/Float32` | Predicted temporal distance to active subgoal |
| **Pub (lazy)** | `/ulvn/debug/trajectory_marker` | `visualization_msgs/msg/Marker` | RViz `POINTS` trajectory marker in `base_link`; zero work when subscriber count is `0` |
| **Pub (lazy)** | `/ulvn/debug/local_subgoal_thumbnail` | `sensor_msgs/msg/Image` | Active subgoal preview thumbnail; zero work when subscriber count is `0` |

### Key Parameters (`ros2/src/ulvn_ros2/config/ulvn_local_planner.yaml` & `ulvn_flownav_planner.yaml`)

- `model_name` / `ULVN_LOCAL_PLANNER_MODEL`: `nomad_ulvn` (default in `ulvn_local_planner`) | `vint_ulvn` | `nomad_original` (alias: `nomad`) | `vint_original` (alias: `vint`) | `flownav_original` (alias: `flownav`, default in `ulvn_flownav_planner`)
- `inference_backend` / `ULVN_LOCAL_INFERENCE_BACKEND` / `ULVN_INFERENCE_BACKEND`: `auto` | `tensorrt` | `cuda` | `cpu` (ONNX Runtime modes, zero PyTorch imported) | `pytorch` | `pytorch_cuda` | `pytorch_cpu` (vanilla PyTorch mode from `.pth` checkpoints)
- `onnx_model_path` / `ULVN_LOCAL_PLANNER_ONNX_PATH`: optional explicit `.onnx` or `.onnx.json` manifest path (ONNX/TRT modes)
- `checkpoints_dir` / `ULVN_CHECKPOINTS_DIR`: directory containing `ulvn/` and `original/` `.pth` checkpoints (`pytorch` mode)
- `checkpoint_path` / `ULVN_LOCAL_PLANNER_CKPT_PATH` and `model_config_path` / `ULVN_LOCAL_PLANNER_CONFIG_PATH`: optional explicit `.pth` checkpoint and `.yaml` config overrides (`pytorch` mode)
- `subgoal_input_mode` / `ULVN_SUBGOAL_INPUT_MODE`: `topograph` (default) | `topic`
- `image_topic` / `ULVN_IMAGE_TOPIC`: live camera topic (default `/camera/image_raw`)
- `trt_fp16` / `ULVN_TRT_FP16`: `false` (default, exact FP32 across Turing/Ampere+) | `true` (optional FP16 on Ampere+)
- `num_samples` / `ULVN_LOCAL_PLANNER_NUM_SAMPLES`: trajectory sample batch size for NoMaD & FlowNav (default `8`)
- `k_steps` / `ULVN_FLOWNAV_K_STEPS`: FlowNav Euler ODE time-grid points in `[0, 1]` (default `10`; set `2` or `1` for single-step Euler mode)
- `scheduler_type`: `""` (use model manifest default `ddpm`) | `ddpm` | `ddim` (NoMaD)
- `max_v` / `ULVN_MAX_V` (`0.3` m/s), `max_w` / `ULVN_MAX_W` (`0.4` rad/s), `frame_rate` (`4.0`), `rate_hz` (`4.0`), `waypoint_idx` (`3`), `stop_on_goal_reached` (`true`)

---

### 6.1 Working with the ROS 2 LoGoNav Metric-Goal Planner (`ulvn_logonav_planner`)

Unlike ViNT, NoMaD, and FlowNav (which take a subgoal **image**), the released **LoGoNav** policy (`IL_gps` from *Learning to Drive Anywhere with Model-Based Reannotation*) takes 6 RGB context frames (`96×96`, `context_size: 5`) plus a **4D local metric goal pose** in `base_link` (`+X` forward, `+Y` left):

$$\text{goal\_pose} = \left[\frac{x_{\text{base}}}{0.25},\; \frac{y_{\text{base}}}{0.25},\; \cos(\psi_{\text{base}}),\; \sin(\psi_{\text{base}})\right]$$

with `(x_base, y_base)` radially clamped at `goal_max_dist_m = 30.0` m, and outputs 8 cumulative 4D waypoints `[dx_norm, dy_norm, cos(dyaw), sin(dyaw)]` (selecting `waypoint_idx: 2` by default, scaled by `max_v / frame_rate` and sent as 4D `[dx_m, dy_m, hx, hy]` to `ulvn_pd_controller`).

#### TF2 `PointStamped` / `PoseStamped` Goal Handling

- Subscribes to `goal_point_topic` (default `/ulvn/goal_point`, `geometry_msgs/msg/PointStamped`) and optional `goal_pose_topic` (default `/ulvn/goal_pose`, `geometry_msgs/msg/PoseStamped`).
- On **every control tick (`rate_hz`)**, `ulvn_logonav_planner` looks up the TF2 transform from `msg.header.frame_id` (e.g. `odom`, `map`, `camera_link`, `camera_color_optical_frame`, or `base_link`) to `base_frame_id` (default `base_link`) via `tf2_ros` + `tf2_geometry_msgs`, so stationary goals published in `odom`/`map` update continuously in the robot's local frame as the robot moves.
- For `PointStamped` (no orientation quaternion), `psi_base` is computed via `goal_heading_mode`:
  - `"bearing"` *(default)*: $\psi_{\text{base}} = \operatorname{atan2}(y_{\text{base}}, x_{\text{base}})$ (approach bearing toward the goal point).
  - `"zero"`: $\psi_{\text{base}} = 0$ (`(1.0, 0.0)`).
  - For `PoseStamped`, $\psi_{\text{base}}$ is extracted directly from the TF2-transformed goal orientation quaternion.

#### Launching LoGoNav (TensorRT FP32 or Vanilla PyTorch FP32)

```bash
cd ros2
# 1. LoGoNav + PD controller -> /cmd_vel in TensorRT FP32 mode (default)
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_INFERENCE_BACKEND=tensorrt \
ULVN_GOAL_POINT_TOPIC=/ulvn/goal_point \
ULVN_BASE_FRAME_ID=base_link \
ULVN_MAX_V=0.3 \
ULVN_MAX_W=0.4 \
pixi run run-logonav-navigation

# 2. LoGoNav + PD controller -> /cmd_vel in vanilla PyTorch FP32 mode
ULVN_CHECKPOINTS_DIR=$(realpath ../checkpoints) \
ULVN_LOCAL_INFERENCE_BACKEND=pytorch \
ULVN_GOAL_POINT_TOPIC=/ulvn/goal_point \
ULVN_BASE_FRAME_ID=base_link \
pixi run run-logonav-navigation

# 3. Publish a test metric goal (e.g. 3.5 m ahead, 1.0 m left in odom or base_link)
ros2 topic pub --once /ulvn/goal_point geometry_msgs/msg/PointStamped \
  "{header: {frame_id: 'base_link'}, point: {x: 3.5, y: 1.0, z: 0.0}}"
```

---

## 7. Working with the ROS 2 PD Velocity Controller (`ulvn_pd_controller`)

`ulvn_pd_controller` (`ulvn_pd_controller_node`) converts 2D `[dx, dy]` (or 4D `[dx, dy, cos(dyaw), sin(dyaw)]`) metric ego-frame waypoints from `/ulvn/waypoint` into `geometry_msgs/msg/Twist` velocity commands (`linear.x`, `angular.z`).

### Control Law & Safety Features

- **ViNT / NoMaD PD Tracking (`dt = 1 / frame_rate`):**
  - Forward & steering: $v = \text{clip}(dx / dt,\, 0,\, v_{\max})$, $\omega = \operatorname{atan2}(dy, dx) / dt$.
  - Pure lateral (`|dx| < eps`): $v = 0$, $\omega = \operatorname{sign}(dy)\cdot \pi / (2\,dt)$.
  - 4D heading alignment at zero translation (`|dx| < eps` and `|dy| < eps`): $v = 0$, $\omega = \operatorname{clip\_angle}(\operatorname{atan2}(h_y, h_x)) / dt$.
- **Curvature-Preserving Saturation (`preserve_curvature: true`, default):** When $|\omega| > \omega_{\max}$, scales $v \leftarrow v \cdot (\omega_{\max} / |\omega|)$ alongside $\omega \leftarrow \pm \omega_{\max}$ so the turning radius $R = v / \omega$ is preserved on sharp corners instead of understeering wide. Set `preserve_curvature: false` for independent clamping.
- **Immediate Goal Stop & Resumability:** Subscribes to `/ulvn/reached_goal` and immediately publishes a zero `Twist` on arrival without shutting down the node, so publishing a new `/ulvn/set_goal_id` resumes navigation seamlessly.
- **Watchdog Timeout (`waypoint_timeout_sec: 1.0`):** Commands zero `Twist` if waypoints stop arriving or contain non-finite values, and publishes one final zero `Twist` on node shutdown.

### Topics & Key Parameters (`ros2/src/ulvn_ros2/config/ulvn_pd_controller.yaml`)

| Direction | Topic | Type | Description |
| :--- | :--- | :--- | :--- |
| **Sub** | `/ulvn/waypoint` | `std_msgs/msg/Float32MultiArray` | 2D `[dx, dy]` or 4D `[dx, dy, hx, hy]` metric waypoint in `base_link` |
| **Sub** | `/ulvn/reached_goal` | `std_msgs/msg/Bool` | Immediate zero-velocity stop when `true` (`stop_on_goal_reached=true`) |
| **Pub** | `/cmd_vel` | `geometry_msgs/msg/Twist` | Differential-drive command (`linear.x` m/s, `angular.z` rad/s) |

- `cmd_vel_topic` / `ULVN_CMD_VEL_TOPIC`: output `Twist` topic (default `/cmd_vel`; e.g. `/cmd_vel_mux/input/navi` for `twist_mux`)
- `waypoint_topic` / `ULVN_WAYPOINT_TOPIC`: input waypoint topic (default `/ulvn/waypoint`)
- `max_v` / `ULVN_MAX_V` (`0.3` m/s), `max_w` / `ULVN_MAX_W` (`0.4` rad/s), `frame_rate` (`4.0` Hz — keep matched with `ulvn_local_planner`)
- `rate_hz` (`20.0` Hz), `waypoint_timeout_sec` (`1.0` s), `preserve_curvature` (`true`), `publish_zero_when_idle` (`true`), `reverse_mode` (`false`)
- Combined launch overrides (`ulvn_navigation.launch.py`): `enable_pd_controller` (`true`), `planner_params_file`, `local_planner_params_file`, `pd_params_file`

---

## 8. Running the Test Suite

```bash
# Core .topograph, ingestion, Web UI job manager, PD controller, VPR & local planner ONNX/TensorRT export tests
uv run pytest tests/test_topograph.py tests/test_ingest.py tests/test_web_jobs.py tests/test_pd_controller.py tests/test_onnx_export.py tests/test_local_planner_export.py -v

# ROS 2 image utilities, global planner, local planner, and PD controller node tests
cd ros2 && pixi run pytest ../tests/test_ros2_node.py -v
```
