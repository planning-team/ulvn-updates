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
| **Containerization** | None | Rootless (`USER ${UID}:${GID}`) NVIDIA GPU Dockerfiles and Compose stacks for both Mapping (`docker-compose.mapping.yml`) and ROS 2 (`docker-compose.yml`) |

---

## Architecture & Repository Additions

```text
ulvn-updates/
├── pyproject.toml                   # uv project (Python 3.12, CUDA PyTorch, extras: mapping/web/export/dev)
├── uv.lock                          # Locked non-ROS dependencies
├── .env.example                     # Default environment variables for Docker Compose
├── docker-compose.yml               # Rootless ROS 2 planner + test replay stack
├── docker-compose.mapping.yml       # Rootless Mapping Web UI + CLI stack
├── docker/
│   ├── Dockerfile.mapping           # Rootless CUDA + uv + ffmpeg image
│   └── Dockerfile.ros2              # Rootless CUDA 12 + Pixi + ROS 2 + ORT/TensorRT image
├── ulvn_core/
│   ├── topograph.py                 # SQLite3 .topograph writer/reader/validator
│   ├── vpr_runtime.py               # Pure NumPy + Pillow + ONNX Runtime (TensorRT/CUDA/CPU)
│   ├── io.py                        # Supports both .topograph and legacy 3-file topomaps
│   └── navigation.py                # Single-source-of-truth ROS-free BPL & BASS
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
│   └── export_vpr_onnx.py           # Exports MegaLoc/DINOv2/ResNet to ONNX + .onnx.json sidecar
└── ros2/
    ├── pixi.toml                    # Multi-distro RoboStack workspace (lyrical default, kilted, jazzy)
    ├── pixi.lock                    # Locked ROS 2 workspace
    ├── scripts/setup_trt_env.sh     # Pixi activation hook for CUDA/TensorRT shared libraries
    └── src/ulvn_ros2/               # ROS 2 ament_python package (ulvn_planner, ulvn_replay)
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

## 3. Exporting the VPR Encoder to ONNX

Online ROS 2 localization runs **without PyTorch**, using an exported ONNX model and its `.onnx.json` sidecar metadata file.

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
- **FP16 vs FP32 note for MegaLoc:** TensorRT FP32 achieves ~`0.999994` cosine similarity to PyTorch (~16–20 ms/frame on A100), whereas forced TensorRT FP16 (`trt_fp16: true`) runs slightly faster (~10–15 ms/frame) with ~`0.9789` cosine similarity due to DINOv2 + Sinkhorn `logsumexp`/`exp` dynamic range. Set `trt_fp16: false` in `ulvn_planner.yaml` if you require near-bit-exact FP32 descriptors.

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

### Option B: Rootless Docker Compose (`docker-compose.yml`)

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
- `trt_fp16`: `true` | `false`
- `subgoal_publish_mode` / `ULVN_SUBGOAL_PUBLISH_MODE`: `name` (default) | `image` | `both`
- `n_ahead`: number of hops ahead on the planned path (`2`)
- `edge_cost`: `unweighted` | `inverse_weight`
- `bpl_max_steps` (`3`), `bpl_delta` (`5.0`), `replan_if_offpath` (`true`)
- `thumbnail_max_size` (`256`), `global_goal_thumbnail_source` (`input` | `matched_node`)

---

## 6. Running the Test Suite

```bash
# Core .topograph, ingestion, Web UI job manager, and ONNX/TensorRT export tests
uv run pytest tests/test_topograph.py tests/test_ingest.py tests/test_web_jobs.py tests/test_onnx_export.py -v

# ROS 2 image utilities and planner node tests
cd ros2 && pixi run pytest ../tests/test_ros2_node.py -v
```
