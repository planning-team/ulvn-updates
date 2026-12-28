#!/usr/bin/env bash

ULVN_TOPOGRAPH_PATH="/home/beluga/artifacts/topographs/graph-debug-2.topograph" \
ULVN_MODELS_DIR="/home/beluga/projects/ulvn-updates/models" \
ULVN_TRT_CACHE_DIR="/home/beluga/projects/ulvn-updates/cache/trt" \
ULVN_INFERENCE_BACKEND=tensorrt \
ULVN_SUBGOAL_PUBLISH_MODE=both \
ULVN_LOCAL_PLANNER_MODEL=nomad_original \
ULVN_IMAGE_TOPIC="/camera/camera/color/image_raw" \
ULVN_CMD_VEL_TOPIC=/cmd_vel \
ULVN_MAX_V=0.3 \
ULVN_MAX_W=0.4 \
pixi run --frozen --no-install run-navigation
