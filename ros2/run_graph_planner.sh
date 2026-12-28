#!/usr/bin/env bash

ULVN_TOPOGRAPH_PATH="/home/beluga/artifacts/topographs/traj-1.topograph" \
ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_INFERENCE_BACKEND=tensorrt \
ULVN_IMAGE_TOPIC="/camera/camera/color/image_raw" \
ULVN_SUBGOAL_PUBLISH_MODE="both" \
ULVN_GOAL_IMAGE_NAME="000193.jpg" \
pixi run --frozen --no-install run-planner
