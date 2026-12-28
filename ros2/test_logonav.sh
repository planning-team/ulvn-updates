#!/usr/bin/env bash

ULVN_MODELS_DIR=$(realpath ../models) \
ULVN_TRT_CACHE_DIR=$(realpath ../cache/trt) \
ULVN_INFERENCE_BACKEND=tensorrt \
ULVN_GOAL_POINT_TOPIC=/traverse/goal \
ULVN_BASE_FRAME_ID=base_link \
ULVN_IMAGE_TOPIC="/camera/camera/color/image_raw" \
ULVN_MAX_V=0.3 \
ULVN_MAX_W=0.4 \
pixi run --frozen --no-install run-logonav-navigation
