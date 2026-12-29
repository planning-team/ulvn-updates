#!/usr/bin/env bash

# Quick rollback flags (uncomment or override in env to revert individual updates):
#   ULVN_CONTROLLER_TYPE=pd                  # Use legacy ulvn_pd_controller instead of ulvn_trajectory_controller
#   ULVN_WAYPOINT_SCALE_MODE=max_v_over_rate # Legacy max_v / frame_rate scaling instead of 0.125m training spacing
#   ULVN_LOGONAV_RATE_HZ=4.0 ULVN_FRAME_RATE=4.0
#   ULVN_USE_ODOM_ANCHORING=false            # Disable /odom trajectory anchoring
#   ULVN_HEADING_BLEND=0.0                   # Pure position curvature without 4D (hx, hy) heading blend
#   ULVN_SPEED_MODE=constant                 # Disable proportional model speed braking
#   ULVN_GOAL_REACHED_DIST_M=0.0             # Disable auto-stop at goal
#   ULVN_PAD_CONTEXT_ON_START=false          # Disable startup context padding

: "${ULVN_MODELS_DIR:=$(realpath ../models)}"
: "${ULVN_TRT_CACHE_DIR:=$(realpath ../cache/trt)}"
: "${ULVN_INFERENCE_BACKEND:=tensorrt}"
: "${ULVN_GOAL_POINT_TOPIC:=/traverse/goal}"
: "${ULVN_BASE_FRAME_ID:=base_link}"
: "${ULVN_IMAGE_TOPIC:=/camera/camera/color/image_raw}"
: "${ULVN_ODOM_TOPIC:=/odom}"
: "${ULVN_CONTROLLER_TYPE:=trajectory}"
: "${ULVN_MAX_V:=0.45}"
: "${ULVN_MAX_W:=0.80}"
: "${ULVN_LOGONAV_RATE_HZ:=3.33}"
: "${ULVN_FRAME_RATE:=3.33}"
: "${ULVN_WAYPOINT_SCALE_MODE:=metric_spacing}"
: "${ULVN_WAYPOINT_SPACING_M:=0.125}"
: "${ULVN_LOOKAHEAD_DIST_M:=0.42}"
: "${ULVN_HEADING_BLEND:=0.35}"
: "${ULVN_SPEED_MODE:=proportional}"
: "${ULVN_TARGET_MODE:=lookahead}"
: "${ULVN_USE_ODOM_ANCHORING:=true}"
: "${ULVN_GOAL_REACHED_DIST_M:=0.35}"
: "${ULVN_PAD_CONTEXT_ON_START:=true}"
: "${ULVN_IMAGE_CENTER_CROP:=false}"
: "${ULVN_IMAGE_INTERPOLATION:=lanczos}"

export ULVN_MODELS_DIR ULVN_TRT_CACHE_DIR ULVN_INFERENCE_BACKEND \
  ULVN_GOAL_POINT_TOPIC ULVN_BASE_FRAME_ID ULVN_IMAGE_TOPIC ULVN_ODOM_TOPIC \
  ULVN_CONTROLLER_TYPE ULVN_MAX_V ULVN_MAX_W ULVN_LOGONAV_RATE_HZ ULVN_FRAME_RATE \
  ULVN_WAYPOINT_SCALE_MODE ULVN_WAYPOINT_SPACING_M ULVN_LOOKAHEAD_DIST_M \
  ULVN_HEADING_BLEND ULVN_SPEED_MODE ULVN_TARGET_MODE ULVN_USE_ODOM_ANCHORING \
  ULVN_GOAL_REACHED_DIST_M ULVN_PAD_CONTEXT_ON_START ULVN_IMAGE_CENTER_CROP \
  ULVN_IMAGE_INTERPOLATION

pixi run --frozen --no-install run-logonav-navigation
