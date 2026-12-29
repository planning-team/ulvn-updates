import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    default_params = os.path.join(pkg_share, "config", "ulvn_logonav_planner.yaml")
    default_model = os.environ.get("ULVN_LOGONAV_MODEL", "").strip() or "logonav_original"
    default_backend = os.environ.get(
        "ULVN_LOCAL_INFERENCE_BACKEND",
        os.environ.get("ULVN_INFERENCE_BACKEND", "auto"),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to ulvn_logonav_planner YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "model_name",
                default_value=default_model,
                description="LoGoNav model identifier (logonav_original | logonav).",
            ),
            DeclareLaunchArgument(
                "onnx_model_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_ONNX_PATH", ""),
                description="Optional explicit path to LoGoNav .onnx or .onnx.json manifest.",
            ),
            DeclareLaunchArgument(
                "models_dir",
                default_value=os.environ.get("ULVN_MODELS_DIR", ""),
                description="Directory containing exported LoGoNav ONNX models.",
            ),
            DeclareLaunchArgument(
                "checkpoint_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_CKPT_PATH", ""),
                description="Optional explicit PyTorch .pth checkpoint path (when inference_backend=pytorch).",
            ),
            DeclareLaunchArgument(
                "model_config_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_CONFIG_PATH", ""),
                description="Optional explicit LoGoNav YAML config path (when inference_backend=pytorch).",
            ),
            DeclareLaunchArgument(
                "checkpoints_dir",
                default_value=os.environ.get("ULVN_CHECKPOINTS_DIR", ""),
                description="Directory containing PyTorch checkpoints (when inference_backend=pytorch).",
            ),
            DeclareLaunchArgument(
                "trt_cache_dir",
                default_value=os.environ.get("ULVN_TRT_CACHE_DIR", ""),
                description="Directory for persistent TensorRT engine/timing caches.",
            ),
            DeclareLaunchArgument(
                "inference_backend",
                default_value=default_backend,
                description="Inference backend (auto|tensorrt|cuda|cpu|pytorch|pytorch_cuda|pytorch_cpu).",
            ),
            DeclareLaunchArgument(
                "trt_fp16",
                default_value=os.environ.get("ULVN_TRT_FP16", "false"),
                description="Enable TensorRT FP16 precision (default false = FP32).",
            ),
            DeclareLaunchArgument(
                "center_crop_4_3",
                default_value=os.environ.get("ULVN_IMAGE_CENTER_CROP", "false"),
                description="Optional 4:3 center-crop before 96x96 resize (default false preserves full camera FOV).",
            ),
            DeclareLaunchArgument(
                "image_interpolation",
                default_value=os.environ.get("ULVN_IMAGE_INTERPOLATION", "lanczos"),
                description="PIL resize filter ('lanczos' | 'bilinear' | 'bicubic').",
            ),
            DeclareLaunchArgument(
                "goal_point_topic",
                default_value=os.environ.get("ULVN_GOAL_POINT_TOPIC", "/ulvn/goal_point"),
                description="Input geometry_msgs/PointStamped goal topic (transformed via TF2 into base_frame_id).",
            ),
            DeclareLaunchArgument(
                "goal_pose_topic",
                default_value=os.environ.get("ULVN_GOAL_POSE_TOPIC", "/ulvn/goal_pose"),
                description="Optional geometry_msgs/PoseStamped goal topic (with explicit goal orientation).",
            ),
            DeclareLaunchArgument(
                "base_frame_id",
                default_value=os.environ.get("ULVN_BASE_FRAME_ID", "base_link"),
                description="Target robot local TF frame (+X forward, +Y left). Default: base_link.",
            ),
            DeclareLaunchArgument(
                "goal_heading_mode",
                default_value=os.environ.get("ULVN_LOGONAV_GOAL_HEADING_MODE", "bearing"),
                description="Heading convention for PointStamped goals ('bearing' = atan2(y,x) | 'zero' = 0 rad).",
            ),
            DeclareLaunchArgument(
                "goal_reached_dist_m",
                default_value=os.environ.get("ULVN_GOAL_REACHED_DIST_M", "0.35"),
                description="Auto-stop Euclidean distance threshold in meters (0.0 = disabled).",
            ),
            DeclareLaunchArgument(
                "image_topic",
                default_value=os.environ.get("ULVN_IMAGE_TOPIC", "/camera/image_raw"),
                description="Input RGB/BGR camera topic.",
            ),
            DeclareLaunchArgument(
                "trajectory_topic",
                default_value=os.environ.get("ULVN_TRAJECTORY_TOPIC", "/ulvn/local_trajectory"),
                description="Output nav_msgs/Path 8-waypoint metric trajectory topic.",
            ),
            DeclareLaunchArgument(
                "rate_hz",
                default_value=os.environ.get("ULVN_LOGONAV_RATE_HZ", "3.33"),
                description="Context sampling and policy inference rate (Hz; training rate is 3.33 Hz).",
            ),
            DeclareLaunchArgument(
                "frame_rate",
                default_value=os.environ.get("ULVN_FRAME_RATE", "3.33"),
                description="Nominal frame rate used when waypoint_scale_mode=max_v_over_rate.",
            ),
            DeclareLaunchArgument(
                "waypoint_scale_mode",
                default_value=os.environ.get("ULVN_WAYPOINT_SCALE_MODE", "metric_spacing"),
                description="Waypoint un-normalization ('metric_spacing' | 'max_v_over_rate' for legacy rollback).",
            ),
            DeclareLaunchArgument(
                "waypoint_spacing_m",
                default_value=os.environ.get("ULVN_WAYPOINT_SPACING_M", "0.125"),
                description="Metric step scale in meters when waypoint_scale_mode=metric_spacing (LoGoNav training = 0.125).",
            ),
            DeclareLaunchArgument(
                "waypoint_idx",
                default_value=os.environ.get("ULVN_WAYPOINT_IDX", "2"),
                description="Predicted waypoint index for /ulvn/waypoint (0..7; upstream LoGoNav default is 2).",
            ),
            DeclareLaunchArgument(
                "pad_context_on_start",
                default_value=os.environ.get("ULVN_PAD_CONTEXT_ON_START", "true"),
                description="Pad initial observation queue on first frame to avoid cold-start delay.",
            ),
            DeclareLaunchArgument(
                "max_v",
                default_value=os.environ.get("ULVN_MAX_V", "0.45"),
                description="Maximum linear speed (m/s).",
            ),
            DeclareLaunchArgument(
                "max_w",
                default_value=os.environ.get("ULVN_MAX_W", "0.80"),
                description="Maximum angular speed (rad/s).",
            ),
            Node(
                package="ulvn_ros2",
                executable="ulvn_logonav_planner",
                name="ulvn_logonav_planner_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "model_name": LaunchConfiguration("model_name"),
                        "onnx_model_path": LaunchConfiguration("onnx_model_path"),
                        "models_dir": LaunchConfiguration("models_dir"),
                        "checkpoint_path": LaunchConfiguration("checkpoint_path"),
                        "model_config_path": LaunchConfiguration("model_config_path"),
                        "checkpoints_dir": LaunchConfiguration("checkpoints_dir"),
                        "trt_cache_dir": LaunchConfiguration("trt_cache_dir"),
                        "inference_backend": LaunchConfiguration("inference_backend"),
                        "trt_fp16": ParameterValue(
                            LaunchConfiguration("trt_fp16"), value_type=bool
                        ),
                        "center_crop_4_3": ParameterValue(
                            LaunchConfiguration("center_crop_4_3"), value_type=bool
                        ),
                        "image_interpolation": LaunchConfiguration("image_interpolation"),
                        "goal_point_topic": LaunchConfiguration("goal_point_topic"),
                        "goal_pose_topic": LaunchConfiguration("goal_pose_topic"),
                        "base_frame_id": LaunchConfiguration("base_frame_id"),
                        "goal_heading_mode": LaunchConfiguration("goal_heading_mode"),
                        "goal_reached_dist_m": ParameterValue(
                            LaunchConfiguration("goal_reached_dist_m"), value_type=float
                        ),
                        "image_topic": LaunchConfiguration("image_topic"),
                        "trajectory_topic": LaunchConfiguration("trajectory_topic"),
                        "rate_hz": ParameterValue(
                            LaunchConfiguration("rate_hz"), value_type=float
                        ),
                        "frame_rate": ParameterValue(
                            LaunchConfiguration("frame_rate"), value_type=float
                        ),
                        "waypoint_scale_mode": LaunchConfiguration("waypoint_scale_mode"),
                        "waypoint_spacing_m": ParameterValue(
                            LaunchConfiguration("waypoint_spacing_m"), value_type=float
                        ),
                        "waypoint_idx": ParameterValue(
                            LaunchConfiguration("waypoint_idx"), value_type=int
                        ),
                        "pad_context_on_start": ParameterValue(
                            LaunchConfiguration("pad_context_on_start"), value_type=bool
                        ),
                        "max_v": ParameterValue(
                            LaunchConfiguration("max_v"), value_type=float
                        ),
                        "max_w": ParameterValue(
                            LaunchConfiguration("max_w"), value_type=float
                        ),
                    },
                ],
            ),
        ]
    )
