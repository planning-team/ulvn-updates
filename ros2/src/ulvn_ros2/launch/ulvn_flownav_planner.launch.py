import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    default_params = os.path.join(pkg_share, "config", "ulvn_flownav_planner.yaml")
    default_model = (
        os.environ.get("ULVN_FLOWNAV_MODEL", "").strip()
        or os.environ.get("ULVN_LOCAL_PLANNER_MODEL", "").strip()
        or "flownav_original"
    )
    default_backend = os.environ.get(
        "ULVN_LOCAL_INFERENCE_BACKEND",
        os.environ.get("ULVN_INFERENCE_BACKEND", "auto"),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to ulvn_flownav_planner YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "model_name",
                default_value=default_model,
                description="FlowNav model identifier (flownav_original | flownav).",
            ),
            DeclareLaunchArgument(
                "onnx_model_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_ONNX_PATH", ""),
                description="Optional explicit path to FlowNav .onnx.json manifest.",
            ),
            DeclareLaunchArgument(
                "models_dir",
                default_value=os.environ.get("ULVN_MODELS_DIR", ""),
                description="Directory containing exported FlowNav ONNX models.",
            ),
            DeclareLaunchArgument(
                "checkpoint_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_CKPT_PATH", ""),
                description="Optional explicit PyTorch .pth checkpoint path (when inference_backend=pytorch).",
            ),
            DeclareLaunchArgument(
                "model_config_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_CONFIG_PATH", ""),
                description="Optional explicit FlowNav YAML config path (when inference_backend=pytorch).",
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
                description="Enable TensorRT FP16 precision (default false for exact FP32 across Turing/Ampere+).",
            ),
            DeclareLaunchArgument(
                "subgoal_input_mode",
                default_value=os.environ.get("ULVN_SUBGOAL_INPUT_MODE", "topograph"),
                description="Subgoal image source (topograph | topic). Default: topograph.",
            ),
            DeclareLaunchArgument(
                "topograph_path",
                default_value=os.environ.get("ULVN_TOPOGRAPH_PATH", ""),
                description="Path to .topograph file (required when subgoal_input_mode=topograph).",
            ),
            DeclareLaunchArgument(
                "image_topic",
                default_value=os.environ.get("ULVN_IMAGE_TOPIC", "/camera/image_raw"),
                description="Input RGB/BGR camera topic.",
            ),
            DeclareLaunchArgument(
                "num_samples",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_NUM_SAMPLES", "8"),
                description="Number of trajectory samples integrated in parallel.",
            ),
            DeclareLaunchArgument(
                "k_steps",
                default_value=os.environ.get("ULVN_FLOWNAV_K_STEPS", "10"),
                description="Number of FlowNav Euler ODE time-grid points in [0, 1] (default: 10).",
            ),
            DeclareLaunchArgument(
                "max_v",
                default_value=os.environ.get("ULVN_MAX_V", "0.3"),
                description="Maximum linear speed (m/s) used for metric waypoint scaling.",
            ),
            DeclareLaunchArgument(
                "max_w",
                default_value=os.environ.get("ULVN_MAX_W", "0.4"),
                description="Maximum angular speed (rad/s).",
            ),
            Node(
                package="ulvn_ros2",
                executable="ulvn_flownav_planner",
                name="ulvn_flownav_planner_node",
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
                        "subgoal_input_mode": LaunchConfiguration("subgoal_input_mode"),
                        "topograph_path": LaunchConfiguration("topograph_path"),
                        "image_topic": LaunchConfiguration("image_topic"),
                        "num_samples": ParameterValue(
                            LaunchConfiguration("num_samples"), value_type=int
                        ),
                        "k_steps": ParameterValue(
                            LaunchConfiguration("k_steps"), value_type=int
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
