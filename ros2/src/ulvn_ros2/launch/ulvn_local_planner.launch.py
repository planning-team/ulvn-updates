import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    default_params = os.path.join(pkg_share, "config", "ulvn_local_planner.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to ulvn_local_planner YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "model_name",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_MODEL", "nomad_ulvn"),
                description="Local planner model (nomad_ulvn | vint_ulvn | nomad_original | vint_original | nomad | vint).",
            ),
            DeclareLaunchArgument(
                "onnx_model_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_ONNX_PATH", ""),
                description="Optional explicit path to local planner .onnx or .onnx.json manifest.",
            ),
            DeclareLaunchArgument(
                "models_dir",
                default_value=os.environ.get("ULVN_MODELS_DIR", ""),
                description="Directory containing exported ONNX models.",
            ),
            DeclareLaunchArgument(
                "trt_cache_dir",
                default_value=os.environ.get("ULVN_TRT_CACHE_DIR", ""),
                description="Directory for persistent TensorRT engine/timing caches.",
            ),
            DeclareLaunchArgument(
                "inference_backend",
                default_value=os.environ.get("ULVN_INFERENCE_BACKEND", "auto"),
                description="Inference backend (auto|tensorrt|cuda|cpu).",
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
                "num_samples",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_NUM_SAMPLES", "8"),
                description="Number of diffusion trajectory samples (NoMaD).",
            ),
            Node(
                package="ulvn_ros2",
                executable="ulvn_local_planner",
                name="ulvn_local_planner_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "model_name": LaunchConfiguration("model_name"),
                        "onnx_model_path": LaunchConfiguration("onnx_model_path"),
                        "models_dir": LaunchConfiguration("models_dir"),
                        "trt_cache_dir": LaunchConfiguration("trt_cache_dir"),
                        "inference_backend": LaunchConfiguration("inference_backend"),
                        "subgoal_input_mode": LaunchConfiguration("subgoal_input_mode"),
                        "topograph_path": LaunchConfiguration("topograph_path"),
                        "num_samples": ParameterValue(
                            LaunchConfiguration("num_samples"), value_type=int
                        ),
                    },
                ],
            ),
        ]
    )
