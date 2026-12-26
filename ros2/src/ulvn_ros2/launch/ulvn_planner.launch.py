import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    default_params = os.path.join(pkg_share, "config", "ulvn_planner.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to ulvn_planner YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "topograph_path",
                default_value=os.environ.get("ULVN_TOPOGRAPH_PATH", ""),
                description="Path to .topograph file.",
            ),
            DeclareLaunchArgument(
                "onnx_model_path",
                default_value=os.environ.get("ULVN_ONNX_MODEL_PATH", ""),
                description="Optional explicit path to VPR .onnx model.",
            ),
            DeclareLaunchArgument(
                "models_dir",
                default_value=os.environ.get("ULVN_MODELS_DIR", ""),
                description="Directory containing exported VPR .onnx models.",
            ),
            DeclareLaunchArgument(
                "trt_cache_dir",
                default_value=os.environ.get("ULVN_TRT_CACHE_DIR", ""),
                description="Directory for persistent TensorRT engine/timing caches.",
            ),
            DeclareLaunchArgument(
                "inference_backend",
                default_value=os.environ.get("ULVN_INFERENCE_BACKEND", "auto"),
                description="VPR inference backend (auto|tensorrt|cuda|cpu).",
            ),
            DeclareLaunchArgument(
                "trt_fp16",
                default_value=os.environ.get("ULVN_TRT_FP16", "false"),
                description="Enable TensorRT FP16 precision (default false for exact FP32 across Turing/Ampere+).",
            ),
            DeclareLaunchArgument(
                "image_topic",
                default_value=os.environ.get("ULVN_IMAGE_TOPIC", "/camera/image_raw"),
                description="Input RGB/BGR camera topic.",
            ),
            DeclareLaunchArgument(
                "subgoal_publish_mode",
                default_value=os.environ.get("ULVN_SUBGOAL_PUBLISH_MODE", "name"),
                description="Subgoal output mode (name|image|both).",
            ),
            DeclareLaunchArgument(
                "goal_node_id",
                default_value=os.environ.get("ULVN_GOAL_NODE_ID", "-1"),
                description="Optional startup goal node index (-1 = unset).",
            ),
            DeclareLaunchArgument(
                "goal_image_name",
                default_value=os.environ.get("ULVN_GOAL_IMAGE_NAME", ""),
                description="Optional startup goal image name inside .topograph.",
            ),
            Node(
                package="ulvn_ros2",
                executable="ulvn_planner",
                name="ulvn_planner_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "topograph_path": LaunchConfiguration("topograph_path"),
                        "onnx_model_path": LaunchConfiguration("onnx_model_path"),
                        "models_dir": LaunchConfiguration("models_dir"),
                        "trt_cache_dir": LaunchConfiguration("trt_cache_dir"),
                        "inference_backend": LaunchConfiguration("inference_backend"),
                        "trt_fp16": ParameterValue(
                            LaunchConfiguration("trt_fp16"), value_type=bool
                        ),
                        "image_topic": LaunchConfiguration("image_topic"),
                        "subgoal_publish_mode": LaunchConfiguration("subgoal_publish_mode"),
                        "goal_node_id": ParameterValue(
                            LaunchConfiguration("goal_node_id"), value_type=int
                        ),
                        "goal_image_name": LaunchConfiguration("goal_image_name"),
                    },
                ],
            ),
        ]
    )
