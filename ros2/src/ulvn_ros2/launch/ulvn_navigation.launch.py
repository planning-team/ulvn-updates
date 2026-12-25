import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    planner_launch = os.path.join(pkg_share, "launch", "ulvn_planner.launch.py")
    local_launch = os.path.join(pkg_share, "launch", "ulvn_local_planner.launch.py")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "topograph_path",
                default_value=os.environ.get("ULVN_TOPOGRAPH_PATH", ""),
                description="Path to .topograph file.",
            ),
            DeclareLaunchArgument(
                "models_dir",
                default_value=os.environ.get("ULVN_MODELS_DIR", ""),
                description="Directory containing exported VPR and local-planner ONNX models.",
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
                "subgoal_publish_mode",
                default_value=os.environ.get("ULVN_SUBGOAL_PUBLISH_MODE", "name"),
                description="Global planner subgoal output mode (name|image|both).",
            ),
            DeclareLaunchArgument(
                "subgoal_input_mode",
                default_value=os.environ.get("ULVN_SUBGOAL_INPUT_MODE", "topograph"),
                description="Local planner subgoal input mode (topograph|topic).",
            ),
            DeclareLaunchArgument(
                "local_planner_model",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_MODEL", "nomad_ulvn"),
                description="Local planner model (nomad_ulvn | vint_ulvn | nomad_original | vint_original | nomad | vint).",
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
            GroupAction(
                scoped=True,
                forwarding=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(planner_launch),
                        launch_arguments={
                            "topograph_path": LaunchConfiguration("topograph_path"),
                            "models_dir": LaunchConfiguration("models_dir"),
                            "trt_cache_dir": LaunchConfiguration("trt_cache_dir"),
                            "inference_backend": LaunchConfiguration("inference_backend"),
                            "subgoal_publish_mode": LaunchConfiguration("subgoal_publish_mode"),
                            "goal_node_id": LaunchConfiguration("goal_node_id"),
                            "goal_image_name": LaunchConfiguration("goal_image_name"),
                        }.items(),
                    )
                ],
            ),
            GroupAction(
                scoped=True,
                forwarding=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(local_launch),
                        launch_arguments={
                            "model_name": LaunchConfiguration("local_planner_model"),
                            "models_dir": LaunchConfiguration("models_dir"),
                            "trt_cache_dir": LaunchConfiguration("trt_cache_dir"),
                            "inference_backend": LaunchConfiguration("inference_backend"),
                            "subgoal_input_mode": LaunchConfiguration("subgoal_input_mode"),
                            "topograph_path": LaunchConfiguration("topograph_path"),
                        }.items(),
                    )
                ],
            ),
        ]
    )
