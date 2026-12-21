import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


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
                "inference_backend",
                default_value=os.environ.get("ULVN_INFERENCE_BACKEND", "auto"),
                description="VPR inference backend (auto|tensorrt|cuda|cpu).",
            ),
            DeclareLaunchArgument(
                "subgoal_publish_mode",
                default_value=os.environ.get("ULVN_SUBGOAL_PUBLISH_MODE", "name"),
                description="Subgoal output mode (name|image|both).",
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
                        "inference_backend": LaunchConfiguration("inference_backend"),
                        "subgoal_publish_mode": LaunchConfiguration("subgoal_publish_mode"),
                    },
                ],
            ),
        ]
    )
