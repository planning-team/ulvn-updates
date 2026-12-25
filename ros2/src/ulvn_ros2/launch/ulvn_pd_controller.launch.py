import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    default_params = os.path.join(pkg_share, "config", "ulvn_pd_controller.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to ulvn_pd_controller YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "waypoint_topic",
                default_value=os.environ.get("ULVN_WAYPOINT_TOPIC", "/ulvn/waypoint"),
                description="Input 2D/4D metric waypoint topic.",
            ),
            DeclareLaunchArgument(
                "reached_goal_topic",
                default_value="/ulvn/reached_goal",
                description="Boolean goal-reached stop topic.",
            ),
            DeclareLaunchArgument(
                "cmd_vel_topic",
                default_value=os.environ.get("ULVN_CMD_VEL_TOPIC", "/cmd_vel"),
                description="Output geometry_msgs/Twist velocity topic (e.g. /cmd_vel or /cmd_vel_nav).",
            ),
            DeclareLaunchArgument(
                "max_v",
                default_value=os.environ.get("ULVN_MAX_V", "0.3"),
                description="Maximum forward linear velocity (m/s).",
            ),
            DeclareLaunchArgument(
                "max_w",
                default_value=os.environ.get("ULVN_MAX_W", "0.4"),
                description="Maximum angular velocity (rad/s).",
            ),
            DeclareLaunchArgument(
                "frame_rate",
                default_value=os.environ.get("ULVN_FRAME_RATE", "4.0"),
                description="Local planner observation/action frame rate (Hz, defines dt = 1 / frame_rate).",
            ),
            DeclareLaunchArgument(
                "rate_hz",
                default_value="20.0",
                description="Twist command publish frequency (Hz).",
            ),
            DeclareLaunchArgument(
                "waypoint_timeout_sec",
                default_value="1.0",
                description="Watchdog timeout (s) before commanding zero velocity.",
            ),
            DeclareLaunchArgument(
                "preserve_curvature",
                default_value="true",
                description="Scale v down proportionally when |w| exceeds max_w to preserve turning radius.",
            ),
            Node(
                package="ulvn_ros2",
                executable="ulvn_pd_controller",
                name="ulvn_pd_controller_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "waypoint_topic": LaunchConfiguration("waypoint_topic"),
                        "reached_goal_topic": LaunchConfiguration("reached_goal_topic"),
                        "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                        "max_v": ParameterValue(
                            LaunchConfiguration("max_v"), value_type=float
                        ),
                        "max_w": ParameterValue(
                            LaunchConfiguration("max_w"), value_type=float
                        ),
                        "frame_rate": ParameterValue(
                            LaunchConfiguration("frame_rate"), value_type=float
                        ),
                        "rate_hz": ParameterValue(
                            LaunchConfiguration("rate_hz"), value_type=float
                        ),
                        "waypoint_timeout_sec": ParameterValue(
                            LaunchConfiguration("waypoint_timeout_sec"), value_type=float
                        ),
                        "preserve_curvature": ParameterValue(
                            LaunchConfiguration("preserve_curvature"), value_type=bool
                        ),
                    },
                ],
            ),
        ]
    )
