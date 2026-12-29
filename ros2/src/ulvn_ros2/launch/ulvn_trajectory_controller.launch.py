import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    default_params = os.path.join(pkg_share, "config", "ulvn_trajectory_controller.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params,
                description="Path to ulvn_trajectory_controller YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "trajectory_topic",
                default_value=os.environ.get("ULVN_TRAJECTORY_TOPIC", "/ulvn/local_trajectory"),
                description="Input nav_msgs/Path metric trajectory topic in base_frame_id.",
            ),
            DeclareLaunchArgument(
                "waypoint_topic",
                default_value=os.environ.get("ULVN_WAYPOINT_TOPIC", "/ulvn/waypoint"),
                description="Fallback 2D/4D Float32MultiArray waypoint topic.",
            ),
            DeclareLaunchArgument(
                "odom_topic",
                default_value=os.environ.get("ULVN_ODOM_TOPIC", "/odom"),
                description="Input nav_msgs/Odometry topic for inter-plan closed-loop anchoring.",
            ),
            DeclareLaunchArgument(
                "reached_goal_topic",
                default_value="/ulvn/reached_goal",
                description="Boolean goal-reached stop topic.",
            ),
            DeclareLaunchArgument(
                "cmd_vel_topic",
                default_value=os.environ.get("ULVN_CMD_VEL_TOPIC", "/cmd_vel"),
                description="Output geometry_msgs/Twist velocity topic.",
            ),
            DeclareLaunchArgument(
                "base_frame_id",
                default_value=os.environ.get("ULVN_BASE_FRAME_ID", "base_link"),
                description="Robot local frame (+X forward, +Y left).",
            ),
            DeclareLaunchArgument(
                "max_v",
                default_value=os.environ.get("ULVN_MAX_V", "0.45"),
                description="Maximum forward linear velocity (m/s).",
            ),
            DeclareLaunchArgument(
                "max_w",
                default_value=os.environ.get("ULVN_MAX_W", "0.80"),
                description="Maximum angular velocity (rad/s).",
            ),
            DeclareLaunchArgument(
                "rate_hz",
                default_value=os.environ.get("ULVN_CONTROLLER_RATE_HZ", "25.0"),
                description="Closed-loop Twist command publish frequency (Hz).",
            ),
            DeclareLaunchArgument(
                "step_dt_sec",
                default_value=os.environ.get("ULVN_STEP_DT_SEC", "0.30"),
                description="Model temporal step spacing between consecutive waypoints (s).",
            ),
            DeclareLaunchArgument(
                "nominal_step_dist_m",
                default_value=os.environ.get("ULVN_NOMINAL_STEP_DIST_M", "0.14"),
                description="Nominal open-space metric step distance (m) for proportional braking.",
            ),
            DeclareLaunchArgument(
                "target_mode",
                default_value=os.environ.get("ULVN_TARGET_MODE", "lookahead"),
                description="Target point selection along trajectory ('lookahead' | 'index').",
            ),
            DeclareLaunchArgument(
                "lookahead_dist_m",
                default_value=os.environ.get("ULVN_LOOKAHEAD_DIST_M", "0.42"),
                description="Pure-Pursuit lookahead arc distance in meters (when target_mode=lookahead).",
            ),
            DeclareLaunchArgument(
                "waypoint_idx",
                default_value=os.environ.get("ULVN_WAYPOINT_IDX", "2"),
                description="Fixed waypoint index (when target_mode=index).",
            ),
            DeclareLaunchArgument(
                "speed_mode",
                default_value=os.environ.get("ULVN_SPEED_MODE", "proportional"),
                description="Linear speed mode ('proportional' | 'constant' | 'legacy_pd').",
            ),
            DeclareLaunchArgument(
                "heading_blend",
                default_value=os.environ.get("ULVN_HEADING_BLEND", "0.35"),
                description="Blend weight [0..1] on predicted 4D pose heading curvature (0.0 = pure position).",
            ),
            DeclareLaunchArgument(
                "use_pose_heading",
                default_value=os.environ.get("ULVN_USE_POSE_HEADING", "true"),
                description="Use PoseStamped orientations in Path for 4D heading curvature blending.",
            ),
            DeclareLaunchArgument(
                "use_odom_anchoring",
                default_value=os.environ.get("ULVN_USE_ODOM_ANCHORING", "true"),
                description="Anchor trajectories in /odom to compensate motion between visual plans.",
            ),
            DeclareLaunchArgument(
                "trajectory_timeout_sec",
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
                executable="ulvn_trajectory_controller",
                name="ulvn_trajectory_controller_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "trajectory_topic": LaunchConfiguration("trajectory_topic"),
                        "waypoint_topic": LaunchConfiguration("waypoint_topic"),
                        "odom_topic": LaunchConfiguration("odom_topic"),
                        "reached_goal_topic": LaunchConfiguration("reached_goal_topic"),
                        "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                        "base_frame_id": LaunchConfiguration("base_frame_id"),
                        "max_v": ParameterValue(
                            LaunchConfiguration("max_v"), value_type=float
                        ),
                        "max_w": ParameterValue(
                            LaunchConfiguration("max_w"), value_type=float
                        ),
                        "rate_hz": ParameterValue(
                            LaunchConfiguration("rate_hz"), value_type=float
                        ),
                        "step_dt_sec": ParameterValue(
                            LaunchConfiguration("step_dt_sec"), value_type=float
                        ),
                        "nominal_step_dist_m": ParameterValue(
                            LaunchConfiguration("nominal_step_dist_m"), value_type=float
                        ),
                        "target_mode": LaunchConfiguration("target_mode"),
                        "lookahead_dist_m": ParameterValue(
                            LaunchConfiguration("lookahead_dist_m"), value_type=float
                        ),
                        "waypoint_idx": ParameterValue(
                            LaunchConfiguration("waypoint_idx"), value_type=int
                        ),
                        "speed_mode": LaunchConfiguration("speed_mode"),
                        "heading_blend": ParameterValue(
                            LaunchConfiguration("heading_blend"), value_type=float
                        ),
                        "use_pose_heading": ParameterValue(
                            LaunchConfiguration("use_pose_heading"), value_type=bool
                        ),
                        "use_odom_anchoring": ParameterValue(
                            LaunchConfiguration("use_odom_anchoring"), value_type=bool
                        ),
                        "trajectory_timeout_sec": ParameterValue(
                            LaunchConfiguration("trajectory_timeout_sec"), value_type=float
                        ),
                        "preserve_curvature": ParameterValue(
                            LaunchConfiguration("preserve_curvature"), value_type=bool
                        ),
                    },
                ],
            ),
        ]
    )
