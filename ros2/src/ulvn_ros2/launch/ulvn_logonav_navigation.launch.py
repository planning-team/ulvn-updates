import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    logonav_launch = os.path.join(pkg_share, "launch", "ulvn_logonav_planner.launch.py")
    traj_launch = os.path.join(pkg_share, "launch", "ulvn_trajectory_controller.launch.py")
    pd_launch = os.path.join(pkg_share, "launch", "ulvn_pd_controller.launch.py")
    default_logonav_params = os.path.join(pkg_share, "config", "ulvn_logonav_planner.yaml")
    default_traj_params = os.path.join(pkg_share, "config", "ulvn_trajectory_controller.yaml")
    default_pd_params = os.path.join(pkg_share, "config", "ulvn_pd_controller.yaml")

    use_traj_ctrl = PythonExpression(
        [
            "'",
            LaunchConfiguration("enable_pd_controller"),
            "'.lower() == 'true' and '",
            LaunchConfiguration("controller_type"),
            "'.lower() == 'trajectory'",
        ]
    )
    use_legacy_pd_ctrl = PythonExpression(
        [
            "'",
            LaunchConfiguration("enable_pd_controller"),
            "'.lower() == 'true' and '",
            LaunchConfiguration("controller_type"),
            "'.lower() == 'pd'",
        ]
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "logonav_params_file",
                default_value=default_logonav_params,
                description="Path to ulvn_logonav_planner YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "trajectory_controller_params_file",
                default_value=default_traj_params,
                description="Path to ulvn_trajectory_controller YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "pd_params_file",
                default_value=default_pd_params,
                description="Path to legacy ulvn_pd_controller YAML parameter file (used when controller_type=pd).",
            ),
            DeclareLaunchArgument(
                "controller_type",
                default_value=os.environ.get("ULVN_CONTROLLER_TYPE", "trajectory"),
                description="Downstream controller ('trajectory' = /odom-anchored Pure-Pursuit+heading | 'pd' = legacy PD rollback).",
            ),
            DeclareLaunchArgument(
                "models_dir",
                default_value=os.environ.get("ULVN_MODELS_DIR", ""),
                description="Directory containing exported LoGoNav ONNX models.",
            ),
            DeclareLaunchArgument(
                "checkpoints_dir",
                default_value=os.environ.get("ULVN_CHECKPOINTS_DIR", ""),
                description="Directory containing PyTorch checkpoints when inference_backend=pytorch.",
            ),
            DeclareLaunchArgument(
                "checkpoint_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_CKPT_PATH", ""),
                description="Optional explicit LoGoNav PyTorch .pth checkpoint path.",
            ),
            DeclareLaunchArgument(
                "trt_cache_dir",
                default_value=os.environ.get("ULVN_TRT_CACHE_DIR", ""),
                description="Directory for persistent TensorRT engine/timing caches.",
            ),
            DeclareLaunchArgument(
                "inference_backend",
                default_value=os.environ.get(
                    "ULVN_LOCAL_INFERENCE_BACKEND",
                    os.environ.get("ULVN_INFERENCE_BACKEND", "auto"),
                ),
                description="LoGoNav inference backend (auto|tensorrt|cuda|cpu|pytorch|pytorch_cuda|pytorch_cpu).",
            ),
            DeclareLaunchArgument(
                "trt_fp16",
                default_value=os.environ.get("ULVN_TRT_FP16", "false"),
                description="Enable TensorRT FP16 precision (default false = FP32).",
            ),
            DeclareLaunchArgument(
                "center_crop_4_3",
                default_value=os.environ.get("ULVN_IMAGE_CENTER_CROP", "false"),
                description="Optional 4:3 center-crop before 96x96 resize (default false).",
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
                description="Optional geometry_msgs/PoseStamped goal topic.",
            ),
            DeclareLaunchArgument(
                "base_frame_id",
                default_value=os.environ.get("ULVN_BASE_FRAME_ID", "base_link"),
                description="Target robot local TF frame (+X forward, +Y left). Default: base_link.",
            ),
            DeclareLaunchArgument(
                "goal_heading_mode",
                default_value=os.environ.get("ULVN_LOGONAV_GOAL_HEADING_MODE", "bearing"),
                description="Heading convention for PointStamped goals ('bearing' | 'zero').",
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
                "odom_topic",
                default_value=os.environ.get("ULVN_ODOM_TOPIC", "/odom"),
                description="Input nav_msgs/Odometry topic for trajectory anchoring.",
            ),
            DeclareLaunchArgument(
                "trajectory_topic",
                default_value=os.environ.get("ULVN_TRAJECTORY_TOPIC", "/ulvn/local_trajectory"),
                description="Shared nav_msgs/Path 8-waypoint trajectory topic.",
            ),
            DeclareLaunchArgument(
                "rate_hz",
                default_value=os.environ.get("ULVN_LOGONAV_RATE_HZ", "3.33"),
                description="LoGoNav context sampling and inference rate (Hz).",
            ),
            DeclareLaunchArgument(
                "frame_rate",
                default_value=os.environ.get("ULVN_FRAME_RATE", "3.33"),
                description="Frame rate parameter for legacy max_v_over_rate scaling / legacy PD controller.",
            ),
            DeclareLaunchArgument(
                "waypoint_scale_mode",
                default_value=os.environ.get("ULVN_WAYPOINT_SCALE_MODE", "metric_spacing"),
                description="Waypoint un-normalization ('metric_spacing' | 'max_v_over_rate').",
            ),
            DeclareLaunchArgument(
                "waypoint_spacing_m",
                default_value=os.environ.get("ULVN_WAYPOINT_SPACING_M", "0.125"),
                description="Metric step spacing in meters when waypoint_scale_mode=metric_spacing.",
            ),
            DeclareLaunchArgument(
                "waypoint_idx",
                default_value=os.environ.get("ULVN_WAYPOINT_IDX", "2"),
                description="Waypoint index for /ulvn/waypoint and index-mode tracking.",
            ),
            DeclareLaunchArgument(
                "pad_context_on_start",
                default_value=os.environ.get("ULVN_PAD_CONTEXT_ON_START", "true"),
                description="Pad initial observation queue on startup.",
            ),
            DeclareLaunchArgument(
                "enable_pd_controller",
                default_value="true",
                description="Launch downstream velocity controller (trajectory or legacy PD).",
            ),
            DeclareLaunchArgument(
                "cmd_vel_topic",
                default_value=os.environ.get("ULVN_CMD_VEL_TOPIC", "/cmd_vel"),
                description="Output geometry_msgs/Twist topic.",
            ),
            DeclareLaunchArgument(
                "max_v",
                default_value=os.environ.get("ULVN_MAX_V", "0.45"),
                description="Maximum linear velocity (m/s).",
            ),
            DeclareLaunchArgument(
                "max_w",
                default_value=os.environ.get("ULVN_MAX_W", "0.80"),
                description="Maximum angular velocity (rad/s).",
            ),
            DeclareLaunchArgument(
                "target_mode",
                default_value=os.environ.get("ULVN_TARGET_MODE", "lookahead"),
                description="Trajectory target selection ('lookahead' | 'index').",
            ),
            DeclareLaunchArgument(
                "lookahead_dist_m",
                default_value=os.environ.get("ULVN_LOOKAHEAD_DIST_M", "0.42"),
                description="Lookahead distance (m) along 8-waypoint polyline.",
            ),
            DeclareLaunchArgument(
                "speed_mode",
                default_value=os.environ.get("ULVN_SPEED_MODE", "proportional"),
                description="Speed modulation ('proportional' | 'constant' | 'legacy_pd').",
            ),
            DeclareLaunchArgument(
                "heading_blend",
                default_value=os.environ.get("ULVN_HEADING_BLEND", "0.35"),
                description="Blend weight [0..1] on predicted 4D heading curvature.",
            ),
            DeclareLaunchArgument(
                "use_odom_anchoring",
                default_value=os.environ.get("ULVN_USE_ODOM_ANCHORING", "true"),
                description="Anchor trajectories in /odom between 3.33 Hz visual updates.",
            ),
            DeclareLaunchArgument(
                "preserve_curvature",
                default_value="true",
                description="Scale v down proportionally when |w| > max_w to preserve turning radius.",
            ),
            GroupAction(
                scoped=True,
                forwarding=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(logonav_launch),
                        launch_arguments={
                            "params_file": LaunchConfiguration("logonav_params_file"),
                            "models_dir": LaunchConfiguration("models_dir"),
                            "checkpoints_dir": LaunchConfiguration("checkpoints_dir"),
                            "checkpoint_path": LaunchConfiguration("checkpoint_path"),
                            "trt_cache_dir": LaunchConfiguration("trt_cache_dir"),
                            "inference_backend": LaunchConfiguration("inference_backend"),
                            "trt_fp16": LaunchConfiguration("trt_fp16"),
                            "center_crop_4_3": LaunchConfiguration("center_crop_4_3"),
                            "image_interpolation": LaunchConfiguration("image_interpolation"),
                            "goal_point_topic": LaunchConfiguration("goal_point_topic"),
                            "goal_pose_topic": LaunchConfiguration("goal_pose_topic"),
                            "base_frame_id": LaunchConfiguration("base_frame_id"),
                            "goal_heading_mode": LaunchConfiguration("goal_heading_mode"),
                            "goal_reached_dist_m": LaunchConfiguration("goal_reached_dist_m"),
                            "image_topic": LaunchConfiguration("image_topic"),
                            "trajectory_topic": LaunchConfiguration("trajectory_topic"),
                            "rate_hz": LaunchConfiguration("rate_hz"),
                            "frame_rate": LaunchConfiguration("frame_rate"),
                            "waypoint_scale_mode": LaunchConfiguration("waypoint_scale_mode"),
                            "waypoint_spacing_m": LaunchConfiguration("waypoint_spacing_m"),
                            "waypoint_idx": LaunchConfiguration("waypoint_idx"),
                            "pad_context_on_start": LaunchConfiguration("pad_context_on_start"),
                            "max_v": LaunchConfiguration("max_v"),
                            "max_w": LaunchConfiguration("max_w"),
                        }.items(),
                    )
                ],
            ),
            GroupAction(
                scoped=True,
                forwarding=True,
                condition=IfCondition(use_traj_ctrl),
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(traj_launch),
                        launch_arguments={
                            "params_file": LaunchConfiguration("trajectory_controller_params_file"),
                            "trajectory_topic": LaunchConfiguration("trajectory_topic"),
                            "odom_topic": LaunchConfiguration("odom_topic"),
                            "base_frame_id": LaunchConfiguration("base_frame_id"),
                            "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                            "max_v": LaunchConfiguration("max_v"),
                            "max_w": LaunchConfiguration("max_w"),
                            "target_mode": LaunchConfiguration("target_mode"),
                            "lookahead_dist_m": LaunchConfiguration("lookahead_dist_m"),
                            "waypoint_idx": LaunchConfiguration("waypoint_idx"),
                            "speed_mode": LaunchConfiguration("speed_mode"),
                            "heading_blend": LaunchConfiguration("heading_blend"),
                            "use_odom_anchoring": LaunchConfiguration("use_odom_anchoring"),
                            "preserve_curvature": LaunchConfiguration("preserve_curvature"),
                        }.items(),
                    )
                ],
            ),
            GroupAction(
                scoped=True,
                forwarding=True,
                condition=IfCondition(use_legacy_pd_ctrl),
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(pd_launch),
                        launch_arguments={
                            "params_file": LaunchConfiguration("pd_params_file"),
                            "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                            "max_v": LaunchConfiguration("max_v"),
                            "max_w": LaunchConfiguration("max_w"),
                            "frame_rate": LaunchConfiguration("frame_rate"),
                            "preserve_curvature": LaunchConfiguration("preserve_curvature"),
                        }.items(),
                    )
                ],
            ),
        ]
    )
