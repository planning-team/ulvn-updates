import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    logonav_launch = os.path.join(pkg_share, "launch", "ulvn_logonav_planner.launch.py")
    pd_launch = os.path.join(pkg_share, "launch", "ulvn_pd_controller.launch.py")
    default_logonav_params = os.path.join(pkg_share, "config", "ulvn_logonav_planner.yaml")
    default_pd_params = os.path.join(pkg_share, "config", "ulvn_pd_controller.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "logonav_params_file",
                default_value=default_logonav_params,
                description="Path to ulvn_logonav_planner YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "pd_params_file",
                default_value=default_pd_params,
                description="Path to ulvn_pd_controller YAML parameter file.",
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
                default_value="0.0",
                description="Optional auto-stop Euclidean distance threshold in meters (0.0 = disabled).",
            ),
            DeclareLaunchArgument(
                "image_topic",
                default_value=os.environ.get("ULVN_IMAGE_TOPIC", "/camera/image_raw"),
                description="Input RGB/BGR camera topic.",
            ),
            DeclareLaunchArgument(
                "enable_pd_controller",
                default_value="true",
                description="Launch ulvn_pd_controller to convert /ulvn/waypoint into Twist commands.",
            ),
            DeclareLaunchArgument(
                "cmd_vel_topic",
                default_value=os.environ.get("ULVN_CMD_VEL_TOPIC", "/cmd_vel"),
                description="Output geometry_msgs/Twist topic for the PD controller.",
            ),
            DeclareLaunchArgument(
                "max_v",
                default_value=os.environ.get("ULVN_MAX_V", "0.3"),
                description="Shared maximum linear velocity (m/s) for waypoint scaling and PD clamping.",
            ),
            DeclareLaunchArgument(
                "max_w",
                default_value=os.environ.get("ULVN_MAX_W", "0.4"),
                description="Shared maximum angular velocity (rad/s) for PD clamping.",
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
                            "goal_point_topic": LaunchConfiguration("goal_point_topic"),
                            "goal_pose_topic": LaunchConfiguration("goal_pose_topic"),
                            "base_frame_id": LaunchConfiguration("base_frame_id"),
                            "goal_heading_mode": LaunchConfiguration("goal_heading_mode"),
                            "goal_reached_dist_m": LaunchConfiguration("goal_reached_dist_m"),
                            "image_topic": LaunchConfiguration("image_topic"),
                            "max_v": LaunchConfiguration("max_v"),
                            "max_w": LaunchConfiguration("max_w"),
                        }.items(),
                    )
                ],
            ),
            GroupAction(
                scoped=True,
                forwarding=True,
                condition=IfCondition(LaunchConfiguration("enable_pd_controller")),
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(pd_launch),
                        launch_arguments={
                            "params_file": LaunchConfiguration("pd_params_file"),
                            "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                            "max_v": LaunchConfiguration("max_v"),
                            "max_w": LaunchConfiguration("max_w"),
                            "preserve_curvature": LaunchConfiguration("preserve_curvature"),
                        }.items(),
                    )
                ],
            ),
        ]
    )
