import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg_share = get_package_share_directory("ulvn_ros2")
    planner_launch = os.path.join(pkg_share, "launch", "ulvn_planner.launch.py")
    flownav_launch = os.path.join(pkg_share, "launch", "ulvn_flownav_planner.launch.py")
    pd_launch = os.path.join(pkg_share, "launch", "ulvn_pd_controller.launch.py")
    default_planner_params = os.path.join(pkg_share, "config", "ulvn_planner.yaml")
    default_flownav_params = os.path.join(pkg_share, "config", "ulvn_flownav_planner.yaml")
    default_pd_params = os.path.join(pkg_share, "config", "ulvn_pd_controller.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "planner_params_file",
                default_value=default_planner_params,
                description="Path to ulvn_planner YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "flownav_params_file",
                default_value=default_flownav_params,
                description="Path to ulvn_flownav_planner YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "pd_params_file",
                default_value=default_pd_params,
                description="Path to ulvn_pd_controller YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "topograph_path",
                default_value=os.environ.get("ULVN_TOPOGRAPH_PATH", ""),
                description="Path to .topograph file.",
            ),
            DeclareLaunchArgument(
                "models_dir",
                default_value=os.environ.get("ULVN_MODELS_DIR", ""),
                description="Directory containing exported VPR and FlowNav ONNX models.",
            ),
            DeclareLaunchArgument(
                "checkpoints_dir",
                default_value=os.environ.get("ULVN_CHECKPOINTS_DIR", ""),
                description="Directory containing PyTorch checkpoints when local_inference_backend=pytorch.",
            ),
            DeclareLaunchArgument(
                "checkpoint_path",
                default_value=os.environ.get("ULVN_LOCAL_PLANNER_CKPT_PATH", ""),
                description="Optional explicit FlowNav PyTorch .pth checkpoint path.",
            ),
            DeclareLaunchArgument(
                "trt_cache_dir",
                default_value=os.environ.get("ULVN_TRT_CACHE_DIR", ""),
                description="Directory for persistent TensorRT engine/timing caches.",
            ),
            DeclareLaunchArgument(
                "inference_backend",
                default_value=os.environ.get("ULVN_INFERENCE_BACKEND", "auto"),
                description="Global VPR inference backend (auto|tensorrt|cuda|cpu).",
            ),
            DeclareLaunchArgument(
                "local_inference_backend",
                default_value=os.environ.get(
                    "ULVN_LOCAL_INFERENCE_BACKEND",
                    os.environ.get("ULVN_INFERENCE_BACKEND", "auto"),
                ),
                description="FlowNav inference backend (auto|tensorrt|cuda|cpu|pytorch|pytorch_cuda|pytorch_cpu).",
            ),
            DeclareLaunchArgument(
                "trt_fp16",
                default_value=os.environ.get("ULVN_TRT_FP16", "false"),
                description="Enable TensorRT FP16 precision across global and FlowNav planners (default false = FP32).",
            ),
            DeclareLaunchArgument(
                "image_topic",
                default_value=os.environ.get("ULVN_IMAGE_TOPIC", "/camera/image_raw"),
                description="Input RGB/BGR camera topic shared by global and FlowNav planners.",
            ),
            DeclareLaunchArgument(
                "subgoal_publish_mode",
                default_value=os.environ.get("ULVN_SUBGOAL_PUBLISH_MODE", "name"),
                description="Global planner subgoal output mode (name|image|both).",
            ),
            DeclareLaunchArgument(
                "subgoal_input_mode",
                default_value=os.environ.get("ULVN_SUBGOAL_INPUT_MODE", "topograph"),
                description="FlowNav subgoal input mode (topograph|topic).",
            ),
            DeclareLaunchArgument(
                "k_steps",
                default_value=os.environ.get("ULVN_FLOWNAV_K_STEPS", "10"),
                description="FlowNav Euler ODE time-grid steps (default: 10).",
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
                        PythonLaunchDescriptionSource(planner_launch),
                        launch_arguments={
                            "params_file": LaunchConfiguration("planner_params_file"),
                            "topograph_path": LaunchConfiguration("topograph_path"),
                            "models_dir": LaunchConfiguration("models_dir"),
                            "trt_cache_dir": LaunchConfiguration("trt_cache_dir"),
                            "inference_backend": LaunchConfiguration("inference_backend"),
                            "trt_fp16": LaunchConfiguration("trt_fp16"),
                            "image_topic": LaunchConfiguration("image_topic"),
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
                        PythonLaunchDescriptionSource(flownav_launch),
                        launch_arguments={
                            "params_file": LaunchConfiguration("flownav_params_file"),
                            "models_dir": LaunchConfiguration("models_dir"),
                            "checkpoints_dir": LaunchConfiguration("checkpoints_dir"),
                            "checkpoint_path": LaunchConfiguration("checkpoint_path"),
                            "trt_cache_dir": LaunchConfiguration("trt_cache_dir"),
                            "inference_backend": LaunchConfiguration("local_inference_backend"),
                            "trt_fp16": LaunchConfiguration("trt_fp16"),
                            "k_steps": LaunchConfiguration("k_steps"),
                            "subgoal_input_mode": LaunchConfiguration("subgoal_input_mode"),
                            "topograph_path": LaunchConfiguration("topograph_path"),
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
