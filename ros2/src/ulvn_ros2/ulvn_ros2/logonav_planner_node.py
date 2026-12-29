"""ROS 2 LoGoNav metric local-goal planner node (TF2 PointStamped/PoseStamped + TensorRT & vanilla PyTorch)."""

from __future__ import annotations

import math
import os
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from nav_msgs.msg import Path as RosPath
from PIL import Image
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import Bool, Float32, Float32MultiArray
import tf2_geometry_msgs
import tf2_ros
from visualization_msgs.msg import Marker

from ulvn_core.local_planner_runtime import load_local_planner_runtime
from ulvn_ros2.image_utils import ros_image_to_pil
from ulvn_ros2.local_planner_node import (
    _normalize_model_name,
    _resolve_checkpoints_dir,
    _resolve_models_dir,
    _resolve_trt_cache_dir,
)

VALID_WAYPOINT_SCALE_MODES = ("metric_spacing", "max_v_over_rate")


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract planar yaw angle (radians, CCW around +Z) from a quaternion."""

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


class UlvnLoGoNavPlannerNode(Node):
    """ROS 2 LoGoNav planner consuming RGB frames + TF2-transformed PointStamped goals to publish trajectories & waypoints."""

    def __init__(self) -> None:
        super().__init__("ulvn_logonav_planner_node")

        default_model = (
            os.environ.get("ULVN_LOGONAV_MODEL", "").strip()
            or "logonav_original"
        )

        # Model & runtime parameters (TensorRT/ONNX FP32 default + vanilla PyTorch)
        self.declare_parameter("model_name", default_model)
        self.declare_parameter("onnx_model_path", os.environ.get("ULVN_LOCAL_PLANNER_ONNX_PATH", ""))
        self.declare_parameter("models_dir", os.environ.get("ULVN_MODELS_DIR", ""))
        self.declare_parameter("checkpoint_path", os.environ.get("ULVN_LOCAL_PLANNER_CKPT_PATH", ""))
        self.declare_parameter("model_config_path", os.environ.get("ULVN_LOCAL_PLANNER_CONFIG_PATH", ""))
        self.declare_parameter("checkpoints_dir", os.environ.get("ULVN_CHECKPOINTS_DIR", ""))
        self.declare_parameter("trt_cache_dir", os.environ.get("ULVN_TRT_CACHE_DIR", ""))
        self.declare_parameter(
            "inference_backend",
            os.environ.get("ULVN_LOCAL_INFERENCE_BACKEND", os.environ.get("ULVN_INFERENCE_BACKEND", "auto")),
        )
        env_fp16 = _env_bool("ULVN_TRT_FP16", False)
        self.declare_parameter("trt_fp16", env_fp16)
        self.declare_parameter("device_id", 0)

        # Configurable image preprocessing options (defaults preserve uncropped camera FOV)
        self.declare_parameter(
            "center_crop_4_3",
            _env_bool("ULVN_IMAGE_CENTER_CROP", False),
        )
        self.declare_parameter(
            "image_interpolation",
            os.environ.get("ULVN_IMAGE_INTERPOLATION", "bilinear"),
        )

        # LoGoNav goal conditioning & TF2 parameters
        self.declare_parameter(
            "goal_point_topic",
            os.environ.get("ULVN_GOAL_POINT_TOPIC", "/ulvn/goal_point"),
        )
        self.declare_parameter(
            "goal_pose_topic",
            os.environ.get("ULVN_GOAL_POSE_TOPIC", "/ulvn/goal_pose"),
        )
        self.declare_parameter(
            "base_frame_id",
            os.environ.get("ULVN_BASE_FRAME_ID", "base_link"),
        )
        self.declare_parameter(
            "goal_heading_mode",
            os.environ.get("ULVN_LOGONAV_GOAL_HEADING_MODE", "bearing"),
        )
        self.declare_parameter("goal_max_dist_m", 30.0)
        self.declare_parameter(
            "goal_reached_dist_m",
            float(os.environ.get("ULVN_GOAL_REACHED_DIST_M", "0.0")),
        )
        self.declare_parameter("goal_timeout_sec", 0.0)
        self.declare_parameter("tf_timeout_sec", 0.1)
        self.declare_parameter("use_latest_tf", True)

        # Camera & output topics
        self.declare_parameter(
            "image_topic",
            os.environ.get("ULVN_IMAGE_TOPIC", "/camera/image_raw"),
        )
        self.declare_parameter("image_qos_reliability", "best_effort")
        self.declare_parameter("reached_goal_topic", "/ulvn/reached_goal")
        self.declare_parameter(
            "waypoint_topic",
            os.environ.get("ULVN_WAYPOINT_TOPIC", "/ulvn/waypoint"),
        )
        self.declare_parameter(
            "trajectory_topic",
            os.environ.get("ULVN_TRAJECTORY_TOPIC", "/ulvn/local_trajectory"),
        )
        self.declare_parameter("sampled_actions_topic", "/ulvn/sampled_actions")
        self.declare_parameter("distance_topic", "/ulvn/predicted_distance")
        self.declare_parameter("trajectory_marker_topic", "/ulvn/debug/trajectory_marker")
        self.declare_parameter("local_goal_marker_topic", "/ulvn/debug/local_goal_marker")

        # Robot, timing & waypoint scaling parameters (all configurable for instant rollback)
        self.declare_parameter(
            "rate_hz",
            float(os.environ.get("ULVN_LOGONAV_RATE_HZ", "3.33")),
        )
        self.declare_parameter("max_v", float(os.environ.get("ULVN_MAX_V", "0.45")))
        self.declare_parameter("max_w", float(os.environ.get("ULVN_MAX_W", "0.80")))
        self.declare_parameter(
            "frame_rate",
            float(os.environ.get("ULVN_FRAME_RATE", "3.33")),
        )
        self.declare_parameter(
            "waypoint_scale_mode",
            os.environ.get("ULVN_WAYPOINT_SCALE_MODE", "metric_spacing"),
        )
        self.declare_parameter(
            "waypoint_spacing_m",
            float(os.environ.get("ULVN_WAYPOINT_SPACING_M", "0.125")),
        )
        self.declare_parameter(
            "waypoint_idx",
            int(os.environ.get("ULVN_WAYPOINT_IDX", "2")),
        )
        self.declare_parameter("publish_4d_waypoint", True)
        self.declare_parameter(
            "pad_context_on_start",
            _env_bool("ULVN_PAD_CONTEXT_ON_START", False),
        )
        self.declare_parameter("stop_on_goal_reached", True)

        # Resolve and load LoGoNav runtime (TensorRT/ONNX or vanilla PyTorch)
        backend = str(self.get_parameter("inference_backend").value).strip()
        is_pytorch = backend.lower() in ("pytorch", "torch", "pytorch_cuda", "pytorch_cpu")
        onnx_path_str = str(
            self.get_parameter("onnx_model_path").value
            or os.environ.get("ULVN_LOCAL_PLANNER_ONNX_PATH", "")
        ).strip()
        models_dir = _resolve_models_dir(str(self.get_parameter("models_dir").value))
        ckpt_path_str = str(
            self.get_parameter("checkpoint_path").value
            or os.environ.get("ULVN_LOCAL_PLANNER_CKPT_PATH", "")
        ).strip() or None
        cfg_path_str = str(
            self.get_parameter("model_config_path").value
            or os.environ.get("ULVN_LOCAL_PLANNER_CONFIG_PATH", "")
        ).strip() or None
        checkpoints_dir = _resolve_checkpoints_dir(str(self.get_parameter("checkpoints_dir").value))
        model_name = _normalize_model_name(
            str(self.get_parameter("model_name").value or default_model)
        )
        model_target = onnx_path_str if (onnx_path_str and not is_pytorch) else model_name

        trt_fp16 = bool(self.get_parameter("trt_fp16").value)
        device_id = int(self.get_parameter("device_id").value)
        trt_cache_dir = _resolve_trt_cache_dir(str(self.get_parameter("trt_cache_dir").value))
        self.center_crop_4_3 = bool(self.get_parameter("center_crop_4_3").value)
        self.image_interpolation = (
            str(self.get_parameter("image_interpolation").value).strip().lower()
            or "bilinear"
        )
        self.goal_heading_mode = str(self.get_parameter("goal_heading_mode").value).strip().lower()
        if self.goal_heading_mode not in ("bearing", "zero"):
            raise ValueError(
                f"Invalid goal_heading_mode={self.goal_heading_mode!r}; expected 'bearing' or 'zero'."
            )
        self.goal_max_dist_m = float(self.get_parameter("goal_max_dist_m").value)

        self.runtime = load_local_planner_runtime(
            model_target,
            models_dir=models_dir,
            backend=backend,
            device_id=device_id,
            fp16=trt_fp16,
            trt_cache_dir=trt_cache_dir,
            goal_heading_mode=self.goal_heading_mode,
            goal_max_dist_m=self.goal_max_dist_m,
            center_crop_4_3=self.center_crop_4_3,
            resize_interpolation=self.image_interpolation,
            checkpoint_path=ckpt_path_str,
            model_config_path=cfg_path_str,
            checkpoints_dir=checkpoints_dir,
            default_num_samples=1,
            warmup=True,
        )
        if self.runtime.model_type != "logonav":
            raise ValueError(
                f"UlvnLoGoNavPlannerNode expected model_type='logonav', got {self.runtime.model_type!r}"
            )

        self.base_frame_id = str(self.get_parameter("base_frame_id").value).strip() or "base_link"
        self.goal_reached_dist_m = float(self.get_parameter("goal_reached_dist_m").value)
        self.goal_timeout_sec = float(self.get_parameter("goal_timeout_sec").value)
        self.tf_timeout_sec = max(0.0, float(self.get_parameter("tf_timeout_sec").value))
        self.use_latest_tf = bool(self.get_parameter("use_latest_tf").value)

        self.max_v = float(self.get_parameter("max_v").value)
        self.max_w = float(self.get_parameter("max_w").value)
        self.frame_rate = max(0.1, float(self.get_parameter("frame_rate").value))
        self.waypoint_scale_mode = (
            str(self.get_parameter("waypoint_scale_mode").value).strip().lower()
        )
        if self.waypoint_scale_mode not in VALID_WAYPOINT_SCALE_MODES:
            raise ValueError(
                f"Invalid waypoint_scale_mode={self.waypoint_scale_mode!r}; "
                f"expected one of {VALID_WAYPOINT_SCALE_MODES}."
            )
        self.waypoint_spacing_m = float(self.get_parameter("waypoint_spacing_m").value)
        if self.waypoint_spacing_m <= 0.0:
            raise ValueError(f"waypoint_spacing_m must be > 0, got {self.waypoint_spacing_m}")
        self.waypoint_idx = int(self.get_parameter("waypoint_idx").value)
        self.publish_4d_waypoint = bool(self.get_parameter("publish_4d_waypoint").value)
        self.pad_context_on_start = bool(self.get_parameter("pad_context_on_start").value)
        self.stop_on_goal_reached = bool(self.get_parameter("stop_on_goal_reached").value)

        rate_hz = max(0.1, float(self.get_parameter("rate_hz").value))
        self.get_logger().info(
            f"Loaded LoGoNav model={self.runtime.model_name} (ctx={self.runtime.context_size}, "
            f"len_traj={self.runtime.len_traj_pred}, img_size={self.runtime.image_size}, "
            f"rate={rate_hz:.2f}Hz, scale_mode={self.waypoint_scale_mode}, "
            f"spacing={self.waypoint_spacing_m:.3f}m, base_frame={self.base_frame_id}, "
            f"heading_mode={self.goal_heading_mode}, goal_stop={self.goal_reached_dist_m:.2f}m, "
            f"pad_start={self.pad_context_on_start}, crop43={self.center_crop_4_3}, "
            f"interp={self.image_interpolation}) | provider={self.runtime.active_provider} | trt_fp16={trt_fp16}"
        )

        # TF2 buffer & listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # State
        self._context_queue: Deque[Image.Image] = deque(maxlen=self.runtime.context_size + 1)
        self._latest_image_msg: Optional[RosImage] = None
        self._has_new_image: bool = False
        self._latest_goal_point_msg: Optional[PointStamped] = None
        self._latest_goal_pose_msg: Optional[PoseStamped] = None
        self._active_goal_kind: Optional[str] = None  # "point" or "pose"
        self._last_goal_rx_sec: Optional[float] = None
        self.goal_reached: bool = False
        self._auto_goal_reached: bool = False

        # Publishers
        self.waypoint_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("waypoint_topic").value), 10
        )
        self.trajectory_pub = self.create_publisher(
            RosPath, str(self.get_parameter("trajectory_topic").value), 10
        )
        self.sampled_actions_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("sampled_actions_topic").value), 10
        )
        self.distance_pub = self.create_publisher(
            Float32, str(self.get_parameter("distance_topic").value), 10
        )
        self.reached_goal_pub = self.create_publisher(
            Bool, str(self.get_parameter("reached_goal_topic").value), 10
        )
        self.trajectory_marker_pub = self.create_publisher(
            Marker, str(self.get_parameter("trajectory_marker_topic").value), 10
        )
        self.local_goal_marker_pub = self.create_publisher(
            Marker, str(self.get_parameter("local_goal_marker_topic").value), 10
        )

        # Subscribers
        reliability = (
            ReliabilityPolicy.BEST_EFFORT
            if str(self.get_parameter("image_qos_reliability").value).lower() == "best_effort"
            else ReliabilityPolicy.RELIABLE
        )
        cam_qos = QoSProfile(
            reliability=reliability,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.image_sub = self.create_subscription(
            RosImage, str(self.get_parameter("image_topic").value), self._on_image, cam_qos
        )
        self.goal_point_sub = self.create_subscription(
            PointStamped, str(self.get_parameter("goal_point_topic").value), self._on_goal_point, 10
        )
        goal_pose_topic = str(self.get_parameter("goal_pose_topic").value).strip()
        if goal_pose_topic:
            self.goal_pose_sub = self.create_subscription(
                PoseStamped, goal_pose_topic, self._on_goal_pose, 10
            )
        self.reached_goal_sub = self.create_subscription(
            Bool, str(self.get_parameter("reached_goal_topic").value), self._on_reached_goal, 10
        )

        self.timer = self.create_timer(1.0 / rate_hz, self._on_timer)

    def _now_sec(self) -> float:
        return float(self.get_clock().now().nanoseconds) * 1e-9

    def _compute_metric_scale(self) -> float:
        if not self.runtime.normalize:
            return 1.0
        if self.waypoint_scale_mode == "metric_spacing":
            return float(self.waypoint_spacing_m)
        return float(self.max_v / self.frame_rate)

    def _zero_waypoint_msg(self) -> Float32MultiArray:
        if self.publish_4d_waypoint:
            return Float32MultiArray(data=[0.0, 0.0, 1.0, 0.0])
        return Float32MultiArray(data=[0.0, 0.0])

    def _empty_path_msg(self, stamp) -> RosPath:
        path = RosPath()
        path.header.frame_id = self.base_frame_id
        path.header.stamp = stamp
        return path

    def _build_path_msg(self, raw_traj: np.ndarray, metric_scale: float, stamp) -> RosPath:
        path = RosPath()
        path.header.frame_id = self.base_frame_id
        path.header.stamp = stamp

        prev_x, prev_y = 0.0, 0.0
        for k in range(raw_traj.shape[0]):
            xk = float(raw_traj[k, 0]) * metric_scale
            yk = float(raw_traj[k, 1]) * metric_scale
            if raw_traj.shape[1] >= 4:
                hx = float(raw_traj[k, 2])
                hy = float(raw_traj[k, 3])
                if abs(hx) < 1e-12 and abs(hy) < 1e-12:
                    yaw = math.atan2(yk - prev_y, xk - prev_x)
                else:
                    yaw = math.atan2(hy, hx)
            else:
                yaw = math.atan2(yk - prev_y, xk - prev_x)

            ps = PoseStamped()
            ps.header.frame_id = self.base_frame_id
            ps.header.stamp = stamp
            ps.pose.position.x = xk
            ps.pose.position.y = yk
            ps.pose.position.z = 0.0
            ps.pose.orientation.z = math.sin(0.5 * yaw)
            ps.pose.orientation.w = math.cos(0.5 * yaw)
            path.poses.append(ps)
            prev_x, prev_y = xk, yk
        return path

    def _publish_zero_stop(self, stamp) -> None:
        self.waypoint_pub.publish(self._zero_waypoint_msg())
        self.trajectory_pub.publish(self._empty_path_msg(stamp))

    def _on_image(self, msg: RosImage) -> None:
        self._latest_image_msg = msg
        self._has_new_image = True

    def _on_goal_point(self, msg: PointStamped) -> None:
        coords = (float(msg.point.x), float(msg.point.y), float(msg.point.z))
        if not all(math.isfinite(v) for v in coords):
            self.get_logger().warning(f"Ignoring non-finite PointStamped goal: {coords}")
            return
        self._latest_goal_point_msg = msg
        self._active_goal_kind = "point"
        self._last_goal_rx_sec = self._now_sec()
        if self._auto_goal_reached:
            self._auto_goal_reached = False
            self.goal_reached = False
            self.reached_goal_pub.publish(Bool(data=False))

    def _on_goal_pose(self, msg: PoseStamped) -> None:
        pos = msg.pose.position
        ori = msg.pose.orientation
        vals = (
            float(pos.x),
            float(pos.y),
            float(pos.z),
            float(ori.x),
            float(ori.y),
            float(ori.z),
            float(ori.w),
        )
        if not all(math.isfinite(v) for v in vals):
            self.get_logger().warning("Ignoring non-finite PoseStamped goal.")
            return
        self._latest_goal_pose_msg = msg
        self._active_goal_kind = "pose"
        self._last_goal_rx_sec = self._now_sec()
        if self._auto_goal_reached:
            self._auto_goal_reached = False
            self.goal_reached = False
            self.reached_goal_pub.publish(Bool(data=False))

    def _on_reached_goal(self, msg: Bool) -> None:
        self.goal_reached = bool(msg.data)
        if not self.goal_reached:
            self._auto_goal_reached = False

    def _lookup_tf(self, target_frame: str, source_frame: str, stamp_msg):
        timeout = Duration(seconds=self.tf_timeout_sec)
        if self.use_latest_tf:
            return self.tf_buffer.lookup_transform(target_frame, source_frame, Time(), timeout=timeout)
        try:
            query_time = Time.from_msg(stamp_msg)
            return self.tf_buffer.lookup_transform(target_frame, source_frame, query_time, timeout=timeout)
        except tf2_ros.ExtrapolationException:
            return self.tf_buffer.lookup_transform(target_frame, source_frame, Time(), timeout=timeout)

    def _resolve_goal_in_base_frame(self) -> Optional[Tuple[float, float, Optional[float]]]:
        """Transform active PointStamped/PoseStamped goal into ``base_frame_id`` meters (+X fwd, +Y left)."""

        if self._active_goal_kind is None:
            return None

        if self.goal_timeout_sec > 0.0 and self._last_goal_rx_sec is not None:
            if (self._now_sec() - self._last_goal_rx_sec) > self.goal_timeout_sec:
                return None

        target_frame = self.base_frame_id.strip().lstrip("/")

        if self._active_goal_kind == "point" and self._latest_goal_point_msg is not None:
            pt_msg = self._latest_goal_point_msg
            source_frame = str(pt_msg.header.frame_id).strip().lstrip("/")
            if not source_frame or source_frame == target_frame:
                return float(pt_msg.point.x), float(pt_msg.point.y), None
            try:
                tf_stamped = self._lookup_tf(target_frame, source_frame, pt_msg.header.stamp)
                local_pt = tf2_geometry_msgs.do_transform_point(pt_msg, tf_stamped)
                return float(local_pt.point.x), float(local_pt.point.y), None
            except tf2_ros.TransformException as exc:
                self.get_logger().warning(
                    f"TF lookup '{source_frame}' -> '{target_frame}' failed for PointStamped goal: {exc}"
                )
                return None

        if self._active_goal_kind == "pose" and self._latest_goal_pose_msg is not None:
            ps_msg = self._latest_goal_pose_msg
            source_frame = str(ps_msg.header.frame_id).strip().lstrip("/")
            if not source_frame or source_frame == target_frame:
                ori = ps_msg.pose.orientation
                yaw = _quat_to_yaw(float(ori.x), float(ori.y), float(ori.z), float(ori.w))
                return float(ps_msg.pose.position.x), float(ps_msg.pose.position.y), yaw
            try:
                tf_stamped = self._lookup_tf(target_frame, source_frame, ps_msg.header.stamp)
                local_ps = tf2_geometry_msgs.do_transform_pose_stamped(ps_msg, tf_stamped)
                ori = local_ps.pose.orientation
                yaw = _quat_to_yaw(float(ori.x), float(ori.y), float(ori.z), float(ori.w))
                return float(local_ps.pose.position.x), float(local_ps.pose.position.y), yaw
            except tf2_ros.TransformException as exc:
                self.get_logger().warning(
                    f"TF lookup '{source_frame}' -> '{target_frame}' failed for PoseStamped goal: {exc}"
                )
                return None

        return None

    def _build_trajectory_marker(self, traj_xy: np.ndarray, stamp) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.base_frame_id
        marker.header.stamp = stamp
        marker.ns = "ulvn_logonav_trajectory"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.scale.x = 0.08
        marker.scale.y = 0.08
        marker.color.a = 1.0
        marker.color.r = 0.1
        marker.color.g = 0.8
        marker.color.b = 0.2
        for pt in traj_xy:
            p = Point()
            p.x = float(pt[0])
            p.y = float(pt[1])
            p.z = 0.0
            marker.points.append(p)
        return marker

    def _build_goal_marker(self, gx_m: float, gy_m: float, stamp) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.base_frame_id
        marker.header.stamp = stamp
        marker.ns = "ulvn_logonav_goal"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(gx_m)
        marker.pose.position.y = float(gy_m)
        marker.pose.position.z = 0.0
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.2
        marker.scale.y = 0.2
        marker.scale.z = 0.2
        marker.color.a = 1.0
        marker.color.r = 1.0
        marker.color.g = 0.7
        marker.color.b = 0.0
        return marker

    def _on_timer(self) -> None:
        if not self._has_new_image or self._latest_image_msg is None:
            return
        msg = self._latest_image_msg
        self._has_new_image = False
        stamp = msg.header.stamp

        try:
            obs_pil = ros_image_to_pil(msg)
        except Exception as exc:
            self.get_logger().error(f"Failed to decode camera frame: {exc}")
            return

        if len(self._context_queue) == 0 and self.pad_context_on_start:
            for _ in range(self.runtime.context_size + 1):
                self._context_queue.append(obs_pil)
        else:
            self._context_queue.append(obs_pil)

        if self.stop_on_goal_reached and self.goal_reached:
            self._publish_zero_stop(stamp)
            return

        resolved_goal = self._resolve_goal_in_base_frame()
        if resolved_goal is None:
            if self._active_goal_kind is not None:
                # Goal exists but failed TF lookup or timed out -> command safe zero stop
                self._publish_zero_stop(stamp)
            return

        gx_m, gy_m, gyaw_rad = resolved_goal
        dist_m = math.hypot(gx_m, gy_m)

        if self.goal_reached_dist_m > 0.0 and dist_m <= self.goal_reached_dist_m:
            self._auto_goal_reached = True
            self.goal_reached = True
            self.reached_goal_pub.publish(Bool(data=True))
            self.distance_pub.publish(Float32(data=float(dist_m)))
            if self.stop_on_goal_reached:
                self._publish_zero_stop(stamp)
                return

        if len(self._context_queue) < self.runtime.context_size + 1:
            return

        pred = self.runtime.predict(
            list(self._context_queue),
            goal_xy_m=(gx_m, gy_m),
            goal_yaw_rad=gyaw_rad,
            goal_heading_mode=self.goal_heading_mode,
        )

        raw_actions = pred.raw_actions  # [1, len_traj_pred, 4] ([dx, dy, cos(dyaw), sin(dyaw)])
        wp_idx = min(max(0, self.waypoint_idx), raw_actions.shape[1] - 1)
        chosen = raw_actions[0, wp_idx].astype(np.float32, copy=True)

        metric_scale = self._compute_metric_scale()
        chosen[:2] *= metric_scale

        if self.publish_4d_waypoint and chosen.shape[0] >= 4:
            wp_data = [float(chosen[0]), float(chosen[1]), float(chosen[2]), float(chosen[3])]
        else:
            wp_data = [float(chosen[0]), float(chosen[1])]
        self.waypoint_pub.publish(Float32MultiArray(data=wp_data))

        # Publish full 8-waypoint metric trajectory with predicted headings for TrajectoryController
        self.trajectory_pub.publish(self._build_path_msg(raw_actions[0], metric_scale, stamp))

        flat_xy = pred.actions[0].reshape(-1).astype(np.float32)
        self.sampled_actions_pub.publish(
            Float32MultiArray(data=[0.0, *[float(v) for v in flat_xy]])
        )
        self.distance_pub.publish(Float32(data=float(pred.distance)))

        if self.trajectory_marker_pub.get_subscription_count() > 0:
            traj_xy = pred.actions[0] * metric_scale
            self.trajectory_marker_pub.publish(self._build_trajectory_marker(traj_xy, stamp))
        if self.local_goal_marker_pub.get_subscription_count() > 0:
            self.local_goal_marker_pub.publish(self._build_goal_marker(gx_m, gy_m, stamp))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UlvnLoGoNavPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
