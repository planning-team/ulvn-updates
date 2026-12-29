"""ROS 2 ViNT / NoMaD / FlowNav local planner node (ONNX Runtime / TensorRT & vanilla PyTorch)."""

from __future__ import annotations

import math
import os
from collections import OrderedDict, deque
from pathlib import Path
from typing import Deque, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path as RosPath
from PIL import Image
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import Bool, Float32, Float32MultiArray, Int32, String
from visualization_msgs.msg import Marker

from ulvn_core.local_planner_runtime import load_local_planner_runtime
from ulvn_core.topograph import TopographReader
from ulvn_ros2.image_utils import make_thumbnail_pil, pil_to_ros_image, ros_image_to_pil


class _LRUCache:
    def __init__(self, maxsize: int = 32) -> None:
        self.maxsize = max(1, int(maxsize))
        self._data: OrderedDict[int, Image.Image] = OrderedDict()

    def get(self, key: int) -> Optional[Image.Image]:
        val = self._data.get(key)
        if val is not None:
            self._data.move_to_end(key)
        return val

    def put(self, key: int, val: Image.Image) -> None:
        self._data[key] = val
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)


def _normalize_model_name(name: str) -> str:
    low = name.strip().lower()
    if low == "nomad":
        return "nomad_original"
    if low == "vint":
        return "vint_original"
    if low == "flownav":
        return "flownav_original"
    if low == "logonav":
        return "logonav_original"
    return name.strip()


def _resolve_checkpoints_dir(param_val: str) -> Optional[Path]:
    raw = str(param_val or os.environ.get("ULVN_CHECKPOINTS_DIR", "")).strip()
    if raw:
        return Path(raw)
    if Path("checkpoints").is_dir():
        return Path("checkpoints")
    if Path("../checkpoints").is_dir():
        return Path("../checkpoints")
    return None


def _resolve_models_dir(param_val: str) -> Path:
    raw = str(param_val or os.environ.get("ULVN_MODELS_DIR", "")).strip()
    if raw:
        return Path(raw)
    if Path("models").is_dir():
        return Path("models")
    if Path("../models").is_dir():
        return Path("../models")
    return Path("models")


def _resolve_trt_cache_dir(param_val: str) -> str:
    raw = str(param_val or os.environ.get("ULVN_TRT_CACHE_DIR", "")).strip()
    if raw:
        return raw
    if Path("../models").is_dir() and not Path("models").is_dir():
        return "../cache/trt"
    return "cache/trt"


class UlvnLocalPlannerNode(Node):
    """ROS 2 local planner consuming camera frames + subgoals to publish ViNT/NoMaD/FlowNav waypoints."""

    def __init__(
        self,
        *,
        node_name: str = "ulvn_local_planner_node",
        default_model_name: Optional[str] = None,
    ) -> None:
        super().__init__(node_name)

        fallback_model = default_model_name or os.environ.get("ULVN_LOCAL_PLANNER_MODEL", "nomad_ulvn")

        # Model & runtime parameters (supports both TensorRT/ONNX and vanilla PyTorch backends)
        self.declare_parameter("model_name", fallback_model)
        self.declare_parameter("onnx_model_path", os.environ.get("ULVN_LOCAL_PLANNER_ONNX_PATH", ""))
        self.declare_parameter("models_dir", os.environ.get("ULVN_MODELS_DIR", ""))
        self.declare_parameter("checkpoint_path", os.environ.get("ULVN_LOCAL_PLANNER_CKPT_PATH", ""))
        self.declare_parameter("model_config_path", os.environ.get("ULVN_LOCAL_PLANNER_CONFIG_PATH", ""))
        self.declare_parameter("checkpoints_dir", os.environ.get("ULVN_CHECKPOINTS_DIR", ""))
        self.declare_parameter("trt_cache_dir", os.environ.get("ULVN_TRT_CACHE_DIR", ""))
        self.declare_parameter("inference_backend", os.environ.get("ULVN_INFERENCE_BACKEND", "auto"))
        env_fp16 = os.environ.get("ULVN_TRT_FP16", "false").strip().lower() in ("1", "true", "yes")
        self.declare_parameter("trt_fp16", env_fp16)
        self.declare_parameter("device_id", 0)
        self.declare_parameter("num_samples", int(os.environ.get("ULVN_LOCAL_PLANNER_NUM_SAMPLES", "8")))
        self.declare_parameter("scheduler_type", "")
        self.declare_parameter("num_inference_steps", 0)
        self.declare_parameter("k_steps", int(os.environ.get("ULVN_FLOWNAV_K_STEPS", "0")))

        # Subgoal input mode: "topograph" (default) or "topic"
        self.declare_parameter(
            "subgoal_input_mode",
            os.environ.get("ULVN_SUBGOAL_INPUT_MODE", "topograph"),
        )
        self.declare_parameter("topograph_path", os.environ.get("ULVN_TOPOGRAPH_PATH", ""))

        # Topics & QoS
        self.declare_parameter(
            "image_topic",
            os.environ.get("ULVN_IMAGE_TOPIC", "/camera/image_raw"),
        )
        self.declare_parameter("image_qos_reliability", "best_effort")
        self.declare_parameter("subgoal_name_topic", "/ulvn/subgoal_name")
        self.declare_parameter("subgoal_node_id_topic", "/ulvn/subgoal_node_id")
        self.declare_parameter("subgoal_image_topic", "/ulvn/subgoal_image")
        self.declare_parameter("reached_goal_topic", "/ulvn/reached_goal")

        self.declare_parameter("waypoint_topic", "/ulvn/waypoint")
        self.declare_parameter(
            "trajectory_topic",
            os.environ.get("ULVN_TRAJECTORY_TOPIC", "/ulvn/local_trajectory"),
        )
        self.declare_parameter("sampled_actions_topic", "/ulvn/sampled_actions")
        self.declare_parameter("distance_topic", "/ulvn/predicted_distance")
        self.declare_parameter("trajectory_marker_topic", "/ulvn/debug/trajectory_marker")
        self.declare_parameter("subgoal_thumbnail_topic", "/ulvn/debug/local_subgoal_thumbnail")

        # Robot & control parameters
        self.declare_parameter("rate_hz", 4.0)
        self.declare_parameter("max_v", float(os.environ.get("ULVN_MAX_V", "0.3")))
        self.declare_parameter("max_w", float(os.environ.get("ULVN_MAX_W", "0.4")))
        self.declare_parameter("frame_rate", 4.0)
        self.declare_parameter("waypoint_idx", 3)
        self.declare_parameter("stop_on_goal_reached", True)
        self.declare_parameter("base_frame_id", "base_link")
        self.declare_parameter("thumbnail_max_size", 256)

        self.subgoal_input_mode = str(self.get_parameter("subgoal_input_mode").value).strip().lower()
        if self.subgoal_input_mode not in ("topograph", "topic"):
            raise ValueError(
                f"Invalid subgoal_input_mode={self.subgoal_input_mode!r}; expected 'topograph' or 'topic'."
            )

        # Open `.topograph` only in "topograph" mode
        self.topograph: Optional[TopographReader] = None
        if self.subgoal_input_mode == "topograph":
            topo_path_str = str(
                self.get_parameter("topograph_path").value or os.environ.get("ULVN_TOPOGRAPH_PATH", "")
            ).strip()
            if not topo_path_str:
                raise ValueError(
                    "topograph_path parameter (or ULVN_TOPOGRAPH_PATH env var) must be set "
                    "when subgoal_input_mode='topograph'."
                )
            self.topograph = TopographReader(topo_path_str)

        # Resolve and load local planner runtime (ONNX/TensorRT or vanilla PyTorch)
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
            str(self.get_parameter("model_name").value or fallback_model)
        )
        if model_name == "logonav_original":
            raise ValueError(
                "LoGoNav is conditioned on metric PointStamped goals (not subgoal images); "
                "use executable 'ulvn_logonav_planner' (ulvn_logonav_planner.launch.py) instead."
            )
        model_target = onnx_path_str if (onnx_path_str and not is_pytorch) else model_name

        trt_fp16 = bool(self.get_parameter("trt_fp16").value)
        device_id = int(self.get_parameter("device_id").value)
        trt_cache_dir = _resolve_trt_cache_dir(str(self.get_parameter("trt_cache_dir").value))
        self.num_samples = max(1, int(self.get_parameter("num_samples").value))
        sched_override = str(self.get_parameter("scheduler_type").value).strip() or None
        steps_param = int(self.get_parameter("num_inference_steps").value)
        steps_override = steps_param if steps_param > 0 else None
        k_steps_param = int(self.get_parameter("k_steps").value)
        k_steps_override = k_steps_param if k_steps_param > 0 else None

        self.runtime = load_local_planner_runtime(
            model_target,
            models_dir=models_dir,
            backend=backend,
            device_id=device_id,
            fp16=trt_fp16,
            trt_cache_dir=trt_cache_dir,
            scheduler_type=sched_override,
            num_inference_steps=steps_override,
            k_steps=k_steps_override,
            checkpoint_path=ckpt_path_str,
            model_config_path=cfg_path_str,
            checkpoints_dir=checkpoints_dir,
            default_num_samples=self.num_samples,
            warmup=True,
        )
        self.get_logger().info(
            f"Loaded local planner model={self.runtime.model_name} (type={self.runtime.model_type}, "
            f"ctx={self.runtime.context_size}, len_traj={self.runtime.len_traj_pred}, "
            f"img_size={self.runtime.image_size}) | subgoal_input_mode={self.subgoal_input_mode} "
            f"| provider={self.runtime.active_provider} | trt_fp16={trt_fp16}"
        )

        # Control params
        self.max_v = float(self.get_parameter("max_v").value)
        self.max_w = float(self.get_parameter("max_w").value)
        self.frame_rate = max(0.1, float(self.get_parameter("frame_rate").value))
        self.waypoint_idx = int(self.get_parameter("waypoint_idx").value)
        self.stop_on_goal_reached = bool(self.get_parameter("stop_on_goal_reached").value)
        self.base_frame_id = str(self.get_parameter("base_frame_id").value)
        self.thumbnail_max_size = int(self.get_parameter("thumbnail_max_size").value)

        # State
        self._context_queue: Deque[Image.Image] = deque(maxlen=self.runtime.context_size + 1)
        self._latest_image_msg: Optional[RosImage] = None
        self._has_new_image: bool = False
        self._current_subgoal_node_id: Optional[int] = None
        self._current_subgoal_pil: Optional[Image.Image] = None
        self._full_image_cache = _LRUCache(maxsize=32)
        self._thumb_cache = _LRUCache(maxsize=64)
        self._topic_subgoal_thumb_pil: Optional[Image.Image] = None
        self.goal_reached: bool = False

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
        self.trajectory_marker_pub = self.create_publisher(
            Marker, str(self.get_parameter("trajectory_marker_topic").value), 10
        )
        self.subgoal_thumb_pub = self.create_publisher(
            RosImage, str(self.get_parameter("subgoal_thumbnail_topic").value), 10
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
        self.reached_goal_sub = self.create_subscription(
            Bool, str(self.get_parameter("reached_goal_topic").value), self._on_reached_goal, 10
        )

        if self.subgoal_input_mode == "topograph":
            self.subgoal_name_sub = self.create_subscription(
                String, str(self.get_parameter("subgoal_name_topic").value), self._on_subgoal_name, 10
            )
            self.subgoal_id_sub = self.create_subscription(
                Int32, str(self.get_parameter("subgoal_node_id_topic").value), self._on_subgoal_node_id, 10
            )
        else:
            self.subgoal_image_sub = self.create_subscription(
                RosImage, str(self.get_parameter("subgoal_image_topic").value), self._on_subgoal_image, 10
            )

        rate_hz = max(0.1, float(self.get_parameter("rate_hz").value))
        self.timer = self.create_timer(1.0 / rate_hz, self._on_timer)

    def _get_topograph_pil(self, node_id: int) -> Image.Image:
        assert self.topograph is not None
        cached = self._full_image_cache.get(node_id)
        if cached is not None:
            return cached
        pil_img = self.topograph.get_pil_image(node_id)
        self._full_image_cache.put(node_id, pil_img)
        return pil_img

    def _set_subgoal_from_node_id(self, node_id: int) -> None:
        if self.topograph is None:
            return
        if node_id < 0 or node_id >= self.topograph.node_count:
            self.get_logger().error(
                f"Invalid subgoal node_id={node_id} (valid range 0..{self.topograph.node_count - 1})"
            )
            return
        if self._current_subgoal_node_id == node_id and self._current_subgoal_pil is not None:
            return
        self._current_subgoal_node_id = int(node_id)
        self._current_subgoal_pil = self._get_topograph_pil(int(node_id))
        self._topic_subgoal_thumb_pil = None

    def _on_subgoal_name(self, msg: String) -> None:
        if self.topograph is None:
            return
        name = str(msg.data).strip()
        if not name:
            return
        try:
            idx = self.topograph.resolve_node_by_name(name)
        except Exception as exc:
            self.get_logger().error(f"Failed to resolve subgoal_name={name!r}: {exc}")
            return
        self._set_subgoal_from_node_id(idx)

    def _on_subgoal_node_id(self, msg: Int32) -> None:
        self._set_subgoal_from_node_id(int(msg.data))

    def _on_subgoal_image(self, msg: RosImage) -> None:
        try:
            pil_img = ros_image_to_pil(msg)
        except Exception as exc:
            self.get_logger().error(f"Failed to decode subgoal image topic: {exc}")
            return
        self._current_subgoal_node_id = None
        self._current_subgoal_pil = pil_img
        self._topic_subgoal_thumb_pil = None

    def _on_reached_goal(self, msg: Bool) -> None:
        self.goal_reached = bool(msg.data)

    def _on_image(self, msg: RosImage) -> None:
        self._latest_image_msg = msg
        self._has_new_image = True

    def _get_subgoal_thumbnail_msg(self, stamp) -> Optional[RosImage]:
        if self._current_subgoal_pil is None:
            return None
        if self._current_subgoal_node_id is not None:
            thumb = self._thumb_cache.get(self._current_subgoal_node_id)
            if thumb is None:
                thumb = make_thumbnail_pil(self._current_subgoal_pil, self.thumbnail_max_size)
                self._thumb_cache.put(self._current_subgoal_node_id, thumb)
            return pil_to_ros_image(thumb, stamp=stamp, frame_id="topomap")

        if self._topic_subgoal_thumb_pil is None:
            self._topic_subgoal_thumb_pil = make_thumbnail_pil(
                self._current_subgoal_pil, self.thumbnail_max_size
            )
        return pil_to_ros_image(self._topic_subgoal_thumb_pil, stamp=stamp, frame_id="subgoal")

    def _build_trajectory_marker(self, traj_xy: np.ndarray, stamp) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.base_frame_id
        marker.header.stamp = stamp
        marker.ns = "ulvn_local_trajectory"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.scale.x = 0.08
        marker.scale.y = 0.08
        marker.color.a = 1.0
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0

        for pt in traj_xy:
            p = Point()
            p.x = float(pt[0])
            p.y = float(pt[1])
            p.z = 0.0
            marker.points.append(p)
        return marker

    def _build_path_msg(self, raw_traj: np.ndarray, metric_scale: float, stamp) -> RosPath:
        path = RosPath()
        path.header.frame_id = self.base_frame_id
        path.header.stamp = stamp
        prev_x, prev_y = 0.0, 0.0
        for k in range(raw_traj.shape[0]):
            xk = float(raw_traj[k, 0]) * metric_scale
            yk = float(raw_traj[k, 1]) * metric_scale
            if raw_traj.shape[1] >= 4:
                hx, hy = float(raw_traj[k, 2]), float(raw_traj[k, 3])
                yaw = math.atan2(hy, hx) if (abs(hx) > 1e-12 or abs(hy) > 1e-12) else math.atan2(yk - prev_y, xk - prev_x)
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

    def _on_timer(self) -> None:
        if not self._has_new_image or self._latest_image_msg is None:
            return
        msg = self._latest_image_msg
        self._has_new_image = False

        try:
            obs_pil = ros_image_to_pil(msg)
        except Exception as exc:
            self.get_logger().error(f"Failed to decode camera frame: {exc}")
            return

        self._context_queue.append(obs_pil)

        if self.stop_on_goal_reached and self.goal_reached:
            self.waypoint_pub.publish(Float32MultiArray(data=[0.0, 0.0]))
            empty_path = RosPath()
            empty_path.header.frame_id = self.base_frame_id
            empty_path.header.stamp = msg.header.stamp
            self.trajectory_pub.publish(empty_path)
            return

        if self._current_subgoal_pil is None:
            return

        if len(self._context_queue) < self.runtime.context_size + 1:
            return

        pred = self.runtime.predict(
            list(self._context_queue),
            self._current_subgoal_pil,
            num_samples=self.num_samples,
        )

        actions = pred.actions  # [num_samples, len_traj_pred, 2]
        wp_idx = min(max(0, self.waypoint_idx), actions.shape[1] - 1)
        chosen_waypoint = actions[0, wp_idx].astype(np.float32, copy=True)

        metric_scale = self.max_v / self.frame_rate
        if self.runtime.normalize:
            chosen_waypoint[:2] *= metric_scale

        self.waypoint_pub.publish(
            Float32MultiArray(data=[float(chosen_waypoint[0]), float(chosen_waypoint[1])])
        )
        raw_for_path = (
            pred.raw_actions[0]
            if (pred.raw_actions is not None and pred.raw_actions.ndim == 3 and pred.raw_actions.shape[0] > 0)
            else actions[0]
        )
        path_scale = metric_scale if self.runtime.normalize else 1.0
        self.trajectory_pub.publish(self._build_path_msg(raw_for_path, path_scale, msg.header.stamp))
        flat_action = actions[0].reshape(-1).astype(np.float32)
        self.sampled_actions_pub.publish(
            Float32MultiArray(data=[0.0, *[float(v) for v in flat_action]])
        )
        self.distance_pub.publish(Float32(data=float(pred.distance)))

        stamp = msg.header.stamp
        # Strictly lazy debug publications: zero work when subscriber count == 0
        if self.trajectory_marker_pub.get_subscription_count() > 0:
            traj_xy = actions[0] * metric_scale if self.runtime.normalize else actions[0]
            self.trajectory_marker_pub.publish(self._build_trajectory_marker(traj_xy, stamp))

        if self.subgoal_thumb_pub.get_subscription_count() > 0:
            thumb_msg = self._get_subgoal_thumbnail_msg(stamp)
            if thumb_msg is not None:
                self.subgoal_thumb_pub.publish(thumb_msg)

    def destroy_node(self) -> bool:
        if getattr(self, "topograph", None) is not None:
            self.topograph.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UlvnLocalPlannerNode()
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
