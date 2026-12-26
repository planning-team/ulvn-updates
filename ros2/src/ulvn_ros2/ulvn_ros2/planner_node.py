"""Main ROS 2 BPL + BASS topological localization and planning node."""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
from PIL import Image
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import Bool, Float32, Int32, Int32MultiArray, String

from ulvn_core.navigation import BeliefAwareSubgoalSearch, PlaceRecognition
from ulvn_core.topograph import TopographReader
from ulvn_core.vpr_runtime import OnnxVPRRuntime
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


class UlvnPlannerNode(Node):
    """ROS 2 node performing BPL localization and BASS subgoal planning on `.topograph`."""

    def __init__(self) -> None:
        super().__init__("ulvn_planner_node")

        # Declare parameters
        self.declare_parameter("topograph_path", os.environ.get("ULVN_TOPOGRAPH_PATH", ""))
        self.declare_parameter("onnx_model_path", os.environ.get("ULVN_ONNX_MODEL_PATH", ""))
        self.declare_parameter("models_dir", os.environ.get("ULVN_MODELS_DIR", "models"))
        self.declare_parameter("trt_cache_dir", os.environ.get("ULVN_TRT_CACHE_DIR", "cache/trt"))
        self.declare_parameter("inference_backend", os.environ.get("ULVN_INFERENCE_BACKEND", "auto"))
        env_fp16 = os.environ.get("ULVN_TRT_FP16", "false").strip().lower() in ("1", "true", "yes")
        self.declare_parameter("trt_fp16", env_fp16)
        self.declare_parameter("device_id", 0)

        self.declare_parameter(
            "image_topic",
            os.environ.get("ULVN_IMAGE_TOPIC", "/camera/image_raw"),
        )
        self.declare_parameter("image_qos_reliability", "best_effort")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("n_ahead", 2)
        self.declare_parameter("edge_cost", "unweighted")
        self.declare_parameter("replan_if_offpath", True)
        self.declare_parameter("bpl_max_steps", 3)
        self.declare_parameter("bpl_delta", 5.0)

        env_goal_id = int(os.environ.get("ULVN_GOAL_NODE_ID", "-1"))
        self.declare_parameter("goal_node_id", env_goal_id)
        self.declare_parameter("goal_image_name", os.environ.get("ULVN_GOAL_IMAGE_NAME", ""))
        self.declare_parameter("goal_image_path", "")

        self.declare_parameter("subgoal_publish_mode", os.environ.get("ULVN_SUBGOAL_PUBLISH_MODE", "name"))
        self.declare_parameter("subgoal_name_topic", "/ulvn/subgoal_name")
        self.declare_parameter("subgoal_image_topic", "/ulvn/subgoal_image")
        self.declare_parameter("thumbnail_max_size", 256)
        self.declare_parameter("global_goal_thumbnail_source", "input")

        topo_path_str = str(self.get_parameter("topograph_path").value or os.environ.get("ULVN_TOPOGRAPH_PATH", "")).strip()
        if not topo_path_str:
            raise ValueError("topograph_path parameter (or ULVN_TOPOGRAPH_PATH env var) must be set.")

        self.topograph = TopographReader(topo_path_str)
        meta = self.topograph.metadata
        self.image_names = self.topograph.image_names

        onnx_path_str = str(self.get_parameter("onnx_model_path").value or os.environ.get("ULVN_ONNX_MODEL_PATH", "")).strip()
        if not onnx_path_str:
            models_dir_str = str(self.get_parameter("models_dir").value or os.environ.get("ULVN_MODELS_DIR", "")).strip()
            if models_dir_str:
                models_dir = Path(models_dir_str)
            elif Path("models").is_dir():
                models_dir = Path("models")
            elif Path("../models").is_dir():
                models_dir = Path("../models")
            else:
                models_dir = Path("models")
            w, h = meta.vpr_img_size[0], meta.vpr_img_size[1]
            onnx_path_str = str(models_dir / f"{meta.vpr_arch}_{w}x{h}.onnx")

        backend = str(self.get_parameter("inference_backend").value)
        trt_fp16 = bool(self.get_parameter("trt_fp16").value)
        device_id = int(self.get_parameter("device_id").value)
        trt_cache_dir = str(self.get_parameter("trt_cache_dir").value or os.environ.get("ULVN_TRT_CACHE_DIR", "")).strip()
        if not trt_cache_dir:
            trt_cache_dir = "../cache/trt" if (Path("../models").is_dir() and not Path("models").is_dir()) else "cache/trt"

        self.vpr_runtime = OnnxVPRRuntime(
            onnx_path_str,
            backend=backend,
            device_id=device_id,
            fp16=trt_fp16,
            trt_cache_dir=trt_cache_dir,
            warmup=True,
        )
        self.vpr_runtime.validate_against_topograph(meta)
        self.get_logger().info(
            f"Loaded .topograph ({meta.node_count} nodes, arch={meta.vpr_arch}, dim={meta.descriptor_dim}) "
            f"| ORT provider={self.vpr_runtime.active_provider} | trt_fp16={trt_fp16}"
        )

        self.place_recognition = PlaceRecognition(
            descriptors=self.topograph.descriptors,
            adjacency_matrix=self.topograph.adjacency_matrix,
            max_steps=int(self.get_parameter("bpl_max_steps").value),
            delta=float(self.get_parameter("bpl_delta").value),
        )
        self.bass = BeliefAwareSubgoalSearch(
            adjacency_matrix=self.topograph.adjacency_matrix,
            node_embeddings=self.topograph.descriptors,
            vpr_encoder=self.vpr_runtime.encode,
        )

        self.n_ahead = int(self.get_parameter("n_ahead").value)
        self.edge_cost = str(self.get_parameter("edge_cost").value)
        self.replan_if_offpath = bool(self.get_parameter("replan_if_offpath").value)
        self.subgoal_publish_mode = str(self.get_parameter("subgoal_publish_mode").value).lower()
        self.thumbnail_max_size = int(self.get_parameter("thumbnail_max_size").value)
        self.goal_thumb_source = str(self.get_parameter("global_goal_thumbnail_source").value).lower()

        self.goal_idx: Optional[int] = None
        self.goal_reached: bool = False
        self._external_goal_thumb_pil: Optional[Image.Image] = None
        self._full_image_cache = _LRUCache(maxsize=32)
        self._thumb_cache = _LRUCache(maxsize=64)

        self._latest_image_msg: Optional[RosImage] = None
        self._has_new_image: bool = False

        # Publishers
        self.current_node_pub = self.create_publisher(Int32, "/ulvn/current_node_id", 10)
        self.confidence_pub = self.create_publisher(Float32, "/ulvn/localization_confidence", 10)
        self.subgoal_node_pub = self.create_publisher(Int32, "/ulvn/subgoal_node_id", 10)
        self.planned_path_pub = self.create_publisher(Int32MultiArray, "/ulvn/planned_path", 10)
        self.reached_goal_pub = self.create_publisher(Bool, "/ulvn/reached_goal", 10)

        subgoal_name_topic = str(self.get_parameter("subgoal_name_topic").value)
        subgoal_image_topic = str(self.get_parameter("subgoal_image_topic").value)
        self.subgoal_name_pub = self.create_publisher(String, subgoal_name_topic, 10)
        self.subgoal_image_pub = self.create_publisher(RosImage, subgoal_image_topic, 10)

        self.subgoal_thumb_pub = self.create_publisher(RosImage, "/ulvn/debug/subgoal_thumbnail", 10)
        self.goal_thumb_pub = self.create_publisher(RosImage, "/ulvn/debug/global_goal_thumbnail", 10)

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
        image_topic = str(self.get_parameter("image_topic").value)
        self.image_sub = self.create_subscription(RosImage, image_topic, self._on_image, cam_qos)
        self.goal_id_sub = self.create_subscription(Int32, "/ulvn/set_goal_id", self._on_goal_id, 10)
        self.goal_name_sub = self.create_subscription(String, "/ulvn/set_goal_name", self._on_goal_name, 10)
        self.goal_img_sub = self.create_subscription(RosImage, "/ulvn/set_goal_image", self._on_goal_image, 10)

        self._init_startup_goal()

        rate_hz = max(0.1, float(self.get_parameter("rate_hz").value))
        self.timer = self.create_timer(1.0 / rate_hz, self._on_timer)

    def _init_startup_goal(self) -> None:
        g_id = int(self.get_parameter("goal_node_id").value)
        g_name = str(self.get_parameter("goal_image_name").value).strip()
        g_path = str(self.get_parameter("goal_image_path").value).strip()

        if g_id >= 0:
            self._set_goal_by_id(g_id)
        elif g_name:
            self._set_goal_by_name(g_name)
        elif g_path:
            with Image.open(g_path) as im:
                self._set_goal_by_pil(im.convert("RGB"), source="startup goal_image_path")

    def _set_goal_by_id(self, node_id: int) -> None:
        if node_id < 0 or node_id >= self.topograph.node_count:
            self.get_logger().error(
                f"Invalid goal node_id={node_id} (valid range 0..{self.topograph.node_count - 1})"
            )
            return
        self.goal_idx = int(node_id)
        self.bass.state.goal_idx = self.goal_idx
        self.bass.state.path = []
        self.bass.state.edge_cost = self.edge_cost
        self.goal_reached = False
        self._external_goal_thumb_pil = None
        self.get_logger().info(
            f"Global goal set to node_id={self.goal_idx} ({self.image_names[self.goal_idx]})"
        )

    def _set_goal_by_name(self, name: str) -> None:
        try:
            idx = self.topograph.resolve_node_by_name(name)
        except Exception as exc:
            self.get_logger().error(f"Failed to resolve goal_image_name={name!r}: {exc}")
            return
        self._set_goal_by_id(idx)

    def _set_goal_by_pil(self, pil_img: Image.Image, source: str = "topic") -> None:
        z_goal = self.vpr_runtime.encode(pil_img)
        cos_sims = self.bass.Z @ z_goal
        idx = int(np.argmax(cos_sims))
        conf = float(cos_sims[idx])
        self.goal_idx = idx
        self.bass.state.goal_idx = idx
        self.bass.state.path = []
        self.bass.state.edge_cost = self.edge_cost
        self.goal_reached = False
        if self.goal_thumb_source == "input":
            self._external_goal_thumb_pil = make_thumbnail_pil(pil_img, self.thumbnail_max_size)
        else:
            self._external_goal_thumb_pil = None
        self.get_logger().info(
            f"External goal image ({source}) localized to node_id={idx} "
            f"({self.image_names[idx]}), cos_sim={conf:.4f}"
        )

    def _on_image(self, msg: RosImage) -> None:
        self._latest_image_msg = msg
        self._has_new_image = True

    def _on_goal_id(self, msg: Int32) -> None:
        self._set_goal_by_id(int(msg.data))

    def _on_goal_name(self, msg: String) -> None:
        self._set_goal_by_name(str(msg.data).strip())

    def _on_goal_image(self, msg: RosImage) -> None:
        try:
            pil_img = ros_image_to_pil(msg)
        except Exception as exc:
            self.get_logger().error(f"Failed to decode /ulvn/set_goal_image: {exc}")
            return
        self._set_goal_by_pil(pil_img, source="/ulvn/set_goal_image")

    def _get_full_node_pil(self, node_id: int) -> Image.Image:
        cached = self._full_image_cache.get(node_id)
        if cached is not None:
            return cached
        pil_img = self.topograph.get_pil_image(node_id)
        self._full_image_cache.put(node_id, pil_img)
        return pil_img

    def _get_thumbnail_msg(self, node_id: int, stamp) -> RosImage:
        thumb = self._thumb_cache.get(node_id)
        if thumb is None:
            full = self._get_full_node_pil(node_id)
            thumb = make_thumbnail_pil(full, self.thumbnail_max_size)
            self._thumb_cache.put(node_id, thumb)
        return pil_to_ros_image(thumb, stamp=stamp, frame_id="topomap")

    def _get_goal_thumbnail_msg(self, stamp) -> Optional[RosImage]:
        if self._external_goal_thumb_pil is not None:
            return pil_to_ros_image(self._external_goal_thumb_pil, stamp=stamp, frame_id="goal")
        if self.goal_idx is not None:
            return self._get_thumbnail_msg(self.goal_idx, stamp)
        return None

    def _on_timer(self) -> None:
        if not self._has_new_image or self._latest_image_msg is None:
            return
        msg = self._latest_image_msg
        self._has_new_image = False

        try:
            pil_img = ros_image_to_pil(msg)
        except Exception as exc:
            self.get_logger().error(f"Failed to decode camera frame: {exc}")
            return

        query_desc = self.vpr_runtime.encode(pil_img)
        current_idx, confidence = self.place_recognition.match(query_desc)

        self.current_node_pub.publish(Int32(data=int(current_idx)))
        self.confidence_pub.publish(Float32(data=float(confidence)))

        if self.goal_idx is None:
            return

        nav = self.bass.next_subgoal(
            current_idx=current_idx,
            n_ahead=self.n_ahead,
            replan_if_offpath=self.replan_if_offpath,
        )
        subgoal_idx = nav.get("subgoal_idx")
        path = nav.get("path") or []
        if subgoal_idx is None:
            self.get_logger().warning(
                f"No path found from node {current_idx} to goal {self.goal_idx}"
            )
            return

        subgoal_idx = int(subgoal_idx)
        self.goal_reached = (current_idx == self.goal_idx) and (subgoal_idx == self.goal_idx)

        self.subgoal_node_pub.publish(Int32(data=subgoal_idx))
        self.planned_path_pub.publish(Int32MultiArray(data=[int(n) for n in path]))
        self.reached_goal_pub.publish(Bool(data=bool(self.goal_reached)))

        stamp = msg.header.stamp
        if self.subgoal_publish_mode in ("name", "both"):
            self.subgoal_name_pub.publish(String(data=self.image_names[subgoal_idx]))
        if self.subgoal_publish_mode in ("image", "both"):
            full_pil = self._get_full_node_pil(subgoal_idx)
            self.subgoal_image_pub.publish(
                pil_to_ros_image(full_pil, stamp=stamp, frame_id="topomap")
            )

        # Strictly lazy debug thumbnails: zero work when subscription_count == 0
        if self.subgoal_thumb_pub.get_subscription_count() > 0:
            self.subgoal_thumb_pub.publish(self._get_thumbnail_msg(subgoal_idx, stamp))
        if self.goal_thumb_pub.get_subscription_count() > 0:
            goal_msg = self._get_goal_thumbnail_msg(stamp)
            if goal_msg is not None:
                self.goal_thumb_pub.publish(goal_msg)

    def destroy_node(self) -> bool:
        if getattr(self, "topograph", None) is not None:
            self.topograph.close()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UlvnPlannerNode()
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
