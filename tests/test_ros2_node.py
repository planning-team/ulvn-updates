"""ROS 2 unit and integration tests (run inside `ros2` pixi environment)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from ulvn_core.topograph import TopographWriter

rclpy = pytest.importorskip("rclpy")
from rclpy.parameter import Parameter  # noqa: E402
from std_msgs.msg import Int32, String  # noqa: E402

ROS2_PKG_ROOT = Path(__file__).resolve().parents[1] / "ros2" / "src" / "ulvn_ros2"
if str(ROS2_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(ROS2_PKG_ROOT))

from ulvn_ros2.image_utils import make_thumbnail_pil, pil_to_ros_image, ros_image_to_pil  # noqa: E402
from ulvn_ros2.planner_node import UlvnPlannerNode  # noqa: E402


def _make_jpeg(color: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _build_synthetic_topograph(tmp_path: Path) -> Path:
    topo_path = tmp_path / "test.topograph"
    # 4 orthogonal unit descriptors
    desc = np.eye(4, dtype=np.float32)
    # Chain 0 - 1 - 2 - 3
    adj = np.array(
        [
            [0, 100, 0, 0],
            [100, 0, 100, 0],
            [0, 100, 0, 100],
            [0, 0, 100, 0],
        ],
        dtype=np.int32,
    )
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    nodes = [(f"{i:06d}.jpg", _make_jpeg(c)) for i, c in enumerate(colors)]
    TopographWriter(topo_path).write(
        desc, adj, nodes, vpr_arch="megaloc", vpr_img_size=[320, 320]
    )
    return topo_path


class _StubVPRRuntime:
    """Deterministic color-matching VPR stub for fast unit testing of planner_node."""

    def __init__(self, *args, **kwargs) -> None:
        self.arch = "megaloc"
        self.output_dim = 4
        self.active_provider = "StubCPU"

    def validate_against_topograph(self, metadata) -> None:
        assert metadata.vpr_arch == self.arch
        assert metadata.descriptor_dim == self.output_dim

    def encode(self, pil_img: Image.Image) -> np.ndarray:
        arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
        r, g, b = arr
        # Match colors [(255,0,0), (0,255,0), (0,0,255), (255,255,0)]
        scores = np.array(
            [
                r - g - b,
                g - r - b,
                b - r - g,
                (r + g) - b * 2.0,
            ],
            dtype=np.float32,
        )
        idx = int(np.argmax(scores))
        out = np.zeros(4, dtype=np.float32)
        out[idx] = 1.0
        return out


def test_image_utils_roundtrip_and_thumbnail() -> None:
    rclpy.init()
    try:
        node = rclpy.create_node("test_img_utils")
        stamp = node.get_clock().now().to_msg()
        orig = Image.new("RGB", (640, 480), color=(12, 34, 56))
        msg = pil_to_ros_image(orig, stamp=stamp, frame_id="cam")
        assert msg.encoding == "rgb8"
        assert msg.width == 640 and msg.height == 480
        back = ros_image_to_pil(msg)
        assert back.size == (640, 480)
        assert np.array_equal(np.asarray(orig), np.asarray(back))

        thumb = make_thumbnail_pil(orig, max_size=256)
        assert max(thumb.size) <= 256
        node.destroy_node()
    finally:
        rclpy.shutdown()


def test_planner_node_goals_and_lazy_thumbnails(tmp_path: Path, monkeypatch) -> None:
    topo_path = _build_synthetic_topograph(tmp_path)
    monkeypatch.setenv("ULVN_TOPOGRAPH_PATH", str(topo_path))
    monkeypatch.setenv("ULVN_ONNX_MODEL_PATH", str(tmp_path / "dummy.onnx"))
    monkeypatch.setenv("ULVN_SUBGOAL_PUBLISH_MODE", "name")

    rclpy.init()
    try:
        with patch("ulvn_ros2.planner_node.OnnxVPRRuntime", _StubVPRRuntime):
            planner = UlvnPlannerNode()

        sub_names = []
        reached_msgs = []
        subgoal_ids = []
        sub_node = rclpy.create_node("test_sub")
        sub_node.create_subscription(String, "/ulvn/subgoal_name", lambda m: sub_names.append(m.data), 10)
        sub_node.create_subscription(Int32, "/ulvn/subgoal_node_id", lambda m: subgoal_ids.append(m.data), 10)
        from std_msgs.msg import Bool
        sub_node.create_subscription(Bool, "/ulvn/reached_goal", lambda m: reached_msgs.append(m.data), 10)

        # 1. Set goal by node ID (3)
        planner._on_goal_id(Int32(data=3))
        assert planner.goal_idx == 3

        # Spy on _get_thumbnail_msg: with 0 thumbnail subscribers, it must NEVER be called
        with patch.object(planner, "_get_thumbnail_msg", wraps=planner._get_thumbnail_msg) as thumb_spy:
            # Allow DDS discovery between planner and sub_node
            for _ in range(5):
                rclpy.spin_once(planner, timeout_sec=0.02)
                rclpy.spin_once(sub_node, timeout_sec=0.02)

            stamp = sub_node.get_clock().now().to_msg()
            # Feed frame 0 (red) -> localized to 0, subgoal ahead on 0-1-2-3 is 2 (n_ahead=2)
            planner._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (255, 0, 0)), stamp))
            planner._on_timer()
            for _ in range(20):
                rclpy.spin_once(sub_node, timeout_sec=0.05)
                if subgoal_ids and sub_names and reached_msgs:
                    break
            assert thumb_spy.call_count == 0
            assert subgoal_ids[-1] == 2
            assert sub_names[-1] == "000002.jpg"
            assert reached_msgs[-1] is False

            # Feed frame 3 (yellow) -> reached goal!
            prev_len = len(reached_msgs)
            planner._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (255, 255, 0)), stamp))
            planner._on_timer()
            for _ in range(20):
                rclpy.spin_once(sub_node, timeout_sec=0.05)
                if len(reached_msgs) > prev_len:
                    break
            assert reached_msgs[-1] is True

        # 2. Set goal by image name
        planner._on_goal_name(String(data="000001.jpg"))
        assert planner.goal_idx == 1

        # 3. Set goal by external image (blue -> node 2)
        planner._on_goal_image(pil_to_ros_image(Image.new("RGB", (320, 240), (0, 0, 255)), stamp))
        assert planner.goal_idx == 2

        sub_node.destroy_node()
        planner.destroy_node()
    finally:
        rclpy.shutdown()
