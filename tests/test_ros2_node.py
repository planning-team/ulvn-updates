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

from ulvn_ros2.flownav_planner_node import UlvnFlowNavPlannerNode  # noqa: E402
from ulvn_ros2.image_utils import make_thumbnail_pil, pil_to_ros_image, ros_image_to_pil  # noqa: E402
from ulvn_ros2.local_planner_node import UlvnLocalPlannerNode  # noqa: E402
from ulvn_ros2.logonav_planner_node import UlvnLoGoNavPlannerNode  # noqa: E402
from ulvn_ros2.pd_controller_node import UlvnPDControllerNode  # noqa: E402
from ulvn_ros2.planner_node import UlvnPlannerNode  # noqa: E402
from ulvn_ros2.trajectory_controller_node import UlvnTrajectoryControllerNode  # noqa: E402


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
    monkeypatch.delenv("ULVN_TRT_FP16", raising=False)

    rclpy.init()
    try:
        with patch("ulvn_ros2.planner_node.OnnxVPRRuntime", _StubVPRRuntime):
            planner = UlvnPlannerNode()
        assert planner.get_parameter("trt_fp16").value is False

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

        # 3. External goal image (blue -> node 2)
        planner._on_goal_image(pil_to_ros_image(Image.new("RGB", (320, 240), (0, 0, 255)), stamp))
        assert planner.goal_idx == 2

        # 4. Disconnected graph edge case ("No path found" warning must not crash RcutilsLogger)
        planner.bass.W[:] = 0
        planner.bass.state.path = []
        planner._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (255, 0, 0)), stamp))
        planner._on_timer()

        sub_node.destroy_node()
        planner.destroy_node()
    finally:
        rclpy.shutdown()


class _StubLocalPlannerRuntime:
    """Deterministic stub local planner runtime for testing UlvnLocalPlannerNode."""

    def __init__(self, model_type: str = "nomad", context_size: int = 3, len_traj_pred: int = 8) -> None:
        self.model_type = model_type
        self.model_name = f"{model_type}_stub"
        self.context_size = context_size
        self.len_traj_pred = len_traj_pred
        self.image_size = (96, 96)
        self.normalize = True
        self.active_provider = "StubCPU"
        self.last_goal_mean: tuple[float, float, float] | None = None

    def predict(self, obs_images, goal_image=None, *, num_samples: int = 8, **kwargs):
        from ulvn_core.local_planner_runtime import LocalPlannerPrediction

        assert len(obs_images) == self.context_size + 1
        assert goal_image is not None
        mean_rgb = tuple(float(v) for v in np.asarray(goal_image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1)))
        self.last_goal_mean = mean_rgb
        # Deterministic trajectory scaled by red channel so tests verify which subgoal image was used
        step_x = 1.0 + mean_rgb[0] / 255.0
        traj = np.zeros((num_samples, self.len_traj_pred, 2), dtype=np.float32)
        for k in range(self.len_traj_pred):
            traj[:, k, 0] = step_x * (k + 1)
            traj[:, k, 1] = 0.25 * (k + 1)
        return LocalPlannerPrediction(actions=traj, distance=3.5, raw_actions=traj)


def test_local_planner_node_topograph_mode_default(tmp_path: Path, monkeypatch) -> None:
    from std_msgs.msg import Bool, Float32, Float32MultiArray

    topo_path = _build_synthetic_topograph(tmp_path)
    monkeypatch.setenv("ULVN_TOPOGRAPH_PATH", str(topo_path))
    monkeypatch.delenv("ULVN_SUBGOAL_INPUT_MODE", raising=False)

    stub = _StubLocalPlannerRuntime(model_type="nomad", context_size=3, len_traj_pred=8)

    rclpy.init()
    try:
        with patch("ulvn_ros2.local_planner_node.load_local_planner_runtime", return_value=stub):
            local_node = UlvnLocalPlannerNode()

        assert local_node.subgoal_input_mode == "topograph"
        assert local_node.topograph is not None

        waypoints = []
        sampled = []
        dists = []
        sub_node = rclpy.create_node("test_local_sub")
        sub_node.create_subscription(Float32MultiArray, "/ulvn/waypoint", lambda m: waypoints.append(list(m.data)), 10)
        sub_node.create_subscription(Float32MultiArray, "/ulvn/sampled_actions", lambda m: sampled.append(list(m.data)), 10)
        sub_node.create_subscription(Float32, "/ulvn/predicted_distance", lambda m: dists.append(float(m.data)), 10)

        for _ in range(5):
            rclpy.spin_once(local_node, timeout_sec=0.02)
            rclpy.spin_once(sub_node, timeout_sec=0.02)

        stamp = sub_node.get_clock().now().to_msg()
        # Deliver subgoal by image name inside .topograph (node 0 = red)
        local_node._on_subgoal_name(String(data="000000.jpg"))
        assert local_node._current_subgoal_node_id == 0

        # Spy on lazy debug builders: with 0 subscribers, they must NEVER be called
        with (
            patch.object(local_node, "_build_trajectory_marker", wraps=local_node._build_trajectory_marker) as marker_spy,
            patch.object(local_node, "_get_subgoal_thumbnail_msg", wraps=local_node._get_subgoal_thumbnail_msg) as thumb_spy,
        ):
            # Feed context_size + 1 = 4 frames
            for _ in range(4):
                local_node._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (10, 20, 30)), stamp))
                local_node._on_timer()

            for _ in range(20):
                rclpy.spin_once(sub_node, timeout_sec=0.05)
                if waypoints and sampled and dists:
                    break

            assert marker_spy.call_count == 0
            assert thumb_spy.call_count == 0
            assert len(waypoints) >= 1
            assert len(waypoints[-1]) == 2
            # Node 0 is red (~255,0,0) -> step_x ~= 2.0, waypoint_idx=3 -> k+1=4 -> raw x~=8.0, scaled by 0.3/4.0 = 0.075 -> ~0.6
            assert waypoints[-1][0] == pytest.approx(2.0 * 4 * (0.3 / 4.0), rel=0.05)
            assert dists[-1] == pytest.approx(3.5)
            assert len(sampled[-1]) == 1 + 8 * 2

        # Goal reached -> stops robot with [0.0, 0.0]
        prev_len = len(waypoints)
        local_node._on_reached_goal(Bool(data=True))
        local_node._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (10, 20, 30)), stamp))
        local_node._on_timer()
        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.05)
            if len(waypoints) > prev_len:
                break
        assert waypoints[-1] == [0.0, 0.0]

        sub_node.destroy_node()
        local_node.destroy_node()
    finally:
        rclpy.shutdown()


def test_local_planner_node_topic_mode(monkeypatch) -> None:
    from std_msgs.msg import Float32MultiArray

    monkeypatch.delenv("ULVN_TOPOGRAPH_PATH", raising=False)
    monkeypatch.setenv("ULVN_SUBGOAL_INPUT_MODE", "topic")

    stub = _StubLocalPlannerRuntime(model_type="vint", context_size=5, len_traj_pred=5)

    rclpy.init()
    try:
        with patch("ulvn_ros2.local_planner_node.load_local_planner_runtime", return_value=stub):
            local_node = UlvnLocalPlannerNode()

        assert local_node.subgoal_input_mode == "topic"
        assert local_node.topograph is None

        waypoints = []
        sub_node = rclpy.create_node("test_local_topic_sub")
        sub_node.create_subscription(Float32MultiArray, "/ulvn/waypoint", lambda m: waypoints.append(list(m.data)), 10)

        for _ in range(5):
            rclpy.spin_once(local_node, timeout_sec=0.02)
            rclpy.spin_once(sub_node, timeout_sec=0.02)

        stamp = sub_node.get_clock().now().to_msg()
        # Deliver subgoal directly as a ROS Image (blue -> red channel = 0 -> step_x = 1.0)
        local_node._on_subgoal_image(pil_to_ros_image(Image.new("RGB", (160, 120), (0, 0, 255)), stamp))
        assert local_node._current_subgoal_pil is not None

        # Feed context_size + 1 = 6 frames
        for _ in range(6):
            local_node._on_image(pil_to_ros_image(Image.new("RGB", (160, 120), (50, 50, 50)), stamp))
            local_node._on_timer()

        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.05)
            if waypoints:
                break

        assert len(waypoints) >= 1
        assert waypoints[-1][0] == pytest.approx(1.0 * 4 * (0.3 / 4.0), rel=0.05)

        sub_node.destroy_node()
        local_node.destroy_node()
    finally:
        rclpy.shutdown()


def test_flownav_planner_node_dedicated_entrypoint(tmp_path: Path, monkeypatch) -> None:
    from std_msgs.msg import Float32, Float32MultiArray

    topo_path = _build_synthetic_topograph(tmp_path)
    monkeypatch.setenv("ULVN_TOPOGRAPH_PATH", str(topo_path))
    monkeypatch.delenv("ULVN_LOCAL_PLANNER_MODEL", raising=False)
    monkeypatch.delenv("ULVN_FLOWNAV_MODEL", raising=False)
    monkeypatch.setenv("ULVN_FLOWNAV_K_STEPS", "6")

    stub = _StubLocalPlannerRuntime(model_type="flownav", context_size=3, len_traj_pred=8)
    called_kwargs = {}

    def _fake_loader(model_target, **kwargs):
        called_kwargs["model_target"] = model_target
        called_kwargs.update(kwargs)
        return stub

    rclpy.init()
    try:
        with patch("ulvn_ros2.local_planner_node.load_local_planner_runtime", side_effect=_fake_loader):
            flownav_node = UlvnFlowNavPlannerNode()

        assert flownav_node.get_name() == "ulvn_flownav_planner_node"
        assert called_kwargs["model_target"] == "flownav_original"
        assert called_kwargs["k_steps"] == 6

        waypoints = []
        dists = []
        sub_node = rclpy.create_node("test_flownav_sub")
        sub_node.create_subscription(Float32MultiArray, "/ulvn/waypoint", lambda m: waypoints.append(list(m.data)), 10)
        sub_node.create_subscription(Float32, "/ulvn/predicted_distance", lambda m: dists.append(float(m.data)), 10)

        for _ in range(5):
            rclpy.spin_once(flownav_node, timeout_sec=0.02)
            rclpy.spin_once(sub_node, timeout_sec=0.02)

        stamp = sub_node.get_clock().now().to_msg()
        flownav_node._on_subgoal_name(String(data="000000.jpg"))
        for _ in range(4):
            flownav_node._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (15, 25, 35)), stamp))
            flownav_node._on_timer()

        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.05)
            if waypoints and dists:
                break

        assert len(waypoints) >= 1
        assert waypoints[-1][0] == pytest.approx(2.0 * 4 * (0.3 / 4.0), rel=0.05)
        assert dists[-1] == pytest.approx(3.5)

        sub_node.destroy_node()
        flownav_node.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize(
    ("model_name", "subgoal_mode", "use_flownav_node"),
    [
        ("nomad_ulvn", "topograph", False),
        ("vint_ulvn", "topic", False),
        ("nomad_original", "topograph", False),
        ("vint_original", "topic", False),
        ("flownav_original", "topograph", True),
    ],
)
def test_local_planner_node_real_tensorrt_in_pixi(
    model_name: str,
    subgoal_mode: str,
    use_flownav_node: bool,
    monkeypatch,
) -> None:
    """End-to-end ROS 2 test running real TensorRT ViNT/NoMaD/FlowNav models inside Pixi."""
    from std_msgs.msg import Float32, Float32MultiArray
    from ulvn_core.topograph import TopographReader

    repo_root = Path(__file__).resolve().parents[1]
    models_dir = repo_root / "models"
    trt_cache = repo_root / "cache" / "trt"
    if not (models_dir / f"{model_name}.onnx.json").is_file():
        pytest.skip(f"Exported local planner ONNX model not present: {model_name}")

    topo_path = repo_root / "outputs" / "tennis_gate.topograph"
    tmp_dir_obj = None
    if not topo_path.is_file():
        import tempfile

        tmp_dir_obj = tempfile.TemporaryDirectory()
        topo_path = _build_synthetic_topograph(Path(tmp_dir_obj.name))

    import onnxruntime as ort
    from ulvn_core.vpr_runtime import prepare_ort_cuda_trt_env

    prepare_ort_cuda_trt_env()
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        pytest.skip("TensorrtExecutionProvider not available")

    monkeypatch.setenv("ULVN_LOCAL_PLANNER_MODEL", model_name)
    monkeypatch.setenv("ULVN_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ULVN_TRT_CACHE_DIR", str(trt_cache))
    monkeypatch.setenv("ULVN_INFERENCE_BACKEND", "tensorrt")
    monkeypatch.setenv("ULVN_SUBGOAL_INPUT_MODE", subgoal_mode)
    if subgoal_mode == "topograph":
        monkeypatch.setenv("ULVN_TOPOGRAPH_PATH", str(topo_path))
    else:
        monkeypatch.delenv("ULVN_TOPOGRAPH_PATH", raising=False)

    reader = TopographReader(topo_path)
    frames = [reader.get_pil_image(i % reader.node_count) for i in range(7)]
    subgoal_name = reader.image_names[min(2, reader.node_count - 1)]
    subgoal_img = frames[min(2, len(frames) - 1)]
    reader.close()

    rclpy.init()
    try:
        local_node = UlvnFlowNavPlannerNode() if use_flownav_node else UlvnLocalPlannerNode()
        assert "TensorrtExecutionProvider" in local_node.runtime.active_provider

        waypoints = []
        dists = []
        sub_node = rclpy.create_node(f"test_real_trt_sub_{model_name}")
        sub_node.create_subscription(Float32MultiArray, "/ulvn/waypoint", lambda m: waypoints.append(list(m.data)), 10)
        sub_node.create_subscription(Float32, "/ulvn/predicted_distance", lambda m: dists.append(float(m.data)), 10)

        for _ in range(5):
            rclpy.spin_once(local_node, timeout_sec=0.02)
            rclpy.spin_once(sub_node, timeout_sec=0.02)

        stamp = sub_node.get_clock().now().to_msg()
        if subgoal_mode == "topograph":
            local_node._on_subgoal_name(String(data=subgoal_name))
        else:
            local_node._on_subgoal_image(pil_to_ros_image(subgoal_img, stamp))

        needed = local_node.runtime.context_size + 1
        for i in range(needed):
            local_node._on_image(pil_to_ros_image(frames[i], stamp))
            local_node._on_timer()

        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.05)
            if waypoints and dists:
                break

        assert len(waypoints) >= 1
        assert len(waypoints[-1]) == 2
        assert all(np.isfinite(v) for v in waypoints[-1])
        assert np.isfinite(dists[-1])

        sub_node.destroy_node()
        local_node.destroy_node()
    finally:
        rclpy.shutdown()
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


@pytest.mark.parametrize(
    ("model_name", "ckpt_rel", "use_flownav_node"),
    [
        ("vint_original", "checkpoints/original/vint.pth", False),
        ("nomad_original", "checkpoints/original/nomad.pth", False),
        ("flownav_original", "checkpoints/original/flownav.pth", True),
    ],
)
def test_local_planner_node_real_pytorch_in_pixi(
    model_name: str,
    ckpt_rel: str,
    use_flownav_node: bool,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """End-to-end ROS 2 test running real vanilla PyTorch ViNT/NoMaD/FlowNav models inside Pixi."""
    pytest.importorskip("torch")
    from std_msgs.msg import Float32, Float32MultiArray
    from ulvn_core.topograph import TopographReader

    repo_root = Path(__file__).resolve().parents[1]
    ckpt_path = repo_root / ckpt_rel
    if not ckpt_path.is_file():
        pytest.skip(f"Checkpoint not present: {ckpt_path}")

    topo_path = _build_synthetic_topograph(tmp_path)
    monkeypatch.setenv("ULVN_LOCAL_PLANNER_MODEL", model_name)
    monkeypatch.setenv("ULVN_CHECKPOINTS_DIR", str(repo_root / "checkpoints"))
    monkeypatch.setenv("ULVN_INFERENCE_BACKEND", "pytorch")
    monkeypatch.setenv("ULVN_SUBGOAL_INPUT_MODE", "topograph")
    monkeypatch.setenv("ULVN_TOPOGRAPH_PATH", str(topo_path))

    reader = TopographReader(topo_path)
    frames = [reader.get_pil_image(i % reader.node_count) for i in range(7)]
    subgoal_name = reader.image_names[2]
    reader.close()

    rclpy.init()
    try:
        local_node = UlvnFlowNavPlannerNode() if use_flownav_node else UlvnLocalPlannerNode()
        assert local_node.runtime.active_provider.startswith("PyTorch")
        assert local_node.runtime.model_name == model_name

        waypoints = []
        dists = []
        sub_node = rclpy.create_node(f"test_real_pt_sub_{model_name}")
        sub_node.create_subscription(Float32MultiArray, "/ulvn/waypoint", lambda m: waypoints.append(list(m.data)), 10)
        sub_node.create_subscription(Float32, "/ulvn/predicted_distance", lambda m: dists.append(float(m.data)), 10)

        for _ in range(5):
            rclpy.spin_once(local_node, timeout_sec=0.02)
            rclpy.spin_once(sub_node, timeout_sec=0.02)

        stamp = sub_node.get_clock().now().to_msg()
        local_node._on_subgoal_name(String(data=subgoal_name))

        needed = local_node.runtime.context_size + 1
        for i in range(needed):
            local_node._on_image(pil_to_ros_image(frames[i], stamp))
            local_node._on_timer()

        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.05)
            if waypoints and dists:
                break

        assert len(waypoints) >= 1
        assert len(waypoints[-1]) == 2
        assert all(np.isfinite(v) for v in waypoints[-1])
        assert np.isfinite(dists[-1])

        sub_node.destroy_node()
        local_node.destroy_node()
    finally:
        rclpy.shutdown()


def test_pd_controller_node_velocity_goal_stop_and_watchdog(monkeypatch) -> None:
    import time
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool, Float32MultiArray

    monkeypatch.setenv("ULVN_CMD_VEL_TOPIC", "/cmd_vel_test")
    monkeypatch.setenv("ULVN_MAX_V", "0.3")
    monkeypatch.setenv("ULVN_MAX_W", "0.4")

    rclpy.init()
    try:
        pd_node = UlvnPDControllerNode()
        pd_node.waypoint_timeout_sec = 0.15

        twists: list[tuple[float, float]] = []
        sub_node = rclpy.create_node("test_pd_sub")
        sub_node.create_subscription(
            Twist,
            "/cmd_vel_test",
            lambda m: twists.append((float(m.linear.x), float(m.angular.z))),
            10,
        )

        for _ in range(5):
            rclpy.spin_once(pd_node, timeout_sec=0.02)
            rclpy.spin_once(sub_node, timeout_sec=0.02)

        # 1. Straight forward waypoint dx=0.05 -> v = 0.05 / 0.25 = 0.20 m/s, w = 0.0
        twists.clear()
        pd_node._on_waypoint(Float32MultiArray(data=[0.05, 0.0]))
        pd_node._on_timer()
        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.03)
            if twists:
                break
        assert twists[-1][0] == pytest.approx(0.20)
        assert twists[-1][1] == pytest.approx(0.0)

        # 2. Immediate zero Twist upon goal reached
        prev = len(twists)
        pd_node._on_reached_goal(Bool(data=True))
        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.03)
            if len(twists) > prev:
                break
        assert twists[-1] == (0.0, 0.0)

        # 3. Clearing goal_reached (new goal) resumes tracking without restarting node
        pd_node._on_reached_goal(Bool(data=False))
        pd_node._on_waypoint(Float32MultiArray(data=[0.05, 0.0]))
        prev = len(twists)
        pd_node._on_timer()
        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.03)
            if len(twists) > prev and twists[-1][0] > 0.0:
                break
        assert twists[-1][0] == pytest.approx(0.20)

        # 4. Watchdog timeout (>0.15s without new waypoint) commands zero Twist
        time.sleep(0.20)
        prev = len(twists)
        pd_node._on_timer()
        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.03)
            if len(twists) > prev and twists[-1] == (0.0, 0.0):
                break
        assert twists[-1] == (0.0, 0.0)

        # 5. Non-finite NaN waypoint is safely rejected and commands zero Twist
        pd_node._on_waypoint(Float32MultiArray(data=[0.05, 0.0]))
        pd_node._on_timer()
        prev = len(twists)
        pd_node._on_waypoint(Float32MultiArray(data=[float("nan"), 0.0]))
        for _ in range(20):
            rclpy.spin_once(sub_node, timeout_sec=0.03)
            if len(twists) > prev and twists[-1] == (0.0, 0.0):
                break
        assert twists[-1] == (0.0, 0.0)

        sub_node.destroy_node()
        pd_node.destroy_node()
    finally:
        rclpy.shutdown()


def test_end_to_end_three_node_navigation_pipeline(tmp_path: Path, monkeypatch) -> None:
    """Closed-loop ROS 2 test: UlvnPlannerNode -> UlvnLocalPlannerNode -> UlvnPDControllerNode -> /cmd_vel."""
    from geometry_msgs.msg import Twist

    topo_path = _build_synthetic_topograph(tmp_path)
    monkeypatch.setenv("ULVN_TOPOGRAPH_PATH", str(topo_path))
    monkeypatch.setenv("ULVN_ONNX_MODEL_PATH", str(tmp_path / "dummy.onnx"))
    monkeypatch.setenv("ULVN_SUBGOAL_PUBLISH_MODE", "name")
    monkeypatch.setenv("ULVN_SUBGOAL_INPUT_MODE", "topograph")
    monkeypatch.setenv("ULVN_CMD_VEL_TOPIC", "/cmd_vel")

    stub_local = _StubLocalPlannerRuntime(model_type="nomad", context_size=3, len_traj_pred=8)

    rclpy.init()
    try:
        with (
            patch("ulvn_ros2.planner_node.OnnxVPRRuntime", _StubVPRRuntime),
            patch("ulvn_ros2.local_planner_node.load_local_planner_runtime", return_value=stub_local),
        ):
            planner = UlvnPlannerNode()
            local_planner = UlvnLocalPlannerNode()
            pd_ctrl = UlvnPDControllerNode()

        cmd_vels: list[tuple[float, float]] = []
        sub_node = rclpy.create_node("test_e2e_cmd_sub")
        sub_node.create_subscription(
            Twist,
            "/cmd_vel",
            lambda m: cmd_vels.append((float(m.linear.x), float(m.angular.z))),
            10,
        )

        def spin_all(rounds: int = 10) -> None:
            for _ in range(rounds):
                rclpy.spin_once(planner, timeout_sec=0.01)
                rclpy.spin_once(local_planner, timeout_sec=0.01)
                rclpy.spin_once(pd_ctrl, timeout_sec=0.01)
                rclpy.spin_once(sub_node, timeout_sec=0.01)

        spin_all(8)
        planner._on_goal_id(Int32(data=3))
        stamp = sub_node.get_clock().now().to_msg()

        # Feed node 0 (red) -> planner publishes subgoal node 2 -> local planner buffers 4 frames -> waypoint -> Twist
        planner._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (255, 0, 0)), stamp))
        planner._on_timer()
        spin_all(10)
        assert local_planner._current_subgoal_node_id == 2

        cmd_vels.clear()
        for _ in range(4):
            local_planner._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (255, 0, 0)), stamp))
            local_planner._on_timer()
            spin_all(6)

        pd_ctrl._on_timer()
        spin_all(10)
        assert any(v > 0.0 for v, _ in cmd_vels), f"Expected positive forward cmd_vel, got {cmd_vels}"

        # Feed goal frame (node 3, yellow) -> planner publishes /ulvn/reached_goal = True -> PD controller stops!
        planner._on_image(pil_to_ros_image(Image.new("RGB", (320, 240), (255, 255, 0)), stamp))
        planner._on_timer()
        spin_all(10)
        pd_ctrl._on_timer()
        spin_all(10)
        assert pd_ctrl.controller.goal_reached is True
        assert cmd_vels[-1] == (0.0, 0.0)

        sub_node.destroy_node()
        pd_ctrl.destroy_node()
        local_planner.destroy_node()
        planner.destroy_node()
    finally:
        rclpy.shutdown()


class _StubLoGoNavRuntime:
    """Deterministic stub LoGoNav runtime verifying TF2-transformed base_link goal coordinates."""

    def __init__(self) -> None:
        self.model_type = "logonav"
        self.goal_type = "point"
        self.model_name = "logonav_stub"
        self.context_size = 5
        self.len_traj_pred = 8
        self.image_size = (96, 96)
        self.normalize = True
        self.active_provider = "StubCPU"
        self.last_goal_xy: tuple[float, float] | None = None
        self.last_goal_yaw: float | None = None

    def predict(self, obs_images, goal_image=None, *, goal_xy_m=None, goal_yaw_rad=None, **kwargs):
        import math
        from ulvn_core.local_planner_runtime import LocalPlannerPrediction

        del goal_image, kwargs
        assert len(obs_images) == self.context_size + 1
        assert goal_xy_m is not None
        gx, gy = float(goal_xy_m[0]), float(goal_xy_m[1])
        self.last_goal_xy = (gx, gy)
        self.last_goal_yaw = goal_yaw_rad
        dist = math.hypot(gx, gy)
        yaw = float(goal_yaw_rad) if goal_yaw_rad is not None else math.atan2(gy, gx)
        raw = np.zeros((1, self.len_traj_pred, 4), dtype=np.float32)
        for k in range(self.len_traj_pred):
            frac = (k + 1) / float(self.len_traj_pred)
            raw[0, k, 0] = gx * frac * 4.0
            raw[0, k, 1] = gy * frac * 4.0
            raw[0, k, 2] = math.cos(yaw)
            raw[0, k, 3] = math.sin(yaw)
        return LocalPlannerPrediction(actions=raw[:, :, :2].copy(), distance=dist, raw_actions=raw)


def test_logonav_planner_node_tf2_pointstamped_and_pd_controller(monkeypatch) -> None:
    """Verify PointStamped TF2 odom->base_link conversion, 4D waypoints, and PD controller /cmd_vel."""
    import math
    from geometry_msgs.msg import PointStamped, TransformStamped, Twist
    from std_msgs.msg import Float32, Float32MultiArray

    monkeypatch.setenv("ULVN_GOAL_POINT_TOPIC", "/test_goal_point")
    monkeypatch.setenv("ULVN_BASE_FRAME_ID", "base_link")
    monkeypatch.setenv("ULVN_CMD_VEL_TOPIC", "/cmd_vel_logonav")
    monkeypatch.delenv("ULVN_TRT_FP16", raising=False)

    stub = _StubLoGoNavRuntime()

    rclpy.init()
    try:
        with patch("ulvn_ros2.logonav_planner_node.load_local_planner_runtime", return_value=stub):
            logonav_node = UlvnLoGoNavPlannerNode()
        pd_node = UlvnPDControllerNode()
        assert logonav_node.get_parameter("trt_fp16").value is False

        waypoints = []
        dists = []
        twists = []
        sub_node = rclpy.create_node("test_logonav_tf_sub")
        sub_node.create_subscription(Float32MultiArray, "/ulvn/waypoint", lambda m: waypoints.append(list(m.data)), 10)
        sub_node.create_subscription(Float32, "/ulvn/predicted_distance", lambda m: dists.append(float(m.data)), 10)
        sub_node.create_subscription(
            Twist,
            "/cmd_vel_logonav",
            lambda m: twists.append((float(m.linear.x), float(m.angular.z))),
            10,
        )

        def spin_all(n: int = 8) -> None:
            for _ in range(n):
                rclpy.spin_once(logonav_node, timeout_sec=0.01)
                rclpy.spin_once(pd_node, timeout_sec=0.01)
                rclpy.spin_once(sub_node, timeout_sec=0.01)

        spin_all(6)
        stamp = sub_node.get_clock().now().to_msg()

        # Inject TF transform T_{base_link <- odom}: +90 deg CCW around Z + translation (1.0, 2.0, 0.0)
        # An odom point (3.0, 0.0, 0.0) rotates to (0.0, 3.0, 0.0) + (1.0, 2.0, 0.0) = (1.0, 5.0, 0.0) in base_link!
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "base_link"
        tf_msg.child_frame_id = "odom"
        tf_msg.transform.translation.x = 1.0
        tf_msg.transform.translation.y = 2.0
        tf_msg.transform.rotation.z = math.sin(math.pi / 4.0)
        tf_msg.transform.rotation.w = math.cos(math.pi / 4.0)
        logonav_node.tf_buffer.set_transform(tf_msg, "test_authority")

        pt_msg = PointStamped()
        pt_msg.header.stamp = stamp
        pt_msg.header.frame_id = "odom"
        pt_msg.point.x = 3.0
        pt_msg.point.y = 0.0
        logonav_node._on_goal_point(pt_msg)

        # Feed context_size + 1 = 6 camera frames
        for _ in range(6):
            logonav_node._on_image(pil_to_ros_image(Image.new("RGB", (160, 120), (40, 80, 120)), stamp))
            logonav_node._on_timer()
            spin_all(4)

        pd_node._on_timer()
        spin_all(8)

        assert stub.last_goal_xy is not None
        assert stub.last_goal_xy[0] == pytest.approx(1.0, abs=1e-4)
        assert stub.last_goal_xy[1] == pytest.approx(5.0, abs=1e-4)
        assert len(waypoints) >= 1
        assert len(waypoints[-1]) == 4  # 4D [dx_m, dy_m, hx, hy]
        assert dists[-1] == pytest.approx(math.hypot(1.0, 5.0), rel=1e-4)
        assert any(v > 0.0 and w > 0.0 for v, w in twists), f"Expected left-turning forward Twist, got {twists}"

        # Missing TF frame -> safely publishes zero 4D waypoint [0.0, 0.0, 1.0, 0.0] without crashing
        bad_pt = PointStamped()
        bad_pt.header.stamp = stamp
        bad_pt.header.frame_id = "unknown_world_frame"
        bad_pt.point.x = 5.0
        logonav_node._on_goal_point(bad_pt)
        prev_wp_count = len(waypoints)
        logonav_node._on_image(pil_to_ros_image(Image.new("RGB", (160, 120), (40, 80, 120)), stamp))
        logonav_node._on_timer()
        spin_all(8)
        assert len(waypoints) > prev_wp_count
        assert waypoints[-1] == [0.0, 0.0, 1.0, 0.0]

        sub_node.destroy_node()
        pd_node.destroy_node()
        logonav_node.destroy_node()
    finally:
        rclpy.shutdown()


def test_logonav_planner_node_real_tensorrt_and_pytorch_parity_in_pixi(monkeypatch) -> None:
    """Run real UlvnLoGoNavPlannerNode in BOTH TensorRT FP32 and PyTorch FP32 modes and verify waypoint parity."""
    from geometry_msgs.msg import PointStamped, TransformStamped
    from std_msgs.msg import Float32MultiArray

    repo_root = Path(__file__).resolve().parents[1]
    manifest = repo_root / "models" / "logonav_original.onnx.json"
    ckpt = repo_root / "checkpoints" / "original" / "logonav.pth"
    if not manifest.is_file() or not ckpt.is_file():
        pytest.skip("logonav_original ONNX manifest or PyTorch checkpoint not present")

    import onnxruntime as ort
    from ulvn_core.vpr_runtime import prepare_ort_cuda_trt_env

    prepare_ort_cuda_trt_env()
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        pytest.skip("TensorrtExecutionProvider not available")

    rng = np.random.default_rng(77)
    frames = [
        Image.fromarray(rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8), mode="RGB")
        for _ in range(6)
    ]

    outputs_by_backend: dict[str, list[float]] = {}
    for backend in ("tensorrt", "pytorch"):
        monkeypatch.setenv("ULVN_MODELS_DIR", str(repo_root / "models"))
        monkeypatch.setenv("ULVN_CHECKPOINTS_DIR", str(repo_root / "checkpoints"))
        monkeypatch.setenv("ULVN_TRT_CACHE_DIR", str(repo_root / "cache" / "trt"))
        monkeypatch.setenv("ULVN_INFERENCE_BACKEND", backend)
        monkeypatch.setenv("ULVN_BASE_FRAME_ID", "base_link")

        rclpy.init()
        try:
            node = UlvnLoGoNavPlannerNode()
            if backend == "tensorrt":
                assert node.runtime.active_provider == "TensorrtExecutionProvider"
            else:
                assert node.runtime.active_provider.startswith("PyTorch")

            wps = []
            sub = rclpy.create_node(f"test_logonav_real_{backend}")
            sub.create_subscription(Float32MultiArray, "/ulvn/waypoint", lambda m: wps.append(list(m.data)), 10)

            for _ in range(5):
                rclpy.spin_once(node, timeout_sec=0.02)
                rclpy.spin_once(sub, timeout_sec=0.02)

            stamp = sub.get_clock().now().to_msg()
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = "base_link"
            tf_msg.child_frame_id = "odom"
            tf_msg.transform.translation.x = -1.0
            tf_msg.transform.rotation.w = 1.0
            node.tf_buffer.set_transform(tf_msg, "test_authority")

            pt = PointStamped()
            pt.header.stamp = stamp
            pt.header.frame_id = "odom"
            pt.point.x = 5.0
            pt.point.y = 1.5
            node._on_goal_point(pt)

            for im in frames:
                node._on_image(pil_to_ros_image(im, stamp))
                node._on_timer()

            for _ in range(20):
                rclpy.spin_once(sub, timeout_sec=0.03)
                if wps:
                    break

            assert len(wps) >= 1
            assert len(wps[-1]) == 4
            outputs_by_backend[backend] = wps[-1]

            sub.destroy_node()
            node.destroy_node()
        finally:
            rclpy.shutdown()

    diff = np.max(np.abs(np.asarray(outputs_by_backend["tensorrt"]) - np.asarray(outputs_by_backend["pytorch"])))
    assert diff < 1e-3, f"LoGoNav TensorRT vs PyTorch ROS 2 waypoint diff too large: {diff} ({outputs_by_backend})"


def test_logonav_planner_and_trajectory_controller_odom_anchoring_and_goal_stop(monkeypatch) -> None:
    """Verify 8-pose Path publishing, 0.125m decoupled scaling, pad_context_on_start, /odom anchoring, and goal auto-stop."""
    import math
    from geometry_msgs.msg import PointStamped, TransformStamped, Twist
    from nav_msgs.msg import Odometry, Path as RosPath
    from std_msgs.msg import Bool

    monkeypatch.setenv("ULVN_GOAL_POINT_TOPIC", "/test_goal_traj")
    monkeypatch.setenv("ULVN_BASE_FRAME_ID", "base_link")
    monkeypatch.setenv("ULVN_CMD_VEL_TOPIC", "/cmd_vel_traj_test")
    monkeypatch.setenv("ULVN_ODOM_TOPIC", "/odom_traj_test")
    monkeypatch.setenv("ULVN_MAX_V", "0.60")
    monkeypatch.setenv("ULVN_MAX_W", "0.80")
    monkeypatch.setenv("ULVN_WAYPOINT_SCALE_MODE", "metric_spacing")
    monkeypatch.setenv("ULVN_WAYPOINT_SPACING_M", "0.125")
    monkeypatch.setenv("ULVN_PAD_CONTEXT_ON_START", "true")
    monkeypatch.setenv("ULVN_GOAL_REACHED_DIST_M", "0.35")

    stub = _StubLoGoNavRuntime()

    rclpy.init()
    try:
        with patch("ulvn_ros2.logonav_planner_node.load_local_planner_runtime", return_value=stub):
            logonav_node = UlvnLoGoNavPlannerNode()
        traj_ctrl_node = UlvnTrajectoryControllerNode()

        paths: list[RosPath] = []
        twists: list[tuple[float, float]] = []
        reached_msgs: list[bool] = []
        io_node = rclpy.create_node("test_traj_ctrl_io")
        odom_pub = io_node.create_publisher(Odometry, "/odom_traj_test", 10)
        io_node.create_subscription(RosPath, "/ulvn/local_trajectory", lambda m: paths.append(m), 10)
        io_node.create_subscription(
            Twist,
            "/cmd_vel_traj_test",
            lambda m: twists.append((float(m.linear.x), float(m.angular.z))),
            10,
        )
        io_node.create_subscription(Bool, "/ulvn/reached_goal", lambda m: reached_msgs.append(bool(m.data)), 10)

        def spin_all(n: int = 8) -> None:
            for _ in range(n):
                rclpy.spin_once(logonav_node, timeout_sec=0.01)
                rclpy.spin_once(traj_ctrl_node, timeout_sec=0.01)
                rclpy.spin_once(io_node, timeout_sec=0.01)

        def pub_odom(x: float, y: float, yaw: float, stamp_msg) -> None:
            od = Odometry()
            od.header.stamp = stamp_msg
            od.header.frame_id = "odom"
            od.child_frame_id = "base_link"
            od.pose.pose.position.x = float(x)
            od.pose.pose.position.y = float(y)
            od.pose.pose.orientation.z = math.sin(0.5 * yaw)
            od.pose.pose.orientation.w = math.cos(0.5 * yaw)
            odom_pub.publish(od)

        spin_all(6)
        stamp = io_node.get_clock().now().to_msg()
        pub_odom(0.0, 0.0, 0.0, stamp)
        spin_all(6)

        # Identity odom -> base_link TF, goal at (+2.0, +0.5) in odom (left forward)
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "base_link"
        tf_msg.child_frame_id = "odom"
        tf_msg.transform.rotation.w = 1.0
        logonav_node.tf_buffer.set_transform(tf_msg, "test_authority")

        pt_msg = PointStamped()
        pt_msg.header.stamp = stamp
        pt_msg.header.frame_id = "odom"
        pt_msg.point.x = 2.0
        pt_msg.point.y = 0.5
        logonav_node._on_goal_point(pt_msg)

        # With pad_context_on_start=True, a SINGLE camera frame immediately produces an 8-pose Path!
        logonav_node._on_image(pil_to_ros_image(Image.new("RGB", (320, 180), (60, 90, 120)), stamp))
        logonav_node._on_timer()
        spin_all(8)
        assert len(paths) >= 1
        assert len(paths[-1].poses) == 8
        # Verify metric_spacing=0.125 decoupled from max_v=0.60: final raw x = 2.0 * 4.0 = 8.0 -> 8.0 * 0.125 = 1.0 m
        assert paths[-1].poses[-1].pose.position.x == pytest.approx(1.0, abs=1e-4)

        twists.clear()
        traj_ctrl_node._on_timer()
        spin_all(6)
        assert len(twists) >= 1
        v_initial, w_initial = twists[-1]
        assert v_initial > 0.20
        assert w_initial > 0.10

        # As /odom rotates left toward the trajectory (+14 deg), closed-loop angular command decreases
        stamp2 = io_node.get_clock().now().to_msg()
        pub_odom(0.08, 0.01, math.atan2(0.5, 2.0), stamp2)
        spin_all(6)
        twists.clear()
        traj_ctrl_node._on_timer()
        spin_all(6)
        _, w_aligned = twists[-1]
        assert abs(w_aligned) < abs(w_initial)

        # Goal within goal_reached_dist_m=0.35 triggers automatic goal stop (empty Path + reached_goal=True + Twist=0)
        pt_close = PointStamped()
        pt_close.header.stamp = stamp2
        pt_close.header.frame_id = "base_link"
        pt_close.point.x = 0.20
        pt_close.point.y = 0.05
        logonav_node._on_goal_point(pt_close)
        logonav_node._on_image(pil_to_ros_image(Image.new("RGB", (320, 180), (60, 90, 120)), stamp2))
        logonav_node._on_timer()
        spin_all(8)
        traj_ctrl_node._on_timer()
        spin_all(8)
        assert any(reached_msgs)
        assert twists[-1] == (0.0, 0.0)

        io_node.destroy_node()
        traj_ctrl_node.destroy_node()
        logonav_node.destroy_node()
    finally:
        rclpy.shutdown()


def test_logonav_and_trajectory_launch_descriptions() -> None:
    """Ensure all updated/added ROS 2 launch files load cleanly without syntax or substitution errors."""
    import importlib.util

    launch_dir = ROS2_PKG_ROOT / "launch"
    for fname in (
        "ulvn_trajectory_controller.launch.py",
        "ulvn_logonav_planner.launch.py",
        "ulvn_logonav_navigation.launch.py",
        "ulvn_pd_controller.launch.py",
    ):
        fpath = launch_dir / fname
        spec = importlib.util.spec_from_file_location(fpath.stem, fpath)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ld = mod.generate_launch_description()
        assert len(ld.entities) > 0
