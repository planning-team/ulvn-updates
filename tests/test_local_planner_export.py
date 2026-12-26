from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from ulvn_core.local_planner_runtime import (
    NumpyDiffusionScheduler,
    OnnxFlowNavRuntime,
    OnnxLoGoNavRuntime,
    OnnxNoMaDRuntime,
    PytorchLocalPlannerRuntime,
    format_logonav_goal_pose,
    load_local_planner_runtime,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_SEQ_DIR = Path(
    "/vol1/personal/timur_akht/sequences/SEBRA_Cohort_2026_12_01/2026_12_01__simplesim-azure__tennis-gate__1"
)


def test_local_planner_runtime_has_no_torch_or_diffusers_import() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import ulvn_core.local_planner_runtime; "
                "assert 'torch' not in sys.modules, 'torch was imported'; "
                "assert 'diffusers' not in sys.modules, 'diffusers was imported'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_numpy_ddpm_and_ddim_scheduler_parity_with_diffusers() -> None:
    import torch
    from diffusers import DDIMScheduler, DDPMScheduler

    num_steps = 10
    rng = np.random.default_rng(7)
    sample_np = rng.standard_normal((4, 8, 2)).astype(np.float32)
    eps_np = rng.standard_normal((4, 8, 2)).astype(np.float32)

    pt_ddpm = DDPMScheduler(
        num_train_timesteps=num_steps,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        prediction_type="epsilon",
    )
    pt_ddpm.set_timesteps(num_steps)
    np_ddpm = NumpyDiffusionScheduler(
        num_train_timesteps=num_steps,
        scheduler_type="ddpm",
        num_inference_steps=num_steps,
        clip_sample=True,
    )
    assert np.allclose(pt_ddpm.betas.numpy(), np_ddpm.betas, atol=1e-6)
    assert np.allclose(pt_ddpm.alphas_cumprod.numpy(), np_ddpm.alphas_cumprod, atol=1e-6)
    assert np.array_equal(pt_ddpm.timesteps.numpy(), np_ddpm.timesteps)

    pt_prev_0 = pt_ddpm.step(torch.from_numpy(eps_np), 0, torch.from_numpy(sample_np)).prev_sample.numpy()
    np_prev_0 = np_ddpm.step(eps_np, 0, sample_np)
    assert np.max(np.abs(pt_prev_0 - np_prev_0)) < 1e-6

    gen = torch.Generator().manual_seed(999)
    z_pt = torch.randn(sample_np.shape, generator=gen, dtype=torch.float32)
    gen_again = torch.Generator().manual_seed(999)
    pt_prev_5 = pt_ddpm.step(
        torch.from_numpy(eps_np), 5, torch.from_numpy(sample_np), generator=gen_again
    ).prev_sample.numpy()
    np_prev_5 = np_ddpm.step(eps_np, 5, sample_np, noise=z_pt.numpy())
    assert np.max(np.abs(pt_prev_5 - np_prev_5)) < 1e-5

    pt_ddim = DDIMScheduler.from_config(pt_ddpm.config, prediction_type="epsilon")
    pt_ddim.set_timesteps(num_steps)
    np_ddim = NumpyDiffusionScheduler(
        num_train_timesteps=num_steps,
        scheduler_type="ddim",
        num_inference_steps=num_steps,
        clip_sample=True,
    )
    x_pt = torch.from_numpy(sample_np.copy())
    x_np = sample_np.copy()
    for t in pt_ddim.timesteps:
        x_pt = pt_ddim.step(torch.from_numpy(eps_np), t, x_pt).prev_sample
        x_np = np_ddim.step(eps_np, int(t), x_np)
    assert np.max(np.abs(x_pt.numpy() - x_np)) < 1e-5


@pytest.mark.parametrize(
    ("model_name", "ckpt_rel", "cfg_rel"),
    [
        ("vint_ulvn", "checkpoints/ulvn/vint_ulvn.pth", "config/model_configs/vint_ulvn.yaml"),
        ("vint_original", "checkpoints/original/vint.pth", "config/model_configs/vint_original.yaml"),
    ],
)
def test_vint_onnx_and_trt_accuracy(model_name: str, ckpt_rel: str, cfg_rel: str) -> None:
    import torch
    from inference_utils.vint_nomad import InferenceViNTTrainer
    from scripts.export_local_planner_onnx import verify_vint_export

    manifest_path = REPO_ROOT / "models" / f"{model_name}.onnx.json"
    ckpt_path = REPO_ROOT / ckpt_rel
    if not manifest_path.is_file() or not ckpt_path.is_file():
        pytest.skip(f"{model_name} manifest or checkpoint not present")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for TensorRT verification")

    cfg = yaml.safe_load((REPO_ROOT / cfg_rel).read_text())
    cfg["device"] = torch.device("cpu")
    trainer = InferenceViNTTrainer(cfg, str(ckpt_path))
    assert not trainer.checkpoint_missing_keys
    assert not trainer.checkpoint_unexpected_keys

    is_ampere_plus = torch.cuda.get_device_capability()[0] >= 8
    imgs = sorted(TEST_SEQ_DIR.glob("*.jpg"))[:12] if TEST_SEQ_DIR.is_dir() else []
    res = verify_vint_export(
        trainer=trainer,
        manifest_path=manifest_path,
        image_paths=imgs,
        verify_trt=True,
        verify_trt_fp16=is_ampere_plus,
        strict_fp16=is_ampere_plus,
        trt_cache_dir=REPO_ROOT / "cache" / "trt",
    )
    assert res["trt_fp32"]["provider"] == "TensorrtExecutionProvider"
    if is_ampere_plus:
        assert res["trt_fp16"]["provider"] == "TensorrtExecutionProvider"


@pytest.mark.parametrize(
    ("model_name", "ckpt_rel", "cfg_rel"),
    [
        ("nomad_ulvn", "checkpoints/ulvn/nomad_ulvn.pth", "config/model_configs/nomad_ulvn.yaml"),
        ("nomad_original", "checkpoints/original/nomad.pth", "config/model_configs/nomad_original.yaml"),
    ],
)
def test_nomad_onnx_and_trt_accuracy_and_dynamic_samples(
    model_name: str, ckpt_rel: str, cfg_rel: str
) -> None:
    import torch
    from inference_utils.vint_nomad import InferenceNoMaDTrainer
    from scripts.export_local_planner_onnx import verify_nomad_export

    manifest_path = REPO_ROOT / "models" / f"{model_name}.onnx.json"
    ckpt_path = REPO_ROOT / ckpt_rel
    if not manifest_path.is_file() or not ckpt_path.is_file():
        pytest.skip(f"{model_name} manifest or checkpoint not present")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for TensorRT verification")

    cfg = yaml.safe_load((REPO_ROOT / cfg_rel).read_text())
    cfg["device"] = torch.device("cpu")
    trainer = InferenceNoMaDTrainer(cfg, str(ckpt_path))
    assert not trainer.checkpoint_missing_keys
    assert not trainer.checkpoint_unexpected_keys

    is_ampere_plus = torch.cuda.get_device_capability()[0] >= 8
    imgs = sorted(TEST_SEQ_DIR.glob("*.jpg"))[:12] if TEST_SEQ_DIR.is_dir() else []
    res = verify_nomad_export(
        trainer=trainer,
        manifest_path=manifest_path,
        image_paths=imgs,
        verify_trt=True,
        verify_trt_fp16=is_ampere_plus,
        strict_fp16=is_ampere_plus,
        trt_cache_dir=REPO_ROOT / "cache" / "trt",
        num_samples=8,
    )
    assert "TensorrtExecutionProvider" in res["trt_fp32"]["provider"]
    if is_ampere_plus:
        assert "TensorrtExecutionProvider" in res["trt_fp16"]["provider"]

    rt = OnnxNoMaDRuntime(
        manifest_path,
        backend="tensorrt",
        fp16=False,
        trt_cache_dir=REPO_ROOT / "cache" / "trt",
        warmup=True,
    )
    obs = np.zeros((1, 3 * (rt.context_size + 1), rt.image_size[1], rt.image_size[0]), dtype=np.float32)
    goal = np.zeros((1, 3, rt.image_size[1], rt.image_size[0]), dtype=np.float32)

    with torch.no_grad():
        pt_cond_masked = trainer.model(
            "vision_encoder",
            obs_img=torch.from_numpy(obs),
            goal_img=torch.from_numpy(goal),
            input_goal_mask=torch.ones((1,), dtype=torch.long),
        ).numpy()
    rt_cond_masked, _ = rt.encode_vision(obs, goal, goal_mask=1)
    cos_masked = float(
        np.dot(rt_cond_masked[0], pt_cond_masked[0])
        / (np.linalg.norm(rt_cond_masked[0]) * np.linalg.norm(pt_cond_masked[0]))
    )
    assert cos_masked >= 0.9999, f"Masked vision cosine similarity too low: {cos_masked}"
    assert np.max(np.abs(rt_cond_masked - pt_cond_masked)) < 0.1

    for n in (1, 4, 8):
        pred = rt.predict_tensors(obs, goal, num_samples=n)
        assert pred.actions.shape == (n, rt.len_traj_pred, 2)
        assert np.all(np.isfinite(pred.actions))


def test_flownav_onnx_and_trt_accuracy_and_dynamic_samples() -> None:
    import torch
    from inference_utils.vint_nomad import InferenceFlowNavTrainer
    from scripts.export_local_planner_onnx import verify_flownav_export

    manifest_path = REPO_ROOT / "models" / "flownav_original.onnx.json"
    ckpt_path = REPO_ROOT / "checkpoints" / "original" / "flownav.pth"
    cfg_path = REPO_ROOT / "config" / "model_configs" / "flownav_original.yaml"
    if not manifest_path.is_file() or not ckpt_path.is_file():
        pytest.skip("flownav_original manifest or checkpoint not present")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for TensorRT verification")

    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["device"] = torch.device("cpu")
    trainer = InferenceFlowNavTrainer(cfg, str(ckpt_path))
    assert not trainer.checkpoint_missing_keys
    assert not trainer.checkpoint_unexpected_keys

    is_ampere_plus = torch.cuda.get_device_capability()[0] >= 8
    imgs = sorted(TEST_SEQ_DIR.glob("*.jpg"))[:12] if TEST_SEQ_DIR.is_dir() else []
    res = verify_flownav_export(
        trainer=trainer,
        manifest_path=manifest_path,
        image_paths=imgs,
        verify_trt=True,
        verify_trt_fp16=is_ampere_plus,
        strict_fp16=is_ampere_plus,
        trt_cache_dir=REPO_ROOT / "cache" / "trt",
        num_samples=8,
        k_steps=10,
    )
    assert "TensorrtExecutionProvider" in res["trt_fp32"]["provider"]
    if is_ampere_plus:
        assert "TensorrtExecutionProvider" in res["trt_fp16"]["provider"]

    rt = OnnxFlowNavRuntime(
        manifest_path,
        backend="tensorrt",
        fp16=False,
        trt_cache_dir=REPO_ROOT / "cache" / "trt",
        warmup=True,
    )
    obs = np.zeros((1, 3 * (rt.context_size + 1), rt.image_size[1], rt.image_size[0]), dtype=np.float32)
    goal = np.zeros((1, 3, rt.image_size[1], rt.image_size[0]), dtype=np.float32)

    with torch.no_grad():
        pt_cond_masked = trainer.model(
            "vision_encoder",
            obs_img=torch.from_numpy(obs),
            goal_img=torch.from_numpy(goal),
            input_goal_mask=torch.ones((1,), dtype=torch.long),
        ).numpy()
    rt_cond_masked, _ = rt.encode_vision(obs, goal, goal_mask=1)
    cos_masked = float(
        np.dot(rt_cond_masked[0], pt_cond_masked[0])
        / (np.linalg.norm(rt_cond_masked[0]) * np.linalg.norm(pt_cond_masked[0]))
    )
    assert cos_masked >= 0.9999, f"FlowNav masked vision cosine similarity too low: {cos_masked}"
    assert np.max(np.abs(rt_cond_masked - pt_cond_masked)) < 0.1

    # Verify dynamic num_samples and k_steps (including 1-step Euler mode)
    for n, k in ((1, 1), (4, 5), (8, 10)):
        pred = rt.predict_tensors(obs, goal, num_samples=n, k_steps=k)
        assert pred.actions.shape == (n, rt.len_traj_pred, 2)
        assert np.all(np.isfinite(pred.actions))


def test_format_logonav_goal_pose_clamping_and_heading_modes() -> None:
    import math

    # 1. Standard bearing mode: (3.0, 4.0) m -> dist = 5.0 m, normalized = (12.0, 16.0), cos=0.6, sin=0.8
    pose_b, dist_b = format_logonav_goal_pose((3.0, 4.0), goal_heading_mode="bearing")
    assert dist_b == pytest.approx(5.0)
    assert pose_b.shape == (1, 4)
    assert np.allclose(pose_b[0], [12.0, 16.0, 0.6, 0.8], atol=1e-6)

    # 2. Zero heading mode: (3.0, 4.0) m -> cos=1.0, sin=0.0
    pose_z, _ = format_logonav_goal_pose((3.0, 4.0), goal_heading_mode="zero")
    assert np.allclose(pose_z[0], [12.0, 16.0, 1.0, 0.0], atol=1e-6)

    # 3. Explicit yaw override (PoseStamped)
    pose_yaw, _ = format_logonav_goal_pose((2.0, 0.0), goal_yaw_rad=math.pi / 2.0)
    assert np.allclose(pose_yaw[0], [8.0, 0.0, 0.0, 1.0], atol=1e-6)

    # 4. Radial clamping at 30.0 m preserves unclipped Euclidean distance & bearing
    pose_far, dist_far = format_logonav_goal_pose((60.0, 80.0), goal_max_dist_m=30.0)
    assert dist_far == pytest.approx(100.0)
    # Clamped to (18.0, 24.0) m -> / 0.25 = (72.0, 96.0)
    assert np.allclose(pose_far[0], [72.0, 96.0, 0.6, 0.8], atol=1e-5)

    # 5. Zero distance point is finite and safe
    pose_zero, dist_zero = format_logonav_goal_pose((0.0, 0.0), goal_heading_mode="bearing")
    assert dist_zero == 0.0
    assert np.allclose(pose_zero[0], [0.0, 0.0, 1.0, 0.0], atol=1e-6)


def test_logonav_onnx_and_trt_accuracy() -> None:
    import torch
    from inference_utils.vint_nomad import InferenceLoGoNavTrainer
    from scripts.export_local_planner_onnx import verify_logonav_export

    manifest_path = REPO_ROOT / "models" / "logonav_original.onnx.json"
    ckpt_path = REPO_ROOT / "checkpoints" / "original" / "logonav.pth"
    cfg_path = REPO_ROOT / "config" / "model_configs" / "logonav_original.yaml"
    if not manifest_path.is_file() or not ckpt_path.is_file():
        pytest.skip("logonav_original manifest or checkpoint not present")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for TensorRT verification")

    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["device"] = torch.device("cpu")
    trainer = InferenceLoGoNavTrainer(cfg, str(ckpt_path))
    assert not trainer.checkpoint_missing_keys
    assert not trainer.checkpoint_unexpected_keys

    is_ampere_plus = torch.cuda.get_device_capability()[0] >= 8
    imgs = sorted(TEST_SEQ_DIR.glob("*.jpg"))[:12] if TEST_SEQ_DIR.is_dir() else []
    res = verify_logonav_export(
        trainer=trainer,
        manifest_path=manifest_path,
        image_paths=imgs,
        verify_trt=True,
        verify_trt_fp16=is_ampere_plus,
        strict_fp16=is_ampere_plus,
        trt_cache_dir=REPO_ROOT / "cache" / "trt",
    )
    assert res["trt_fp32"]["provider"] == "TensorrtExecutionProvider"
    if is_ampere_plus:
        assert res["trt_fp16"]["provider"] == "TensorrtExecutionProvider"


@pytest.mark.parametrize(
    ("alias_or_name", "expected_name", "expected_type", "ckpt_rel"),
    [
        ("vint", "vint_original", "vint", "checkpoints/original/vint.pth"),
        ("nomad", "nomad_original", "nomad", "checkpoints/original/nomad.pth"),
        ("flownav", "flownav_original", "flownav", "checkpoints/original/flownav.pth"),
        ("logonav", "logonav_original", "logonav", "checkpoints/original/logonav.pth"),
    ],
)
def test_pytorch_local_planner_runtime_vint_nomad_flownav(
    alias_or_name: str,
    expected_name: str,
    expected_type: str,
    ckpt_rel: str,
) -> None:
    from PIL import Image

    ckpt_path = REPO_ROOT / ckpt_rel
    if not ckpt_path.is_file():
        pytest.skip(f"Checkpoint not present: {ckpt_path}")

    rt = load_local_planner_runtime(
        alias_or_name,
        backend="pytorch",
        checkpoints_dir=REPO_ROOT / "checkpoints",
        default_num_samples=4,
        warmup=True,
    )
    assert isinstance(rt, PytorchLocalPlannerRuntime)
    assert rt.model_name == expected_name
    assert rt.model_type == expected_type
    assert rt.active_provider.startswith("PyTorch")

    imgs = [Image.new("RGB", (160, 120), (30 * i, 60, 90)) for i in range(rt.context_size + 2)]
    if expected_type == "logonav":
        pred = rt.predict(imgs[: rt.context_size + 1], goal_xy_m=(4.0, 1.5))
        assert pred.raw_actions.shape == (1, rt.len_traj_pred, 4)
    else:
        pred = rt.predict(imgs[: rt.context_size + 1], imgs[-1], num_samples=4)
    expected_batch = 1 if expected_type in ("vint", "logonav") else 4
    assert pred.actions.shape == (expected_batch, rt.len_traj_pred, 2)
    assert np.all(np.isfinite(pred.actions))
    assert np.isfinite(pred.distance)


def test_short_aliases_resolve_to_original_models() -> None:
    models_dir = REPO_ROOT / "models"
    if not (models_dir / "vint_original.onnx.json").is_file() or not (models_dir / "nomad_original.onnx.json").is_file():
        pytest.skip("Original exported ONNX manifests not present")
    rt_v = load_local_planner_runtime("vint", models_dir=models_dir, backend="cpu", warmup=False)
    rt_n = load_local_planner_runtime("nomad", models_dir=models_dir, backend="cpu", warmup=False)
    assert rt_v.model_name == "vint_original"
    assert rt_n.model_name == "nomad_original"
    if (models_dir / "flownav_original.onnx.json").is_file():
        rt_f = load_local_planner_runtime("flownav", models_dir=models_dir, backend="cpu", warmup=False)
        assert rt_f.model_name == "flownav_original"
        assert rt_f.model_type == "flownav"
    if (models_dir / "logonav_original.onnx.json").is_file():
        rt_l = load_local_planner_runtime("logonav", models_dir=models_dir, backend="cpu", warmup=False)
        assert isinstance(rt_l, OnnxLoGoNavRuntime)
        assert rt_l.model_name == "logonav_original"
        assert rt_l.model_type == "logonav"
