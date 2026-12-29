"""Local planner runtime for ViNT, NoMaD, FlowNav, and LoGoNav (ONNX Runtime / TensorRT & lazy vanilla PyTorch).

Intentionally free of top-level PyTorch, diffusers, and ROS imports so ONNX/TensorRT
inference runs inside lightweight environments without importing torch or diffusers.
When ``backend='pytorch'`` is explicitly requested, PyTorch trainers are imported lazily.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from .vpr_runtime import prepare_ort_cuda_trt_env

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

DEFAULT_ACTION_STATS: Dict[str, List[float]] = {
    "min": [-2.5, -4.0],
    "max": [5.0, 4.0],
}


@dataclass
class LocalPlannerPrediction:
    """Output of a ViNT or NoMaD local planner inference step."""

    actions: np.ndarray  # [num_samples, len_traj_pred, 2] float32
    distance: float  # Predicted temporal distance to subgoal
    raw_actions: np.ndarray  # Full raw action tensor ([B, T, 2 or 4])


def _betas_for_alpha_bar_cosine(num_train_timesteps: int, max_beta: float = 0.999) -> np.ndarray:
    """Exact NumPy equivalent of diffusers squaredcos_cap_v2 beta schedule."""

    def alpha_bar_fn(t: float) -> float:
        return math.cos((t + 0.008) / 1.008 * math.pi / 2.0) ** 2

    betas = []
    for i in range(num_train_timesteps):
        t1 = i / num_train_timesteps
        t2 = (i + 1) / num_train_timesteps
        betas.append(min(1.0 - alpha_bar_fn(t2) / alpha_bar_fn(t1), max_beta))
    return np.asarray(betas, dtype=np.float32)


class NumpyDiffusionScheduler:
    """Pure-NumPy DDPM/DDIM scheduler matching diffusers squaredcos_cap_v2 epsilon mode."""

    def __init__(
        self,
        num_train_timesteps: int = 10,
        scheduler_type: str = "ddpm",
        num_inference_steps: Optional[int] = None,
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
    ) -> None:
        self.num_train_timesteps = int(num_train_timesteps)
        self.scheduler_type = str(scheduler_type).lower()
        if self.scheduler_type not in ("ddpm", "ddim"):
            raise ValueError(f"Unsupported scheduler_type: {scheduler_type!r}")
        self.clip_sample = bool(clip_sample)
        self.clip_sample_range = float(clip_sample_range)

        self.betas = _betas_for_alpha_bar_cosine(self.num_train_timesteps)
        self.alphas = (1.0 - self.betas).astype(np.float32)
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0).astype(np.float32)
        self.final_alpha_cumprod = np.float32(1.0)

        steps = int(num_inference_steps) if num_inference_steps else self.num_train_timesteps
        self.set_timesteps(steps)

    def set_timesteps(self, num_inference_steps: int) -> None:
        self.num_inference_steps = max(1, min(int(num_inference_steps), self.num_train_timesteps))
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        timesteps = (np.arange(0, self.num_inference_steps) * step_ratio).round()[::-1].copy()
        self.timesteps = timesteps.astype(np.int64)

    def _previous_timestep(self, timestep: int) -> int:
        if self.scheduler_type == "ddim":
            return int(timestep) - (self.num_train_timesteps // self.num_inference_steps)
        return int(timestep) - (self.num_train_timesteps // self.num_inference_steps)

    def step(
        self,
        model_output: np.ndarray,
        timestep: int,
        sample: np.ndarray,
        *,
        noise: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        t = int(timestep)
        prev_t = self._previous_timestep(t)

        alpha_prod_t = float(self.alphas_cumprod[t])
        alpha_prod_t_prev = float(self.alphas_cumprod[prev_t]) if prev_t >= 0 else float(self.final_alpha_cumprod)
        beta_prod_t = 1.0 - alpha_prod_t
        beta_prod_t_prev = 1.0 - alpha_prod_t_prev

        pred_original_sample = (sample - math.sqrt(beta_prod_t) * model_output) / math.sqrt(alpha_prod_t)
        if self.clip_sample:
            pred_original_sample = np.clip(
                pred_original_sample,
                -self.clip_sample_range,
                self.clip_sample_range,
            )

        if self.scheduler_type == "ddim":
            pred_sample_direction = math.sqrt(1.0 - alpha_prod_t_prev) * model_output
            prev_sample = math.sqrt(alpha_prod_t_prev) * pred_original_sample + pred_sample_direction
            return prev_sample.astype(np.float32, copy=False)

        # DDPM fixed_small variance
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1.0 - current_alpha_t
        pred_original_coeff = (math.sqrt(alpha_prod_t_prev) * current_beta_t) / beta_prod_t
        current_sample_coeff = (math.sqrt(current_alpha_t) * beta_prod_t_prev) / beta_prod_t

        pred_prev_sample = pred_original_coeff * pred_original_sample + current_sample_coeff * sample

        if t > 0:
            if noise is None:
                if rng is None:
                    noise = np.random.randn(*model_output.shape).astype(np.float32)
                else:
                    noise = rng.standard_normal(size=model_output.shape).astype(np.float32)
            variance = (beta_prod_t_prev / beta_prod_t) * current_beta_t
            variance = max(variance, 1e-20)
            pred_prev_sample = pred_prev_sample + math.sqrt(variance) * noise

        return pred_prev_sample.astype(np.float32, copy=False)


def _create_ort_session(
    onnx_path: Path,
    *,
    backend: str,
    device_id: int,
    fp16: bool,
    trt_cache_dir: Path,
    trt_extra_options: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, str]:
    prepare_ort_cuda_trt_env()
    import onnxruntime as ort

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    trt_options: Dict[str, Any] = {
        "device_id": int(device_id),
        "trt_fp16_enable": bool(fp16),
        "trt_builder_optimization_level": 2,
        "trt_max_workspace_size": 2 * 1024 * 1024 * 1024,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(trt_cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(trt_cache_dir),
    }
    if trt_extra_options:
        trt_options.update(trt_extra_options)
    cuda_options = {"device_id": int(device_id)}

    req = backend.lower()
    if req == "tensorrt":
        providers: List[Any] = [("TensorrtExecutionProvider", trt_options)]
    elif req == "cuda":
        providers = [("CUDAExecutionProvider", cuda_options)]
    elif req == "cpu":
        providers = ["CPUExecutionProvider"]
    elif req == "auto":
        providers = [
            ("TensorrtExecutionProvider", trt_options),
            ("CUDAExecutionProvider", cuda_options),
            "CPUExecutionProvider",
        ]
    else:
        raise ValueError(f"Unsupported inference backend: {backend!r}")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=providers,
    )
    active_providers = session.get_providers()
    active = active_providers[0] if active_providers else "unknown"

    if req == "tensorrt" and "TensorrtExecutionProvider" not in active_providers:
        raise RuntimeError(
            "TensorrtExecutionProvider was explicitly requested, but is unavailable. "
            f"Active providers: {active_providers}; available: {ort.get_available_providers()}"
        )
    if req == "cuda" and "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(
            "CUDAExecutionProvider was explicitly requested, but is unavailable. "
            f"Active providers: {active_providers}"
        )

    logger.info("Initialized ORT session (%s) with providers=%s", onnx_path.name, active_providers)
    return session, active


_PIL_RESAMPLE_MODES: Dict[str, Any] = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
    "nearest": Image.Resampling.NEAREST,
}


def _crop_pil_to_aspect(pil_img: Image.Image, aspect_ratio: float = 4.0 / 3.0) -> Image.Image:
    w, h = pil_img.size
    if w <= 0 or h <= 0:
        return pil_img
    cur_ratio = float(w) / float(h)
    if abs(cur_ratio - aspect_ratio) <= 1e-3:
        return pil_img
    if cur_ratio > aspect_ratio:
        new_w = max(1, int(round(h * aspect_ratio)))
        left = (w - new_w) // 2
        return pil_img.crop((left, 0, left + new_w, h))
    new_h = max(1, int(round(w / aspect_ratio)))
    top = (h - new_h) // 2
    return pil_img.crop((0, top, w, top + new_h))


def _preprocess_pil_stack(
    pil_images: Sequence[Image.Image],
    image_size: Tuple[int, int],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    center_crop_4_3: bool = False,
    resize_interpolation: str = "bilinear",
) -> np.ndarray:
    """Convert PIL image list to channel-concatenated NCHW float32 [1, 3*K, H, W]."""

    interp_key = str(resize_interpolation or "bilinear").strip().lower()
    if interp_key not in _PIL_RESAMPLE_MODES:
        raise ValueError(
            f"Unsupported resize_interpolation={resize_interpolation!r}; "
            f"expected one of {sorted(_PIL_RESAMPLE_MODES)}"
        )
    resample = _PIL_RESAMPLE_MODES[interp_key]

    chw_list = []
    for pil_img in pil_images:
        img = pil_img.convert("RGB")
        if center_crop_4_3:
            img = _crop_pil_to_aspect(img, 4.0 / 3.0)
        if img.size != image_size:
            if interp_key == "bilinear":
                # Matches PIL default resize behavior in inference_utils.vint_nomad.transform_images
                img = img.resize(image_size)
            else:
                img = img.resize(image_size, resample)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        chw_list.append(np.transpose(arr, (2, 0, 1)))
    stacked = np.concatenate(chw_list, axis=0)[np.newaxis, ...]
    return np.ascontiguousarray(stacked, dtype=np.float32)


MODEL_NAME_ALIASES: Dict[str, str] = {
    "nomad": "nomad_original",
    "vint": "vint_original",
    "flownav": "flownav_original",
    "logonav": "logonav_original",
}

PYTORCH_MODEL_SPECS: Dict[str, Tuple[str, Tuple[str, ...], str]] = {
    "vint_ulvn": ("vint", ("ulvn/vint_ulvn.pth",), "model_configs/vint_ulvn.yaml"),
    "nomad_ulvn": ("nomad", ("ulvn/nomad_ulvn.pth",), "model_configs/nomad_ulvn.yaml"),
    "vint_original": ("vint", ("original/vint.pth", "vint.pth"), "model_configs/vint_original.yaml"),
    "nomad_original": ("nomad", ("original/nomad.pth", "nomad.pth"), "model_configs/nomad_original.yaml"),
    "flownav_original": (
        "flownav",
        ("original/flownav.pth", "original/flownav_weights.pth", "flownav.pth", "flownav_weights.pth"),
        "model_configs/flownav_original.yaml",
    ),
    "logonav_original": (
        "logonav",
        ("original/logonav.pth", "logonav.pth"),
        "model_configs/logonav_original.yaml",
    ),
}


def format_logonav_goal_pose(
    goal_xy_m: Sequence[float],
    *,
    goal_yaw_rad: Optional[float] = None,
    goal_heading_mode: str = "bearing",
    metric_waypoint_spacing: float = 0.25,
    goal_max_dist_m: float = 30.0,
) -> Tuple[np.ndarray, float]:
    """Convert a metric goal in ``base_link`` meters (``+X`` forward, ``+Y`` left) into LoGoNav's 4D pose input.

    Follows ``Learning-to-Drive-Anywhere-with-MBRA`` (``train_LogoNav`` & ``LogoNav_ros.py``):
      1. Clamps ``(x, y)`` radially to ``goal_max_dist_m`` (``30.0 m`` default).
      2. Divides ``(x, y)`` by ``metric_waypoint_spacing`` (``0.25 m`` default).
      3. Appends ``(cos(psi), sin(psi))`` where ``psi`` is explicit ``goal_yaw_rad`` if provided,
         ``atan2(y, x)`` when ``goal_heading_mode == 'bearing'`` (default for ``PointStamped``),
         or ``0.0`` when ``goal_heading_mode == 'zero'``.

    Returns:
        ``(goal_pose_1x4_float32, unclipped_euclidean_distance_m)``
    """

    arr = np.asarray(goal_xy_m, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected at least 2 goal coordinates [x_m, y_m], got {arr.size}")
    if not np.all(np.isfinite(arr[:2])):
        raise ValueError(f"Goal coordinates contain non-finite values: {arr[:2].tolist()}")
    if metric_waypoint_spacing <= 0.0:
        raise ValueError(f"metric_waypoint_spacing must be > 0, got {metric_waypoint_spacing}")

    gx = float(arr[0])
    gy = float(arr[1])
    dist_m = math.hypot(gx, gy)

    if goal_max_dist_m > 0.0 and dist_m > goal_max_dist_m:
        scale = float(goal_max_dist_m) / dist_m
        gx_clamped = gx * scale
        gy_clamped = gy * scale
    else:
        gx_clamped = gx
        gy_clamped = gy

    if goal_yaw_rad is not None:
        if not math.isfinite(float(goal_yaw_rad)):
            raise ValueError(f"goal_yaw_rad must be finite, got {goal_yaw_rad}")
        psi = float(goal_yaw_rad)
    else:
        mode = str(goal_heading_mode).strip().lower()
        if mode == "bearing":
            psi = math.atan2(gy, gx) if dist_m > 1e-6 else 0.0
        elif mode == "zero":
            psi = 0.0
        else:
            raise ValueError(
                f"Unsupported goal_heading_mode={goal_heading_mode!r}; expected 'bearing' or 'zero'."
            )

    pose = np.asarray(
        [
            [
                gx_clamped / float(metric_waypoint_spacing),
                gy_clamped / float(metric_waypoint_spacing),
                math.cos(psi),
                math.sin(psi),
            ]
        ],
        dtype=np.float32,
    )
    return pose, float(dist_m)


def _resolve_manifest(path_or_name: Union[str, Path], models_dir: Optional[Union[str, Path]] = None) -> Tuple[Path, Dict[str, Any]]:
    raw_str = str(path_or_name).strip()
    aliased = MODEL_NAME_ALIASES.get(raw_str.lower(), raw_str)
    raw = Path(aliased)
    candidates: List[Path] = []
    if str(raw).endswith(".onnx.json"):
        candidates.append(raw)
    elif str(raw).endswith(".onnx"):
        candidates.append(Path(f"{raw}.json"))
        raw_s = str(raw)
        for suffix in ("_vision.onnx", "_noise_pred.onnx"):
            if raw_s.endswith(suffix):
                candidates.append(Path(f"{raw_s[:-len(suffix)]}.onnx.json"))
    else:
        candidates.append(Path(f"{raw}.onnx.json"))
        if models_dir is not None:
            mdir = Path(models_dir)
            candidates.append(mdir / f"{raw}.onnx.json")
            candidates.append(mdir / f"{raw}.onnx")

    for cand in candidates:
        if cand.is_file():
            if str(cand).endswith(".json"):
                return cand.resolve(), json.loads(cand.read_text(encoding="utf-8"))
            sidecar = Path(f"{cand}.json")
            if sidecar.is_file():
                return sidecar.resolve(), json.loads(sidecar.read_text(encoding="utf-8"))

    raise FileNotFoundError(
        f"Local planner ONNX manifest (.onnx.json) not found for {path_or_name!r} "
        f"(searched: {[str(c) for c in candidates]})"
    )


class OnnxViNTRuntime:
    """Pure NumPy + ONNX Runtime inference wrapper for ViNT."""

    model_type: str = "vint"

    def __init__(
        self,
        manifest_or_onnx_path: Union[str, Path],
        *,
        backend: str = "auto",
        device_id: int = 0,
        fp16: bool = False,
        trt_cache_dir: Optional[Union[str, Path]] = None,
        warmup: bool = True,
    ) -> None:
        manifest_path, sidecar = _resolve_manifest(manifest_or_onnx_path)
        if sidecar.get("model_type") != "vint":
            raise ValueError(f"Expected model_type='vint' in {manifest_path}, got {sidecar.get('model_type')!r}")

        self.manifest_path = manifest_path
        self.sidecar = sidecar
        self.model_name = str(sidecar.get("model_name", "vint_ulvn"))
        img_sz = sidecar.get("image_size", [85, 64])
        self.image_size: Tuple[int, int] = (int(img_sz[0]), int(img_sz[1]))  # (W, H)
        self.context_size: int = int(sidecar.get("context_size", 5))
        self.len_traj_pred: int = int(sidecar.get("len_traj_pred", 5))
        self.learn_angle: bool = bool(sidecar.get("learn_angle", True))
        self.normalize: bool = bool(sidecar.get("normalize", True))
        self.frame_rate: float = float(sidecar.get("frame_rate", 4.0))
        self.mean = np.asarray(sidecar.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(sidecar.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)

        onnx_rel = sidecar.get("onnx_files", {}).get("model")
        if onnx_rel:
            self.onnx_path = (manifest_path.parent / onnx_rel).resolve()
        else:
            self.onnx_path = Path(str(manifest_path).removesuffix(".json")).resolve()

        cache_dir = Path(
            trt_cache_dir or os.environ.get("ULVN_TRT_CACHE_DIR", "") or (Path.cwd() / "cache" / "trt")
        ).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.trt_cache_dir = cache_dir

        self.session, self.active_provider = _create_ort_session(
            self.onnx_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=cache_dir,
        )

        if warmup:
            w, h = self.image_size
            obs_dummy = np.zeros((1, 3 * (self.context_size + 1), h, w), dtype=np.float32)
            goal_dummy = np.zeros((1, 3, h, w), dtype=np.float32)
            self.session.run(
                ["dist_pred", "action_pred"],
                {"obs_img": obs_dummy, "goal_img": goal_dummy},
            )

    def predict_tensors(
        self,
        obs_tensor: np.ndarray,
        goal_tensor: np.ndarray,
    ) -> LocalPlannerPrediction:
        dist_pred, action_pred = self.session.run(
            ["dist_pred", "action_pred"],
            {
                "obs_img": np.ascontiguousarray(obs_tensor, dtype=np.float32),
                "goal_img": np.ascontiguousarray(goal_tensor, dtype=np.float32),
            },
        )
        raw_actions = np.asarray(action_pred, dtype=np.float32)
        actions = raw_actions[:, :, :2].copy() if self.learn_angle else raw_actions.copy()
        dist = float(np.asarray(dist_pred, dtype=np.float32).reshape(-1)[0])
        return LocalPlannerPrediction(actions=actions, distance=dist, raw_actions=raw_actions)

    def predict(
        self,
        obs_images: Sequence[Image.Image],
        goal_image: Optional[Image.Image] = None,
        *,
        num_samples: int = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> LocalPlannerPrediction:
        del num_samples, rng
        expected = self.context_size + 1
        if len(obs_images) != expected:
            raise ValueError(f"ViNT expects {expected} context images, got {len(obs_images)}")
        obs_tensor = _preprocess_pil_stack(obs_images, self.image_size, self.mean, self.std)
        if goal_image is None:
            goal_tensor = obs_tensor[:, -3:, :, :]
        else:
            goal_tensor = _preprocess_pil_stack([goal_image], self.image_size, self.mean, self.std)
        return self.predict_tensors(obs_tensor, goal_tensor)


class OnnxNoMaDRuntime:
    """Pure NumPy + ONNX Runtime inference wrapper for NoMaD (vision + diffusion UNet)."""

    model_type: str = "nomad"

    def __init__(
        self,
        manifest_or_onnx_path: Union[str, Path],
        *,
        backend: str = "auto",
        device_id: int = 0,
        fp16: bool = False,
        trt_cache_dir: Optional[Union[str, Path]] = None,
        scheduler_type: Optional[str] = None,
        num_inference_steps: Optional[int] = None,
        default_num_samples: int = 8,
        max_num_samples: int = 16,
        warmup: bool = True,
    ) -> None:
        manifest_path, sidecar = _resolve_manifest(manifest_or_onnx_path)
        if sidecar.get("model_type") != "nomad":
            raise ValueError(f"Expected model_type='nomad' in {manifest_path}, got {sidecar.get('model_type')!r}")

        self.manifest_path = manifest_path
        self.sidecar = sidecar
        self.model_name = str(sidecar.get("model_name", "nomad_ulvn"))
        img_sz = sidecar.get("image_size", [96, 96])
        self.image_size: Tuple[int, int] = (int(img_sz[0]), int(img_sz[1]))  # (W, H)
        self.context_size: int = int(sidecar.get("context_size", 3))
        self.len_traj_pred: int = int(sidecar.get("len_traj_pred", 8))
        self.encoding_size: int = int(sidecar.get("encoding_size", 256))
        self.learn_angle: bool = bool(sidecar.get("learn_angle", False))
        self.normalize: bool = bool(sidecar.get("normalize", True))
        self.frame_rate: float = float(sidecar.get("frame_rate", 4.0))
        self.mean = np.asarray(sidecar.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(sidecar.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)

        stats_raw = sidecar.get("action_stats", DEFAULT_ACTION_STATS)
        self.action_min = np.asarray(stats_raw["min"], dtype=np.float32)
        self.action_max = np.asarray(stats_raw["max"], dtype=np.float32)

        num_train_steps = int(sidecar.get("num_diffusion_iters", 10))
        sched_type = scheduler_type or str(sidecar.get("scheduler_type", "ddpm"))
        inf_steps = num_inference_steps or int(sidecar.get("num_inference_steps", num_train_steps))
        self.scheduler = NumpyDiffusionScheduler(
            num_train_timesteps=num_train_steps,
            scheduler_type=sched_type,
            num_inference_steps=inf_steps,
            clip_sample=True,
        )

        onnx_files = sidecar.get("onnx_files", {})
        self.vision_onnx_path = (manifest_path.parent / onnx_files["vision_encoder"]).resolve()
        self.noise_onnx_path = (manifest_path.parent / onnx_files["noise_pred_net"]).resolve()

        cache_dir = Path(
            trt_cache_dir or os.environ.get("ULVN_TRT_CACHE_DIR", "") or (Path.cwd() / "cache" / "trt")
        ).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.trt_cache_dir = cache_dir

        self.vision_session, vision_provider = _create_ort_session(
            self.vision_onnx_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=cache_dir,
        )

        # Configure explicit dynamic shape profile for noise_pred_net batch (num_samples)
        opt_n = max(1, int(default_num_samples))
        max_n = max(opt_n, int(max_num_samples))
        t_len = self.len_traj_pred
        c_dim = self.encoding_size
        noise_trt_extra = {
            "trt_profile_min_shapes": f"sample:1x{t_len}x2,timestep:1,global_cond:1x{c_dim}",
            "trt_profile_opt_shapes": f"sample:{opt_n}x{t_len}x2,timestep:{opt_n},global_cond:{opt_n}x{c_dim}",
            "trt_profile_max_shapes": f"sample:{max_n}x{t_len}x2,timestep:{max_n},global_cond:{max_n}x{c_dim}",
        }
        self.noise_session, noise_provider = _create_ort_session(
            self.noise_onnx_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=cache_dir,
            trt_extra_options=noise_trt_extra,
        )
        self.active_provider = vision_provider if vision_provider == noise_provider else f"{vision_provider}/{noise_provider}"
        self.vision_provider = vision_provider
        self.noise_provider = noise_provider

        if warmup:
            w, h = self.image_size
            obs_dummy = np.zeros((1, 3 * (self.context_size + 1), h, w), dtype=np.float32)
            goal_dummy = np.zeros((1, 3, h, w), dtype=np.float32)
            mask_dummy = np.zeros((1,), dtype=np.int64)
            cond, _ = self.vision_session.run(
                ["obs_cond", "dist_pred"],
                {"obs_img": obs_dummy, "goal_img": goal_dummy, "input_goal_mask": mask_dummy},
            )
            cond_rep = np.repeat(cond, opt_n, axis=0)
            sample_dummy = np.zeros((opt_n, t_len, 2), dtype=np.float32)
            t_dummy = np.zeros((opt_n,), dtype=np.float32)
            self.noise_session.run(
                ["noise_pred"],
                {"sample": sample_dummy, "timestep": t_dummy, "global_cond": cond_rep},
            )

    def encode_vision(
        self,
        obs_tensor: np.ndarray,
        goal_tensor: np.ndarray,
        goal_mask: int = 0,
    ) -> Tuple[np.ndarray, float]:
        mask_arr = np.asarray([int(goal_mask)], dtype=np.int64)
        obs_cond, dist_pred = self.vision_session.run(
            ["obs_cond", "dist_pred"],
            {
                "obs_img": np.ascontiguousarray(obs_tensor, dtype=np.float32),
                "goal_img": np.ascontiguousarray(goal_tensor, dtype=np.float32),
                "input_goal_mask": mask_arr,
            },
        )
        return np.asarray(obs_cond, dtype=np.float32), float(np.asarray(dist_pred, dtype=np.float32).reshape(-1)[0])

    def predict_noise(
        self,
        sample: np.ndarray,
        timestep: Union[int, float, np.ndarray],
        global_cond: np.ndarray,
    ) -> np.ndarray:
        n = sample.shape[0]
        if np.ndim(timestep) == 0:
            t_arr = np.full((n,), float(timestep), dtype=np.float32)
        else:
            t_arr = np.asarray(timestep, dtype=np.float32).reshape(n)
        out = self.noise_session.run(
            ["noise_pred"],
            {
                "sample": np.ascontiguousarray(sample, dtype=np.float32),
                "timestep": t_arr,
                "global_cond": np.ascontiguousarray(global_cond, dtype=np.float32),
            },
        )[0]
        return np.asarray(out, dtype=np.float32)

    def _diffusion_to_actions(self, diffusion_output: np.ndarray) -> np.ndarray:
        ndeltas = diffusion_output.reshape(diffusion_output.shape[0], -1, 2)
        deltas = ((ndeltas + 1.0) / 2.0) * (self.action_max - self.action_min) + self.action_min
        return np.cumsum(deltas, axis=1).astype(np.float32, copy=False)

    def sample_actions(
        self,
        obs_cond: np.ndarray,
        *,
        num_samples: int = 8,
        initial_noise: Optional[np.ndarray] = None,
        step_noises: Optional[Dict[int, np.ndarray]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        n = max(1, int(num_samples))
        cond = np.repeat(obs_cond, n, axis=0).astype(np.float32, copy=False)
        if initial_noise is not None:
            noisy = np.asarray(initial_noise, dtype=np.float32).copy()
        elif rng is not None:
            noisy = rng.standard_normal(size=(n, self.len_traj_pred, 2)).astype(np.float32)
        else:
            noisy = np.random.randn(n, self.len_traj_pred, 2).astype(np.float32)

        for t in self.scheduler.timesteps:
            t_int = int(t)
            noise_pred = self.predict_noise(noisy, t_int, cond)
            step_noise = step_noises.get(t_int) if step_noises is not None else None
            noisy = self.scheduler.step(noise_pred, t_int, noisy, noise=step_noise, rng=rng)

        return self._diffusion_to_actions(noisy)

    def predict_tensors(
        self,
        obs_tensor: np.ndarray,
        goal_tensor: np.ndarray,
        *,
        num_samples: int = 8,
        goal_mask: int = 0,
        initial_noise: Optional[np.ndarray] = None,
        step_noises: Optional[Dict[int, np.ndarray]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> LocalPlannerPrediction:
        obs_cond, dist = self.encode_vision(obs_tensor, goal_tensor, goal_mask=goal_mask)
        actions = self.sample_actions(
            obs_cond,
            num_samples=num_samples,
            initial_noise=initial_noise,
            step_noises=step_noises,
            rng=rng,
        )
        return LocalPlannerPrediction(actions=actions, distance=dist, raw_actions=actions)

    def predict(
        self,
        obs_images: Sequence[Image.Image],
        goal_image: Optional[Image.Image] = None,
        *,
        num_samples: int = 8,
        goal_mask: int = 0,
        rng: Optional[np.random.Generator] = None,
    ) -> LocalPlannerPrediction:
        expected = self.context_size + 1
        if len(obs_images) != expected:
            raise ValueError(f"NoMaD expects {expected} context images, got {len(obs_images)}")
        obs_tensor = _preprocess_pil_stack(obs_images, self.image_size, self.mean, self.std)
        if goal_image is None:
            goal_tensor = obs_tensor[:, -3:, :, :]
        else:
            goal_tensor = _preprocess_pil_stack([goal_image], self.image_size, self.mean, self.std)
        return self.predict_tensors(
            obs_tensor,
            goal_tensor,
            num_samples=num_samples,
            goal_mask=goal_mask,
            rng=rng,
        )


class OnnxFlowNavRuntime:
    """Pure NumPy + ONNX Runtime inference wrapper for FlowNav (DINOv2+ViNT vision + Flow Matching Euler UNet)."""

    model_type: str = "flownav"

    def __init__(
        self,
        manifest_or_onnx_path: Union[str, Path],
        *,
        backend: str = "auto",
        device_id: int = 0,
        fp16: bool = False,
        trt_cache_dir: Optional[Union[str, Path]] = None,
        k_steps: Optional[int] = None,
        default_num_samples: int = 8,
        max_num_samples: int = 16,
        warmup: bool = True,
    ) -> None:
        manifest_path, sidecar = _resolve_manifest(manifest_or_onnx_path)
        if sidecar.get("model_type") != "flownav":
            raise ValueError(f"Expected model_type='flownav' in {manifest_path}, got {sidecar.get('model_type')!r}")

        self.manifest_path = manifest_path
        self.sidecar = sidecar
        self.model_name = str(sidecar.get("model_name", "flownav_original"))
        img_sz = sidecar.get("image_size", [96, 96])
        self.image_size: Tuple[int, int] = (int(img_sz[0]), int(img_sz[1]))  # (W, H)
        self.context_size: int = int(sidecar.get("context_size", 3))
        self.len_traj_pred: int = int(sidecar.get("len_traj_pred", 8))
        self.encoding_size: int = int(sidecar.get("encoding_size", 256))
        self.learn_angle: bool = bool(sidecar.get("learn_angle", False))
        self.normalize: bool = bool(sidecar.get("normalize", True))
        self.frame_rate: float = float(sidecar.get("frame_rate", 4.0))
        self.k_steps: int = max(1, int(k_steps if k_steps is not None else sidecar.get("k_steps", 10)))
        self.mean = np.asarray(sidecar.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(sidecar.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)

        stats_raw = sidecar.get("action_stats", DEFAULT_ACTION_STATS)
        self.action_min = np.asarray(stats_raw["min"], dtype=np.float32)
        self.action_max = np.asarray(stats_raw["max"], dtype=np.float32)

        onnx_files = sidecar.get("onnx_files", {})
        self.vision_onnx_path = (manifest_path.parent / onnx_files["vision_encoder"]).resolve()
        self.noise_onnx_path = (manifest_path.parent / onnx_files["noise_pred_net"]).resolve()

        cache_dir = Path(
            trt_cache_dir or os.environ.get("ULVN_TRT_CACHE_DIR", "") or (Path.cwd() / "cache" / "trt")
        ).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.trt_cache_dir = cache_dir

        self.vision_session, vision_provider = _create_ort_session(
            self.vision_onnx_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=cache_dir,
        )

        opt_n = max(1, int(default_num_samples))
        max_n = max(opt_n, int(max_num_samples))
        t_len = self.len_traj_pred
        c_dim = self.encoding_size
        noise_trt_extra = {
            "trt_profile_min_shapes": f"sample:1x{t_len}x2,timestep:1,global_cond:1x{c_dim}",
            "trt_profile_opt_shapes": f"sample:{opt_n}x{t_len}x2,timestep:{opt_n},global_cond:{opt_n}x{c_dim}",
            "trt_profile_max_shapes": f"sample:{max_n}x{t_len}x2,timestep:{max_n},global_cond:{max_n}x{c_dim}",
        }
        self.noise_session, noise_provider = _create_ort_session(
            self.noise_onnx_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=cache_dir,
            trt_extra_options=noise_trt_extra,
        )
        self.active_provider = vision_provider if vision_provider == noise_provider else f"{vision_provider}/{noise_provider}"
        self.vision_provider = vision_provider
        self.noise_provider = noise_provider

        if warmup:
            w, h = self.image_size
            obs_dummy = np.zeros((1, 3 * (self.context_size + 1), h, w), dtype=np.float32)
            goal_dummy = np.zeros((1, 3, h, w), dtype=np.float32)
            mask_dummy = np.zeros((1,), dtype=np.int64)
            cond, _ = self.vision_session.run(
                ["obs_cond", "dist_pred"],
                {"obs_img": obs_dummy, "goal_img": goal_dummy, "input_goal_mask": mask_dummy},
            )
            cond_rep = np.repeat(cond, opt_n, axis=0)
            sample_dummy = np.zeros((opt_n, t_len, 2), dtype=np.float32)
            t_dummy = np.zeros((opt_n,), dtype=np.float32)
            self.noise_session.run(
                ["noise_pred"],
                {"sample": sample_dummy, "timestep": t_dummy, "global_cond": cond_rep},
            )

    def encode_vision(
        self,
        obs_tensor: np.ndarray,
        goal_tensor: np.ndarray,
        goal_mask: int = 0,
    ) -> Tuple[np.ndarray, float]:
        mask_arr = np.asarray([int(goal_mask)], dtype=np.int64)
        obs_cond, dist_pred = self.vision_session.run(
            ["obs_cond", "dist_pred"],
            {
                "obs_img": np.ascontiguousarray(obs_tensor, dtype=np.float32),
                "goal_img": np.ascontiguousarray(goal_tensor, dtype=np.float32),
                "input_goal_mask": mask_arr,
            },
        )
        return np.asarray(obs_cond, dtype=np.float32), float(np.asarray(dist_pred, dtype=np.float32).reshape(-1)[0])

    def predict_velocity(
        self,
        sample: np.ndarray,
        timestep: Union[int, float, np.ndarray],
        global_cond: np.ndarray,
    ) -> np.ndarray:
        n = sample.shape[0]
        if np.ndim(timestep) == 0:
            t_arr = np.full((n,), float(timestep), dtype=np.float32)
        else:
            t_arr = np.asarray(timestep, dtype=np.float32).reshape(n)
        out = self.noise_session.run(
            ["noise_pred"],
            {
                "sample": np.ascontiguousarray(sample, dtype=np.float32),
                "timestep": t_arr,
                "global_cond": np.ascontiguousarray(global_cond, dtype=np.float32),
            },
        )[0]
        return np.asarray(out, dtype=np.float32)

    def _flow_to_actions(self, flow_output: np.ndarray) -> np.ndarray:
        ndeltas = flow_output.reshape(flow_output.shape[0], -1, 2)
        deltas = ((ndeltas + 1.0) / 2.0) * (self.action_max - self.action_min) + self.action_min
        return np.cumsum(deltas, axis=1).astype(np.float32, copy=False)

    def sample_actions(
        self,
        obs_cond: np.ndarray,
        *,
        num_samples: int = 8,
        k_steps: Optional[int] = None,
        initial_noise: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        n = max(1, int(num_samples))
        cond = np.repeat(obs_cond, n, axis=0).astype(np.float32, copy=False)
        if initial_noise is not None:
            x = np.asarray(initial_noise, dtype=np.float32).copy()
        elif rng is not None:
            x = rng.standard_normal(size=(n, self.len_traj_pred, 2)).astype(np.float32)
        else:
            x = np.random.randn(n, self.len_traj_pred, 2).astype(np.float32)

        steps = max(1, int(k_steps if k_steps is not None else self.k_steps))
        grid_points = 2 if steps == 1 else steps
        ts = np.linspace(0.0, 1.0, grid_points, dtype=np.float32)

        for i in range(grid_points - 1):
            t_curr = float(ts[i])
            dt = np.float32(ts[i + 1] - ts[i])
            vel = self.predict_velocity(x, t_curr, cond)
            x = (x + dt * vel).astype(np.float32, copy=False)

        return self._flow_to_actions(x)

    def predict_tensors(
        self,
        obs_tensor: np.ndarray,
        goal_tensor: np.ndarray,
        *,
        num_samples: int = 8,
        goal_mask: int = 0,
        k_steps: Optional[int] = None,
        initial_noise: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> LocalPlannerPrediction:
        obs_cond, dist = self.encode_vision(obs_tensor, goal_tensor, goal_mask=goal_mask)
        actions = self.sample_actions(
            obs_cond,
            num_samples=num_samples,
            k_steps=k_steps,
            initial_noise=initial_noise,
            rng=rng,
        )
        return LocalPlannerPrediction(actions=actions, distance=dist, raw_actions=actions)

    def predict(
        self,
        obs_images: Sequence[Image.Image],
        goal_image: Optional[Image.Image] = None,
        *,
        num_samples: int = 8,
        goal_mask: int = 0,
        k_steps: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> LocalPlannerPrediction:
        expected = self.context_size + 1
        if len(obs_images) != expected:
            raise ValueError(f"FlowNav expects {expected} context images, got {len(obs_images)}")
        obs_tensor = _preprocess_pil_stack(obs_images, self.image_size, self.mean, self.std)
        if goal_image is None:
            goal_tensor = obs_tensor[:, -3:, :, :]
        else:
            goal_tensor = _preprocess_pil_stack([goal_image], self.image_size, self.mean, self.std)
        return self.predict_tensors(
            obs_tensor,
            goal_tensor,
            num_samples=num_samples,
            goal_mask=goal_mask,
            k_steps=k_steps,
            rng=rng,
        )


class OnnxLoGoNavRuntime:
    """Pure NumPy + ONNX Runtime inference wrapper for LoGoNav (metric local-goal visual navigation)."""

    model_type: str = "logonav"
    goal_type: str = "point"

    def __init__(
        self,
        manifest_or_onnx_path: Union[str, Path],
        *,
        backend: str = "auto",
        device_id: int = 0,
        fp16: bool = False,
        trt_cache_dir: Optional[Union[str, Path]] = None,
        goal_heading_mode: Optional[str] = None,
        goal_max_dist_m: Optional[float] = None,
        center_crop_4_3: bool = False,
        resize_interpolation: str = "bilinear",
        warmup: bool = True,
    ) -> None:
        manifest_path, sidecar = _resolve_manifest(manifest_or_onnx_path)
        if sidecar.get("model_type") != "logonav":
            raise ValueError(f"Expected model_type='logonav' in {manifest_path}, got {sidecar.get('model_type')!r}")

        self.manifest_path = manifest_path
        self.sidecar = sidecar
        self.model_name = str(sidecar.get("model_name", "logonav_original"))
        img_sz = sidecar.get("image_size", [96, 96])
        self.image_size: Tuple[int, int] = (int(img_sz[0]), int(img_sz[1]))  # (W, H)
        self.context_size: int = int(sidecar.get("context_size", 5))
        self.len_traj_pred: int = int(sidecar.get("len_traj_pred", 8))
        self.learn_angle: bool = bool(sidecar.get("learn_angle", True))
        self.normalize: bool = bool(sidecar.get("normalize", True))
        self.frame_rate: float = float(sidecar.get("frame_rate", 4.0))
        self.metric_waypoint_spacing: float = float(sidecar.get("metric_waypoint_spacing", 0.25))
        self.goal_max_dist_m: float = float(
            goal_max_dist_m if goal_max_dist_m is not None else sidecar.get("goal_max_dist_m", 30.0)
        )
        self.goal_heading_mode: str = str(
            goal_heading_mode or sidecar.get("goal_heading_mode", "bearing")
        ).strip().lower()
        self.center_crop_4_3: bool = bool(center_crop_4_3)
        self.resize_interpolation: str = str(resize_interpolation or "bilinear").strip().lower()
        if self.resize_interpolation not in _PIL_RESAMPLE_MODES:
            raise ValueError(
                f"Unsupported resize_interpolation={resize_interpolation!r}; "
                f"expected one of {sorted(_PIL_RESAMPLE_MODES)}"
            )
        self.mean = np.asarray(sidecar.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(sidecar.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)

        onnx_rel = sidecar.get("onnx_files", {}).get("model")
        if onnx_rel:
            self.onnx_path = (manifest_path.parent / onnx_rel).resolve()
        else:
            self.onnx_path = Path(str(manifest_path).removesuffix(".json")).resolve()

        cache_dir = Path(
            trt_cache_dir or os.environ.get("ULVN_TRT_CACHE_DIR", "") or (Path.cwd() / "cache" / "trt")
        ).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.trt_cache_dir = cache_dir

        self.session, self.active_provider = _create_ort_session(
            self.onnx_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=cache_dir,
        )

        if warmup:
            w, h = self.image_size
            obs_dummy = np.zeros((1, 3 * (self.context_size + 1), h, w), dtype=np.float32)
            goal_dummy = np.asarray([[4.0, 0.0, 1.0, 0.0]], dtype=np.float32)
            self.session.run(
                ["action_pred"],
                {"obs_img": obs_dummy, "goal_pose": goal_dummy},
            )

    def format_goal_pose(
        self,
        goal_xy_m: Sequence[float],
        *,
        goal_yaw_rad: Optional[float] = None,
        goal_heading_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        return format_logonav_goal_pose(
            goal_xy_m,
            goal_yaw_rad=goal_yaw_rad,
            goal_heading_mode=goal_heading_mode or self.goal_heading_mode,
            metric_waypoint_spacing=self.metric_waypoint_spacing,
            goal_max_dist_m=self.goal_max_dist_m,
        )

    def predict_tensors(
        self,
        obs_tensor: np.ndarray,
        goal_pose_tensor: np.ndarray,
        *,
        euclidean_dist_m: Optional[float] = None,
    ) -> LocalPlannerPrediction:
        gp = np.ascontiguousarray(goal_pose_tensor, dtype=np.float32).reshape(-1, 4)
        action_pred = self.session.run(
            ["action_pred"],
            {
                "obs_img": np.ascontiguousarray(obs_tensor, dtype=np.float32),
                "goal_pose": gp,
            },
        )[0]
        raw_actions = np.asarray(action_pred, dtype=np.float32)
        actions = raw_actions[:, :, :2].copy() if self.learn_angle else raw_actions.copy()
        if euclidean_dist_m is None:
            dist = float(math.hypot(float(gp[0, 0]), float(gp[0, 1])) * self.metric_waypoint_spacing)
        else:
            dist = float(euclidean_dist_m)
        return LocalPlannerPrediction(actions=actions, distance=dist, raw_actions=raw_actions)

    def predict_point_goal(
        self,
        obs_images: Sequence[Image.Image],
        goal_xy_m: Sequence[float],
        *,
        goal_yaw_rad: Optional[float] = None,
        goal_heading_mode: Optional[str] = None,
    ) -> LocalPlannerPrediction:
        expected = self.context_size + 1
        if len(obs_images) != expected:
            raise ValueError(f"LoGoNav expects {expected} context images, got {len(obs_images)}")
        obs_tensor = _preprocess_pil_stack(
            obs_images,
            self.image_size,
            self.mean,
            self.std,
            center_crop_4_3=self.center_crop_4_3,
            resize_interpolation=self.resize_interpolation,
        )
        goal_pose, dist_m = self.format_goal_pose(
            goal_xy_m,
            goal_yaw_rad=goal_yaw_rad,
            goal_heading_mode=goal_heading_mode,
        )
        return self.predict_tensors(obs_tensor, goal_pose, euclidean_dist_m=dist_m)

    def predict(
        self,
        obs_images: Sequence[Image.Image],
        goal_image: Optional[Image.Image] = None,
        *,
        goal_xy_m: Optional[Sequence[float]] = None,
        goal_yaw_rad: Optional[float] = None,
        goal_pose: Optional[Union[Sequence[float], np.ndarray]] = None,
        goal_heading_mode: Optional[str] = None,
        num_samples: int = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> LocalPlannerPrediction:
        del goal_image, num_samples, rng
        if goal_pose is not None:
            expected = self.context_size + 1
            if len(obs_images) != expected:
                raise ValueError(f"LoGoNav expects {expected} context images, got {len(obs_images)}")
            obs_tensor = _preprocess_pil_stack(
                obs_images,
                self.image_size,
                self.mean,
                self.std,
                center_crop_4_3=self.center_crop_4_3,
                resize_interpolation=self.resize_interpolation,
            )
            gp_arr = np.asarray(goal_pose, dtype=np.float32).reshape(1, 4)
            return self.predict_tensors(obs_tensor, gp_arr)
        if goal_xy_m is None:
            raise ValueError(
                "LoGoNav requires a metric local goal (`goal_xy_m=[x_m, y_m]` in base_link or `goal_pose=[x_n, y_n, cos, sin]`)."
            )
        return self.predict_point_goal(
            obs_images,
            goal_xy_m,
            goal_yaw_rad=goal_yaw_rad,
            goal_heading_mode=goal_heading_mode,
        )


def _resolve_pytorch_checkpoint_and_config(
    model_path_or_name: Union[str, Path],
    *,
    checkpoint_path: Optional[Union[str, Path]] = None,
    model_config_path: Optional[Union[str, Path]] = None,
    checkpoints_dir: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
) -> Tuple[str, Path, Dict[str, Any]]:
    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    raw_name = str(model_path_or_name).strip()
    canonical_name = MODEL_NAME_ALIASES.get(raw_name.lower(), raw_name)

    # Search roots for checkpoints/ and config/
    ckpt_roots: List[Path] = []
    for candidate in (
        checkpoints_dir,
        os.environ.get("ULVN_CHECKPOINTS_DIR", "").strip() or None,
        Path.cwd() / "checkpoints",
        Path.cwd().parent / "checkpoints",
        repo_root / "checkpoints",
    ):
        if candidate is not None:
            p = Path(candidate)
            if p not in ckpt_roots:
                ckpt_roots.append(p)

    cfg_roots: List[Path] = []
    for candidate in (
        config_dir,
        os.environ.get("ULVN_CONFIG_DIR", "").strip() or None,
        Path.cwd() / "config",
        Path.cwd().parent / "config",
        repo_root / "config",
    ):
        if candidate is not None:
            p = Path(candidate)
            if p not in cfg_roots:
                cfg_roots.append(p)

    explicit_ckpt_str = str(checkpoint_path or os.environ.get("ULVN_LOCAL_PLANNER_CKPT_PATH", "")).strip()
    explicit_cfg_str = str(model_config_path or os.environ.get("ULVN_LOCAL_PLANNER_CONFIG_PATH", "")).strip()

    # Allow passing a .pth path directly as model_path_or_name
    if not explicit_ckpt_str and raw_name.endswith((".pth", ".pt", ".ckpt")):
        explicit_ckpt_str = raw_name
        stem = Path(raw_name).stem.lower()
        canonical_name = MODEL_NAME_ALIASES.get(stem, stem)

    resolved_cfg: Optional[Dict[str, Any]] = None
    resolved_ckpt: Optional[Path] = None

    if explicit_cfg_str:
        cfg_file = Path(explicit_cfg_str)
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Local planner model config file not found: {cfg_file}")
        resolved_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}

    if explicit_ckpt_str:
        ckpt_file = Path(explicit_ckpt_str)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Local planner PyTorch checkpoint not found: {ckpt_file}")
        resolved_ckpt = ckpt_file.resolve()

    # Check config/models.yaml if present and either ckpt or cfg is still unresolved
    if resolved_cfg is None or resolved_ckpt is None:
        from inference_utils.common import load_config

        for c_root in cfg_roots:
            models_yaml = c_root / "models.yaml"
            if models_yaml.is_file():
                for key in (raw_name, canonical_name):
                    try:
                        m_cfg, m_ckpt = load_config(key, str(models_yaml))
                        if resolved_cfg is None:
                            resolved_cfg = m_cfg
                        if resolved_ckpt is None and Path(m_ckpt).is_file():
                            resolved_ckpt = Path(m_ckpt).resolve()
                        break
                    except KeyError:
                        continue

    # Fall back to built-in model registry specs (vint_ulvn, nomad_ulvn, vint_original, nomad_original, flownav_original)
    spec = PYTORCH_MODEL_SPECS.get(canonical_name)
    if spec is not None:
        _arch, ckpt_rels, cfg_rel = spec
        if resolved_cfg is None:
            for c_root in cfg_roots:
                cand_cfg = c_root / cfg_rel
                if cand_cfg.is_file():
                    resolved_cfg = yaml.safe_load(cand_cfg.read_text(encoding="utf-8")) or {}
                    break
        if resolved_ckpt is None:
            searched_ckpts: List[Path] = []
            for k_root in ckpt_roots:
                for rel in ckpt_rels:
                    cand_ckpt = k_root / rel
                    searched_ckpts.append(cand_ckpt)
                    if cand_ckpt.is_file():
                        resolved_ckpt = cand_ckpt.resolve()
                        break
                if resolved_ckpt is not None:
                    break
            if resolved_ckpt is None:
                raise FileNotFoundError(
                    f"PyTorch checkpoint for {canonical_name!r} not found. "
                    f"Searched: {[str(p) for p in searched_ckpts]}"
                )

    if resolved_cfg is None:
        raise FileNotFoundError(
            f"Could not resolve model config YAML for {model_path_or_name!r}. "
            "Pass model_config_path / ULVN_LOCAL_PLANNER_CONFIG_PATH or use a known model_name."
        )
    if resolved_ckpt is None:
        raise FileNotFoundError(
            f"Could not resolve PyTorch checkpoint (.pth) for {model_path_or_name!r}. "
            "Pass checkpoint_path / ULVN_LOCAL_PLANNER_CKPT_PATH or place checkpoint under checkpoints/."
        )

    return canonical_name, resolved_ckpt, resolved_cfg


class PytorchLocalPlannerRuntime:
    """Lazy vanilla PyTorch local planner runtime supporting ViNT, NoMaD, FlowNav, and LoGoNav."""

    def __init__(
        self,
        model_path_or_name: Union[str, Path],
        *,
        backend: str = "pytorch",
        device_id: int = 0,
        checkpoint_path: Optional[Union[str, Path]] = None,
        model_config_path: Optional[Union[str, Path]] = None,
        checkpoints_dir: Optional[Union[str, Path]] = None,
        config_dir: Optional[Union[str, Path]] = None,
        scheduler_type: Optional[str] = None,
        num_inference_steps: Optional[int] = None,
        k_steps: Optional[int] = None,
        goal_heading_mode: Optional[str] = None,
        goal_max_dist_m: Optional[float] = None,
        center_crop_4_3: bool = False,
        resize_interpolation: str = "bilinear",
        default_num_samples: int = 8,
        warmup: bool = True,
    ) -> None:
        import torch
        from inference_utils import MODEL_REGISTRY

        canonical_name, ckpt_file, cfg = _resolve_pytorch_checkpoint_and_config(
            model_path_or_name,
            checkpoint_path=checkpoint_path,
            model_config_path=model_config_path,
            checkpoints_dir=checkpoints_dir,
            config_dir=config_dir,
        )

        req = backend.strip().lower()
        if req == "pytorch_cpu":
            device = torch.device("cpu")
        elif req == "pytorch_cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("pytorch_cuda backend requested, but torch.cuda.is_available() is False.")
            device = torch.device(f"cuda:{int(device_id)}")
        else:
            device = torch.device(f"cuda:{int(device_id)}" if torch.cuda.is_available() else "cpu")

        cfg = dict(cfg)
        cfg["device"] = device
        if scheduler_type:
            cfg["scheduler_type"] = str(scheduler_type)
        if num_inference_steps is not None and int(num_inference_steps) > 0:
            cfg["num_inference_steps"] = int(num_inference_steps)
        effective_k_steps = k_steps if (k_steps is not None and int(k_steps) > 0) else num_inference_steps
        if effective_k_steps is not None and int(effective_k_steps) > 0:
            cfg["k_steps"] = int(effective_k_steps)
        if goal_heading_mode:
            cfg["goal_heading_mode"] = str(goal_heading_mode).strip().lower()
        if goal_max_dist_m is not None:
            cfg["goal_max_dist_m"] = float(goal_max_dist_m)

        model_type = str(cfg.get("model_type", "")).strip().lower()
        if model_type not in MODEL_REGISTRY:
            raise ValueError(
                f"Unsupported PyTorch local planner model_type={model_type!r} for {canonical_name!r}; "
                f"expected one of {sorted(MODEL_REGISTRY)}"
            )

        trainer_cls = MODEL_REGISTRY[model_type]
        self._torch = torch
        self.trainer = trainer_cls(config=cfg, checkpoint_path=str(ckpt_file))
        if self.trainer.checkpoint_missing_keys or self.trainer.checkpoint_unexpected_keys:
            raise RuntimeError(
                f"Checkpoint key mismatch for {canonical_name} ({ckpt_file}): "
                f"missing={self.trainer.checkpoint_missing_keys[:8]}, "
                f"unexpected={self.trainer.checkpoint_unexpected_keys[:8]}"
            )

        self.checkpoint_path = ckpt_file
        self.device = device
        self.model_name = canonical_name
        self.model_type = model_type
        self.goal_type = "point" if model_type == "logonav" else str(cfg.get("goal_type", "image"))
        img_sz = cfg.get("image_size", [96, 96])
        self.image_size: Tuple[int, int] = (int(img_sz[0]), int(img_sz[1]))  # (W, H)
        self.context_size: int = int(cfg["context_size"])
        self.len_traj_pred: int = int(cfg["len_traj_pred"])
        self.learn_angle: bool = bool(cfg.get("learn_angle", False))
        self.normalize: bool = bool(cfg.get("normalize", True))
        self.frame_rate: float = float(cfg.get("frame_rate", 4.0))
        self.k_steps: int = int(cfg.get("k_steps", 10))
        self.metric_waypoint_spacing: float = float(cfg.get("metric_waypoint_spacing", 0.25))
        self.goal_max_dist_m: float = float(cfg.get("goal_max_dist_m", 30.0))
        self.goal_heading_mode: str = str(cfg.get("goal_heading_mode", "bearing")).strip().lower()
        self.center_crop_4_3: bool = bool(center_crop_4_3)
        self.resize_interpolation: str = str(resize_interpolation or "bilinear").strip().lower()
        if self.resize_interpolation not in _PIL_RESAMPLE_MODES:
            raise ValueError(
                f"Unsupported resize_interpolation={resize_interpolation!r}; "
                f"expected one of {sorted(_PIL_RESAMPLE_MODES)}"
            )
        self.mean = IMAGENET_MEAN
        self.std = IMAGENET_STD
        self.active_provider = f"PyTorchCUDA ({device})" if device.type == "cuda" else "PyTorchCPU"

        if warmup:
            w, h = self.image_size
            obs_dummy = np.zeros((1, 3 * (self.context_size + 1), h, w), dtype=np.float32)
            if self.model_type == "logonav":
                goal_dummy = np.asarray([[4.0, 0.0, 1.0, 0.0]], dtype=np.float32)
            else:
                goal_dummy = np.zeros((1, 3, h, w), dtype=np.float32)
            self.predict_tensors(obs_dummy, goal_dummy, num_samples=max(1, int(default_num_samples)))

    def format_goal_pose(
        self,
        goal_xy_m: Sequence[float],
        *,
        goal_yaw_rad: Optional[float] = None,
        goal_heading_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        return format_logonav_goal_pose(
            goal_xy_m,
            goal_yaw_rad=goal_yaw_rad,
            goal_heading_mode=goal_heading_mode or self.goal_heading_mode,
            metric_waypoint_spacing=self.metric_waypoint_spacing,
            goal_max_dist_m=self.goal_max_dist_m,
        )

    def predict_tensors(
        self,
        obs_tensor: np.ndarray,
        goal_tensor: np.ndarray,
        *,
        num_samples: int = 8,
        goal_mask: int = 0,
        k_steps: Optional[int] = None,
        euclidean_dist_m: Optional[float] = None,
    ) -> LocalPlannerPrediction:
        torch = self._torch
        obs_t = torch.from_numpy(np.ascontiguousarray(obs_tensor, dtype=np.float32)).to(self.device)
        if self.model_type == "logonav":
            gp_t = torch.from_numpy(np.ascontiguousarray(goal_tensor, dtype=np.float32).reshape(-1, 4)).to(self.device)
            actions, dist, raw = self.trainer.predict_with_goal_pose(
                obs_t,
                gp_t,
                euclidean_dist_m=euclidean_dist_m,
            )
            return LocalPlannerPrediction(actions=actions, distance=dist, raw_actions=raw)

        goal_t = torch.from_numpy(np.ascontiguousarray(goal_tensor, dtype=np.float32)).to(self.device)
        if self.model_type == "flownav":
            actions, dist, raw = self.trainer.predict_with_distance(
                obs_t,
                goal_images=goal_t,
                num_samples=max(1, int(num_samples)),
                goal_mask=int(goal_mask),
                k_steps=k_steps,
            )
        else:
            actions, dist, raw = self.trainer.predict_with_distance(
                obs_t,
                goal_images=goal_t,
                num_samples=max(1, int(num_samples)),
                goal_mask=int(goal_mask),
            )
        return LocalPlannerPrediction(actions=actions, distance=dist, raw_actions=raw)

    def predict_point_goal(
        self,
        obs_images: Sequence[Image.Image],
        goal_xy_m: Sequence[float],
        *,
        goal_yaw_rad: Optional[float] = None,
        goal_heading_mode: Optional[str] = None,
    ) -> LocalPlannerPrediction:
        if self.model_type != "logonav":
            raise ValueError(f"predict_point_goal is only supported for LoGoNav, not {self.model_type!r}")
        expected = self.context_size + 1
        if len(obs_images) != expected:
            raise ValueError(f"{self.model_name} expects {expected} context images, got {len(obs_images)}")
        obs_tensor = _preprocess_pil_stack(
            obs_images,
            self.image_size,
            self.mean,
            self.std,
            center_crop_4_3=self.center_crop_4_3,
            resize_interpolation=self.resize_interpolation,
        )
        goal_pose, dist_m = self.format_goal_pose(
            goal_xy_m,
            goal_yaw_rad=goal_yaw_rad,
            goal_heading_mode=goal_heading_mode,
        )
        return self.predict_tensors(obs_tensor, goal_pose, euclidean_dist_m=dist_m)

    def predict(
        self,
        obs_images: Sequence[Image.Image],
        goal_image: Optional[Image.Image] = None,
        *,
        goal_xy_m: Optional[Sequence[float]] = None,
        goal_yaw_rad: Optional[float] = None,
        goal_pose: Optional[Union[Sequence[float], np.ndarray]] = None,
        goal_heading_mode: Optional[str] = None,
        num_samples: int = 8,
        goal_mask: int = 0,
        k_steps: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> LocalPlannerPrediction:
        del rng
        if self.model_type == "logonav":
            if goal_pose is not None:
                expected = self.context_size + 1
                if len(obs_images) != expected:
                    raise ValueError(f"{self.model_name} expects {expected} context images, got {len(obs_images)}")
                obs_tensor = _preprocess_pil_stack(
                    obs_images,
                    self.image_size,
                    self.mean,
                    self.std,
                    center_crop_4_3=self.center_crop_4_3,
                    resize_interpolation=self.resize_interpolation,
                )
                gp_arr = np.asarray(goal_pose, dtype=np.float32).reshape(1, 4)
                return self.predict_tensors(obs_tensor, gp_arr)
            if goal_xy_m is None:
                raise ValueError(
                    "LoGoNav requires a metric local goal (`goal_xy_m=[x_m, y_m]` in base_link or `goal_pose=[x_n, y_n, cos, sin]`)."
                )
            return self.predict_point_goal(
                obs_images,
                goal_xy_m,
                goal_yaw_rad=goal_yaw_rad,
                goal_heading_mode=goal_heading_mode,
            )

        expected = self.context_size + 1
        if len(obs_images) != expected:
            raise ValueError(f"{self.model_name} expects {expected} context images, got {len(obs_images)}")
        obs_tensor = _preprocess_pil_stack(obs_images, self.image_size, self.mean, self.std)
        if goal_image is None:
            goal_tensor = obs_tensor[:, -3:, :, :]
        else:
            goal_tensor = _preprocess_pil_stack([goal_image], self.image_size, self.mean, self.std)
        return self.predict_tensors(
            obs_tensor,
            goal_tensor,
            num_samples=num_samples,
            goal_mask=goal_mask,
            k_steps=k_steps,
        )


def load_local_planner_runtime(
    model_path_or_name: Union[str, Path],
    *,
    models_dir: Optional[Union[str, Path]] = None,
    backend: str = "auto",
    device_id: int = 0,
    fp16: bool = False,
    trt_cache_dir: Optional[Union[str, Path]] = None,
    scheduler_type: Optional[str] = None,
    num_inference_steps: Optional[int] = None,
    k_steps: Optional[int] = None,
    goal_heading_mode: Optional[str] = None,
    goal_max_dist_m: Optional[float] = None,
    center_crop_4_3: bool = False,
    resize_interpolation: str = "bilinear",
    checkpoint_path: Optional[Union[str, Path]] = None,
    model_config_path: Optional[Union[str, Path]] = None,
    checkpoints_dir: Optional[Union[str, Path]] = None,
    config_dir: Optional[Union[str, Path]] = None,
    default_num_samples: int = 8,
    warmup: bool = True,
) -> Union[
    OnnxViNTRuntime,
    OnnxNoMaDRuntime,
    OnnxFlowNavRuntime,
    OnnxLoGoNavRuntime,
    PytorchLocalPlannerRuntime,
]:
    """Load an ONNX/TensorRT or vanilla PyTorch local planner runtime (ViNT, NoMaD, FlowNav, or LoGoNav)."""

    req = backend.strip().lower()
    if req in ("pytorch", "torch", "pytorch_cuda", "pytorch_cpu"):
        return PytorchLocalPlannerRuntime(
            model_path_or_name,
            backend=req,
            device_id=device_id,
            checkpoint_path=checkpoint_path,
            model_config_path=model_config_path,
            checkpoints_dir=checkpoints_dir,
            config_dir=config_dir,
            scheduler_type=scheduler_type,
            num_inference_steps=num_inference_steps,
            k_steps=k_steps,
            goal_heading_mode=goal_heading_mode,
            goal_max_dist_m=goal_max_dist_m,
            center_crop_4_3=center_crop_4_3,
            resize_interpolation=resize_interpolation,
            default_num_samples=default_num_samples,
            warmup=warmup,
        )

    manifest_path, sidecar = _resolve_manifest(model_path_or_name, models_dir=models_dir)
    model_type = str(sidecar.get("model_type", "")).lower()
    if model_type == "vint":
        return OnnxViNTRuntime(
            manifest_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=trt_cache_dir,
            warmup=warmup,
        )
    if model_type == "nomad":
        return OnnxNoMaDRuntime(
            manifest_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=trt_cache_dir,
            scheduler_type=scheduler_type,
            num_inference_steps=num_inference_steps,
            default_num_samples=default_num_samples,
            warmup=warmup,
        )
    if model_type == "flownav":
        effective_k_steps = k_steps if (k_steps is not None and int(k_steps) > 0) else num_inference_steps
        return OnnxFlowNavRuntime(
            manifest_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=trt_cache_dir,
            k_steps=effective_k_steps,
            default_num_samples=default_num_samples,
            warmup=warmup,
        )
    if model_type == "logonav":
        return OnnxLoGoNavRuntime(
            manifest_path,
            backend=backend,
            device_id=device_id,
            fp16=fp16,
            trt_cache_dir=trt_cache_dir,
            goal_heading_mode=goal_heading_mode,
            goal_max_dist_m=goal_max_dist_m,
            center_crop_4_3=center_crop_4_3,
            resize_interpolation=resize_interpolation,
            warmup=warmup,
        )
    raise ValueError(f"Unsupported local planner model_type in {manifest_path}: {model_type!r}")
