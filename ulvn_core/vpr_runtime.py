"""Pure NumPy + Pillow + ONNX Runtime VPR inference runtime (zero PyTorch dependency)."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _discover_nvidia_lib_dirs() -> List[Path]:
    """Locate nvidia/*/lib and tensorrt_libs directories inside active Python site-packages."""

    lib_dirs: List[Path] = []
    seen = set()
    for base in sys.path:
        if not base:
            continue
        p = Path(base)
        if not p.is_dir():
            continue
        for candidate in [
            *p.glob("nvidia/*/lib"),
            p / "tensorrt_libs",
            p / "tensorrt",
        ]:
            if candidate.is_dir():
                resolved = candidate.resolve()
                if str(resolved) not in seen:
                    seen.add(str(resolved))
                    lib_dirs.append(resolved)
    return lib_dirs


def prepare_ort_cuda_trt_env() -> List[Path]:
    """Ensure CUDA/cuDNN/TensorRT shared libraries from site-packages are discoverable."""

    import ctypes

    lib_dirs = _discover_nvidia_lib_dirs()
    if lib_dirs:
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        existing_parts = [x for x in existing.split(":") if x]
        new_parts = [str(d) for d in lib_dirs if str(d) not in existing_parts]
        if new_parts:
            os.environ["LD_LIBRARY_PATH"] = ":".join(new_parts + existing_parts)

    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True, msvc=False, directory=None)
    except Exception as exc:
        logger.debug("onnxruntime.preload_dlls skipped or failed: %s", exc)

    # Preload TensorRT shared libraries with RTLD_GLOBAL so dlopen finds them even if
    # LD_LIBRARY_PATH was not set before process launch.
    for lib_dir in lib_dirs:
        if lib_dir.name == "tensorrt_libs":
            for pattern in ("libnvinfer.so.*", "libnvinfer_plugin.so.*", "libnvonnxparser.so.*"):
                for so_file in sorted(lib_dir.glob(pattern)):
                    if so_file.is_file():
                        try:
                            ctypes.CDLL(str(so_file), mode=ctypes.RTLD_GLOBAL)
                        except OSError as exc:
                            logger.debug("Failed to preload %s: %s", so_file, exc)

    return lib_dirs


class OnnxVPRRuntime:
    """ONNX Runtime VPR encoder supporting TensorRT, CUDA, and CPU execution providers."""

    def __init__(
        self,
        onnx_path: Union[str, Path],
        *,
        backend: str = "auto",
        device_id: int = 0,
        fp16: bool = False,
        trt_cache_dir: Optional[Union[str, Path]] = None,
        warmup: bool = True,
    ) -> None:
        prepare_ort_cuda_trt_env()
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path).resolve()
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        sidecar_path = Path(f"{self.onnx_path}.json")
        if sidecar_path.is_file():
            self.sidecar: Dict[str, Any] = json.loads(sidecar_path.read_text(encoding="utf-8"))
        else:
            self.sidecar = {}

        self.arch: str = str(self.sidecar.get("arch", "megaloc"))
        logical = self.sidecar.get("logical_img_size", [320, 320])
        self.logical_img_size: Tuple[int, int] = (int(logical[0]), int(logical[1]))
        model_sz = self.sidecar.get("model_input_size", list(self.logical_img_size))
        self.model_input_size: Tuple[int, int] = (int(model_sz[0]), int(model_sz[1]))
        self.mean = np.asarray(self.sidecar.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(self.sidecar.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 1, 3)

        cache_dir = Path(
            trt_cache_dir
            or os.environ.get("ULVN_TRT_CACHE_DIR", "")
            or (Path.cwd() / "cache" / "trt")
        ).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.trt_cache_dir = cache_dir

        trt_options = {
            "device_id": int(device_id),
            "trt_fp16_enable": bool(fp16),
            "trt_max_workspace_size": 2 * 1024 * 1024 * 1024,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_dir),
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": str(cache_dir),
        }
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

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=providers,
        )
        active_providers = self.session.get_providers()
        self.active_provider = active_providers[0] if active_providers else "unknown"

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

        logger.info(
            "Initialized OnnxVPRRuntime (%s) with providers=%s",
            self.onnx_path.name,
            active_providers,
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        sidecar_dim = self.sidecar.get("output_dim")
        if sidecar_dim is not None:
            self.output_dim = int(sidecar_dim)
        elif len(out_shape) >= 2 and isinstance(out_shape[1], int):
            self.output_dim = int(out_shape[1])
        else:
            self.output_dim = 0

        if warmup:
            w_eff, h_eff = self.model_input_size
            dummy = np.zeros((1, 3, h_eff, w_eff), dtype=np.float32)
            out = self.session.run([self.output_name], {self.input_name: dummy})[0]
            if self.output_dim == 0:
                self.output_dim = int(out.shape[1])

    def preprocess(self, pil_image: Image.Image) -> np.ndarray:
        """Resize, normalize, and convert a PIL image to NCHW float32 [1, 3, H_eff, W_eff]."""

        img = pil_image.convert("RGB")
        if img.size != self.logical_img_size:
            img = img.resize(self.logical_img_size, Image.Resampling.BILINEAR)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        nchw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]

        if self.model_input_size != self.logical_img_size:
            w_eff, h_eff = self.model_input_size
            nchw = _bilinear_resize_nchw(nchw, h_eff, w_eff)

        return np.ascontiguousarray(nchw, dtype=np.float32)

    def encode(self, pil_image: Image.Image) -> np.ndarray:
        """Encode a PIL image into an L2-normalized 1D float32 descriptor."""

        x = self.preprocess(pil_image)
        desc = self.session.run([self.output_name], {self.input_name: x})[0]
        vec = np.asarray(desc[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec

    def encode_batch(self, pil_images: Sequence[Image.Image]) -> np.ndarray:
        """Encode a list of PIL images into L2-normalized [B, D] float32 descriptors."""

        if not pil_images:
            return np.zeros((0, self.output_dim), dtype=np.float32)
        batch = np.concatenate([self.preprocess(im) for im in pil_images], axis=0)
        desc = self.session.run([self.output_name], {self.input_name: batch})[0]
        arr = np.asarray(desc, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return arr / norms

    def validate_against_topograph(self, metadata: Any) -> None:
        """Fail fast if ONNX model arch or descriptor_dim does not match `.topograph`."""

        if metadata.vpr_arch != self.arch:
            raise ValueError(
                f"VPR arch mismatch: .topograph uses {metadata.vpr_arch!r}, "
                f"but ONNX model is {self.arch!r}"
            )
        if metadata.descriptor_dim != self.output_dim:
            raise ValueError(
                f"Descriptor dim mismatch: .topograph has {metadata.descriptor_dim}, "
                f"but ONNX model outputs {self.output_dim}"
            )


def _bilinear_resize_nchw(x: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize matching PyTorch align_corners=False on float32 NCHW."""

    _, _, in_h, in_w = x.shape
    if in_h == out_h and in_w == out_w:
        return x

    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / out_h) - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / out_w) - 0.5
    ys = np.clip(ys, 0.0, in_h - 1.0)
    xs = np.clip(xs, 0.0, in_w - 1.0)

    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (ys - y0).reshape(1, 1, out_h, 1)
    wx = (xs - x0).reshape(1, 1, 1, out_w)

    top = x[:, :, y0, :][:, :, :, x0] * (1.0 - wx) + x[:, :, y0, :][:, :, :, x1] * wx
    bot = x[:, :, y1, :][:, :, :, x0] * (1.0 - wx) + x[:, :, y1, :][:, :, :, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32, copy=False)


VPRRuntime = OnnxVPRRuntime
