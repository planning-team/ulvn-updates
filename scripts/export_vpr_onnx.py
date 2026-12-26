#!/usr/bin/env python3
"""Export VPR backbones (MegaLoc, DINOv2, ResNet) to ONNX + sidecar JSON and verify."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ulvn_core.vpr_runtime import OnnxVPRRuntime

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _onnx_log_otp_solver(
    log_a: torch.Tensor, log_b: torch.Tensor, M: torch.Tensor, num_iters: int = 3, reg: float = 1.0
) -> torch.Tensor:
    M = M / reg
    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    for _ in range(num_iters):
        u = log_a - torch.logsumexp(M + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(M + u.unsqueeze(2), dim=1)
    return M + u.unsqueeze(2) + v.unsqueeze(1)


class OnnxFriendlyMegaLoc(nn.Module):
    """Wraps pretrained MegaLoc without altering weights or math for clean ONNX/TRT export."""

    def __init__(self, megaloc_model: nn.Module, h_eff: int, w_eff: int) -> None:
        super().__init__()
        self.backbone = megaloc_model.backbone
        self.agg = megaloc_model.aggregator.agg
        self.linear = megaloc_model.aggregator.linear
        self.l2norm = megaloc_model.l2norm
        self.h_eff = int(h_eff)
        self.w_eff = int(w_eff)

        patch_sz = self.backbone.patch_size
        n_patches = (self.h_eff // patch_sz) * (self.w_eff // patch_sz)

        with torch.no_grad():
            dummy_tokens = torch.zeros(1, n_patches + 1, self.backbone.embed_dim)
            pos_embed_fixed = self.backbone.interpolate_pos_encoding(
                dummy_tokens, self.h_eff, self.w_eff
            )
            m = self.agg.num_clusters
            n = n_patches
            norm_val = -math.log(n + m)
            log_a_base = torch.full((1, m + 1), norm_val, dtype=torch.float32)
            log_a_base[0, -1] = norm_val + math.log(n - m)
            log_b_base = torch.full((1, n), norm_val, dtype=torch.float32)

        self.register_buffer("pos_embed_fixed", pos_embed_fixed)
        self.register_buffer("log_a_base", log_a_base)
        self.register_buffer("log_b_base", log_b_base)
        self.norm_val = norm_val

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B = images.shape[0]
        x = self.backbone.patch_embed(images)
        cls_tokens = self.backbone.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed_fixed

        for block in self.backbone.blocks:
            x = block(x)
        x = self.backbone.norm(x)

        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]
        ps = self.backbone.patch_size
        patch_features = patch_tokens.reshape(
            B, self.h_eff // ps, self.w_eff // ps, self.backbone.embed_dim
        ).permute(0, 3, 1, 2)

        f = self.agg.cluster_features(patch_features).flatten(2)
        p = self.agg.score(patch_features).flatten(2)
        t = self.agg.token_features(cls_token)

        _, _, n = p.shape
        dust = self.agg.dust_bin.view(1, 1, 1).expand(B, 1, n)
        S_aug = torch.cat([p, dust], dim=1)
        log_a = self.log_a_base.expand(B, -1)
        log_b = self.log_b_base.expand(B, -1)
        log_P = _onnx_log_otp_solver(log_a, log_b, S_aug, num_iters=3, reg=1.0)
        p_ot = torch.exp(log_P - self.norm_val)[:, :-1, :]

        vlad = torch.bmm(f, p_ot.transpose(1, 2))
        agg_desc = torch.cat(
            [
                F.normalize(t, p=2, dim=-1),
                F.normalize(vlad, p=2, dim=1).flatten(1),
            ],
            dim=-1,
        )
        agg_desc = F.normalize(agg_desc, p=2, dim=-1)
        out = self.linear(agg_desc)
        return self.l2norm(out)


def _compute_effective_size(arch: str, w: int, h: int) -> Tuple[int, int]:
    if arch == "megaloc" or arch.startswith("dinov2"):
        return int(round(w / 14) * 14), int(round(h / 14) * 14)
    return int(w), int(h)


def _load_pytorch_encoder(arch: str, h_eff: int, w_eff: int) -> Tuple[nn.Module, nn.Module]:
    """Return (raw_pytorch_model, onnx_export_model) both in eval mode on CPU."""

    if arch == "megaloc":
        raw = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True)
        raw.eval()
        wrapper = OnnxFriendlyMegaLoc(raw, h_eff=h_eff, w_eff=w_eff).eval()
        return raw, wrapper

    if arch in ("dinov2_vits14", "dinov2_vitb14"):
        backbone = torch.hub.load("facebookresearch/dinov2", arch, trust_repo=True).eval()

        class DinoWrapper(nn.Module):
            def __init__(self, m: nn.Module) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.normalize(self.m(x), p=2, dim=-1)

        mod = DinoWrapper(backbone).eval()
        return mod, mod

    if arch in ("resnet18", "resnet50"):
        import torchvision.models as tv_models

        if arch == "resnet18":
            net = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        else:
            net = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT)
        trunk = nn.Sequential(*list(net.children())[:-1], nn.Flatten(1)).eval()

        class ResNetWrapper(nn.Module):
            def __init__(self, m: nn.Module) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.normalize(self.m(x), p=2, dim=-1)

        mod = ResNetWrapper(trunk).eval()
        return mod, mod

    raise ValueError(f"Unsupported VPR architecture: {arch!r}")


def export_vpr_onnx(
    arch: str = "megaloc",
    img_size: Sequence[int] = (320, 320),
    output_path: Optional[Path] = None,
    opset: int = 17,
    static_batch: bool = True,
    verify_images: Optional[Sequence[Path]] = None,
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
) -> Path:
    w, h = int(img_size[0]), int(img_size[1])
    w_eff, h_eff = _compute_effective_size(arch, w, h)

    if output_path is None:
        output_path = REPO_ROOT / "models" / f"{arch}_{w}x{h}.onnx"
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_model, export_model = _load_pytorch_encoder(arch, h_eff=h_eff, w_eff=w_eff)

    dummy = torch.randn(1, 3, h_eff, w_eff, dtype=torch.float32)
    with torch.no_grad():
        sample_out = export_model(dummy)
    output_dim = int(sample_out.shape[1])

    dynamic_axes = None if static_batch else {"image": {0: "batch"}, "descriptor": {0: "batch"}}
    torch.onnx.export(
        export_model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["descriptor"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    import onnx

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    sidecar = {
        "arch": arch,
        "logical_img_size": [w, h],
        "model_input_size": [w_eff, h_eff],
        "resize_before_norm": [w_eff, h_eff] != [w, h],
        "output_dim": output_dim,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "opset": opset,
        "static_batch": bool(static_batch),
        "sha256": sha256,
    }
    sidecar_path = Path(f"{output_path}.json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(f"[Export] Saved {output_path} (dim={output_dim}, input=[B,3,{h_eff},{w_eff}])")

    if verify_images:
        verify_exported_model(
            raw_model=raw_model,
            onnx_path=output_path,
            logical_size=(w, h),
            image_paths=list(verify_images),
            verify_trt=verify_trt,
            verify_trt_fp16=verify_trt_fp16,
        )

    return output_path


def verify_exported_model(
    *,
    raw_model: nn.Module,
    onnx_path: Path,
    logical_size: Tuple[int, int],
    image_paths: Sequence[Path],
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
) -> dict:
    """Compare raw PyTorch model vs ORT CPU/CUDA FP32 and TensorRT FP32 (plus optional FP16) on real images."""

    pil_imgs = [Image.open(p).convert("RGB") for p in image_paths]
    pt_vecs: List[np.ndarray] = []
    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    with torch.no_grad():
        for im in pil_imgs:
            resized = im.resize(logical_size, Image.Resampling.BILINEAR)
            arr = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0)
            t = arr.permute(2, 0, 1).unsqueeze(0)
            t = (t - mean_t) / std_t
            vec = raw_model(t)[0].cpu().numpy().astype(np.float32)
            vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
            pt_vecs.append(vec)

    fp32_backend = "cuda" if torch.cuda.is_available() else "cpu"
    rt_fp32 = OnnxVPRRuntime(onnx_path, backend=fp32_backend, fp16=False, warmup=True)
    fp32_sims = [float(np.dot(pt, rt_fp32.encode(im))) for pt, im in zip(pt_vecs, pil_imgs)]
    min_fp32 = min(fp32_sims)
    print(f"[Verify] PyTorch vs ORT ({rt_fp32.active_provider}): min cos_sim = {min_fp32:.6f}")
    if min_fp32 < 0.9999:
        raise AssertionError(f"ORT FP32 cosine similarity {min_fp32:.6f} < 0.9999")

    min_trt_fp32 = None
    min_trt_fp16 = None
    if verify_trt:
        rt_trt = OnnxVPRRuntime(onnx_path, backend="tensorrt", fp16=False, warmup=True)
        trt_sims = [float(np.dot(pt, rt_trt.encode(im))) for pt, im in zip(pt_vecs, pil_imgs)]
        min_trt_fp32 = min(trt_sims)
        print(f"[Verify] PyTorch vs TensorRT FP32: min cos_sim = {min_trt_fp32:.6f}")
        if min_trt_fp32 < 0.9999:
            raise AssertionError(f"TensorRT FP32 cosine similarity {min_trt_fp32:.6f} < 0.9999")
        if verify_trt_fp16:
            rt_trt16 = OnnxVPRRuntime(onnx_path, backend="tensorrt", fp16=True, warmup=True)
            trt16_sims = [float(np.dot(pt, rt_trt16.encode(im))) for pt, im in zip(pt_vecs, pil_imgs)]
            min_trt_fp16 = min(trt16_sims)
            print(f"[Verify] PyTorch vs TensorRT FP16: min cos_sim = {min_trt_fp16:.6f}")

    return {
        "min_cos_fp32": min_fp32,
        "min_cos_trt_fp32": min_trt_fp32,
        "min_cos_trt_fp16": min_trt_fp16,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export ULVN VPR encoder to ONNX.")
    parser.add_argument(
        "--arch",
        default="megaloc",
        choices=["megaloc", "dinov2_vits14", "dinov2_vitb14", "resnet18", "resnet50"],
    )
    parser.add_argument("--img-size", type=int, nargs=2, default=[320, 320], metavar=("W", "H"))
    parser.add_argument("--output", default=None, help="Output .onnx path.")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic-batch", action="store_true", help="Export dynamic batch axis instead of static batch=1.")
    parser.add_argument("--verify-dir", default=None, help="Optional directory of images to verify ORT/TRT accuracy.")
    parser.add_argument("--verify-count", type=int, default=5)
    parser.add_argument("--skip-trt-verify", action="store_true")
    parser.add_argument("--verify-fp16", action="store_true", help="Also benchmark TensorRT FP16 (optional; FP32 is default).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    verify_imgs = None
    if args.verify_dir:
        vdir = Path(args.verify_dir)
        verify_imgs = sorted(
            p for p in vdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )[: args.verify_count]
    export_vpr_onnx(
        arch=args.arch,
        img_size=args.img_size,
        output_path=Path(args.output) if args.output else None,
        opset=args.opset,
        static_batch=not args.dynamic_batch,
        verify_images=verify_imgs,
        verify_trt=not args.skip_trt_verify,
        verify_trt_fp16=args.verify_fp16,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
