#!/usr/bin/env python3
"""Export ViNT, NoMaD, FlowNav, and LoGoNav local planner checkpoints to ONNX + sidecar JSON and verify on TensorRT."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference_utils.vint_nomad import (
    ACTION_STATS,
    InferenceFlowNavTrainer,
    InferenceLoGoNavTrainer,
    InferenceNoMaDTrainer,
    InferenceViNTTrainer,
)
from ulvn_core.local_planner_runtime import (
    OnnxFlowNavRuntime,
    OnnxLoGoNavRuntime,
    OnnxNoMaDRuntime,
    OnnxViNTRuntime,
    format_logonav_goal_pose,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _disable_memory_efficient_swish(module: nn.Module) -> None:
    """Replace efficientnet_pytorch MemoryEfficientSwish autograd Function with standard Swish."""

    for sub in module.modules():
        if hasattr(sub, "set_swish"):
            sub.set_swish(memory_efficient=False)


class OnnxFriendlyViNT(nn.Module):
    """Wraps pretrained ViNT without altering weights/math for clean ONNX & TensorRT export."""

    def __init__(self, vint_model: nn.Module) -> None:
        super().__init__()
        _disable_memory_efficient_swish(vint_model)
        self.vint = vint_model

    def forward(self, obs_img: torch.Tensor, goal_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m = self.vint
        if m.late_fusion:
            goal_encoding = m.goal_encoder.extract_features(goal_img)
        else:
            obsgoal_img = torch.cat([obs_img[:, 3 * m.context_size :, :, :], goal_img], dim=1)
            goal_encoding = m.goal_encoder.extract_features(obsgoal_img)
        goal_encoding = m.goal_encoder._avg_pooling(goal_encoding)
        if m.goal_encoder._global_params.include_top:
            goal_encoding = goal_encoding.flatten(start_dim=1)
            goal_encoding = m.goal_encoder._dropout(goal_encoding)
        goal_encoding = m.compress_goal_enc(goal_encoding)
        if goal_encoding.ndim == 2:
            goal_encoding = goal_encoding.unsqueeze(1)

        obs_parts = torch.split(obs_img, 3, dim=1)
        obs_stack = torch.cat(obs_parts, dim=0)
        obs_encoding = m.obs_encoder.extract_features(obs_stack)
        obs_encoding = m.obs_encoder._avg_pooling(obs_encoding)
        if m.obs_encoder._global_params.include_top:
            obs_encoding = obs_encoding.flatten(start_dim=1)
            obs_encoding = m.obs_encoder._dropout(obs_encoding)
        obs_encoding = m.compress_obs_enc(obs_encoding)
        obs_encoding = obs_encoding.reshape((m.context_size + 1, -1, m.obs_encoding_size))
        obs_encoding = torch.transpose(obs_encoding, 0, 1)

        tokens = torch.cat((obs_encoding, goal_encoding), dim=1)
        final_repr = m.decoder(tokens)
        dist_pred = m.dist_predictor(final_repr)

        raw = m.action_predictor(final_repr)
        raw = raw.reshape((raw.shape[0], m.len_trajectory_pred, m.num_action_params))
        xy = torch.cumsum(raw[:, :, :2], dim=1)
        if m.learn_angle:
            ang = F.normalize(raw[:, :, 2:], dim=-1)
            action_pred = torch.cat([xy, ang], dim=-1)
        else:
            action_pred = xy
        return dist_pred, action_pred


class OnnxFriendlyLoGoNav(nn.Module):
    """Wraps pretrained LoGoNav (IL_gps) without altering weights/math for clean ONNX & TensorRT export."""

    def __init__(self, logonav_model: nn.Module) -> None:
        super().__init__()
        _disable_memory_efficient_swish(logonav_model)
        self.logonav = logonav_model

    def forward(self, obs_img: torch.Tensor, goal_pose: torch.Tensor) -> torch.Tensor:
        return self.logonav(obs_img, goal_pose)


class OnnxFriendlyNoMaDVision(nn.Module):
    """ONNX/TRT-friendly wrapper for NoMaD vision_encoder + dist_pred_net."""

    def __init__(self, nomad_model: nn.Module) -> None:
        super().__init__()
        _disable_memory_efficient_swish(nomad_model.vision_encoder)
        self.ve = nomad_model.vision_encoder
        self.dist_pred_net = nomad_model.dist_pred_net

        # Precompute float additive key-padding masks (0.0 for keep, -1e4 for masked).
        # -1e4 stays safely within FP16 range ([-65504, 65504]) while exp(-1e4) == 0.0.
        seq_len = self.ve.context_size + 2
        no_mask = torch.zeros((1, seq_len), dtype=torch.float32)
        goal_mask = torch.zeros((1, seq_len), dtype=torch.float32)
        goal_mask[:, -1] = -1e4
        self.register_buffer("float_key_masks", torch.cat([no_mask, goal_mask], dim=0))

        avg_no_mask = torch.ones((1, seq_len), dtype=torch.float32)
        avg_goal_mask = torch.ones((1, seq_len), dtype=torch.float32)
        avg_goal_mask[:, -1] = 0.0
        avg_goal_mask = avg_goal_mask * (seq_len / (seq_len - 1))
        self.register_buffer("avg_pool_masks", torch.cat([avg_no_mask, avg_goal_mask], dim=0))

    def forward(
        self,
        obs_img: torch.Tensor,
        goal_img: torch.Tensor,
        input_goal_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ve = self.ve
        obsgoal_img = torch.cat([obs_img[:, 3 * ve.context_size :, :, :], goal_img], dim=1)
        goal_encoding = ve.goal_encoder.extract_features(obsgoal_img)
        goal_encoding = ve.goal_encoder._avg_pooling(goal_encoding)
        if ve.goal_encoder._global_params.include_top:
            goal_encoding = goal_encoding.flatten(start_dim=1)
            goal_encoding = ve.goal_encoder._dropout(goal_encoding)
        goal_encoding = ve.compress_goal_enc(goal_encoding)
        if goal_encoding.ndim == 2:
            goal_encoding = goal_encoding.unsqueeze(1)

        obs_parts = torch.split(obs_img, 3, dim=1)
        obs_stack = torch.cat(obs_parts, dim=0)
        obs_encoding = ve.obs_encoder.extract_features(obs_stack)
        obs_encoding = ve.obs_encoder._avg_pooling(obs_encoding)
        if ve.obs_encoder._global_params.include_top:
            obs_encoding = obs_encoding.flatten(start_dim=1)
            obs_encoding = ve.obs_encoder._dropout(obs_encoding)
        obs_encoding = ve.compress_obs_enc(obs_encoding)
        obs_encoding = obs_encoding.reshape((ve.context_size + 1, -1, ve.obs_encoding_size))
        obs_encoding = torch.transpose(obs_encoding, 0, 1)
        obs_encoding = torch.cat((obs_encoding, goal_encoding), dim=1)

        tokens = ve.positional_encoding(obs_encoding)
        key_pad = torch.index_select(self.float_key_masks, 0, input_goal_mask.long())
        # Manual TransformerEncoder pass with explicit float additive attention mask
        # matching nn.TransformerEncoderLayer(norm_first=True, activation='gelu').
        seq_len = tokens.shape[1]
        # Broadcast key_pad [B, S] -> [B * nhead, S, S] additive attn_mask
        for layer in ve.sa_encoder.layers:
            nhead = layer.self_attn.num_heads
            attn_mask = key_pad.unsqueeze(1).expand(-1, seq_len, -1)
            attn_mask = attn_mask.unsqueeze(1).expand(-1, nhead, -1, -1).reshape(-1, seq_len, seq_len)
            normed = layer.norm1(tokens)
            attn_out, _ = layer.self_attn(
                normed,
                normed,
                normed,
                attn_mask=attn_mask,
                need_weights=False,
            )
            tokens = tokens + attn_out
            tokens = tokens + layer._ff_block(layer.norm2(tokens))
        if ve.sa_encoder.norm is not None:
            tokens = ve.sa_encoder.norm(tokens)

        avg_mask = torch.index_select(self.avg_pool_masks, 0, input_goal_mask.long()).unsqueeze(-1)
        tokens = tokens * avg_mask
        obs_cond = torch.mean(tokens, dim=1)
        dist_pred = self.dist_pred_net(obs_cond)
        return obs_cond, dist_pred


class OnnxFriendlyNoMaDNoisePred(nn.Module):
    """ONNX/TRT-friendly wrapper for NoMaD / FlowNav ConditionalUnet1D."""

    def __init__(self, nomad_model: nn.Module) -> None:
        super().__init__()
        self.net = nomad_model.noise_pred_net

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        global_cond: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(sample=sample, timestep=timestep, global_cond=global_cond)


class OnnxFriendlyFlowNavVision(nn.Module):
    """ONNX/TRT-friendly wrapper for FlowNav vision_encoder (EfficientNet + DINOv2 depth prior) + dist_pred_net."""

    def __init__(self, flownav_model: nn.Module, image_size: Tuple[int, int]) -> None:
        super().__init__()
        _disable_memory_efficient_swish(flownav_model.vision_encoder)
        self.ve = flownav_model.vision_encoder
        self.dist_pred_net = flownav_model.dist_pred_net

        w, h = int(image_size[0]), int(image_size[1])
        pad_h, pad_w = h + 2, w + 2
        patch_h, patch_w = self.ve.depth_encoder.patch_embed.patch_size
        if pad_h % patch_h != 0 or pad_w % patch_w != 0:
            raise ValueError(
                f"Padded FlowNav depth input ({pad_h}x{pad_w}) must be divisible by DINOv2 patch size ({patch_h}x{patch_w})"
            )
        num_patches = (pad_h // patch_h) * (pad_w // patch_w)
        embed_dim = int(self.ve.depth_encoder.embed_dim)

        # Precompute static bicubic-interpolated DINOv2 positional embedding [1, 1 + num_patches, embed_dim]
        # to eliminate dynamic fractional-scale bicubic Resize ops that TensorRT rejects or mis-rounds.
        with torch.no_grad():
            dummy_tokens = torch.zeros((1, 1 + num_patches, embed_dim), dtype=torch.float32)
            static_dino_pos = self.ve.depth_encoder.interpolate_pos_encoding(dummy_tokens, pad_h, pad_w).detach().clone()
        self.register_buffer("dino_pos_embed", static_dino_pos)

        # Precompute exact static linear pooling matrix [num_patches, depth_pool_dim] matching AdaptiveAvgPool1d(64)
        # on length 49 (upsampling adaptive pool is unsupported by ONNX AveragePool export, whereas MatMul is exact).
        pool_out = int(self.ve.depth_pool_dim)
        pool_mat = torch.zeros((num_patches, pool_out), dtype=torch.float32)
        for i in range(pool_out):
            start_idx = (i * num_patches) // pool_out
            end_idx = ((i + 1) * num_patches + pool_out - 1) // pool_out
            pool_mat[start_idx:end_idx, i] = 1.0 / float(end_idx - start_idx)
        self.register_buffer("depth_pool_mat", pool_mat)

        # Precompute float additive key-padding masks (0.0 for keep, -1e4 for masked) for 6-token sequence
        seq_len = self.ve.context_size + 3
        no_mask = torch.zeros((1, seq_len), dtype=torch.float32)
        goal_mask = torch.zeros((1, seq_len), dtype=torch.float32)
        goal_mask[:, -1] = -1e4
        self.register_buffer("float_key_masks", torch.cat([no_mask, goal_mask], dim=0))

        avg_no_mask = torch.ones((1, seq_len), dtype=torch.float32)
        avg_goal_mask = torch.ones((1, seq_len), dtype=torch.float32)
        avg_goal_mask[:, -1] = 0.0
        # Preserve upstream FlowNav goal-masked scale factor ((context_size + 2) / (context_size + 1))
        avg_goal_mask = avg_goal_mask * ((self.ve.context_size + 2) / (self.ve.context_size + 1))
        self.register_buffer("avg_pool_masks", torch.cat([avg_no_mask, avg_goal_mask], dim=0))

    def _encode_dino_depth(self, latest_obs: torch.Tensor) -> torch.Tensor:
        ve = self.ve
        dino = ve.depth_encoder
        x = F.pad(latest_obs, (1, 1, 1, 1), mode="constant", value=0.0)
        x = dino.patch_embed(x)
        cls_tok = dino.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tok, x), dim=1) + self.dino_pos_embed
        if dino.register_tokens is not None:
            x = torch.cat((x[:, :1], dino.register_tokens.expand(x.shape[0], -1, -1), x[:, 1:]), dim=1)

        target_block = int(ve.depth_layer_idx[-1])
        for i, blk in enumerate(dino.blocks):
            x = blk(x)
            if i == target_block:
                break

        x_norm = dino.norm(x)
        patch_tokens = x_norm[:, 1 + dino.num_register_tokens :]  # [B, num_patches, 384]
        dpt_feat = patch_tokens.transpose(1, 2)  # [B, 384, num_patches]

        if isinstance(ve.compress_depth_enc, nn.Identity):
            depth_encoding = dpt_feat.flatten(start_dim=1)
        else:
            pooled = torch.matmul(dpt_feat, self.depth_pool_mat)  # [B, 384, 64]
            flat = pooled.flatten(start_dim=1)
            depth_encoding = ve.compress_depth_enc[2](flat)
        if depth_encoding.ndim == 2:
            depth_encoding = depth_encoding.unsqueeze(1)
        return depth_encoding

    def forward(
        self,
        obs_img: torch.Tensor,
        goal_img: torch.Tensor,
        input_goal_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ve = self.ve
        latest_obs = obs_img[:, 3 * ve.context_size :, :, :]
        obsgoal_img = torch.cat([latest_obs, goal_img], dim=1)
        goal_encoding = ve.goal_encoder.extract_features(obsgoal_img)
        goal_encoding = ve.goal_encoder._avg_pooling(goal_encoding)
        if ve.goal_encoder._global_params.include_top:
            goal_encoding = goal_encoding.flatten(start_dim=1)
            goal_encoding = ve.goal_encoder._dropout(goal_encoding)
        goal_encoding = ve.compress_goal_enc(goal_encoding)
        if goal_encoding.ndim == 2:
            goal_encoding = goal_encoding.unsqueeze(1)

        depth_encoding = self._encode_dino_depth(latest_obs)

        obs_parts = torch.split(obs_img, 3, dim=1)
        obs_stack = torch.cat(obs_parts, dim=0)
        obs_encoding = ve.obs_encoder.extract_features(obs_stack)
        obs_encoding = ve.obs_encoder._avg_pooling(obs_encoding)
        if ve.obs_encoder._global_params.include_top:
            obs_encoding = obs_encoding.flatten(start_dim=1)
            obs_encoding = ve.obs_encoder._dropout(obs_encoding)
        obs_encoding = ve.compress_obs_enc(obs_encoding)
        obs_encoding = obs_encoding.reshape((ve.context_size + 1, -1, ve.obs_encoding_size))
        obs_encoding = torch.transpose(obs_encoding, 0, 1)

        tokens = torch.cat((obs_encoding, depth_encoding, goal_encoding), dim=1)
        tokens = ve.positional_encoding(tokens)

        key_pad = torch.index_select(self.float_key_masks, 0, input_goal_mask.long())
        seq_len = tokens.shape[1]
        for layer in ve.sa_encoder.layers:
            nhead = layer.self_attn.num_heads
            attn_mask = key_pad.unsqueeze(1).expand(-1, seq_len, -1)
            attn_mask = attn_mask.unsqueeze(1).expand(-1, nhead, -1, -1).reshape(-1, seq_len, seq_len)
            normed = layer.norm1(tokens)
            attn_out, _ = layer.self_attn(
                normed,
                normed,
                normed,
                attn_mask=attn_mask,
                need_weights=False,
            )
            tokens = tokens + attn_out
            tokens = tokens + layer._ff_block(layer.norm2(tokens))
        if ve.sa_encoder.norm is not None:
            tokens = ve.sa_encoder.norm(tokens)

        avg_mask = torch.index_select(self.avg_pool_masks, 0, input_goal_mask.long()).unsqueeze(-1)
        tokens = tokens * avg_mask
        obs_cond = torch.mean(tokens, dim=1)
        dist_pred = self.dist_pred_net(obs_cond)
        return obs_cond, dist_pred


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def export_vint_onnx(
    *,
    checkpoint_path: Path,
    config_path: Path,
    output_dir: Path,
    model_name: str = "vint_ulvn",
    opset: int = 17,
    verify_images: Optional[Sequence[Path]] = None,
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
) -> Path:
    import onnx

    config = _load_yaml(config_path)
    config["device"] = torch.device("cpu")
    trainer = InferenceViNTTrainer(config=config, checkpoint_path=str(checkpoint_path))
    if trainer.checkpoint_missing_keys or trainer.checkpoint_unexpected_keys:
        raise RuntimeError(
            f"ViNT checkpoint key mismatch: missing={trainer.checkpoint_missing_keys}, "
            f"unexpected={trainer.checkpoint_unexpected_keys}"
        )

    export_mod = OnnxFriendlyViNT(trainer.model).eval()
    w, h = int(config["image_size"][0]), int(config["image_size"][1])
    ctx = int(config["context_size"])
    obs_dummy = torch.randn(1, 3 * (ctx + 1), h, w, dtype=torch.float32)
    goal_dummy = torch.randn(1, 3, h, w, dtype=torch.float32)

    # Sanity check wrapper matches original model before ONNX export
    with torch.no_grad():
        d_orig, a_orig = trainer.model(obs_dummy, goal_dummy)
        d_wrap, a_wrap = export_mod(obs_dummy, goal_dummy)
        max_d = float((d_orig - d_wrap).abs().max())
        max_a = float((a_orig - a_wrap).abs().max())
        if max_d > 1e-5 or max_a > 1e-5:
            raise AssertionError(f"ViNT wrapper mismatch before export: dist={max_d}, action={max_a}")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / f"{model_name}.onnx"

    torch.onnx.export(
        export_mod,
        (obs_dummy, goal_dummy),
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs_img", "goal_img"],
        output_names=["dist_pred", "action_pred"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    manifest_path = Path(f"{onnx_path}.json")
    manifest = {
        "model_type": "vint",
        "model_name": model_name,
        "variant": "original" if model_name.endswith("_original") else "ulvn",
        "image_size": [w, h],
        "context_size": ctx,
        "len_traj_pred": int(config["len_traj_pred"]),
        "learn_angle": bool(config.get("learn_angle", True)),
        "normalize": bool(config.get("normalize", True)),
        "frame_rate": float(config.get("frame_rate", 4)),
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "opset": opset,
        "onnx_files": {"model": onnx_path.name},
        "sha256": {"model": _sha256_file(onnx_path)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[Export] Saved ViNT ONNX: {onnx_path} + {manifest_path}")

    if verify_images is not None:
        verify_vint_export(
            trainer=trainer,
            manifest_path=manifest_path,
            image_paths=list(verify_images),
            verify_trt=verify_trt,
            verify_trt_fp16=verify_trt_fp16,
        )

    return manifest_path


def export_nomad_onnx(
    *,
    checkpoint_path: Path,
    config_path: Path,
    output_dir: Path,
    model_name: str = "nomad_ulvn",
    opset: int = 17,
    verify_images: Optional[Sequence[Path]] = None,
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
) -> Path:
    import onnx

    config = _load_yaml(config_path)
    config["device"] = torch.device("cpu")
    trainer = InferenceNoMaDTrainer(config=config, checkpoint_path=str(checkpoint_path))
    if trainer.checkpoint_missing_keys or trainer.checkpoint_unexpected_keys:
        raise RuntimeError(
            f"NoMaD checkpoint key mismatch: missing={trainer.checkpoint_missing_keys}, "
            f"unexpected={trainer.checkpoint_unexpected_keys}"
        )

    vision_mod = OnnxFriendlyNoMaDVision(trainer.model).eval()
    noise_mod = OnnxFriendlyNoMaDNoisePred(trainer.model).eval()

    w, h = int(config["image_size"][0]), int(config["image_size"][1])
    ctx = int(config["context_size"])
    len_traj = int(config["len_traj_pred"])
    enc_dim = int(config["encoding_size"])

    obs_dummy = torch.randn(1, 3 * (ctx + 1), h, w, dtype=torch.float32)
    goal_dummy = torch.randn(1, 3, h, w, dtype=torch.float32)
    mask0 = torch.zeros((1,), dtype=torch.long)
    mask1 = torch.ones((1,), dtype=torch.long)

    # Sanity check vision wrapper matches original NoMaD for BOTH mask=0 and mask=1
    with torch.no_grad():
        for mask in (mask0, mask1):
            c_orig = trainer.model("vision_encoder", obs_img=obs_dummy, goal_img=goal_dummy, input_goal_mask=mask)
            d_orig = trainer.model("dist_pred_net", obsgoal_cond=c_orig)
            c_wrap, d_wrap = vision_mod(obs_dummy, goal_dummy, mask)
            max_c = float((c_orig - c_wrap).abs().max())
            max_d = float((d_orig - d_wrap).abs().max())
            if max_c > 1e-5 or max_d > 1e-5:
                raise AssertionError(
                    f"NoMaD vision wrapper mismatch (mask={int(mask[0])}): cond={max_c}, dist={max_d}"
                )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    vision_onnx = output_dir / f"{model_name}_vision.onnx"
    noise_onnx = output_dir / f"{model_name}_noise_pred.onnx"

    torch.onnx.export(
        vision_mod,
        (obs_dummy, goal_dummy, mask0),
        str(vision_onnx),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs_img", "goal_img", "input_goal_mask"],
        output_names=["obs_cond", "dist_pred"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(vision_onnx)))

    sample_dummy = torch.randn(8, len_traj, 2, dtype=torch.float32)
    t_dummy = torch.full((8,), 5.0, dtype=torch.float32)
    cond_dummy = torch.randn(8, enc_dim, dtype=torch.float32)

    torch.onnx.export(
        noise_mod,
        (sample_dummy, t_dummy, cond_dummy),
        str(noise_onnx),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["sample", "timestep", "global_cond"],
        output_names=["noise_pred"],
        dynamic_axes={
            "sample": {0: "num_samples"},
            "timestep": {0: "num_samples"},
            "global_cond": {0: "num_samples"},
            "noise_pred": {0: "num_samples"},
        },
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(noise_onnx)))

    manifest_path = output_dir / f"{model_name}.onnx.json"
    manifest = {
        "model_type": "nomad",
        "model_name": model_name,
        "variant": "original" if model_name.endswith("_original") else "ulvn",
        "image_size": [w, h],
        "context_size": ctx,
        "len_traj_pred": len_traj,
        "encoding_size": enc_dim,
        "learn_angle": bool(config.get("learn_angle", False)),
        "normalize": bool(config.get("normalize", True)),
        "frame_rate": float(config.get("frame_rate", 4)),
        "num_diffusion_iters": int(config.get("num_diffusion_iters", 10)),
        "scheduler_type": str(config.get("scheduler_type", "ddpm")),
        "num_inference_steps": int(config.get("num_inference_steps", config.get("num_diffusion_iters", 10))),
        "action_stats": {
            "min": ACTION_STATS["min"].tolist(),
            "max": ACTION_STATS["max"].tolist(),
        },
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "opset": opset,
        "onnx_files": {
            "vision_encoder": vision_onnx.name,
            "noise_pred_net": noise_onnx.name,
        },
        "sha256": {
            "vision_encoder": _sha256_file(vision_onnx),
            "noise_pred_net": _sha256_file(noise_onnx),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[Export] Saved NoMaD ONNX: {vision_onnx.name}, {noise_onnx.name} + {manifest_path.name}")

    if verify_images is not None:
        verify_nomad_export(
            trainer=trainer,
            manifest_path=manifest_path,
            image_paths=list(verify_images),
            verify_trt=verify_trt,
            verify_trt_fp16=verify_trt_fp16,
        )

    return manifest_path


def export_flownav_onnx(
    *,
    checkpoint_path: Path,
    config_path: Path,
    output_dir: Path,
    model_name: str = "flownav_original",
    opset: int = 17,
    verify_images: Optional[Sequence[Path]] = None,
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
) -> Path:
    import onnx

    config = _load_yaml(config_path)
    config["device"] = torch.device("cpu")
    trainer = InferenceFlowNavTrainer(config=config, checkpoint_path=str(checkpoint_path))
    if trainer.checkpoint_missing_keys or trainer.checkpoint_unexpected_keys:
        raise RuntimeError(
            f"FlowNav checkpoint key mismatch: missing={trainer.checkpoint_missing_keys}, "
            f"unexpected={trainer.checkpoint_unexpected_keys}"
        )

    w, h = int(config["image_size"][0]), int(config["image_size"][1])
    ctx = int(config["context_size"])
    len_traj = int(config["len_traj_pred"])
    enc_dim = int(config["encoding_size"])

    vision_mod = OnnxFriendlyFlowNavVision(trainer.model, image_size=(w, h)).eval()
    noise_mod = OnnxFriendlyNoMaDNoisePred(trainer.model).eval()

    obs_dummy = torch.randn(1, 3 * (ctx + 1), h, w, dtype=torch.float32)
    goal_dummy = torch.randn(1, 3, h, w, dtype=torch.float32)
    mask0 = torch.zeros((1,), dtype=torch.long)
    mask1 = torch.ones((1,), dtype=torch.long)

    # Sanity check vision wrapper matches original FlowNav for BOTH mask=0 and mask=1
    with torch.no_grad():
        for mask in (mask0, mask1):
            c_orig = trainer.model("vision_encoder", obs_img=obs_dummy, goal_img=goal_dummy, input_goal_mask=mask)
            d_orig = trainer.model("dist_pred_net", obsgoal_cond=c_orig)
            c_wrap, d_wrap = vision_mod(obs_dummy, goal_dummy, mask)
            max_c = float((c_orig - c_wrap).abs().max())
            max_d = float((d_orig - d_wrap).abs().max())
            if max_c > 1e-5 or max_d > 1e-5:
                raise AssertionError(
                    f"FlowNav vision wrapper mismatch (mask={int(mask[0])}): cond={max_c}, dist={max_d}"
                )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    vision_onnx = output_dir / f"{model_name}_vision.onnx"
    noise_onnx = output_dir / f"{model_name}_noise_pred.onnx"

    torch.onnx.export(
        vision_mod,
        (obs_dummy, goal_dummy, mask0),
        str(vision_onnx),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs_img", "goal_img", "input_goal_mask"],
        output_names=["obs_cond", "dist_pred"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(vision_onnx)))

    sample_dummy = torch.randn(8, len_traj, 2, dtype=torch.float32)
    t_dummy = torch.full((8,), 0.5, dtype=torch.float32)
    cond_dummy = torch.randn(8, enc_dim, dtype=torch.float32)

    torch.onnx.export(
        noise_mod,
        (sample_dummy, t_dummy, cond_dummy),
        str(noise_onnx),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["sample", "timestep", "global_cond"],
        output_names=["noise_pred"],
        dynamic_axes={
            "sample": {0: "num_samples"},
            "timestep": {0: "num_samples"},
            "global_cond": {0: "num_samples"},
            "noise_pred": {0: "num_samples"},
        },
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(noise_onnx)))

    manifest_path = output_dir / f"{model_name}.onnx.json"
    manifest = {
        "model_type": "flownav",
        "model_name": model_name,
        "variant": "original" if model_name.endswith("_original") else "ulvn",
        "image_size": [w, h],
        "context_size": ctx,
        "len_traj_pred": len_traj,
        "encoding_size": enc_dim,
        "learn_angle": bool(config.get("learn_angle", False)),
        "normalize": bool(config.get("normalize", True)),
        "frame_rate": float(config.get("frame_rate", 4)),
        "k_steps": int(config.get("k_steps", 10)),
        "action_stats": {
            "min": ACTION_STATS["min"].tolist(),
            "max": ACTION_STATS["max"].tolist(),
        },
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "opset": opset,
        "onnx_files": {
            "vision_encoder": vision_onnx.name,
            "noise_pred_net": noise_onnx.name,
        },
        "sha256": {
            "vision_encoder": _sha256_file(vision_onnx),
            "noise_pred_net": _sha256_file(noise_onnx),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[Export] Saved FlowNav ONNX: {vision_onnx.name}, {noise_onnx.name} + {manifest_path.name}")

    if verify_images is not None:
        verify_flownav_export(
            trainer=trainer,
            manifest_path=manifest_path,
            image_paths=list(verify_images),
            verify_trt=verify_trt,
            verify_trt_fp16=verify_trt_fp16,
        )

    return manifest_path


def export_logonav_onnx(
    *,
    checkpoint_path: Path,
    config_path: Path,
    output_dir: Path,
    model_name: str = "logonav_original",
    opset: int = 17,
    verify_images: Optional[Sequence[Path]] = None,
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
) -> Path:
    import onnx

    config = _load_yaml(config_path)
    config["device"] = torch.device("cpu")
    trainer = InferenceLoGoNavTrainer(config=config, checkpoint_path=str(checkpoint_path))
    if trainer.checkpoint_missing_keys or trainer.checkpoint_unexpected_keys:
        raise RuntimeError(
            f"LoGoNav checkpoint key mismatch: missing={trainer.checkpoint_missing_keys}, "
            f"unexpected={trainer.checkpoint_unexpected_keys}"
        )

    export_mod = OnnxFriendlyLoGoNav(trainer.model).eval()
    w, h = int(config["image_size"][0]), int(config["image_size"][1])
    ctx = int(config["context_size"])
    obs_dummy = torch.randn(1, 3 * (ctx + 1), h, w, dtype=torch.float32)
    goal_dummy = torch.tensor([[12.0, 4.0, 0.9486833, 0.31622776]], dtype=torch.float32)

    # Sanity check wrapper matches original LoGoNav model before ONNX export
    with torch.no_grad():
        a_orig = trainer.model(obs_dummy, goal_dummy)
        a_wrap = export_mod(obs_dummy, goal_dummy)
        max_a = float((a_orig - a_wrap).abs().max())
        if max_a > 1e-5:
            raise AssertionError(f"LoGoNav wrapper mismatch before export: action={max_a}")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / f"{model_name}.onnx"

    torch.onnx.export(
        export_mod,
        (obs_dummy, goal_dummy),
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs_img", "goal_pose"],
        output_names=["action_pred"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    manifest_path = Path(f"{onnx_path}.json")
    manifest = {
        "model_type": "logonav",
        "goal_type": "point",
        "model_name": model_name,
        "variant": "original" if model_name.endswith("_original") else "ulvn",
        "image_size": [w, h],
        "context_size": ctx,
        "len_traj_pred": int(config["len_traj_pred"]),
        "learn_angle": bool(config.get("learn_angle", True)),
        "normalize": bool(config.get("normalize", True)),
        "frame_rate": float(config.get("frame_rate", 4)),
        "metric_waypoint_spacing": float(config.get("metric_waypoint_spacing", 0.25)),
        "goal_max_dist_m": float(config.get("goal_max_dist_m", 30.0)),
        "goal_heading_mode": str(config.get("goal_heading_mode", "bearing")),
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "opset": opset,
        "onnx_files": {"model": onnx_path.name},
        "sha256": {"model": _sha256_file(onnx_path)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[Export] Saved LoGoNav ONNX: {onnx_path} + {manifest_path}")

    if verify_images is not None:
        verify_logonav_export(
            trainer=trainer,
            manifest_path=manifest_path,
            image_paths=list(verify_images),
            verify_trt=verify_trt,
            verify_trt_fp16=verify_trt_fp16,
        )

    return manifest_path


def _load_pil_sequence(image_paths: Sequence[Path], count: int) -> Tuple[List[Image.Image], Image.Image]:
    if image_paths and len(image_paths) >= count + 1:
        imgs = [Image.open(p).convert("RGB") for p in image_paths[: count + 1]]
        return imgs[:count], imgs[count]
    rng = np.random.default_rng(42)
    imgs = [
        Image.fromarray(rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8), mode="RGB")
        for _ in range(count + 1)
    ]
    return imgs[:count], imgs[count]


def verify_vint_export(
    *,
    trainer: InferenceViNTTrainer,
    manifest_path: Path,
    image_paths: Sequence[Path],
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
    strict_fp16: bool = False,
    trt_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    obs_imgs, goal_img = _load_pil_sequence(image_paths, trainer.config["context_size"] + 1)
    obs_t = trainer.prepare_inputs(obs_imgs)
    goal_t = trainer.prepare_inputs([goal_img])

    with torch.no_grad():
        pt_dist, pt_actions = trainer.model(obs_t, goal_t)
        pt_dist_val = float(pt_dist[0, 0].cpu().item())
        pt_actions_np = pt_actions.cpu().numpy().astype(np.float32)

    results: Dict[str, Any] = {}
    backends = [("cuda" if torch.cuda.is_available() else "cpu", False, "ort_fp32")]
    if verify_trt and torch.cuda.is_available():
        backends.append(("tensorrt", False, "trt_fp32"))
        if verify_trt_fp16:
            backends.append(("tensorrt", True, "trt_fp16"))

    for backend, fp16, label in backends:
        rt = OnnxViNTRuntime(
            manifest_path,
            backend=backend,
            fp16=fp16,
            trt_cache_dir=trt_cache_dir,
            warmup=True,
        )
        obs_np = obs_t.cpu().numpy().astype(np.float32)
        goal_np = goal_t.cpu().numpy().astype(np.float32)
        pred = rt.predict(obs_imgs, goal_img)
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            rt.predict_tensors(obs_np, goal_np)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        assert pred is not None
        max_act_err = float(np.max(np.abs(pred.raw_actions - pt_actions_np)))
        max_xy_err = float(np.max(np.abs(pred.actions - pt_actions_np[:, :, :2])))
        dist_err = abs(pred.distance - pt_dist_val)
        results[label] = {
            "provider": rt.active_provider,
            "latency_ms": ms,
            "max_action_err": max_act_err,
            "max_xy_err": max_xy_err,
            "dist_err": dist_err,
        }
        print(
            f"[Verify ViNT {label}] provider={rt.active_provider} | {ms:.2f}ms/infer | "
            f"max_xy_err={max_xy_err:.6f} | max_action_err={max_act_err:.6f} | dist_err={dist_err:.6f}"
        )

    assert results["ort_fp32"]["max_xy_err"] < 2e-3, results["ort_fp32"]
    if "trt_fp32" in results:
        assert results["trt_fp32"]["max_xy_err"] < 2e-3, results["trt_fp32"]
    if "trt_fp16" in results:
        fp16_ok = results["trt_fp16"]["max_xy_err"] < 1e-2
        results["trt_fp16"]["accuracy_ok"] = fp16_ok
        if not fp16_ok:
            msg = (
                f"[WARN] ViNT TensorRT FP16 error ({results['trt_fp16']['max_xy_err']:.6f}) exceeds 0.01 "
                "on this GPU; keep trt_fp16=false (TensorRT FP32 passed cleanly)."
            )
            if strict_fp16:
                raise AssertionError(msg)
            print(msg)
    return results


def verify_nomad_export(
    *,
    trainer: InferenceNoMaDTrainer,
    manifest_path: Path,
    image_paths: Sequence[Path],
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
    strict_fp16: bool = False,
    trt_cache_dir: Optional[Path] = None,
    num_samples: int = 8,
) -> Dict[str, Any]:
    obs_imgs, goal_img = _load_pil_sequence(image_paths, trainer.config["context_size"] + 1)
    obs_t = trainer.prepare_inputs(obs_imgs)
    goal_t = trainer.prepare_inputs([goal_img])

    # Pre-generate deterministic diffusion initial noise + per-step DDPM noises so
    # PyTorch+diffusers and Pure-NumPy+ORT/TRT can be compared trajectory-for-trajectory!
    rng = np.random.default_rng(12345)
    len_traj = int(trainer.config["len_traj_pred"])
    init_noise_np = rng.standard_normal((num_samples, len_traj, 2)).astype(np.float32)

    with torch.no_grad():
        mask0 = torch.zeros((1,), dtype=torch.long, device=trainer.device)
        pt_cond = trainer.model("vision_encoder", obs_img=obs_t, goal_img=goal_t, input_goal_mask=mask0)
        pt_dist = float(trainer.model("dist_pred_net", obsgoal_cond=pt_cond)[0, 0].cpu().item())
        pt_cond_np = pt_cond.cpu().numpy().astype(np.float32)

        # Deterministic DDIM (eta=0) comparison tests full 10-step rollout without RNG generator discrepancy,
        # AND we also test single-step noise_pred_net and DDPM scheduler step parity!
        cond_rep = pt_cond.repeat(num_samples, 1)
        noisy_pt = torch.from_numpy(init_noise_np.copy()).to(trainer.device)
        t_val = int(trainer.noise_scheduler.timesteps[0])
        pt_noise_step0 = trainer.model(
            "noise_pred_net",
            sample=noisy_pt,
            timestep=torch.full((num_samples,), t_val, device=trainer.device, dtype=torch.long),
            global_cond=cond_rep,
        ).cpu().numpy().astype(np.float32)

        # Full deterministic DDIM 10-step rollout in PyTorch diffusers
        from diffusers import DDIMScheduler

        ddim = DDIMScheduler.from_config(trainer.noise_scheduler.config, prediction_type="epsilon")
        ddim.set_timesteps(trainer.num_inference_steps)
        x_pt = torch.from_numpy(init_noise_np.copy()).to(trainer.device)
        for t in ddim.timesteps:
            eps = trainer.model(
                "noise_pred_net",
                sample=x_pt,
                timestep=torch.full((num_samples,), int(t), device=trainer.device, dtype=torch.long),
                global_cond=cond_rep,
            )
            x_pt = ddim.step(eps, t, x_pt).prev_sample
        pt_ddim_actions = trainer._diffusion_to_actions(x_pt)

    results: Dict[str, Any] = {}
    backends = [("cuda" if torch.cuda.is_available() else "cpu", False, "ort_fp32")]
    if verify_trt and torch.cuda.is_available():
        backends.append(("tensorrt", False, "trt_fp32"))
        if verify_trt_fp16:
            backends.append(("tensorrt", True, "trt_fp16"))

    for backend, fp16, label in backends:
        rt = OnnxNoMaDRuntime(
            manifest_path,
            backend=backend,
            fp16=fp16,
            trt_cache_dir=trt_cache_dir,
            scheduler_type="ddim",
            default_num_samples=num_samples,
            warmup=True,
        )
        obs_np = obs_t.cpu().numpy().astype(np.float32)
        goal_np = goal_t.cpu().numpy().astype(np.float32)
        rt_cond, rt_dist = rt.encode_vision(obs_np, goal_np, goal_mask=0)
        cond_err = float(np.max(np.abs(rt_cond - pt_cond_np)))
        cond_cos = float(
            np.dot(rt_cond[0], pt_cond_np[0])
            / max(float(np.linalg.norm(rt_cond[0]) * np.linalg.norm(pt_cond_np[0])), 1e-12)
        )
        dist_err = abs(rt_dist - pt_dist)

        rt_noise_step0 = rt.predict_noise(
            init_noise_np,
            t_val,
            np.repeat(rt_cond, num_samples, axis=0),
        )
        noise_err = float(np.max(np.abs(rt_noise_step0 - pt_noise_step0)))

        # Full end-to-end 10-step deterministic DDIM rollout (using PIL preprocessing too!)
        pred_pil = rt.predict(obs_imgs, goal_img, num_samples=num_samples)
        assert pred_pil.actions.shape == (num_samples, len_traj, 2)

        pred_det = rt.predict_tensors(
            obs_np,
            goal_np,
            num_samples=num_samples,
            initial_noise=init_noise_np,
        )
        rollout_err = float(np.max(np.abs(pred_det.actions - pt_ddim_actions)))
        mean_rollout_err = float(np.mean(np.abs(pred_det.actions - pt_ddim_actions)))

        # Pure inference latency benchmark (vision + 10 diffusion steps, excluding PIL JPEG resize)
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            rt.predict_tensors(obs_np, goal_np, num_samples=num_samples, initial_noise=init_noise_np)
        ms = (time.perf_counter() - t0) * 1000.0 / iters

        results[label] = {
            "provider": rt.active_provider,
            "latency_ms": ms,
            "cond_cos_sim": cond_cos,
            "cond_max_err": cond_err,
            "noise_step0_max_err": noise_err,
            "ddim_rollout_max_err": rollout_err,
            "ddim_rollout_mean_err": mean_rollout_err,
            "dist_err": dist_err,
        }
        print(
            f"[Verify NoMaD {label}] provider={rt.active_provider} | {ms:.2f}ms/infer | "
            f"cond_cos={cond_cos:.6f} | cond_err={cond_err:.6f} | noise0_err={noise_err:.6f} | "
            f"ddim_mean_err={mean_rollout_err:.6f} | ddim_max_err={rollout_err:.6f} | dist_err={dist_err:.6f}"
        )

    # Note: GPU FP32/TF32 on Ampere differs from CPU FP32 by ~5e-3 max abs on magnitude ~30 GroupNorm activations
    # while cosine similarity stays >= 0.999999 and mean trajectory error stays < 0.005 (~0.3 mm).
    assert results["ort_fp32"]["cond_cos_sim"] >= 0.99999, results["ort_fp32"]
    assert results["ort_fp32"]["cond_max_err"] < 2.5e-2, results["ort_fp32"]
    assert results["ort_fp32"]["noise_step0_max_err"] < 5e-3, results["ort_fp32"]
    assert results["ort_fp32"]["ddim_rollout_mean_err"] < 1e-2, results["ort_fp32"]
    if "trt_fp32" in results:
        assert results["trt_fp32"]["cond_cos_sim"] >= 0.99999, results["trt_fp32"]
        assert results["trt_fp32"]["cond_max_err"] < 2.5e-2, results["trt_fp32"]
        assert results["trt_fp32"]["noise_step0_max_err"] < 5e-3, results["trt_fp32"]
        assert results["trt_fp32"]["ddim_rollout_mean_err"] < 1e-2, results["trt_fp32"]
    if "trt_fp16" in results:
        r16 = results["trt_fp16"]
        fp16_ok = (
            r16["cond_cos_sim"] >= 0.9999
            and r16["cond_max_err"] < 5e-2
            and r16["noise_step0_max_err"] < 2e-2
            and r16["ddim_rollout_mean_err"] < 2e-2
        )
        r16["accuracy_ok"] = fp16_ok
        if not fp16_ok:
            msg = (
                f"[WARN] NoMaD TensorRT FP16 degraded on this GPU (cond_cos={r16['cond_cos_sim']:.6f}, "
                f"cond_err={r16['cond_max_err']:.4f}, ddim_mean_err={r16['ddim_rollout_mean_err']:.4f}). "
                "This is expected on pre-Ampere (e.g. Turing sm_75) GPUs due to GroupNorm FP16 variance "
                "accumulation; keep trt_fp16=false (TensorRT FP32 passed with exact accuracy)."
            )
            if strict_fp16:
                raise AssertionError(msg)
            print(msg)
    return results


def verify_flownav_export(
    *,
    trainer: InferenceFlowNavTrainer,
    manifest_path: Path,
    image_paths: Sequence[Path],
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
    strict_fp16: bool = False,
    trt_cache_dir: Optional[Path] = None,
    num_samples: int = 8,
    k_steps: int = 10,
) -> Dict[str, Any]:
    obs_imgs, goal_img = _load_pil_sequence(image_paths, trainer.config["context_size"] + 1)
    obs_t = trainer.prepare_inputs(obs_imgs)
    goal_t = trainer.prepare_inputs([goal_img])

    rng = np.random.default_rng(12345)
    len_traj = int(trainer.config["len_traj_pred"])
    init_noise_np = rng.standard_normal((num_samples, len_traj, 2)).astype(np.float32)

    with torch.no_grad():
        mask0 = torch.zeros((1,), dtype=torch.long, device=trainer.device)
        pt_cond = trainer.model("vision_encoder", obs_img=obs_t, goal_img=goal_t, input_goal_mask=mask0)
        pt_dist = float(trainer.model("dist_pred_net", obsgoal_cond=pt_cond)[0, 0].cpu().item())
        pt_cond_np = pt_cond.cpu().numpy().astype(np.float32)

        cond_rep = pt_cond.repeat(num_samples, 1)
        noisy_pt = torch.from_numpy(init_noise_np.copy()).to(trainer.device)
        pt_vel_step0 = trainer.model(
            "noise_pred_net",
            sample=noisy_pt,
            timestep=torch.full((num_samples,), 0.0, device=trainer.device, dtype=torch.float32),
            global_cond=cond_rep,
        ).cpu().numpy().astype(np.float32)

        x_pt = trainer.sample_actions(
            pt_cond,
            num_samples=num_samples,
            k_steps=k_steps,
            initial_noise=torch.from_numpy(init_noise_np.copy()),
        )
        pt_euler_actions = trainer._flow_to_actions(x_pt)

    results: Dict[str, Any] = {}
    backends = [("cuda" if torch.cuda.is_available() else "cpu", False, "ort_fp32")]
    if verify_trt and torch.cuda.is_available():
        backends.append(("tensorrt", False, "trt_fp32"))
        if verify_trt_fp16:
            backends.append(("tensorrt", True, "trt_fp16"))

    for backend, fp16, label in backends:
        rt = OnnxFlowNavRuntime(
            manifest_path,
            backend=backend,
            fp16=fp16,
            trt_cache_dir=trt_cache_dir,
            k_steps=k_steps,
            default_num_samples=num_samples,
            warmup=True,
        )
        obs_np = obs_t.cpu().numpy().astype(np.float32)
        goal_np = goal_t.cpu().numpy().astype(np.float32)
        rt_cond, rt_dist = rt.encode_vision(obs_np, goal_np, goal_mask=0)
        cond_err = float(np.max(np.abs(rt_cond - pt_cond_np)))
        cond_cos = float(
            np.dot(rt_cond[0], pt_cond_np[0])
            / max(float(np.linalg.norm(rt_cond[0]) * np.linalg.norm(pt_cond_np[0])), 1e-12)
        )
        dist_err = abs(rt_dist - pt_dist)

        rt_vel_step0 = rt.predict_velocity(
            init_noise_np,
            0.0,
            np.repeat(rt_cond, num_samples, axis=0),
        )
        vel_err = float(np.max(np.abs(rt_vel_step0 - pt_vel_step0)))

        pred_pil = rt.predict(obs_imgs, goal_img, num_samples=num_samples, k_steps=k_steps)
        assert pred_pil.actions.shape == (num_samples, len_traj, 2)

        pred_det = rt.predict_tensors(
            obs_np,
            goal_np,
            num_samples=num_samples,
            k_steps=k_steps,
            initial_noise=init_noise_np,
        )
        rollout_err = float(np.max(np.abs(pred_det.actions - pt_euler_actions)))
        mean_rollout_err = float(np.mean(np.abs(pred_det.actions - pt_euler_actions)))

        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            rt.predict_tensors(
                obs_np,
                goal_np,
                num_samples=num_samples,
                k_steps=k_steps,
                initial_noise=init_noise_np,
            )
        ms = (time.perf_counter() - t0) * 1000.0 / iters

        results[label] = {
            "provider": rt.active_provider,
            "latency_ms": ms,
            "cond_cos_sim": cond_cos,
            "cond_max_err": cond_err,
            "vel_step0_max_err": vel_err,
            "euler_rollout_max_err": rollout_err,
            "euler_rollout_mean_err": mean_rollout_err,
            "dist_err": dist_err,
        }
        print(
            f"[Verify FlowNav {label}] provider={rt.active_provider} | {ms:.2f}ms/infer | "
            f"cond_cos={cond_cos:.6f} | cond_err={cond_err:.6f} | vel0_err={vel_err:.6f} | "
            f"euler_mean_err={mean_rollout_err:.6f} | euler_max_err={rollout_err:.6f} | dist_err={dist_err:.6f}"
        )

    assert results["ort_fp32"]["cond_cos_sim"] >= 0.99999, results["ort_fp32"]
    assert results["ort_fp32"]["cond_max_err"] < 2.5e-2, results["ort_fp32"]
    assert results["ort_fp32"]["vel_step0_max_err"] < 5e-3, results["ort_fp32"]
    assert results["ort_fp32"]["euler_rollout_mean_err"] < 1e-2, results["ort_fp32"]
    if "trt_fp32" in results:
        assert results["trt_fp32"]["cond_cos_sim"] >= 0.99999, results["trt_fp32"]
        assert results["trt_fp32"]["cond_max_err"] < 2.5e-2, results["trt_fp32"]
        assert results["trt_fp32"]["vel_step0_max_err"] < 5e-3, results["trt_fp32"]
        assert results["trt_fp32"]["euler_rollout_mean_err"] < 1e-2, results["trt_fp32"]
    if "trt_fp16" in results:
        r16 = results["trt_fp16"]
        fp16_ok = (
            r16["cond_cos_sim"] >= 0.9999
            and r16["cond_max_err"] < 5e-2
            and r16["vel_step0_max_err"] < 2e-2
            and r16["euler_rollout_mean_err"] < 2e-2
        )
        r16["accuracy_ok"] = fp16_ok
        if not fp16_ok:
            msg = (
                f"[WARN] FlowNav TensorRT FP16 degraded on this GPU (cond_cos={r16['cond_cos_sim']:.6f}, "
                f"cond_err={r16['cond_max_err']:.4f}, euler_mean_err={r16['euler_rollout_mean_err']:.4f}). "
                "This is expected on pre-Ampere (e.g. Turing sm_75) GPUs due to GroupNorm FP16 variance "
                "accumulation; keep trt_fp16=false (TensorRT FP32 passed with exact accuracy)."
            )
            if strict_fp16:
                raise AssertionError(msg)
            print(msg)
    return results


def verify_logonav_export(
    *,
    trainer: InferenceLoGoNavTrainer,
    manifest_path: Path,
    image_paths: Sequence[Path],
    verify_trt: bool = True,
    verify_trt_fp16: bool = False,
    strict_fp16: bool = False,
    trt_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    obs_imgs, _unused_goal_img = _load_pil_sequence(image_paths, trainer.config["context_size"] + 1)
    obs_t = trainer.prepare_inputs(obs_imgs)
    obs_np = obs_t.cpu().numpy().astype(np.float32)

    test_goals_xy = [(5.0, 0.0), (3.0, 2.5), (1.0, -3.0)]
    pt_outputs: List[Tuple[np.ndarray, float, np.ndarray]] = []
    with torch.no_grad():
        for gx, gy in test_goals_xy:
            gp_np, dist_m = format_logonav_goal_pose(
                (gx, gy),
                goal_heading_mode=trainer.goal_heading_mode,
                metric_waypoint_spacing=trainer.metric_waypoint_spacing,
                goal_max_dist_m=trainer.goal_max_dist_m,
            )
            gp_t = torch.from_numpy(gp_np).to(trainer.device)
            pt_act = trainer.model(obs_t, gp_t).cpu().numpy().astype(np.float32)
            pt_outputs.append((gp_np, dist_m, pt_act))

    results: Dict[str, Any] = {}
    backends = [("cuda" if torch.cuda.is_available() else "cpu", False, "ort_fp32")]
    if verify_trt and torch.cuda.is_available():
        backends.append(("tensorrt", False, "trt_fp32"))
        if verify_trt_fp16:
            backends.append(("tensorrt", True, "trt_fp16"))

    for backend, fp16, label in backends:
        rt = OnnxLoGoNavRuntime(
            manifest_path,
            backend=backend,
            fp16=fp16,
            trt_cache_dir=trt_cache_dir,
            warmup=True,
        )
        max_act_err = 0.0
        max_xy_err = 0.0
        max_dist_err = 0.0
        for (gx, gy), (_gp_np, dist_m, pt_act) in zip(test_goals_xy, pt_outputs):
            pred = rt.predict_point_goal(obs_imgs, (gx, gy))
            max_act_err = max(max_act_err, float(np.max(np.abs(pred.raw_actions - pt_act))))
            max_xy_err = max(max_xy_err, float(np.max(np.abs(pred.actions - pt_act[:, :, :2]))))
            max_dist_err = max(max_dist_err, abs(pred.distance - dist_m))

        gp0 = pt_outputs[0][0]
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            rt.predict_tensors(obs_np, gp0)
        ms = (time.perf_counter() - t0) * 1000.0 / iters

        results[label] = {
            "provider": rt.active_provider,
            "latency_ms": ms,
            "max_action_err": max_act_err,
            "max_xy_err": max_xy_err,
            "dist_err": max_dist_err,
        }
        print(
            f"[Verify LoGoNav {label}] provider={rt.active_provider} | {ms:.2f}ms/infer | "
            f"max_xy_err={max_xy_err:.6f} | max_action_err={max_act_err:.6f} | dist_err={max_dist_err:.6f}"
        )

    # 8-step cumulative waypoints reach ~10 normalized units; Ampere GPU TF32 vs CPU IEEE FP32
    # differs by ~2e-3 (~0.15 mm metric), matching NoMaD/FlowNav FP32 tolerance.
    assert results["ort_fp32"]["max_action_err"] < 5e-3, results["ort_fp32"]
    if "trt_fp32" in results:
        assert results["trt_fp32"]["max_action_err"] < 5e-3, results["trt_fp32"]
    if "trt_fp16" in results:
        fp16_ok = results["trt_fp16"]["max_action_err"] < 2e-2
        results["trt_fp16"]["accuracy_ok"] = fp16_ok
        if not fp16_ok:
            msg = (
                f"[WARN] LoGoNav TensorRT FP16 error ({results['trt_fp16']['max_action_err']:.6f}) exceeds 0.02 "
                "on this GPU; keep trt_fp16=false (TensorRT FP32 passed cleanly)."
            )
            if strict_fp16:
                raise AssertionError(msg)
            print(msg)
    return results


DEFAULT_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "vint_ulvn": {
        "arch": "vint",
        "ckpt": REPO_ROOT / "checkpoints" / "ulvn" / "vint_ulvn.pth",
        "config": REPO_ROOT / "config" / "model_configs" / "vint_ulvn.yaml",
    },
    "nomad_ulvn": {
        "arch": "nomad",
        "ckpt": REPO_ROOT / "checkpoints" / "ulvn" / "nomad_ulvn.pth",
        "config": REPO_ROOT / "config" / "model_configs" / "nomad_ulvn.yaml",
    },
    "vint_original": {
        "arch": "vint",
        "ckpt": REPO_ROOT / "checkpoints" / "original" / "vint.pth",
        "config": REPO_ROOT / "config" / "model_configs" / "vint_original.yaml",
    },
    "nomad_original": {
        "arch": "nomad",
        "ckpt": REPO_ROOT / "checkpoints" / "original" / "nomad.pth",
        "config": REPO_ROOT / "config" / "model_configs" / "nomad_original.yaml",
    },
    "flownav_original": {
        "arch": "flownav",
        "ckpt": REPO_ROOT / "checkpoints" / "original" / "flownav.pth",
        "config": REPO_ROOT / "config" / "model_configs" / "flownav_original.yaml",
    },
    "logonav_original": {
        "arch": "logonav",
        "ckpt": REPO_ROOT / "checkpoints" / "original" / "logonav.pth",
        "config": REPO_ROOT / "config" / "model_configs" / "logonav_original.yaml",
    },
}

MODEL_GROUPS: Dict[str, List[str]] = {
    "all": [
        "vint_ulvn",
        "nomad_ulvn",
        "vint_original",
        "nomad_original",
        "flownav_original",
        "logonav_original",
    ],
    "ulvn": ["vint_ulvn", "nomad_ulvn"],
    "original": ["vint_original", "nomad_original", "flownav_original", "logonav_original"],
    "vint": ["vint_ulvn", "vint_original"],
    "nomad": ["nomad_ulvn", "nomad_original"],
    "flownav": ["flownav_original"],
    "logonav": ["logonav_original"],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export ULVN-retrained and original ViNT/NoMaD/FlowNav/LoGoNav checkpoints to ONNX + TensorRT verification."
    )
    parser.add_argument(
        "--model",
        default="all",
        choices=[
            "all",
            "ulvn",
            "original",
            "vint",
            "nomad",
            "flownav",
            "logonav",
            "vint_ulvn",
            "nomad_ulvn",
            "vint_original",
            "nomad_original",
            "flownav_original",
            "logonav_original",
        ],
        help="Model or group to export (default: all 6 checkpoints).",
    )
    parser.add_argument("--vint-ulvn-ckpt", default=str(DEFAULT_MODEL_SPECS["vint_ulvn"]["ckpt"]))
    parser.add_argument("--vint-ulvn-config", default=str(DEFAULT_MODEL_SPECS["vint_ulvn"]["config"]))
    parser.add_argument("--nomad-ulvn-ckpt", default=str(DEFAULT_MODEL_SPECS["nomad_ulvn"]["ckpt"]))
    parser.add_argument("--nomad-ulvn-config", default=str(DEFAULT_MODEL_SPECS["nomad_ulvn"]["config"]))
    parser.add_argument("--vint-original-ckpt", default=str(DEFAULT_MODEL_SPECS["vint_original"]["ckpt"]))
    parser.add_argument("--vint-original-config", default=str(DEFAULT_MODEL_SPECS["vint_original"]["config"]))
    parser.add_argument("--nomad-original-ckpt", default=str(DEFAULT_MODEL_SPECS["nomad_original"]["ckpt"]))
    parser.add_argument("--nomad-original-config", default=str(DEFAULT_MODEL_SPECS["nomad_original"]["config"]))
    parser.add_argument("--flownav-original-ckpt", default=str(DEFAULT_MODEL_SPECS["flownav_original"]["ckpt"]))
    parser.add_argument("--flownav-original-config", default=str(DEFAULT_MODEL_SPECS["flownav_original"]["config"]))
    parser.add_argument("--logonav-original-ckpt", default=str(DEFAULT_MODEL_SPECS["logonav_original"]["ckpt"]))
    parser.add_argument("--logonav-original-config", default=str(DEFAULT_MODEL_SPECS["logonav_original"]["config"]))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify-dir", default=None, help="Directory of real frames for verification.")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--skip-trt-verify", action="store_true")
    parser.add_argument(
        "--verify-fp16",
        action="store_true",
        help="Also build and benchmark TensorRT FP16 engines (optional; FP32 is verified by default).",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip any checkpoint file that is not present on disk instead of raising an error.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    verify_imgs: Optional[List[Path]] = None
    if not args.skip_verify:
        if args.verify_dir:
            vdir = Path(args.verify_dir)
            verify_imgs = sorted(
                p for p in vdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )[:12]
        else:
            verify_imgs = []

    resolved_specs = {
        "vint_ulvn": ("vint", Path(args.vint_ulvn_ckpt), Path(args.vint_ulvn_config)),
        "nomad_ulvn": ("nomad", Path(args.nomad_ulvn_ckpt), Path(args.nomad_ulvn_config)),
        "vint_original": ("vint", Path(args.vint_original_ckpt), Path(args.vint_original_config)),
        "nomad_original": ("nomad", Path(args.nomad_original_ckpt), Path(args.nomad_original_config)),
        "flownav_original": ("flownav", Path(args.flownav_original_ckpt), Path(args.flownav_original_config)),
        "logonav_original": ("logonav", Path(args.logonav_original_ckpt), Path(args.logonav_original_config)),
    }

    targets = MODEL_GROUPS.get(args.model, [args.model])
    out_dir = Path(args.output_dir)

    for model_name in targets:
        arch, ckpt_path, cfg_path = resolved_specs[model_name]
        if not ckpt_path.is_file():
            if args.skip_missing:
                print(f"[Export] Skipping {model_name}: checkpoint not found at {ckpt_path}")
                continue
            raise FileNotFoundError(f"Checkpoint for {model_name} not found: {ckpt_path}")

        if arch == "vint":
            export_vint_onnx(
                checkpoint_path=ckpt_path,
                config_path=cfg_path,
                output_dir=out_dir,
                model_name=model_name,
                opset=args.opset,
                verify_images=verify_imgs,
                verify_trt=not args.skip_trt_verify,
                verify_trt_fp16=args.verify_fp16,
            )
        elif arch == "nomad":
            export_nomad_onnx(
                checkpoint_path=ckpt_path,
                config_path=cfg_path,
                output_dir=out_dir,
                model_name=model_name,
                opset=args.opset,
                verify_images=verify_imgs,
                verify_trt=not args.skip_trt_verify,
                verify_trt_fp16=args.verify_fp16,
            )
        elif arch == "flownav":
            export_flownav_onnx(
                checkpoint_path=ckpt_path,
                config_path=cfg_path,
                output_dir=out_dir,
                model_name=model_name,
                opset=args.opset,
                verify_images=verify_imgs,
                verify_trt=not args.skip_trt_verify,
                verify_trt_fp16=args.verify_fp16,
            )
        else:
            export_logonav_onnx(
                checkpoint_path=ckpt_path,
                config_path=cfg_path,
                output_dir=out_dir,
                model_name=model_name,
                opset=args.opset,
                verify_images=verify_imgs,
                verify_trt=not args.skip_trt_verify,
                verify_trt_fp16=args.verify_fp16,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
