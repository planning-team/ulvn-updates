"""FlowNav vision + monocular depth-prior encoder (Depth-Anything-V2 DINOv2 + EfficientNet-B0)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet

from vint_train.models.nomad.nomad_vint import replace_bn_with_gn
from vint_train.models.vint.self_attention import PositionalEncoding
from .dinov2 import DINOv2


DEFAULT_DEPTH_CFG: Dict[str, Any] = {
    "depth_encoder": "vits",
    "dino_layer_idx": {"vits": [2, 5, 8, 11]},
    "pool_dim": 64,
    "out_dim": {"vits": 384},
}


class FlowNav_ViNT(nn.Module):
    """FlowNav vision encoder fusing EfficientNet-B0 RGB context/goal tokens with a frozen DINOv2 depth token."""

    def __init__(
        self,
        context_size: int = 3,
        obs_encoder: str = "efficientnet-b0",
        obs_encoding_size: int = 256,
        mha_num_attention_heads: int = 4,
        mha_num_attention_layers: int = 4,
        mha_ff_dim_factor: int = 4,
        depth_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.obs_encoding_size = int(obs_encoding_size)
        self.goal_encoding_size = int(obs_encoding_size)
        self.context_size = int(context_size)
        self.depth_cfg = dict(depth_cfg or DEFAULT_DEPTH_CFG)

        if obs_encoder.split("-")[0] != "efficientnet":
            raise NotImplementedError("FlowNav_ViNT supports efficientnet observation encoders.")
        self.obs_encoder = replace_bn_with_gn(EfficientNet.from_name(obs_encoder, in_channels=3))
        self.num_obs_features = self.obs_encoder._fc.in_features
        self.obs_encoder_type = "efficientnet"

        self.goal_encoder = replace_bn_with_gn(EfficientNet.from_name("efficientnet-b0", in_channels=6))
        self.num_goal_features = self.goal_encoder._fc.in_features

        self.compress_obs_enc = (
            nn.Linear(self.num_obs_features, self.obs_encoding_size)
            if self.num_obs_features != self.obs_encoding_size
            else nn.Identity()
        )
        self.compress_goal_enc = (
            nn.Linear(self.num_goal_features, self.goal_encoding_size)
            if self.num_goal_features != self.goal_encoding_size
            else nn.Identity()
        )

        self.depth_enc_str = str(self.depth_cfg["depth_encoder"])
        self.depth_encoder = DINOv2(model_name=self.depth_enc_str)
        for param in self.depth_encoder.parameters():
            param.requires_grad = False
        self.depth_layer_idx = list(self.depth_cfg["dino_layer_idx"][self.depth_enc_str])
        self.depth_pool_dim = int(self.depth_cfg["pool_dim"])
        self.depth_enc_dim = int(self.depth_cfg["out_dim"][self.depth_enc_str])
        self.num_depth_features = self.depth_enc_dim * self.depth_pool_dim
        if self.num_depth_features != self.goal_encoding_size:
            self.compress_depth_enc = nn.Sequential(
                nn.AdaptiveAvgPool1d(self.depth_pool_dim),
                nn.Flatten(),
                nn.Linear(self.num_depth_features, self.goal_encoding_size),
            )
        else:
            self.compress_depth_enc = nn.Identity()

        mask_size = self.context_size + 3
        self.positional_encoding = PositionalEncoding(self.obs_encoding_size, max_seq_len=mask_size)
        self.sa_layer = nn.TransformerEncoderLayer(
            d_model=self.obs_encoding_size,
            nhead=mha_num_attention_heads,
            dim_feedforward=mha_ff_dim_factor * self.obs_encoding_size,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.sa_encoder = nn.TransformerEncoder(
            self.sa_layer,
            num_layers=mha_num_attention_layers,
            enable_nested_tensor=False,
        )

        goal_mask = torch.zeros((1, mask_size), dtype=torch.bool)
        goal_mask[:, -1] = True
        no_mask = torch.zeros((1, mask_size), dtype=torch.bool)
        self.register_buffer("all_masks", torch.cat([no_mask, goal_mask], dim=0), persistent=False)
        # Preserve upstream FlowNav masking scale ((context_size + 2) / (context_size + 1)) for checkpoint parity
        avg_pool_mask = torch.cat(
            [
                1.0 - no_mask.float(),
                (1.0 - goal_mask.float()) * ((self.context_size + 2) / (self.context_size + 1)),
            ],
            dim=0,
        )
        self.register_buffer("avg_pool_mask", avg_pool_mask, persistent=False)

    def forward(
        self,
        obs_img: torch.Tensor,
        goal_img: torch.Tensor,
        input_goal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = obs_img.device
        goal_mask = input_goal_mask.to(device) if input_goal_mask is not None else None

        obsgoal_img = torch.cat([obs_img[:, 3 * self.context_size :, :, :], goal_img], dim=1)
        obsgoal_encoding = self.goal_encoder.extract_features(obsgoal_img)
        obsgoal_encoding = self.goal_encoder._avg_pooling(obsgoal_encoding)
        if self.goal_encoder._global_params.include_top:
            obsgoal_encoding = obsgoal_encoding.flatten(start_dim=1)
            obsgoal_encoding = self.goal_encoder._dropout(obsgoal_encoding)
        goal_encoding = self.compress_goal_enc(obsgoal_encoding)
        if goal_encoding.ndim == 2:
            goal_encoding = goal_encoding.unsqueeze(1)

        depth_inp = obs_img[:, 3 * self.context_size :, :, :]
        depth_inp = F.pad(depth_inp, (1, 1, 1, 1), mode="constant", value=0)
        dpt_enc_all = self.depth_encoder.get_intermediate_layers(
            depth_inp,
            self.depth_layer_idx,
            return_class_token=False,
        )
        dpt_enc_last = dpt_enc_all[-1].permute(0, 2, 1)
        depth_encoding = self.compress_depth_enc(dpt_enc_last.float())
        if depth_encoding.ndim == 2:
            depth_encoding = depth_encoding.unsqueeze(1)

        obs_parts = torch.split(obs_img, 3, dim=1)
        obs_stack = torch.cat(obs_parts, dim=0)
        obs_encoding = self.obs_encoder.extract_features(obs_stack)
        obs_encoding = self.obs_encoder._avg_pooling(obs_encoding)
        if self.obs_encoder._global_params.include_top:
            obs_encoding = obs_encoding.flatten(start_dim=1)
            obs_encoding = self.obs_encoder._dropout(obs_encoding)
        obs_encoding = self.compress_obs_enc(obs_encoding)
        obs_encoding = obs_encoding.unsqueeze(1)
        obs_encoding = obs_encoding.reshape((self.context_size + 1, -1, self.obs_encoding_size))
        obs_encoding = torch.transpose(obs_encoding, 0, 1)

        tokens = torch.cat((obs_encoding, depth_encoding, goal_encoding), dim=1)

        if goal_mask is not None:
            no_goal_mask = goal_mask.long()
            src_key_padding_mask = torch.index_select(self.all_masks.to(device), 0, no_goal_mask)
        else:
            no_goal_mask = None
            src_key_padding_mask = None

        tokens = self.positional_encoding(tokens)
        tokens = self.sa_encoder(tokens, src_key_padding_mask=src_key_padding_mask)
        if src_key_padding_mask is not None and no_goal_mask is not None:
            avg_mask = torch.index_select(self.avg_pool_mask.to(device), 0, no_goal_mask).unsqueeze(-1)
            tokens = tokens * avg_mask
        return torch.mean(tokens, dim=1)
