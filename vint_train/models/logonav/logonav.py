"""LoGoNav local-goal-conditioned visual navigation model (IL_gps from Learning-to-Drive-Anywhere-with-MBRA)."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet

from vint_train.models.base_model import BaseModel
from vint_train.models.vint.self_attention import MultiLayerDecoder


class LoGoNav(BaseModel):
    """Transformer visual navigation policy conditioned on RGB context + 4D local goal pose.

    Matches ``IL_gps`` in ``Learning-to-Drive-Anywhere-with-MBRA/train/vint_train/models/il/il.py``
    state_dict keys 1-for-1 (``obs_encoder``, ``compress_obs_enc``, ``decoder``, ``action_predictor``,
    ``local_goal``) so ``logonav.pth`` loads with zero missing or unexpected keys.
    """

    def __init__(
        self,
        context_size: int = 5,
        len_traj_pred: int = 8,
        learn_angle: bool = True,
        obs_encoder: str = "efficientnet-b0",
        obs_encoding_size: int = 1024,
        late_fusion: bool = False,
        mha_num_attention_heads: int = 4,
        mha_num_attention_layers: int = 4,
        mha_ff_dim_factor: int = 4,
        decoder_output_layers: Optional[List[int]] = None,
    ) -> None:
        super().__init__(context_size, len_traj_pred, learn_angle)
        self.obs_encoding_size = int(obs_encoding_size)
        self.goal_encoding_size = int(obs_encoding_size)
        self.late_fusion = bool(late_fusion)

        if obs_encoder.split("-")[0] != "efficientnet":
            raise NotImplementedError("LoGoNav supports efficientnet observation encoders.")
        self.obs_encoder = EfficientNet.from_name(obs_encoder, in_channels=3)
        self.num_obs_features = self.obs_encoder._fc.in_features

        self.compress_obs_enc = (
            nn.Linear(self.num_obs_features, self.obs_encoding_size)
            if self.num_obs_features != self.obs_encoding_size
            else nn.Identity()
        )
        self.compress_goal_enc = nn.Identity()

        out_layers = list(decoder_output_layers) if decoder_output_layers is not None else [256, 128, 64, 32]
        self.decoder = MultiLayerDecoder(
            embed_dim=self.obs_encoding_size,
            seq_len=self.context_size + 2,
            output_layers=out_layers,
            nhead=mha_num_attention_heads,
            num_layers=mha_num_attention_layers,
            ff_dim_factor=mha_ff_dim_factor,
        )

        last_dim = out_layers[-1]
        self.action_predictor = nn.Sequential(
            nn.Linear(last_dim, self.len_trajectory_pred * self.num_action_params),
        )
        self.max_linvel = 0.5
        self.max_angvel = 1.0

        self.local_goal = nn.Sequential(
            nn.Linear(4, self.goal_encoding_size),
        )

    def forward(self, obs_img: torch.Tensor, goal_pose: torch.Tensor) -> torch.Tensor:
        """Predict future ego-frame waypoints from RGB context and normalized 4D local goal pose.

        Args:
            obs_img: ``[B, 3 * (context_size + 1), H, W]`` ImageNet-normalized RGB context stack.
            goal_pose: ``[B, 4]`` local goal ``[x / spacing, y / spacing, cos(dyaw), sin(dyaw)]``
                in ``base_link`` coordinates (``+X`` forward, ``+Y`` left, ``spacing = 0.25 m``).

        Returns:
            ``[B, len_traj_pred, 4]`` (when ``learn_angle=True``) cumulative waypoints
            ``[dx_norm, dy_norm, cos(dyaw), sin(dyaw)]``.
        """

        goal_encoding = self.local_goal(goal_pose).unsqueeze(1)

        obs_parts = torch.split(obs_img, 3, dim=1)
        obs_stack = torch.cat(obs_parts, dim=0)

        obs_encoding = self.obs_encoder.extract_features(obs_stack)
        obs_encoding = self.obs_encoder._avg_pooling(obs_encoding)
        if self.obs_encoder._global_params.include_top:
            obs_encoding = obs_encoding.flatten(start_dim=1)
            obs_encoding = self.obs_encoder._dropout(obs_encoding)

        obs_encoding = self.compress_obs_enc(obs_encoding)
        obs_encoding = obs_encoding.reshape((self.context_size + 1, -1, self.obs_encoding_size))
        obs_encoding = torch.transpose(obs_encoding, 0, 1)

        tokens = torch.cat((obs_encoding, goal_encoding), dim=1)
        final_repr = self.decoder(tokens)

        raw = self.action_predictor(final_repr)
        raw = raw.reshape((raw.shape[0], self.len_trajectory_pred, self.num_action_params))
        xy = torch.cumsum(raw[:, :, :2], dim=1)
        if self.learn_angle:
            ang = F.normalize(raw[:, :, 2:], dim=-1)
            return torch.cat([xy, ang], dim=-1)
        return xy
