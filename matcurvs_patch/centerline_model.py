"""MatCurvs foreground model with an additional centerline heatmap head."""
# ##20261212 qing.zhou [OFFICIAL-DIFF] [EXPERIMENTAL]
# 官方 forward 只有 union/query mask；centerline head 是项目实验分支。
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from matdeplot.foreground import ConvNormAct, Mask2FormerStyleModel


class CenterlineMask2Former(Mask2FormerStyleModel):
    def __init__(
        self,
        encoder_name: str = "mit_b3",
        hidden_dim: int = 256,
        n_queries: int = 12,
        dec_layers: int = 3,
        n_heads: int = 8,
        dim_feedforward: int = 1024,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            hidden_dim=hidden_dim,
            n_queries=n_queries,
            dec_layers=dec_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
        )
        self.centerline_head = nn.Sequential(
            ConvNormAct(hidden_dim, hidden_dim),
            nn.Conv2d(hidden_dim, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.encoder(x)
        feats = self._select_encoder_features(feats)
        mask_features = self.pixel_decoder(feats)
        pos = self.position_embedding(mask_features)
        batch, channels, _, _ = mask_features.shape
        memory = (mask_features + pos).flatten(2).transpose(1, 2)
        queries = self.query_embed.weight.unsqueeze(0).expand(batch, -1, -1)
        queries = queries + self.query_pos.weight.unsqueeze(0)
        decoded = self.decoder_norm(self.decoder(queries, memory))
        mask_embed = self.mask_embed(decoded)
        mask_logits = torch.einsum(
            "bqc,bchw->bqhw", mask_embed, mask_features
        ) / math.sqrt(channels)
        centerline_features = F.interpolate(
            mask_features,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )
        return {
            "mask_logits": mask_logits,
            "objectness_logits": self.objectness_head(decoded).squeeze(-1),
            "aux_logits": self.aux_seg_head(mask_features),
            "centerline_logits": self.centerline_head(centerline_features),
            "mask_features": mask_features,
            "centerline_features": centerline_features,
        }


class HighResolutionCenterlineDecoder(nn.Module):
    """Independent FPN decoder that restores full-resolution centerlines."""

    def __init__(
        self,
        in_channels=(64, 128, 320, 512),
        width: int = 64,
    ) -> None:
        super().__init__()
        self.lateral = nn.ModuleList([
            nn.Conv2d(channels, width, 1) for channels in in_channels
        ])
        self.smooth = nn.ModuleList([
            ConvNormAct(width, width) for _ in in_channels
        ])
        self.fuse = nn.Sequential(
            ConvNormAct(width * len(in_channels), width * 2),
            ConvNormAct(width * 2, width * 2),
        )
        self.refine_2x = nn.Sequential(
            ConvNormAct(width * 2, width),
            ConvNormAct(width, width),
        )
        self.refine_4x = nn.Sequential(
            ConvNormAct(width, width),
            ConvNormAct(width, width),
        )
        self.head = nn.Conv2d(width, 1, 1)

    def forward(
        self,
        features: list[torch.Tensor],
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        laterals = [
            layer(feature) for layer, feature in zip(self.lateral, features)
        ]
        pyramid = [laterals[-1]]
        for index in range(len(laterals) - 2, -1, -1):
            up = F.interpolate(
                pyramid[0],
                size=laterals[index].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            pyramid.insert(0, laterals[index] + up)
        pyramid = [
            smooth(feature) for smooth, feature in zip(self.smooth, pyramid)
        ]
        size = pyramid[0].shape[-2:]
        fused = self.fuse(torch.cat([
            F.interpolate(
                feature,
                size=size,
                mode="bilinear",
                align_corners=False,
            )
            for feature in pyramid
        ], dim=1))
        refined = self.refine_2x(F.interpolate(
            fused,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        ))
        refined = self.refine_4x(F.interpolate(
            refined,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        ))
        logits = self.head(refined)
        return F.interpolate(
            logits,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )


class HighResolutionCenterlineModel(CenterlineMask2Former):
    """Add an independent full-resolution centerline decoder.

    Foreground weights remain checkpoint-compatible with
    ``CenterlineMask2Former``. Only the new centerline decoder is missing when
    a production foreground checkpoint is loaded.
    """

    def __init__(
        self,
        encoder_name: str = "mit_b3",
        hidden_dim: int = 256,
        n_queries: int = 12,
        dec_layers: int = 3,
        n_heads: int = 8,
        dim_feedforward: int = 1024,
        centerline_width: int = 64,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            hidden_dim=hidden_dim,
            n_queries=n_queries,
            dec_layers=dec_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
        )
        self.centerline_decoder = HighResolutionCenterlineDecoder(
            in_channels=tuple(self.encoder.out_channels[-4:]),
            width=centerline_width,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(x)
        selected = self._select_encoder_features(features)
        mask_features = self.pixel_decoder(selected)
        position = self.position_embedding(mask_features)
        batch, channels, _, _ = mask_features.shape
        memory = (mask_features + position).flatten(2).transpose(1, 2)
        queries = self.query_embed.weight.unsqueeze(0).expand(batch, -1, -1)
        queries = queries + self.query_pos.weight.unsqueeze(0)
        decoded = self.decoder_norm(self.decoder(queries, memory))
        mask_embed = self.mask_embed(decoded)
        mask_logits = torch.einsum(
            "bqc,bchw->bqhw", mask_embed, mask_features
        ) / math.sqrt(channels)
        centerline_logits = self.centerline_decoder(
            selected,
            tuple(x.shape[-2:]),
        )
        return {
            "mask_logits": mask_logits,
            "objectness_logits": self.objectness_head(decoded).squeeze(-1),
            "aux_logits": self.aux_seg_head(mask_features),
            "centerline_logits": centerline_logits,
            "mask_features": mask_features,
            "centerline_features": centerline_logits,
        }


def centerline_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    distance: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted BCE + Dice loss shared by centerline and instance training."""
    target = F.interpolate(
        target[:, None],
        size=logits.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        target = target.float()
        if distance is not None:
            distance = F.interpolate(
                distance[:, None],
                size=logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[:, 0].float()
            pixel_weight = 1.0 + 3.0 * (1.0 - distance)
        else:
            pixel_weight = torch.ones_like(target)
        bce = F.binary_cross_entropy_with_logits(
            logits,
            target,
            weight=pixel_weight,
            pos_weight=torch.tensor(8.0, device=logits.device),
        )
        probability = logits.sigmoid()
        dice = 1 - (2 * (probability * target).sum() + 1e-6) / (
            probability.sum() + target.sum() + 1e-6
        )
        if distance is None:
            return bce + dice
        soft_distance = (probability * distance).sum() / (
            probability.sum() + 1e-6
        )
        return bce + dice + 0.1 * soft_distance
