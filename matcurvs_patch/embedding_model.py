"""MatCurvs foreground model with centerline and pixel-embedding heads."""
# ##20261212 qing.zhou [OFFICIAL-DIFF] [EXPERIMENTAL]
# pixel embedding 用于 instance identity 研究；未通过 promotion gate 不得替换
# 生产 Plottracer/adaptive 路线。
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from matdeplot.foreground import ConvNormAct
from matcurvs_patch.centerline_model import (
    CenterlineMask2Former,
    HighResolutionCenterlineDecoder,
)


class EmbeddingCenterlineMask2Former(CenterlineMask2Former):
    def __init__(
        self,
        encoder_name: str = "mit_b3",
        hidden_dim: int = 256,
        n_queries: int = 12,
        dec_layers: int = 3,
        n_heads: int = 8,
        dim_feedforward: int = 1024,
        embedding_dim: int = 8,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            hidden_dim=hidden_dim,
            n_queries=n_queries,
            dec_layers=dec_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
        )
        self.embedding_dim = int(embedding_dim)
        self.embedding_head = nn.Sequential(
            ConvNormAct(hidden_dim, hidden_dim),
            nn.Conv2d(hidden_dim, self.embedding_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        output = super().forward(x)
        embeddings = F.normalize(
            self.embedding_head(output["centerline_features"]),
            p=2,
            dim=1,
        )
        output["embeddings"] = embeddings
        return output


class IndependentEmbeddingDecoder(nn.Module):
    """Small FPN branch independent from the foreground mask decoder."""

    def __init__(self, in_channels=(64, 128, 320, 512), width=64, embedding_dim=16):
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
        self.refine = nn.Sequential(
            ConvNormAct(width * 2, width * 2),
            ConvNormAct(width * 2, width * 2),
        )
        self.head = nn.Conv2d(width * 2, embedding_dim, 1)

    def forward(self, features):
        laterals = [layer(feature) for layer, feature in zip(self.lateral, features)]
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
        refined = self.refine(F.interpolate(
            fused,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        ))
        return self.head(refined)


class IndependentEmbeddingCenterlineModel(CenterlineMask2Former):
    """Separate embedding decoder while preserving the foreground model."""

    def __init__(
        self,
        encoder_name: str = "mit_b3",
        hidden_dim: int = 256,
        n_queries: int = 12,
        dec_layers: int = 3,
        n_heads: int = 8,
        dim_feedforward: int = 1024,
        embedding_dim: int = 16,
        embedding_width: int = 64,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            hidden_dim=hidden_dim,
            n_queries=n_queries,
            dec_layers=dec_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
        )
        self.embedding_dim = int(embedding_dim)
        self.embedding_decoder = IndependentEmbeddingDecoder(
            in_channels=tuple(self.encoder.out_channels[-4:]),
            width=embedding_width,
            embedding_dim=embedding_dim,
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
        centerline_features = F.interpolate(
            mask_features,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )
        embeddings = F.normalize(
            self.embedding_decoder(selected),
            p=2,
            dim=1,
        )
        return {
            "mask_logits": mask_logits,
            "objectness_logits": self.objectness_head(decoded).squeeze(-1),
            "aux_logits": self.aux_seg_head(mask_features),
            "centerline_logits": self.centerline_head(centerline_features),
            "mask_features": mask_features,
            "centerline_features": centerline_features,
            "embeddings": embeddings,
        }


class PrecisionEmbeddingCenterlineModel(IndependentEmbeddingCenterlineModel):
    """Add a dedicated precision foreground decoder to the instance model."""

    def __init__(
        self,
        encoder_name: str = "mit_b3",
        hidden_dim: int = 256,
        n_queries: int = 12,
        dec_layers: int = 3,
        n_heads: int = 8,
        dim_feedforward: int = 1024,
        embedding_dim: int = 16,
        embedding_width: int = 64,
        precision_width: int = 64,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            hidden_dim=hidden_dim,
            n_queries=n_queries,
            dec_layers=dec_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            embedding_dim=embedding_dim,
            embedding_width=embedding_width,
        )
        self.precision_decoder = IndependentEmbeddingDecoder(
            in_channels=tuple(self.encoder.out_channels[-4:]),
            width=precision_width,
            embedding_dim=1,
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
        centerline_features = F.interpolate(
            mask_features,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )
        embeddings = F.normalize(
            self.embedding_decoder(selected),
            p=2,
            dim=1,
        )
        precision_logits = self.precision_decoder(selected)
        return {
            "mask_logits": mask_logits,
            "objectness_logits": self.objectness_head(decoded).squeeze(-1),
            "aux_logits": self.aux_seg_head(mask_features),
            "centerline_logits": self.centerline_head(centerline_features),
            "mask_features": mask_features,
            "centerline_features": centerline_features,
            "embeddings": embeddings,
            "precision_logits": precision_logits,
        }


class HighResCenterlineEmbeddingModel(IndependentEmbeddingCenterlineModel):
    """Combine the stable embedding decoder with a full-resolution centerline."""

    def __init__(
        self,
        encoder_name: str = "mit_b3",
        hidden_dim: int = 256,
        n_queries: int = 12,
        dec_layers: int = 3,
        n_heads: int = 8,
        dim_feedforward: int = 1024,
        embedding_dim: int = 16,
        centerline_width: int = 64,
    ) -> None:
        super().__init__(
            encoder_name=encoder_name,
            hidden_dim=hidden_dim,
            n_queries=n_queries,
            dec_layers=dec_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            embedding_dim=embedding_dim,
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
        embeddings = F.normalize(
            self.embedding_decoder(selected),
            p=2,
            dim=1,
        )
        return {
            "mask_logits": mask_logits,
            "objectness_logits": self.objectness_head(decoded).squeeze(-1),
            "aux_logits": self.aux_seg_head(mask_features),
            "centerline_logits": centerline_logits,
            "mask_features": mask_features,
            "centerline_features": centerline_logits,
            "embeddings": embeddings,
        }
