from __future__ import annotations

import torch
from torch import nn


class LatentOperator(nn.Module):
    def __init__(self, latent_dim: int, depth: int = 2) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=max(1, min(4, latent_dim // 16)),
            dim_feedforward=latent_dim * 4,
            batch_first=True,
            activation="gelu",
        )
        self.net = nn.TransformerEncoder(layer, num_layers=max(1, depth))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.ndim == 3, f"tokens must be [B,L,C], got {tuple(tokens.shape)}"
        return self.net(tokens)
