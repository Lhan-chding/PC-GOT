from __future__ import annotations

import torch
from torch import nn

from pcgota.models.grid_encoder import conv_nd


class SpectralFallbackBlock(nn.Module):
    """A lightweight spectral/grid path.

    This keeps the interface stable when neuraloperator is unavailable. It is a
    pointwise residual block, not a replacement claim for full FNO experiments.
    """

    def __init__(self, spatial_dims: int, hidden_dim: int) -> None:
        super().__init__()
        _, conv = conv_nd(spatial_dims)
        self.net = nn.Sequential(
            conv(hidden_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            conv(hidden_dim, hidden_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)
