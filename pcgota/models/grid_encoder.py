from __future__ import annotations

import torch
from torch import nn


def conv_nd(spatial_dims: int):
    if spatial_dims == 1:
        return nn.LazyConv1d, nn.Conv1d
    if spatial_dims == 2:
        return nn.LazyConv2d, nn.Conv2d
    if spatial_dims == 3:
        return nn.LazyConv3d, nn.Conv3d
    raise ValueError(f"spatial_dims must be 1, 2, or 3; got {spatial_dims}")


class GridEncoder(nn.Module):
    def __init__(self, spatial_dims: int, hidden_dim: int, depth: int = 4) -> None:
        super().__init__()
        lazy_conv, conv = conv_nd(spatial_dims)
        layers: list[nn.Module] = [lazy_conv(hidden_dim, kernel_size=1), nn.GELU()]
        for _ in range(max(0, depth - 1)):
            layers.extend([conv(hidden_dim, hidden_dim, kernel_size=1), nn.GELU()])
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim in (3, 4, 5), f"dense input must be [B,C,*spatial], got {tuple(x.shape)}"
        return self.net(x)
