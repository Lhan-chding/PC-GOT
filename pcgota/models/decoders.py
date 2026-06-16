from __future__ import annotations

import torch
from torch import nn

from pcgota.models.condition import MLP
from pcgota.models.grid_encoder import conv_nd


class DenseDecoder(nn.Module):
    def __init__(self, spatial_dims: int, hidden_dim: int, out_channels: int) -> None:
        super().__init__()
        _, conv = conv_nd(spatial_dims)
        self.net = conv(hidden_dim, out_channels, kernel_size=1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


class MeshDecoder(nn.Module):
    def __init__(self, hidden_dim: int, out_channels: int) -> None:
        super().__init__()
        self.net = MLP(None, hidden_dim, out_channels, depth=3)

    def forward(self, query_pos: torch.Tensor, graph_context: torch.Tensor) -> torch.Tensor:
        assert query_pos.ndim == 2, f"query_pos must be [Q,D], got {tuple(query_pos.shape)}"
        assert graph_context.ndim == 2 and graph_context.shape[0] == query_pos.shape[0]
        return self.net(torch.cat([query_pos, graph_context], dim=-1))
