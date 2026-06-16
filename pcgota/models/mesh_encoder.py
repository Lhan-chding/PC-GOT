from __future__ import annotations

import torch
from torch import nn

from pcgota.models.condition import MLP
from pcgota.models.graph_blocks import MessagePassingBlock


class MeshEncoder(nn.Module):
    def __init__(self, hidden_dim: int, steps: int = 3, edge_dim: int = 3) -> None:
        super().__init__()
        self.node_in = MLP(None, hidden_dim, hidden_dim, depth=2)
        self.blocks = nn.ModuleList([MessagePassingBlock(hidden_dim, edge_dim=edge_dim) for _ in range(steps)])

    def forward(
        self,
        pos: torch.Tensor,
        x_node: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None,
    ) -> torch.Tensor:
        assert pos.ndim == 2, f"pos must be [N,D], got {tuple(pos.shape)}"
        assert x_node.ndim == 2 and x_node.shape[0] == pos.shape[0], "x_node must be [N,C]"
        hidden = self.node_in(torch.cat([pos, x_node], dim=-1))
        for block in self.blocks:
            hidden = block(hidden, edge_index, edge_attr)
        return hidden
