from __future__ import annotations

import torch
from torch import nn

from pcgota.models.condition import MLP


def scatter_mean(values: torch.Tensor, index: torch.Tensor, dim_size: int | None = None) -> torch.Tensor:
    assert values.ndim == 2, f"values must be [N,C], got {tuple(values.shape)}"
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() else 1
    out = values.new_zeros(dim_size, values.shape[1])
    count = values.new_zeros(dim_size, 1)
    out.index_add_(0, index, values)
    count.index_add_(0, index, torch.ones(values.shape[0], 1, device=values.device, dtype=values.dtype))
    return out / count.clamp_min(1.0)


class MessagePassingBlock(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int = 3) -> None:
        super().__init__()
        self.edge_mlp = MLP(None, hidden_dim, hidden_dim, depth=2)
        self.node_mlp = MLP(hidden_dim * 2, hidden_dim, hidden_dim, depth=2)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None,
    ) -> torch.Tensor:
        assert node.ndim == 2, f"node must be [N,H], got {tuple(node.shape)}"
        assert edge_index.shape[0] == 2, "edge_index must be [2,E]"
        if edge_index.numel() == 0:
            return self.norm(node)
        src, dst = edge_index
        if edge_attr is None:
            edge_attr = node.new_zeros(edge_index.shape[1], 1)
        message_input = torch.cat([node[src], node[dst], edge_attr.to(node.device)], dim=-1)
        messages = self.edge_mlp(message_input)
        agg = node.new_zeros(node.shape)
        agg.index_add_(0, dst, messages)
        updated = self.node_mlp(torch.cat([node, agg], dim=-1))
        return self.norm(node + updated)
