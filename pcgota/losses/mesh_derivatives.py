from __future__ import annotations

import torch


def edge_gradient_residual(pos: torch.Tensor, values: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    assert edge_index.shape[0] == 2, "edge_index must be [2,E]"
    if edge_index.numel() == 0:
        return values.new_zeros(())
    src, dst = edge_index
    delta_x = pos[dst] - pos[src]
    delta_y = values[dst] - values[src]
    length = delta_x.norm(dim=-1).clamp_min(1.0e-8)
    return (delta_y.norm(dim=-1) / length).mean()
