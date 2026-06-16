from __future__ import annotations

import torch


def boundary_no_penetration(pred: torch.Tensor, normals: torch.Tensor, boundary_mask: torch.Tensor) -> torch.Tensor:
    if boundary_mask.dtype != torch.bool:
        boundary_mask = boundary_mask.bool()
    mask = boundary_mask.view(-1)
    if mask.sum() == 0:
        return pred.new_zeros(())
    velocity = pred[:, :2][mask]
    normal = normals[:, :2][mask]
    return (velocity * normal).sum(dim=-1).pow(2).mean()


def mesh_smoothness_residual(pred: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    if edge_index.numel() == 0:
        return pred.new_zeros(())
    src, dst = edge_index
    return (pred[src] - pred[dst]).pow(2).mean()
