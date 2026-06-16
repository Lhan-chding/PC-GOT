from __future__ import annotations

import torch


def central_diff_1d(values: torch.Tensor, dx: float = 1.0, dim: int = -1) -> torch.Tensor:
    assert values.ndim >= 1, "values must have at least one dimension"
    forward = torch.roll(values, shifts=-1, dims=dim)
    backward = torch.roll(values, shifts=1, dims=dim)
    grad = (forward - backward) / (2.0 * dx)
    first = [slice(None)] * values.ndim
    last = [slice(None)] * values.ndim
    first[dim] = 0
    last[dim] = -1
    grad[tuple(first)] = (values.index_select(dim, torch.tensor([1], device=values.device)).squeeze(dim) - values[tuple(first)]) / dx
    grad[tuple(last)] = (values[tuple(last)] - values.index_select(dim, torch.tensor([values.shape[dim] - 2], device=values.device)).squeeze(dim)) / dx
    return grad


def divergence_2d(vector: torch.Tensor, dx: float = 1.0, dy: float = 1.0) -> torch.Tensor:
    assert vector.ndim >= 4, f"Expected [...,2,H,W] or [B,2,H,W], got {tuple(vector.shape)}"
    assert vector.shape[-3] >= 2, "vector channel dimension must contain u and v"
    du_dx = central_diff_1d(vector[..., 0, :, :], dx=dx, dim=-1)
    dv_dy = central_diff_1d(vector[..., 1, :, :], dx=dy, dim=-2)
    return du_dx + dv_dy
