from __future__ import annotations

import torch


def normalize_minus_one_one(values: torch.Tensor, dim: int = 0, eps: float = 1.0e-8) -> torch.Tensor:
    min_value = values.amin(dim=dim, keepdim=True)
    max_value = values.amax(dim=dim, keepdim=True)
    return 2.0 * (values - min_value) / (max_value - min_value + eps) - 1.0


def standardize(values: torch.Tensor, dim: int = 0, eps: float = 1.0e-6) -> torch.Tensor:
    return (values - values.mean(dim=dim, keepdim=True)) / (values.std(dim=dim, keepdim=True) + eps)
