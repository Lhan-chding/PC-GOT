from __future__ import annotations

import torch


def masked_consistency(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    assert a.shape == b.shape, "consistency inputs must have the same shape"
    error = (a - b).abs()
    if mask is not None:
        error = error * mask
        return error.sum() / mask.sum().clamp_min(1.0)
    return error.mean()
