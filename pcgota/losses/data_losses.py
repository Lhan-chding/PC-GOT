from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    assert pred.shape == target.shape, f"pred/target shape mismatch: {pred.shape} vs {target.shape}"
    error = (pred - target) ** 2
    if mask is not None:
        assert mask.shape == target.shape, "mask must match target"
        error = error * mask
        return error.sum() / mask.sum().clamp_min(1.0)
    return error.mean()


def relative_l2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    assert pred.shape == target.shape, f"pred/target shape mismatch: {pred.shape} vs {target.shape}"
    error = pred - target
    if mask is not None:
        assert mask.shape == target.shape, "mask must match target"
        error = error * mask
        target = target * mask
    numerator = error.flatten(1).norm(dim=1)
    denominator = target.flatten(1).norm(dim=1).clamp_min(1.0e-8)
    return (numerator / denominator).mean()
