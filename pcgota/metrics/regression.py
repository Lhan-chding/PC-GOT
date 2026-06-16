from __future__ import annotations

import torch


def regression_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, float]:
    assert pred.shape == target.shape, "pred/target shape mismatch"
    if mask is not None:
        pred = pred * mask
        target = target * mask
    error = pred - target
    mae = error.abs().mean()
    rmse = error.pow(2).mean().sqrt()
    rel = error.flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1).clamp_min(1.0e-8)
    target_mean = target.mean()
    ss_res = error.pow(2).sum()
    ss_tot = (target - target_mean).pow(2).sum().clamp_min(1.0e-8)
    return {
        "mae": float(mae.detach().cpu()),
        "rmse": float(rmse.detach().cpu()),
        "rel_l2_mean": float(rel.mean().detach().cpu()),
        "rel_l2_std": float(rel.std(unbiased=False).detach().cpu()),
        "r2": float((1.0 - ss_res / ss_tot).detach().cpu()),
    }
