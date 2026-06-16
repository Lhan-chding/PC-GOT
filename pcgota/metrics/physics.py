from __future__ import annotations

import torch


def residual_metric(value: torch.Tensor) -> float:
    return float(value.detach().abs().mean().cpu())
