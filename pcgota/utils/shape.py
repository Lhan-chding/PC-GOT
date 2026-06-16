from __future__ import annotations

from collections.abc import Sequence

import torch


def assert_shape_prefix(tensor: torch.Tensor, prefix: Sequence[int | None], name: str) -> None:
    if tensor.ndim < len(prefix):
        raise AssertionError(f"{name} expected at least {len(prefix)} dims, got {tuple(tensor.shape)}")
    for idx, expected in enumerate(prefix):
        if expected is not None and tensor.shape[idx] != expected:
            raise AssertionError(
                f"{name} dim {idx} expected {expected}, got {tensor.shape[idx]} in {tuple(tensor.shape)}"
            )


def assert_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        bad = (~torch.isfinite(tensor)).sum().item()
        raise ValueError(f"{name} contains {bad} non-finite values")
