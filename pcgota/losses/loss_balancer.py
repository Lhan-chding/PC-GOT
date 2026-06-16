from __future__ import annotations

import torch


def weighted_sum(terms: dict[str, tuple[torch.Tensor, float]]) -> torch.Tensor:
    if not terms:
        raise ValueError("weighted_sum requires at least one loss term")
    total = None
    for value, weight in terms.values():
        contribution = value * float(weight)
        total = contribution if total is None else total + contribution
    assert total is not None
    return total
