from __future__ import annotations

import torch


def rollout_error(predictions: list[torch.Tensor], targets: list[torch.Tensor]) -> torch.Tensor:
    assert len(predictions) == len(targets), "rollout lengths differ"
    if not predictions:
        raise ValueError("rollout_error requires at least one prediction")
    losses = [(p - t).pow(2).mean() for p, t in zip(predictions, targets, strict=True)]
    return torch.stack(losses).mean()
