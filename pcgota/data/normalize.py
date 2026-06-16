from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StandardStats:
    mean: torch.Tensor
    std: torch.Tensor

    def apply(self, value: torch.Tensor) -> torch.Tensor:
        return (value - self.mean) / self.std.clamp_min(1.0e-6)

    def invert(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.std.clamp_min(1.0e-6) + self.mean
