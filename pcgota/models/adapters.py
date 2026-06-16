from __future__ import annotations

import torch
from torch import nn


class FiLMAdapter(nn.Module):
    def __init__(self, condition_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(condition_dim, hidden_dim * 2)

    def forward(self, hidden: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        assert cond.ndim == 2, f"cond must be [B,C], got {tuple(cond.shape)}"
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        while gamma.ndim < hidden.ndim:
            gamma = gamma.unsqueeze(-1)
            beta = beta.unsqueeze(-1)
        return hidden * (1.0 + gamma) + beta


class ResidualAdapter(nn.Module):
    def __init__(self, hidden_dim: int, rank: int = 16) -> None:
        super().__init__()
        self.down = nn.Linear(hidden_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        original_shape = hidden.shape
        flat = hidden.movedim(1, -1).reshape(-1, original_shape[1])
        update = self.up(torch.relu(self.down(flat))).reshape(*original_shape[:1], *original_shape[2:], original_shape[1])
        update = update.movedim(-1, 1)
        return hidden + update
