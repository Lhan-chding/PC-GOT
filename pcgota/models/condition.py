from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim: int | None, hidden_dim: int, out_dim: int, depth: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if in_dim is None:
            layers.append(nn.LazyLinear(hidden_dim))
        else:
            layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.GELU())
        for _ in range(max(0, depth - 2)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 2, f"MLP input must be [B,C], got {tuple(x.shape)}"
        return self.net(x)


class ConditionEncoder(nn.Module):
    def __init__(
        self,
        numeric_dim: int | None = None,
        condition_dim: int = 32,
        categorical_keys: list[str] | None = None,
        vocab_size: int = 128,
    ) -> None:
        super().__init__()
        self.condition_dim = condition_dim
        self.categorical_keys = categorical_keys or [
            "dataset_id",
            "pde_id",
            "task_id",
            "geometry_type_id",
            "mesh_type_id",
        ]
        self.numeric = MLP(numeric_dim, condition_dim, condition_dim, depth=2)
        self.embeddings = nn.ModuleDict(
            {key: nn.Embedding(vocab_size, condition_dim) for key in self.categorical_keys}
        )
        self.out = nn.Sequential(nn.LayerNorm(condition_dim), nn.Linear(condition_dim, condition_dim), nn.GELU())

    def forward(
        self,
        cond_numeric: torch.Tensor | None,
        cond_mask: torch.Tensor | None,
        cond_category: dict[str, torch.Tensor] | None,
        batch_size: int | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        if cond_numeric is None:
            if batch_size is None:
                raise ValueError("batch_size is required when cond_numeric is None")
            cond_numeric = torch.zeros(batch_size, 1, device=device)
            cond_mask = torch.zeros_like(cond_numeric)
        assert cond_numeric.ndim == 2, f"cond_numeric must be [B,P], got {tuple(cond_numeric.shape)}"
        if cond_mask is None:
            cond_mask = torch.ones_like(cond_numeric)
        assert cond_mask.shape == cond_numeric.shape, "cond_mask must match cond_numeric"
        masked = cond_numeric * cond_mask
        encoded = self.numeric(masked)
        if cond_category:
            for key, embedding in self.embeddings.items():
                if key not in cond_category:
                    continue
                value = cond_category[key].to(cond_numeric.device).long().view(-1)
                if value.shape[0] != cond_numeric.shape[0]:
                    value = value.expand(cond_numeric.shape[0])
                encoded = encoded + embedding(value.clamp_min(0))
        return self.out(encoded)
