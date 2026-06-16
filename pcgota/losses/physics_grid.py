from __future__ import annotations

import torch

from pcgota.losses.finite_diff import central_diff_1d, divergence_2d


def burgers_residual_1d(pred: torch.Tensor, viscosity: torch.Tensor | float = 0.01) -> torch.Tensor:
    assert pred.ndim >= 4, f"Expected [B,T,C,X], got {tuple(pred.shape)}"
    u = pred[:, -1, 0]
    dx = 2.0 / max(1, u.shape[-1] - 1)
    ux = central_diff_1d(u, dx=dx, dim=-1)
    uxx = central_diff_1d(ux, dx=dx, dim=-1)
    nu = torch.as_tensor(viscosity, dtype=pred.dtype, device=pred.device)
    while nu.ndim < u.ndim:
        nu = nu.unsqueeze(-1)
    return (u * ux - nu * uxx).pow(2).mean()


def incompressibility_residual_grid(vector: torch.Tensor) -> torch.Tensor:
    return divergence_2d(vector).pow(2).mean()
