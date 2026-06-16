from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def save_mesh_prediction(pos: torch.Tensor, pred: torch.Tensor, target: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_cpu = pred.detach().cpu().numpy()
    target_cpu = target.detach().cpu().numpy()
    np.savez(
        path,
        pos=pos.detach().cpu().numpy(),
        pred=pred_cpu,
        target=target_cpu,
        error=np.abs(pred_cpu - target_cpu),
    )
