from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    data = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f"Checkpoint must contain a dict, got {type(data).__name__}")
    return data


def find_latest_checkpoint(run_root: str | Path = "./runs") -> Path:
    root = Path(run_root)
    candidates = sorted(root.glob("*/checkpoints/last.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No last.pt checkpoint found under {root}")
    return candidates[-1]
