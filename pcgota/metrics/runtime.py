from __future__ import annotations

import torch


def gpu_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / 1024**3)
