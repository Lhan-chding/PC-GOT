from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import torch
from torch.utils.data import Dataset

from pcgota.data.base import DenseBatch
from pcgota.data.synthetic import make_dense_coords_1d


def list_h5_keys(path: str | Path) -> list[str]:
    keys: list[str] = []
    with h5py.File(path, "r") as h5:
        def visitor(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                keys.append(name)

        h5.visititems(visitor)
    return keys


def _make_coords(spatial_shape: tuple[int, ...]) -> torch.Tensor:
    axes = [torch.linspace(-1.0, 1.0, n, dtype=torch.float32) for n in spatial_shape]
    if len(axes) == 1:
        return make_dense_coords_1d(spatial_shape[0])
    mesh = torch.meshgrid(*axes, indexing="ij")
    return torch.stack(mesh, dim=-1)


class PDEBenchDenseDataset(Dataset):
    """Config-driven HDF5 reader for PDEBench arrays shaped [B,T,*spatial,C]."""

    def __init__(self, cfg: dict, split: str = "train") -> None:
        self.cfg = cfg
        self.split = split
        self.root = Path(cfg.get("root", "./data/PDEBench"))
        self.array_key = str(cfg.get("array_key", ""))
        if not self.array_key:
            raise KeyError("PDEBench data.array_key is required; run inspect_h5 to list keys.")
        self.files = sorted(self.root.glob(str(cfg.get("file_glob", "**/*.h5"))))
        if not self.files:
            raise FileNotFoundError(f"No PDEBench HDF5 files found under {self.root}")
        self.index: list[tuple[Path, int]] = []
        for path in self.files:
            with h5py.File(path, "r") as h5:
                if self.array_key not in h5:
                    available = list_h5_keys(path)
                    raise KeyError(f"{self.array_key!r} missing in {path}. Available keys: {available}")
                size = int(h5[self.array_key].shape[0])
            self.index.extend((path, i) for i in range(size))
        self.categories = {
            key: torch.tensor(int(value), dtype=torch.long)
            for key, value in cfg.get("categorical", {}).items()
        }

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> DenseBatch:
        path, local_idx = self.index[idx]
        with h5py.File(path, "r") as h5:
            arr = torch.as_tensor(h5[self.array_key][local_idx], dtype=torch.float32)
        if arr.ndim < 3:
            raise ValueError(f"Expected sample [T,*spatial,C], got {tuple(arr.shape)} from {path}")
        arr = arr.movedim(-1, 1)
        t_in = int(self.cfg.get("t_in", 1))
        t_out = int(self.cfg.get("t_out", 1))
        if arr.shape[0] < t_in + t_out:
            raise ValueError(f"Need at least {t_in + t_out} time steps, got {arr.shape[0]} in {path}")
        x = arr[:t_in]
        y = arr[t_in : t_in + t_out]
        coords = _make_coords(tuple(arr.shape[2:]))
        cond = torch.zeros(1, dtype=torch.float32)
        return DenseBatch(
            dataset_name="pdebench",
            task_name=str(self.cfg.get("task", "unknown")),
            case_id=[f"{path.stem}_{local_idx}"],
            x=x,
            y=y,
            coords=coords,
            cond_numeric=cond,
            cond_mask=torch.ones_like(cond),
            cond_category={key: value.clone() for key, value in self.categories.items()},
            meta=[{"path": str(path), "local_idx": local_idx, "split": self.split}],
        )
