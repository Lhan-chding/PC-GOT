from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from pcgota.data.base import MeshBatch
from pcgota.data.samplers import build_knn_graph, sample_points


class AirfRANSPointDataset(Dataset):
    """AirfRANS point-cloud adapter.

    Expected field order:
    0: x, 1: y, 2: inlet_u, 3: inlet_v, 4: dist, 5: nx, 6: ny,
    7: u, 8: v, 9: pressure/rho, 10: turbulent viscosity, 11: airfoil mask.
    """

    def __init__(self, cfg: dict, split: str = "train", seed: int = 1) -> None:
        self.cfg = cfg
        self.split = split
        self.seed = seed
        self.root = Path(cfg.get("root", "./data/airfrans"))
        self.max_points = cfg.get("max_points")
        self.knn_k = int(cfg.get("knn_k", 8))
        self.files = sorted(self.root.glob("**/*.npz"))
        self.official_data = None
        if not self.files:
            try:
                import airfrans as af  # type: ignore

                self.official_data = af.dataset.load(str(self.root), str(cfg.get("task", "full")), train=split == "train")
            except Exception as exc:
                raise FileNotFoundError(
                    f"No AirfRANS .npz files found under {self.root} and official loader failed: {exc}"
                ) from exc
        self.categories = {
            key: torch.tensor(int(value), dtype=torch.long)
            for key, value in cfg.get("categorical", {}).items()
        }

    def __len__(self) -> int:
        if self.official_data is not None:
            return len(self.official_data)
        return len(self.files)

    def _load_array(self, idx: int) -> tuple[np.ndarray, str]:
        if self.official_data is not None:
            return np.asarray(self.official_data[idx]), f"airfrans_{self.split}_{idx}"
        path = self.files[idx]
        with np.load(path) as data:
            if "array" in data:
                arr = data["array"]
            elif "points" in data:
                arr = data["points"]
            else:
                keys = list(data.keys())
                raise KeyError(f"AirfRANS npz must contain 'array' or 'points'. Available: {keys}")
        return np.asarray(arr), path.stem

    def __getitem__(self, idx: int) -> MeshBatch:
        arr_np, case_id = self._load_array(idx)
        arr = torch.as_tensor(arr_np, dtype=torch.float32)
        if arr.ndim != 2 or arr.shape[1] < 12:
            raise ValueError(f"AirfRANS sample must be [N,12+], got {tuple(arr.shape)}")
        selected = sample_points(arr.shape[0], self.max_points, self.seed + idx)
        arr = arr[selected]
        pos = arr[:, 0:2]
        x_node = arr[:, 0:7]
        y = arr[:, 7:11]
        boundary_mask = arr[:, 11:12].bool()
        edge_index, edge_attr = build_knn_graph(pos, self.knn_k)
        cond = torch.tensor(
            [
                float(arr[:, 2].mean()),
                float(arr[:, 3].mean()),
                float(arr[:, 4].mean()),
            ],
            dtype=torch.float32,
        )
        return MeshBatch(
            dataset_name="airfrans",
            task_name=str(self.cfg.get("task", "full")),
            pos=pos,
            x_node=x_node,
            edge_index=edge_index,
            edge_attr=edge_attr,
            batch=torch.zeros(pos.shape[0], dtype=torch.long),
            query_pos=pos,
            y=y,
            query_batch=torch.zeros(pos.shape[0], dtype=torch.long),
            boundary_mask=boundary_mask,
            cond_numeric=cond,
            cond_mask=torch.ones_like(cond),
            cond_category={key: value.clone() for key, value in self.categories.items()},
            case_id=[case_id],
            meta=[{"split": self.split, "index": idx}],
        )
