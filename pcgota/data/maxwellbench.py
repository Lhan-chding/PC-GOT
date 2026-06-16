from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import torch
from torch.utils.data import Dataset

from pcgota.data.base import MeshBatch
from pcgota.data.samplers import build_knn_graph


def _first_group(h5: h5py.File) -> str:
    groups = [key for key, value in h5.items() if isinstance(value, h5py.Group)]
    if not groups:
        raise KeyError("MaxwellBench file has no top-level subset group")
    return groups[0]


def _dataset(group: h5py.Group, key: str) -> torch.Tensor:
    if key not in group:
        available = list(group.keys())
        raise KeyError(f"Missing {group.name}/{key}. Available keys: {available}")
    return torch.as_tensor(group[key][...], dtype=torch.float32)


def _physics_component(root: h5py.Group, key: str, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    physics = root["Physics"]
    if key in physics:
        value = torch.as_tensor(physics[key][...], dtype=torch.float32).view(n, 1)
        mask = torch.ones_like(value)
        return value, mask
    return torch.zeros(n, 1), torch.zeros(n, 1)


class MaxwellBenchFEMDataset(Dataset):
    def __init__(self, cfg: dict, split: str = "train") -> None:
        self.cfg = cfg
        self.split = split
        self.root = Path(cfg.get("root", "./data/MaxwellBench"))
        subset_key = f"{split}_subsets"
        subsets = cfg.get(subset_key) or cfg.get("train_subsets") or []
        self.files: list[Path] = []
        for subset in subsets:
            self.files.extend(sorted((self.root / subset).glob("**/*.h5")))
            self.files.extend(sorted(self.root.glob(f"**/{subset}/**/*.h5")))
        if not self.files:
            self.files = sorted(self.root.glob("**/*.h5"))
        if not self.files:
            raise FileNotFoundError(f"No MaxwellBench HDF5 files found under {self.root}")
        self.knn_k = int(cfg.get("knn_fallback_k", 8))
        self.max_cells = cfg.get("max_cells")
        self.categories = {
            key: torch.tensor(int(value), dtype=torch.long)
            for key, value in cfg.get("categorical", {}).items()
        }

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> MeshBatch:
        path = self.files[idx]
        with h5py.File(path, "r") as h5:
            subset = _first_group(h5)
            root = h5[subset]
            fields = root["Fields"]
            nodes = _dataset(fields, "Nodes")
            pos = nodes[:, :2].contiguous()
            node_type = nodes[:, 2:3] if nodes.shape[1] >= 3 else torch.zeros(pos.shape[0], 1)
            body = _dataset(fields, "Body_elements").long()
            if self.max_cells is not None:
                body = body[: int(self.max_cells)]
            query_pos = pos[body].mean(dim=1)
            n_cells = body.shape[0]
            real_bx, mask_x = _physics_component(root, "realBx_elem", n_cells)
            real_by, mask_y = _physics_component(root, "realBy_elem", n_cells)
            imag_bx, mask_ix = _physics_component(root, "imagBx_elem", n_cells)
            imag_by, mask_iy = _physics_component(root, "imagBy_elem", n_cells)
            y = torch.cat([real_bx, real_by, imag_bx, imag_by], dim=1)
            target_mask = torch.cat([mask_x, mask_y, mask_ix, mask_iy], dim=1)
            if "Nodes_connectivity" in fields:
                edge_index = torch.as_tensor(fields["Nodes_connectivity"][...], dtype=torch.long).t().contiguous()
                if edge_index.numel() and int(edge_index.max()) >= pos.shape[0]:
                    edge_index = edge_index - int(edge_index.min())
                src, dst = edge_index
                delta = pos[dst] - pos[src]
                edge_attr = torch.cat([delta, delta.norm(dim=-1, keepdim=True)], dim=-1)
            else:
                edge_index, edge_attr = build_knn_graph(pos, self.knn_k)
            areas = _dataset(fields, "Body_areas").view(-1, 1)[:n_cells] if "Body_areas" in fields else torch.ones(n_cells, 1)

        x_node = torch.cat([pos, node_type], dim=1)
        pad = max(0, int(self.cfg.get("in_channels", 7)) - x_node.shape[1])
        if pad:
            x_node = torch.cat([x_node, torch.zeros(x_node.shape[0], pad)], dim=1)
        cond = torch.tensor([float(n_cells), float(pos.shape[0])], dtype=torch.float32)
        return MeshBatch(
            dataset_name="maxwellbench",
            task_name=str(self.cfg.get("task", "unknown")),
            pos=pos,
            x_node=x_node,
            edge_index=edge_index,
            edge_attr=edge_attr,
            batch=torch.zeros(pos.shape[0], dtype=torch.long),
            query_pos=query_pos,
            y=y,
            query_batch=torch.zeros(query_pos.shape[0], dtype=torch.long),
            cell_index=body,
            cell_attr=areas,
            target_mask=target_mask,
            cond_numeric=cond,
            cond_mask=torch.ones_like(cond),
            cond_category={key: value.clone() for key, value in self.categories.items()},
            case_id=[path.stem],
            meta=[{"path": str(path), "split": self.split}],
        )
