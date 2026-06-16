from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from pcgota.data.base import DenseBatch


def make_dense_coords_1d(nx: int) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, nx, dtype=torch.float32).view(nx, 1)


def generate_burgers_like(
    num_samples: int,
    nx: int,
    viscosity_range: tuple[float, float],
    seed: int,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    coords = make_dense_coords_1d(nx).squeeze(-1)
    x_values = []
    y_values = []
    cond = []
    for _ in range(num_samples):
        amp = 0.5 + torch.rand((), generator=generator) * 1.0
        phase = torch.rand((), generator=generator) * (2.0 * torch.pi)
        freq = torch.randint(1, 4, (), generator=generator, dtype=torch.int64).float()
        viscosity = viscosity_range[0] + torch.rand((), generator=generator) * (
            viscosity_range[1] - viscosity_range[0]
        )
        u0 = amp * torch.sin(freq * torch.pi * coords + phase)
        diffusion = torch.exp(-viscosity * (freq * torch.pi) ** 2)
        nonlinear = 0.08 * u0 * torch.roll(u0, shifts=1, dims=0)
        u1 = diffusion * u0 - nonlinear
        x_values.append(u0.view(1, 1, nx))
        y_values.append(u1.view(1, 1, nx))
        cond.append(torch.tensor([float(viscosity), float(freq), float(amp)], dtype=torch.float32))
    return {
        "x": torch.stack(x_values, dim=0),
        "y": torch.stack(y_values, dim=0),
        "coords": make_dense_coords_1d(nx),
        "cond_numeric": torch.stack(cond, dim=0),
    }


class SyntheticPDEDataset(Dataset):
    def __init__(self, cfg: dict, split: str = "train", seed: int = 1) -> None:
        self.cfg = cfg
        self.split = split
        self.root = Path(cfg.get("root", "./data/synthetic"))
        self.num_samples = int(cfg.get("num_samples", 128))
        self.nx = int(cfg.get("nx", 64))
        lo, hi = cfg.get("viscosity_range", [0.005, 0.05])
        self.viscosity_range = (float(lo), float(hi))
        path = self.root / f"{cfg.get('task', 'burgers_1d')}.pt"
        if path.exists():
            payload = torch.load(path, map_location="cpu", weights_only=True)
        else:
            offset = {"train": 0, "val": 10_000, "test": 20_000}.get(split, 0)
            payload = generate_burgers_like(self.num_samples, self.nx, self.viscosity_range, seed + offset)
        self.x = payload["x"].float()
        self.y = payload["y"].float()
        self.coords = payload["coords"].float()
        self.cond_numeric = payload["cond_numeric"].float()
        self.cond_mask = torch.ones_like(self.cond_numeric)
        self.categories = {
            key: torch.tensor(int(value), dtype=torch.long)
            for key, value in cfg.get("categorical", {}).items()
        }

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> DenseBatch:
        return DenseBatch(
            dataset_name="synthetic",
            task_name=str(self.cfg.get("task", "burgers_1d")),
            case_id=[f"synthetic_{self.split}_{idx}"],
            x=self.x[idx],
            y=self.y[idx],
            coords=self.coords,
            cond_numeric=self.cond_numeric[idx],
            cond_mask=self.cond_mask[idx],
            cond_category={key: value.clone() for key, value in self.categories.items()},
            meta=[{"split": self.split, "index": idx}],
        )
