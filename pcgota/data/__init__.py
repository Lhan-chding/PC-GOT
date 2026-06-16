from __future__ import annotations

from pcgota.data.base import DenseBatch, MeshBatch
from torch.utils.data import Dataset


def build_dataset(cfg: dict, split: str = "train") -> Dataset:
    data_cfg = cfg["data"]
    name = data_cfg["name"]
    if name == "synthetic":
        from pcgota.data.synthetic import SyntheticPDEDataset

        return SyntheticPDEDataset(data_cfg, split=split, seed=int(cfg.get("seed", 1)))
    if name == "pdebench":
        from pcgota.data.pdebench import PDEBenchDenseDataset

        return PDEBenchDenseDataset(data_cfg, split=split)
    if name == "pdearena":
        from pcgota.data.pdearena import PDEArenaDenseDataset

        return PDEArenaDenseDataset(data_cfg, split=split)
    if name == "airfrans":
        from pcgota.data.airfrans import AirfRANSPointDataset

        return AirfRANSPointDataset(data_cfg, split=split, seed=int(cfg.get("seed", 1)))
    if name == "maxwellbench":
        from pcgota.data.maxwellbench import MaxwellBenchFEMDataset

        return MaxwellBenchFEMDataset(data_cfg, split=split)
    if name == "realpdebench":
        from pcgota.data.realpdebench import RealPDEBenchDataset

        return RealPDEBenchDataset(data_cfg, split=split)
    raise KeyError(f"Unknown dataset name: {name}")


__all__ = [
    "DenseBatch",
    "MeshBatch",
    "build_dataset",
]
