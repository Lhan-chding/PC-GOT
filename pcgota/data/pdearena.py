from __future__ import annotations

from pcgota.data.pdebench import PDEBenchDenseDataset


class PDEArenaDenseDataset(PDEBenchDenseDataset):
    """PDEArena dense files use the same config-driven HDF5 path contract."""

    def __getitem__(self, idx):
        batch = super().__getitem__(idx)
        batch.dataset_name = "pdearena"
        return batch
