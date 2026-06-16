from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset


class RealPDEBenchDataset(Dataset):
    """Thin adapter placeholder for RealPDEBench HF/CLI managed data.

    The real loader is intentionally explicit: users must download data on the
    Ubuntu server and provide a supported local export. This avoids silent schema
    guessing across RealPDEBench scenarios.
    """

    def __init__(self, cfg: dict, split: str = "train") -> None:
        self.cfg = cfg
        self.split = split
        self.root = Path(cfg.get("root", "./data/realpdebench"))
        self.files = sorted(self.root.glob("**/*.h5")) + sorted(self.root.glob("**/*.npz"))
        if not self.files:
            raise FileNotFoundError(
                f"No RealPDEBench local files found under {self.root}. "
                "Run scripts/download_realpdebench.sh on the Ubuntu server first."
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        raise NotImplementedError(
            "RealPDEBench scenario-specific decoding is not enabled for this file yet. "
            "Use inspect_dataset after downloading to add explicit keys."
        )
