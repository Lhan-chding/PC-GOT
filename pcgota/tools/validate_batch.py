from __future__ import annotations

import sys

from torch.utils.data import DataLoader

from pcgota.config import load_config
from pcgota.data import build_dataset
from pcgota.data.collate import collate
from pcgota.data.validators import validate_batch


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(argv if argv is not None else sys.argv[1:])
    dataset = build_dataset(cfg, split=str(cfg.get("split", "train")))
    loader = DataLoader(dataset, batch_size=int(cfg["data"].get("batch_size", 1)), collate_fn=collate)
    batch = next(iter(loader))
    validate_batch(batch)
    print(f"OK {type(batch).__name__}")


if __name__ == "__main__":
    main()
