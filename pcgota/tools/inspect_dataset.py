from __future__ import annotations

import json
import sys

from torch.utils.data import DataLoader

from pcgota.config import load_config
from pcgota.data import build_dataset
from pcgota.data.collate import collate
from pcgota.data.validators import validate_batch
from pcgota.utils.hashing import tree_fingerprint


def describe_tensor(value) -> list[int] | None:
    return list(value.shape) if hasattr(value, "shape") else None


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(argv if argv is not None else sys.argv[1:])
    split = str(cfg.get("split", "train"))
    dataset = build_dataset(cfg, split=split)
    loader = DataLoader(dataset, batch_size=int(cfg["data"].get("batch_size", 1)), collate_fn=collate)
    batch = next(iter(loader))
    validate_batch(batch)
    payload = {
        "dataset": cfg["data"]["name"],
        "task": cfg["data"].get("task"),
        "split": split,
        "length": len(dataset),
        "fingerprint": tree_fingerprint(cfg["data"].get("root", "")),
        "batch_type": type(batch).__name__,
    }
    for key, value in batch.__dict__.items():
        shape = describe_tensor(value)
        if shape is not None:
            payload[key] = shape
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
