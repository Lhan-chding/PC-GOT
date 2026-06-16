from __future__ import annotations

import sys

from torch.utils.data import DataLoader

from pcgota.config import load_config
from pcgota.data import build_dataset
from pcgota.data.collate import collate
from pcgota.models import build_model
from pcgota.train import move_batch, resolve_device


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(argv if argv is not None else sys.argv[1:])
    device = resolve_device(cfg)
    model = build_model(cfg).to(device)
    dataset = build_dataset(cfg, split="train")
    batch = next(iter(DataLoader(dataset, batch_size=int(cfg["data"].get("batch_size", 1)), collate_fn=collate)))
    batch = move_batch(batch, device)
    pred = model(batch)
    params = sum(p.numel() for p in model.parameters())
    print({"params": params, "prediction_shape": list(pred.shape)})


if __name__ == "__main__":
    main()
