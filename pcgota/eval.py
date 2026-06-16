from __future__ import annotations

import sys
from pathlib import Path

import torch

from pcgota.config import load_config
from pcgota.metrics.regression import regression_metrics
from pcgota.models import build_model
from pcgota.train import build_loader, move_batch, resolve_device
from pcgota.utils.checkpoint import find_latest_checkpoint, load_checkpoint
from pcgota.utils.io import write_json
from pcgota.viz.dense import save_dense_prediction
from pcgota.viz.mesh import save_mesh_prediction


def resolve_checkpoint(value: str | Path | None, run_root: str | Path) -> Path:
    if value is None or str(value) == "last":
        return find_latest_checkpoint(run_root)
    path = Path(value)
    if path.is_dir():
        return path / "checkpoints" / "last.pt"
    return path


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(argv if argv is not None else sys.argv[1:])
    ckpt_path = resolve_checkpoint(cfg.get("checkpoint"), cfg.get("run_root", "./runs"))
    payload = load_checkpoint(ckpt_path)
    train_cfg = payload.get("cfg", cfg)
    split = str(cfg.get("split", "test"))
    train_cfg["trainer"]["device"] = cfg["trainer"].get("device", train_cfg["trainer"].get("device", "auto"))
    device = resolve_device(train_cfg)
    model = build_model(train_cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    loader = build_loader(train_cfg, split)
    metrics_accum: list[dict[str, float]] = []
    run_dir = ckpt_path.parents[1]
    pred_dir = run_dir / "predictions" / split
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            batch = move_batch(batch, device)
            pred = model(batch)
            metrics_accum.append(regression_metrics(pred, batch.y, getattr(batch, "target_mask", None)))
            if idx < 3:
                if pred.ndim >= 4:
                    save_dense_prediction(pred, batch.y, pred_dir / f"dense_{idx}.npz")
                else:
                    save_mesh_prediction(batch.query_pos, pred, batch.y, pred_dir / f"mesh_{idx}.npz")
    summary = {
        key: float(sum(item[key] for item in metrics_accum) / max(1, len(metrics_accum)))
        for key in metrics_accum[0]
    }
    summary["num_batches"] = len(metrics_accum)
    write_json(run_dir / "metrics" / f"{split}.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
