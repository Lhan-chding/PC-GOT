from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

from pcgota.config import load_config
from pcgota.data.base import DenseBatch, MeshBatch
from pcgota.losses.physics_grid import burgers_residual_1d
from pcgota.losses.physics_mesh import mesh_smoothness_residual
from pcgota.metrics.regression import regression_metrics
from pcgota.models import build_model
from pcgota.train import build_loader, move_batch, resolve_device
from pcgota.utils.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from pcgota.utils.io import write_json


def freeze_for_tta(model: torch.nn.Module) -> torch.nn.Module:
    for name, param in model.named_parameters():
        param.requires_grad = "residual_adapter" in name
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No residual_adapter parameters are trainable for TTA")
    return model


def clone_for_tta(model: torch.nn.Module) -> torch.nn.Module:
    return freeze_for_tta(copy.deepcopy(model))


def tta_objective(pred: torch.Tensor, batch: DenseBatch | MeshBatch) -> torch.Tensor:
    if isinstance(batch, DenseBatch):
        return burgers_residual_1d(pred, batch.cond_numeric[:, 0])
    return mesh_smoothness_residual(pred, batch.edge_index)


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(argv if argv is not None else sys.argv[1:])
    ckpt_path = Path(cfg.get("checkpoint")) if cfg.get("checkpoint") not in (None, "last") else find_latest_checkpoint(cfg.get("run_root", "./runs"))
    payload = load_checkpoint(ckpt_path)
    train_cfg = payload.get("cfg", cfg)
    device = resolve_device(train_cfg)
    base_model = build_model(train_cfg).to(device)
    base_model.load_state_dict(payload["model"], strict=True)
    split = str(cfg.get("split", "test"))
    loader = build_loader(train_cfg, split)
    steps = int(cfg.get("tta", {}).get("steps", 10))
    lr = float(cfg.get("tta", {}).get("lr", 1.0e-4))
    metrics = []
    run_dir = ckpt_path.parents[1]
    for batch_idx, batch in enumerate(loader):
        batch = move_batch(batch, device)
        model = clone_for_tta(base_model).to(device)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = tta_objective(pred, batch)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred = model(batch)
            metrics.append(regression_metrics(pred, batch.y, getattr(batch, "target_mask", None)))
        if batch_idx >= 4:
            break
    summary = {
        key: float(sum(item[key] for item in metrics) / max(1, len(metrics)))
        for key in metrics[0]
    }
    summary["tta_steps"] = steps
    write_json(run_dir / "metrics" / "tta.json", summary)
    save_checkpoint(run_dir / "checkpoints" / "tta_adapter_last.pt", {"metrics": summary, "cfg": train_cfg})
    print(summary)


if __name__ == "__main__":
    main()
