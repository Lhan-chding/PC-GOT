from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    class _Progress:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def update(self, *_args, **_kwargs) -> None:
            pass

        def close(self) -> None:
            pass

    def tqdm(*args, **kwargs):  # type: ignore
        if args and hasattr(args[0], "__iter__"):
            return args[0]
        return _Progress()

from pcgota.config import load_config, save_config
from pcgota.data import build_dataset
from pcgota.data.base import DenseBatch, MeshBatch
from pcgota.data.collate import collate
from pcgota.losses.data_losses import masked_mse, relative_l2
from pcgota.losses.physics_grid import burgers_residual_1d
from pcgota.losses.physics_mesh import mesh_smoothness_residual
from pcgota.metrics.regression import regression_metrics
from pcgota.models import build_model
from pcgota.utils.checkpoint import save_checkpoint
from pcgota.utils.env import save_env
from pcgota.utils.hashing import tree_fingerprint
from pcgota.utils.io import write_json
from pcgota.utils.logging import get_logger
from pcgota.utils.seed import set_seed


def resolve_device(cfg: dict) -> torch.device:
    requested = str(cfg["trainer"].get("device", "auto"))
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def move_batch(batch: DenseBatch | MeshBatch, device: torch.device) -> DenseBatch | MeshBatch:
    def move(value):
        return value.to(device) if torch.is_tensor(value) else value

    if isinstance(batch, DenseBatch):
        return DenseBatch(
            dataset_name=batch.dataset_name,
            task_name=batch.task_name,
            case_id=batch.case_id,
            x=move(batch.x),
            y=move(batch.y),
            coords=move(batch.coords),
            cond_numeric=move(batch.cond_numeric),
            cond_mask=move(batch.cond_mask),
            cond_category={key: move(value) for key, value in batch.cond_category.items()},
            valid_mask=move(batch.valid_mask),
            boundary_mask=move(batch.boundary_mask),
            meta=batch.meta,
        )
    return MeshBatch(
        dataset_name=batch.dataset_name,
        task_name=batch.task_name,
        pos=move(batch.pos),
        x_node=move(batch.x_node),
        edge_index=move(batch.edge_index),
        edge_attr=move(batch.edge_attr),
        batch=move(batch.batch),
        query_pos=move(batch.query_pos),
        y=move(batch.y),
        query_batch=move(batch.query_batch),
        cell_index=move(batch.cell_index),
        cell_attr=move(batch.cell_attr),
        target_mask=move(batch.target_mask),
        boundary_mask=move(batch.boundary_mask),
        cond_numeric=move(batch.cond_numeric),
        cond_mask=move(batch.cond_mask),
        cond_category={key: move(value) for key, value in (batch.cond_category or {}).items()},
        case_id=batch.case_id,
        meta=batch.meta,
    )


def build_loader(cfg: dict, split: str) -> DataLoader:
    dataset = build_dataset(cfg, split=split)
    trainer = cfg["trainer"]
    num_workers = int(trainer.get("num_workers", cfg["data"].get("num_workers", 0)))
    return DataLoader(
        dataset,
        batch_size=int(cfg["data"].get("batch_size", 1)),
        shuffle=split == "train",
        num_workers=num_workers,
        pin_memory=bool(trainer.get("pin_memory", False)),
        persistent_workers=bool(trainer.get("persistent_workers", False)) and num_workers > 0,
        collate_fn=collate,
    )


def compute_loss(model: torch.nn.Module, batch: DenseBatch | MeshBatch, cfg: dict) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    pred = model(batch)
    if isinstance(batch, DenseBatch):
        target = batch.y
        mask = batch.valid_mask
        phys = burgers_residual_1d(pred, batch.cond_numeric[:, 0]) if cfg["loss"]["physics"].get("enabled", False) else pred.new_zeros(())
    else:
        target = batch.y
        mask = batch.target_mask
        phys = mesh_smoothness_residual(pred, batch.edge_index) if cfg["loss"]["physics"].get("enabled", False) else pred.new_zeros(())
    data = relative_l2(pred, target, mask)
    mse = masked_mse(pred, target, mask)
    total = data * float(cfg["loss"]["data"].get("weight", 1.0))
    total = total + mse * float(cfg["loss"].get("mse", {}).get("weight", 0.0))
    total = total + phys * float(cfg["loss"]["physics"].get("weight", 0.0))
    logs = {
        "loss_total": float(total.detach().cpu()),
        "loss_data": float(data.detach().cpu()),
        "loss_mse": float(mse.detach().cpu()),
        "loss_phys": float(phys.detach().cpu()),
    }
    return total, logs, pred


def create_run_dir(cfg: dict) -> Path:
    name = cfg.get("experiment", {}).get("name", "experiment")
    model = cfg.get("model", {}).get("name", "model")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.get("run_root", "./runs")) / f"{name}_{model}_{stamp}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    save_env(run_dir / "env.json")
    write_json(run_dir / "data_fingerprint.json", {"fingerprint": tree_fingerprint(cfg["data"].get("root", ""))})
    return run_dir


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(argv if argv is not None else sys.argv[1:])
    set_seed(int(cfg.get("seed", 1)), deterministic=bool(cfg["trainer"].get("deterministic", False)))
    device = resolve_device(cfg)
    run_dir = create_run_dir(cfg)
    logger = get_logger("pcgota.train", run_dir / "train.log")
    logger.info("run_dir=%s device=%s", run_dir, device)
    train_loader = build_loader(cfg, "train")
    val_loader = build_loader(cfg, "val")
    model = build_model(cfg).to(device)
    if bool(cfg["trainer"].get("compile", False)):
        model = torch.compile(model)
    optim_cfg = cfg["optim"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optim_cfg.get("lr", 1.0e-3)),
        weight_decay=float(optim_cfg.get("weight_decay", 0.0)),
        betas=tuple(optim_cfg.get("betas", [0.9, 0.95])),
    )
    max_steps = int(cfg["trainer"].get("max_steps", 20))
    grad_clip = float(cfg["trainer"].get("clip_grad_norm", 1.0))
    best_rel = float("inf")
    step = 0
    iterator = iter(train_loader)
    progress = tqdm(total=max_steps, desc="train", leave=False)
    while step < max_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        batch = move_batch(batch, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, logs, pred = compute_loss(model, batch, cfg)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        step += 1
        logs["grad_norm"] = float(grad_norm.detach().cpu())
        if step % int(cfg["trainer"].get("log_every", 1)) == 0:
            logger.info("step=%d %s", step, logs)
        if step % int(cfg["trainer"].get("val_every", 10)) == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                val_batch = move_batch(next(iter(val_loader)), device)
                _, val_logs, val_pred = compute_loss(model, val_batch, cfg)
                val_metrics = regression_metrics(val_pred, val_batch.y, getattr(val_batch, "target_mask", None))
            val_payload = {**val_logs, **val_metrics, "step": step}
            write_json(run_dir / "metrics" / "val.json", val_payload)
            if val_payload["rel_l2_mean"] < best_rel:
                best_rel = val_payload["rel_l2_mean"]
                save_checkpoint(
                    run_dir / "checkpoints" / "best_rel_l2.pt",
                    {"model": model.state_dict(), "cfg": cfg, "step": step, "metrics": val_payload},
                )
        if step % int(cfg["trainer"].get("save_every", max_steps)) == 0 or step == max_steps:
            save_checkpoint(
                run_dir / "checkpoints" / "last.pt",
                {"model": model.state_dict(), "cfg": cfg, "step": step, "metrics": logs},
            )
        progress.update(1)
    progress.close()
    write_json(run_dir / "metrics" / "train.json", {"step": step, "best_rel_l2": best_rel})
    logger.info("finished step=%d best_rel_l2=%.6f", step, best_rel)


if __name__ == "__main__":
    main()
