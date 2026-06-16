from __future__ import annotations

import torch

from pcgota.data.base import DenseBatch, MeshBatch


def _check_finite(name: str, tensor: torch.Tensor | None) -> None:
    if tensor is None:
        return
    if not torch.isfinite(tensor).all():
        bad = (~torch.isfinite(tensor)).sum().item()
        min_value = torch.nan_to_num(tensor).min().item()
        max_value = torch.nan_to_num(tensor).max().item()
        raise ValueError(f"{name} has {bad} non-finite values, min={min_value}, max={max_value}")


def validate_dense_batch(batch: DenseBatch) -> None:
    assert batch.x.ndim >= 4, f"Expected x [B,T,C,*spatial], got {tuple(batch.x.shape)}"
    assert batch.y.ndim >= 4, f"Expected y [B,T,C,*spatial], got {tuple(batch.y.shape)}"
    assert batch.x.shape[0] == batch.y.shape[0], "x/y batch size mismatch"
    assert batch.cond_numeric.ndim == 2, "cond_numeric must be [B,P]"
    assert batch.cond_mask.shape == batch.cond_numeric.shape, "cond_mask shape mismatch"
    assert batch.cond_numeric.shape[0] == batch.x.shape[0], "condition batch size mismatch"
    assert batch.coords.ndim >= 2, f"coords must include spatial and coordinate dims: {batch.coords.shape}"
    assert batch.coords.shape[-1] in (1, 2, 3), f"coords last dim must be 1/2/3: {batch.coords.shape}"
    if batch.valid_mask is not None:
        assert batch.valid_mask.shape == batch.y.shape, "valid_mask must match y shape"
    _check_finite("dense.x", batch.x)
    _check_finite("dense.y", batch.y)
    _check_finite("dense.coords", batch.coords)
    _check_finite("dense.cond_numeric", batch.cond_numeric)


def validate_mesh_batch(batch: MeshBatch) -> None:
    assert batch.pos.ndim == 2, f"pos must be [N,D], got {tuple(batch.pos.shape)}"
    assert batch.x_node.ndim == 2, f"x_node must be [N,C], got {tuple(batch.x_node.shape)}"
    assert batch.pos.shape[0] == batch.x_node.shape[0], "pos/x_node N mismatch"
    assert batch.edge_index.ndim == 2 and batch.edge_index.shape[0] == 2, "edge_index must be [2,E]"
    assert batch.batch.ndim == 1 and batch.batch.shape[0] == batch.pos.shape[0], "batch must be [N]"
    assert batch.query_pos.ndim == 2, "query_pos must be [Q,D]"
    assert batch.y.ndim == 2, "y must be [Q,C]"
    assert batch.query_pos.shape[0] == batch.y.shape[0], "query_pos/y Q mismatch"
    assert batch.query_batch.shape[0] == batch.query_pos.shape[0], "query_batch Q mismatch"
    if batch.edge_attr is not None:
        assert batch.edge_attr.ndim == 2 and batch.edge_attr.shape[0] == batch.edge_index.shape[1]
    if batch.target_mask is not None:
        assert batch.target_mask.shape == batch.y.shape, "target_mask must match y"
    if batch.cond_numeric is not None:
        assert batch.cond_numeric.ndim == 2, "mesh cond_numeric must be [B,P]"
    _check_finite("mesh.pos", batch.pos)
    _check_finite("mesh.x_node", batch.x_node)
    _check_finite("mesh.query_pos", batch.query_pos)
    _check_finite("mesh.y", batch.y)


def validate_batch(batch: DenseBatch | MeshBatch) -> None:
    if isinstance(batch, DenseBatch):
        validate_dense_batch(batch)
    elif isinstance(batch, MeshBatch):
        validate_mesh_batch(batch)
    else:
        raise TypeError(f"Unsupported batch type: {type(batch).__name__}")
