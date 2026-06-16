from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class DenseBatch:
    dataset_name: str
    task_name: str
    case_id: list[str]

    # x: [B, T_in, C_in, *spatial]
    # y: [B, T_out, C_out, *spatial]
    x: torch.Tensor
    y: torch.Tensor

    # coords: [B, *spatial, D] or [*spatial, D]
    coords: torch.Tensor

    # cond_numeric: [B, P], cond_mask: [B, P]
    cond_numeric: torch.Tensor
    cond_mask: torch.Tensor

    # Category tensors are [B] or broadcastable to [B].
    cond_category: dict[str, torch.Tensor]

    valid_mask: torch.Tensor | None = None
    boundary_mask: torch.Tensor | None = None
    meta: list[dict[str, Any]] | None = None


@dataclass
class MeshBatch:
    dataset_name: str
    task_name: str

    # PyG-style concatenated graph batch.
    pos: torch.Tensor
    x_node: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor | None
    batch: torch.Tensor

    # Query positions and target field.
    query_pos: torch.Tensor
    y: torch.Tensor
    query_batch: torch.Tensor

    cell_index: torch.Tensor | None = None
    cell_attr: torch.Tensor | None = None
    target_mask: torch.Tensor | None = None
    boundary_mask: torch.Tensor | None = None

    cond_numeric: torch.Tensor | None = None
    cond_mask: torch.Tensor | None = None
    cond_category: dict[str, torch.Tensor] | None = None

    case_id: list[str] | None = None
    meta: list[dict[str, Any]] | None = None
