from __future__ import annotations

import torch

from pcgota.data.base import DenseBatch, MeshBatch
from pcgota.data.validators import validate_batch


def dense_collate(samples: list[DenseBatch]) -> DenseBatch:
    first = samples[0]
    x = torch.stack([s.x for s in samples], dim=0)
    y = torch.stack([s.y for s in samples], dim=0)
    cond_numeric = torch.stack([s.cond_numeric for s in samples], dim=0)
    cond_mask = torch.stack([s.cond_mask for s in samples], dim=0)
    coords = first.coords
    if any(not torch.equal(s.coords, coords) for s in samples[1:]):
        coords = torch.stack([s.coords for s in samples], dim=0)
    cond_category = {
        key: torch.stack([s.cond_category[key] for s in samples], dim=0)
        for key in first.cond_category
    }
    valid_mask = None
    if first.valid_mask is not None:
        valid_mask = torch.stack([s.valid_mask for s in samples], dim=0)
    boundary_mask = None
    if first.boundary_mask is not None:
        boundary_mask = torch.stack([s.boundary_mask for s in samples], dim=0)
    batch = DenseBatch(
        dataset_name=first.dataset_name,
        task_name=first.task_name,
        case_id=[case for sample in samples for case in sample.case_id],
        x=x,
        y=y,
        coords=coords,
        cond_numeric=cond_numeric,
        cond_mask=cond_mask,
        cond_category=cond_category,
        valid_mask=valid_mask,
        boundary_mask=boundary_mask,
        meta=[m for sample in samples for m in (sample.meta or [])],
    )
    validate_batch(batch)
    return batch


def _cat_optional(items: list[torch.Tensor | None], dim: int = 0) -> torch.Tensor | None:
    if items[0] is None:
        return None
    return torch.cat([item for item in items if item is not None], dim=dim)


def mesh_collate(samples: list[MeshBatch]) -> MeshBatch:
    first = samples[0]
    pos_parts: list[torch.Tensor] = []
    x_parts: list[torch.Tensor] = []
    edge_parts: list[torch.Tensor] = []
    edge_attr_parts: list[torch.Tensor] = []
    batch_parts: list[torch.Tensor] = []
    query_parts: list[torch.Tensor] = []
    y_parts: list[torch.Tensor] = []
    query_batch_parts: list[torch.Tensor] = []
    cell_parts: list[torch.Tensor] = []
    target_mask_parts: list[torch.Tensor] = []
    node_offset = 0
    for graph_id, sample in enumerate(samples):
        n = sample.pos.shape[0]
        q = sample.query_pos.shape[0]
        pos_parts.append(sample.pos)
        x_parts.append(sample.x_node)
        edge_parts.append(sample.edge_index + node_offset)
        if sample.edge_attr is not None:
            edge_attr_parts.append(sample.edge_attr)
        batch_parts.append(torch.full((n,), graph_id, dtype=torch.long))
        query_parts.append(sample.query_pos)
        y_parts.append(sample.y)
        query_batch_parts.append(torch.full((q,), graph_id, dtype=torch.long))
        if sample.cell_index is not None:
            cell_parts.append(sample.cell_index + node_offset)
        if sample.target_mask is not None:
            target_mask_parts.append(sample.target_mask)
        node_offset += n

    cond_numeric = None
    cond_mask = None
    if first.cond_numeric is not None:
        cond_numeric = torch.stack([s.cond_numeric for s in samples], dim=0)
    if first.cond_mask is not None:
        cond_mask = torch.stack([s.cond_mask for s in samples], dim=0)
    cond_category = None
    if first.cond_category is not None:
        cond_category = {
            key: torch.stack([s.cond_category[key] for s in samples], dim=0)
            for key in first.cond_category
        }

    batch = MeshBatch(
        dataset_name=first.dataset_name,
        task_name=first.task_name,
        pos=torch.cat(pos_parts, dim=0),
        x_node=torch.cat(x_parts, dim=0),
        edge_index=torch.cat(edge_parts, dim=1),
        edge_attr=torch.cat(edge_attr_parts, dim=0) if edge_attr_parts else None,
        batch=torch.cat(batch_parts, dim=0),
        query_pos=torch.cat(query_parts, dim=0),
        y=torch.cat(y_parts, dim=0),
        query_batch=torch.cat(query_batch_parts, dim=0),
        cell_index=torch.cat(cell_parts, dim=0) if cell_parts else None,
        cell_attr=_cat_optional([s.cell_attr for s in samples], dim=0),
        target_mask=torch.cat(target_mask_parts, dim=0) if target_mask_parts else None,
        boundary_mask=_cat_optional([s.boundary_mask for s in samples], dim=0),
        cond_numeric=cond_numeric,
        cond_mask=cond_mask,
        cond_category=cond_category,
        case_id=[case for sample in samples for case in (sample.case_id or [])],
        meta=[m for sample in samples for m in (sample.meta or [])],
    )
    validate_batch(batch)
    return batch


def collate(samples: list[DenseBatch | MeshBatch]) -> DenseBatch | MeshBatch:
    if isinstance(samples[0], DenseBatch):
        return dense_collate(samples)  # type: ignore[arg-type]
    if isinstance(samples[0], MeshBatch):
        return mesh_collate(samples)  # type: ignore[arg-type]
    raise TypeError(f"Unsupported sample type: {type(samples[0]).__name__}")
