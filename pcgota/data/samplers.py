from __future__ import annotations

import torch


def sample_points(num_points: int, max_points: int | None, seed: int) -> torch.Tensor:
    if max_points is None or num_points <= max_points:
        return torch.arange(num_points, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_points, generator=generator)
    return perm[:max_points].sort().values


def build_knn_graph(pos: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    assert pos.ndim == 2, f"Expected pos [N,D], got {tuple(pos.shape)}"
    num_nodes = pos.shape[0]
    if num_nodes <= 1:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, pos.shape[1] + 1))
    k_eff = min(k, num_nodes - 1)
    dist = torch.cdist(pos.float(), pos.float())
    nearest = dist.topk(k=k_eff + 1, largest=False).indices[:, 1:]
    src = torch.arange(num_nodes, dtype=torch.long).view(-1, 1).expand(-1, k_eff).reshape(-1)
    dst = nearest.reshape(-1)
    edge_index = torch.stack([src, dst], dim=0)
    delta = pos[dst] - pos[src]
    length = delta.norm(dim=-1, keepdim=True)
    edge_attr = torch.cat([delta, length], dim=-1)
    return edge_index, edge_attr
