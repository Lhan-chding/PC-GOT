from __future__ import annotations

import torch
from torch import nn

from pcgota.data.base import MeshBatch
from pcgota.models.condition import MLP
from pcgota.models.graph_blocks import MessagePassingBlock, scatter_mean


class MeshGraphNetBaseline(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        hidden = int(model_cfg.get("hidden_dim", 64))
        self.node_in = MLP(None, hidden, hidden, depth=2)
        self.blocks = nn.ModuleList(
            [
                MessagePassingBlock(hidden, edge_dim=int(model_cfg.get("edge_dim", 4)))
                for _ in range(int(model_cfg.get("message_passing_steps", 3)))
            ]
        )
        self.decoder = MLP(None, hidden, int(data_cfg.get("out_channels", 4)), depth=3)

    def forward(self, batch: MeshBatch) -> torch.Tensor:
        assert batch.pos.ndim == 2 and batch.x_node.ndim == 2, "mesh inputs must be rank-2"
        hidden = self.node_in(torch.cat([batch.pos, batch.x_node], dim=-1))
        for block in self.blocks:
            hidden = block(hidden, batch.edge_index, batch.edge_attr)
        graph = scatter_mean(hidden, batch.batch)
        query_context = graph[batch.query_batch]
        return self.decoder(torch.cat([batch.query_pos, query_context], dim=-1))
