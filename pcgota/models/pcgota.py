from __future__ import annotations

import torch
from torch import nn

from pcgota.data.base import DenseBatch, MeshBatch
from pcgota.models.adapters import FiLMAdapter, ResidualAdapter
from pcgota.models.condition import ConditionEncoder
from pcgota.models.decoders import DenseDecoder, MeshDecoder
from pcgota.models.graph_blocks import scatter_mean
from pcgota.models.grid_encoder import GridEncoder
from pcgota.models.latent_operator import LatentOperator
from pcgota.models.latent_tokenizer import PerceiverTokenizer
from pcgota.models.mesh_encoder import MeshEncoder
from pcgota.models.spectral_operator import SpectralFallbackBlock


def _dense_coords_channels(coords: torch.Tensor, batch_size: int, spatial: tuple[int, ...]) -> torch.Tensor:
    if coords.ndim == len(spatial) + 1:
        values = coords.movedim(-1, 0).unsqueeze(0).expand(batch_size, -1, *spatial)
    elif coords.ndim == len(spatial) + 2:
        values = coords.movedim(-1, 1)
    else:
        raise AssertionError(f"coords shape {tuple(coords.shape)} incompatible with spatial {spatial}")
    return values


class PCGOTALite(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        spatial_dims = int(model_cfg.get("spatial_dims", 1))
        hidden_dim = int(model_cfg.get("hidden_dim", 64))
        condition_dim = int(model_cfg.get("condition_dim", 32))
        latent_dim = int(model_cfg.get("latent_dim", hidden_dim))
        depth = int(model_cfg.get("depth", 4))
        out_channels = int(data_cfg.get("t_out", 1)) * int(data_cfg.get("out_channels", 1))
        self.t_out = int(data_cfg.get("t_out", 1))
        self.out_channels = int(data_cfg.get("out_channels", 1))
        self.include_coords = bool(model_cfg.get("include_coords", True))
        self.encoder = GridEncoder(spatial_dims, hidden_dim, depth=depth)
        self.condition = ConditionEncoder(condition_dim=condition_dim)
        self.film = FiLMAdapter(condition_dim, hidden_dim)
        self.tokenizer = PerceiverTokenizer(hidden_dim, latent_dim)
        self.latent_operator = LatentOperator(latent_dim, depth=2)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.spectral = SpectralFallbackBlock(spatial_dims, hidden_dim)
        self.residual_adapter = ResidualAdapter(hidden_dim, int(model_cfg.get("adapter_rank", 16)))
        self.decoder = DenseDecoder(spatial_dims, hidden_dim, out_channels)

    def forward(self, batch: DenseBatch) -> torch.Tensor:
        assert batch.x.ndim >= 4, f"Expected x [B,T,C,*spatial], got {tuple(batch.x.shape)}"
        bsz, _, _, *spatial = batch.x.shape
        x = batch.x.reshape(bsz, batch.x.shape[1] * batch.x.shape[2], *spatial)
        if self.include_coords:
            x = torch.cat([x, _dense_coords_channels(batch.coords.to(x.device), bsz, tuple(spatial))], dim=1)
        cond = self.condition(
            batch.cond_numeric.to(x.device),
            batch.cond_mask.to(x.device),
            {k: v.to(x.device) for k, v in batch.cond_category.items()},
        )
        hidden = self.encoder(x)
        hidden = self.film(hidden, cond)
        tokens = self.latent_operator(self.tokenizer(hidden))
        global_hidden = self.latent_to_hidden(tokens.mean(dim=1))
        while global_hidden.ndim < hidden.ndim:
            global_hidden = global_hidden.unsqueeze(-1)
        hidden = hidden + global_hidden
        hidden = self.spectral(hidden)
        hidden = self.residual_adapter(hidden)
        out = self.decoder(hidden)
        return out.reshape(bsz, self.t_out, self.out_channels, *spatial)


class PCGOTAMesh(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        hidden_dim = int(model_cfg.get("hidden_dim", 64))
        condition_dim = int(model_cfg.get("condition_dim", 32))
        latent_dim = int(model_cfg.get("latent_dim", hidden_dim))
        out_channels = int(data_cfg.get("out_channels", 4))
        self.encoder = MeshEncoder(
            hidden_dim=hidden_dim,
            steps=int(model_cfg.get("message_passing_steps", 3)),
            edge_dim=int(model_cfg.get("edge_dim", 3)),
        )
        self.condition = ConditionEncoder(condition_dim=condition_dim)
        self.condition_to_hidden = nn.Linear(condition_dim, hidden_dim)
        self.tokenizer = PerceiverTokenizer(hidden_dim, latent_dim)
        self.latent_operator = LatentOperator(latent_dim, depth=2)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.residual_adapter = ResidualAdapter(hidden_dim, int(model_cfg.get("adapter_rank", 16)))
        self.decoder = MeshDecoder(hidden_dim, out_channels)

    def forward(self, batch: MeshBatch) -> torch.Tensor:
        assert batch.pos.ndim == 2, f"pos must be [N,D], got {tuple(batch.pos.shape)}"
        assert batch.query_pos.ndim == 2, f"query_pos must be [Q,D], got {tuple(batch.query_pos.shape)}"
        device = batch.pos.device
        num_graphs = int(batch.batch.max().item()) + 1 if batch.batch.numel() else 1
        cond = self.condition(
            batch.cond_numeric.to(device) if batch.cond_numeric is not None else None,
            batch.cond_mask.to(device) if batch.cond_mask is not None else None,
            {k: v.to(device) for k, v in (batch.cond_category or {}).items()},
            batch_size=num_graphs,
            device=device,
        )
        hidden = self.encoder(batch.pos, batch.x_node, batch.edge_index, batch.edge_attr)
        hidden = hidden + self.condition_to_hidden(cond)[batch.batch]
        tokens = self.latent_operator(self.tokenizer(hidden, batch.batch))
        graph_context = scatter_mean(hidden, batch.batch, dim_size=num_graphs)
        graph_context = graph_context + self.latent_to_hidden(tokens.mean(dim=1))
        query_context = graph_context[batch.query_batch]
        query_context = self.residual_adapter(query_context.unsqueeze(-1)).squeeze(-1)
        return self.decoder(batch.query_pos, query_context)
