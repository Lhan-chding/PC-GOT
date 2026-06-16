from __future__ import annotations

import torch
from torch import nn

from pcgota.data.base import DenseBatch
from pcgota.models.condition import MLP


class DeepONetBaseline(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        hidden = int(model_cfg.get("hidden_dim", 64))
        latent = int(model_cfg.get("latent_dim", hidden))
        self.t_out = int(data_cfg.get("t_out", 1))
        self.out_channels = int(data_cfg.get("out_channels", 1))
        self.branch = MLP(None, hidden, latent, depth=int(model_cfg.get("depth", 3)))
        self.trunk = MLP(None, hidden, latent * self.out_channels * self.t_out, depth=3)

    def forward(self, batch: DenseBatch) -> torch.Tensor:
        assert batch.x.ndim >= 4, f"Expected DenseBatch.x [B,T,C,*spatial], got {tuple(batch.x.shape)}"
        bsz, _, _, *spatial = batch.x.shape
        branch = self.branch(batch.x.flatten(1))
        coords = batch.coords.to(batch.x.device).reshape(-1, batch.coords.shape[-1])
        trunk = self.trunk(coords).view(coords.shape[0], branch.shape[-1], self.t_out * self.out_channels)
        out = torch.einsum("bl,nlo->bno", branch, trunk)
        out = out.transpose(1, 2).reshape(bsz, self.t_out, self.out_channels, *spatial)
        return out
