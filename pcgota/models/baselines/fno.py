from __future__ import annotations

import torch
from torch import nn

from pcgota.data.base import DenseBatch
from pcgota.models.grid_encoder import GridEncoder
from pcgota.models.decoders import DenseDecoder


class FNOBaseline(nn.Module):
    """FNO-compatible baseline interface with a local pointwise fallback."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        spatial_dims = int(model_cfg.get("spatial_dims", 1))
        hidden = int(model_cfg.get("hidden_channels", 32))
        self.t_out = int(data_cfg.get("t_out", 1))
        self.out_channels = int(data_cfg.get("out_channels", 1))
        self.include_coords = bool(model_cfg.get("include_coords", True))
        self.encoder = GridEncoder(spatial_dims, hidden, depth=int(model_cfg.get("depth", 4)))
        self.decoder = DenseDecoder(spatial_dims, hidden, self.t_out * self.out_channels)

    def forward(self, batch: DenseBatch) -> torch.Tensor:
        assert batch.x.ndim >= 4, f"Expected DenseBatch.x [B,T,C,*spatial], got {tuple(batch.x.shape)}"
        bsz, _, _, *spatial = batch.x.shape
        x = batch.x.reshape(bsz, batch.x.shape[1] * batch.x.shape[2], *spatial)
        if self.include_coords:
            coords = batch.coords.to(x.device)
            if coords.ndim == len(spatial) + 1:
                coords = coords.movedim(-1, 0).unsqueeze(0).expand(bsz, -1, *spatial)
            else:
                coords = coords.movedim(-1, 1)
            x = torch.cat([x, coords], dim=1)
        out = self.decoder(self.encoder(x))
        return out.reshape(bsz, self.t_out, self.out_channels, *spatial)
