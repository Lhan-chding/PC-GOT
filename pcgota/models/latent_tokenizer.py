from __future__ import annotations

import torch
from torch import nn


class PerceiverTokenizer(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, num_tokens: int = 8) -> None:
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(num_tokens, latent_dim) * 0.02)
        self.to_q = nn.Linear(latent_dim, latent_dim)
        self.to_k = nn.Linear(hidden_dim, latent_dim)
        self.to_v = nn.Linear(hidden_dim, latent_dim)
        self.scale = latent_dim**-0.5

    def forward(self, hidden: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        if hidden.ndim > 2:
            pooled = hidden.flatten(2).mean(dim=-1)
            hidden_seq = pooled.unsqueeze(1)
            bsz = hidden.shape[0]
        else:
            assert batch is not None, "batch ids are required for mesh tokenization"
            bsz = int(batch.max().item()) + 1 if batch.numel() else 1
            hidden_seq = []
            for graph_id in range(bsz):
                values = hidden[batch == graph_id]
                hidden_seq.append(values.mean(dim=0, keepdim=True))
            hidden_seq = torch.stack(hidden_seq, dim=0)
        tokens = self.tokens.unsqueeze(0).expand(bsz, -1, -1)
        q = self.to_q(tokens)
        k = self.to_k(hidden_seq)
        v = self.to_v(hidden_seq)
        attn = torch.softmax(q @ k.transpose(-1, -2) * self.scale, dim=-1)
        return attn @ v
