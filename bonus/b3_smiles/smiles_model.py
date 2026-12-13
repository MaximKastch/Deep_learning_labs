from __future__ import annotations

import torch
import torch.nn as nn

from modules.transformer import TransformerEncoder


class SmilesTransformerRegressor(nn.Module):


    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        d_ff: int = 256,
        num_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ) -> None:

        super().__init__()
        self.encoder = TransformerEncoder(
            vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout, pad_idx
        )
        self.head = nn.Linear(d_model, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:

        hidden = self.encoder(input_ids, attention_mask)
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


class BagOfTokensBaseline(nn.Module):


    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        pad_idx: int = 0,
    ) -> None:

        super().__init__()
        if vocab_size < 1 or embed_dim < 1:
            raise ValueError(
                f"vocab_size and embed_dim must be positive: {vocab_size}, {embed_dim}"
            )
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.head = nn.Linear(embed_dim, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:

        embedded = self.embed(input_ids)
        mask = attention_mask.unsqueeze(-1).to(embedded.dtype)
        pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)
