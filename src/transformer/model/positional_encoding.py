"""Sinusoidal positional encoding (Vaswani et al., 2017, §3.5)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class PositionalEncoding(nn.Module):
    r"""Fixed sinusoidal position signal added to token embeddings.

    .. math::
        PE_{(pos, 2i)}   = \sin(pos / 10000^{2i/d_{model}}) \\
        PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{model}})

    The encoding is deterministic (no learned parameters) and is registered as
    a buffer so it moves with ``.to(device)`` and is saved in ``state_dict``
    only if ``persistent=True``.

    Args:
        d_model: Embedding dimension.
        max_seq_length: Longest sequence the table supports.
        dropout: Dropout applied to the sum of embedding and position signal.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_length: int = 5000,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)[:, : d_model // 2]

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """Add positional encoding to ``x`` of shape ``(B, L, D)``."""
        seq_length = x.size(1)
        if seq_length > self.max_seq_length:
            raise ValueError(
                f"Sequence length {seq_length} exceeds max_seq_length "
                f"{self.max_seq_length}. Increase model.max_seq_length in the config."
            )
        return self.dropout(x + self.pe[:, :seq_length])
