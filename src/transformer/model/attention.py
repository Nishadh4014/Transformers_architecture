"""Multi-head scaled dot-product attention (Vaswani et al., 2017, §3.2)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class MultiHeadAttention(nn.Module):
    """Multi-head attention.

    Projects queries, keys and values into ``num_heads`` subspaces of size
    ``d_k = d_model // num_heads``, applies scaled dot-product attention in
    each subspace independently, concatenates the results and projects back
    to ``d_model``.

    Args:
        d_model: Model (embedding) dimension.
        num_heads: Number of parallel attention heads. Must divide ``d_model``.
        dropout: Dropout applied to the attention probability matrix.
        bias: Whether the four projections use a bias term.

    Shape:
        - query: :math:`(B, L_q, D)`
        - key/value: :math:`(B, L_{kv}, D)`
        - mask: broadcastable to :math:`(B, H, L_q, L_{kv})`
        - output: :math:`(B, L_q, D)`
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_k)

        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)
        self.W_o = nn.Linear(d_model, d_model, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)

        # Populated when ``need_weights=True``; useful for attention plots.
        self.last_attention: Optional[Tensor] = None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _split_heads(self, x: Tensor) -> Tensor:
        """(B, L, D) -> (B, H, L, d_k)."""
        batch_size, seq_length, _ = x.size()
        return x.view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)

    def _combine_heads(self, x: Tensor) -> Tensor:
        """(B, H, L, d_k) -> (B, L, D)."""
        batch_size, _, seq_length, _ = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_length, self.d_model)

    def scaled_dot_product_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """``Attention(Q, K, V) = softmax(QKᵀ / √d_k) V``."""
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale

        if mask is not None:
            # ``finfo.min`` instead of -1e9 keeps this correct under fp16/bf16.
            scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        return torch.matmul(attn, value), attn

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tensor:
        q = self._split_heads(self.W_q(query))
        k = self._split_heads(self.W_k(key))
        v = self._split_heads(self.W_v(value))

        context, attn = self.scaled_dot_product_attention(q, k, v, mask)
        self.last_attention = attn.detach() if need_weights else None

        return self.W_o(self._combine_heads(context))

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"d_model={self.d_model}, num_heads={self.num_heads}, d_k={self.d_k}"
