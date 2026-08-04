"""Encoder and decoder blocks.

Both blocks support ``pre_norm`` (Pre-LN, as in most modern implementations —
more stable, trains without warmup) and the original Post-LN arrangement from
the 2017 paper. Post-LN is the default so behaviour matches the reference.
"""

from __future__ import annotations

from typing import Optional

import torch.nn as nn
from torch import Tensor

from .attention import MultiHeadAttention
from .feed_forward import PositionWiseFeedForward


class EncoderLayer(nn.Module):
    """Self-attention sublayer followed by a position-wise FFN sublayer."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
        pre_norm: bool = False,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm

        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout, activation)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        src_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tensor:
        if self.pre_norm:
            h = self.norm1(x)
            x = x + self.dropout(self.self_attn(h, h, h, src_mask, need_weights))
            h = self.norm2(x)
            x = x + self.dropout(self.feed_forward(h))
        else:
            x = self.norm1(
                x + self.dropout(self.self_attn(x, x, x, src_mask, need_weights))
            )
            x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x


class DecoderLayer(nn.Module):
    """Masked self-attention, encoder-decoder cross-attention, then FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "relu",
        pre_norm: bool = False,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm

        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout, activation)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tensor:
        if self.pre_norm:
            h = self.norm1(x)
            x = x + self.dropout(self.self_attn(h, h, h, tgt_mask, need_weights))
            h = self.norm2(x)
            x = x + self.dropout(
                self.cross_attn(h, memory, memory, src_mask, need_weights)
            )
            h = self.norm3(x)
            x = x + self.dropout(self.feed_forward(h))
        else:
            x = self.norm1(
                x + self.dropout(self.self_attn(x, x, x, tgt_mask, need_weights))
            )
            x = self.norm2(
                x
                + self.dropout(
                    self.cross_attn(x, memory, memory, src_mask, need_weights)
                )
            )
            x = self.norm3(x + self.dropout(self.feed_forward(x)))
        return x
