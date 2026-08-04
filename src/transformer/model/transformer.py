"""Full encoder-decoder Transformer."""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .layers import DecoderLayer, EncoderLayer
from .masking import make_padding_mask, make_target_mask
from .positional_encoding import PositionalEncoding


class Encoder(nn.Module):
    """Stack of ``num_layers`` identical encoder blocks."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        max_seq_length: int,
        dropout: float,
        activation: str,
        pre_norm: bool,
        pad_idx: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, num_heads, d_ff, dropout, activation, pre_norm)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model) if pre_norm else nn.Identity()

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tensor:
        # Embedding scaling from §3.4 of the paper.
        x = self.positional_encoding(self.embedding(src) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, src_mask, need_weights)
        return self.norm(x)


class Decoder(nn.Module):
    """Stack of ``num_layers`` identical decoder blocks."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        max_seq_length: int,
        dropout: float,
        activation: str,
        pre_norm: bool,
        pad_idx: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        self.layers = nn.ModuleList(
            DecoderLayer(d_model, num_heads, d_ff, dropout, activation, pre_norm)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model) if pre_norm else nn.Identity()

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tensor:
        x = self.positional_encoding(self.embedding(tgt) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask, need_weights)
        return self.norm(x)


class Transformer(nn.Module):
    """Sequence-to-sequence Transformer.

    Args:
        src_vocab_size: Source vocabulary size.
        tgt_vocab_size: Target vocabulary size.
        d_model: Model dimension.
        num_heads: Attention heads per layer.
        num_layers: Number of encoder and decoder blocks.
        d_ff: Feed-forward inner dimension.
        max_seq_length: Maximum supported sequence length.
        dropout: Dropout probability used throughout.
        activation: FFN activation (``relu`` / ``gelu`` / ``silu``).
        pre_norm: Use Pre-LN residual arrangement instead of Post-LN.
        pad_idx: Padding token id, masked out of attention and the loss.
        tie_embeddings: Share weights between the decoder embedding and the
            output projection (requires matching vocab sizes for full tying).

    Example:
        >>> model = Transformer(1000, 1000, d_model=64, num_heads=4,
        ...                     num_layers=2, d_ff=128, max_seq_length=32)
        >>> src = torch.randint(1, 1000, (2, 10))
        >>> tgt = torch.randint(1, 1000, (2, 12))
        >>> model(src, tgt).shape
        torch.Size([2, 12, 1000])
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        max_seq_length: int = 512,
        dropout: float = 0.1,
        activation: str = "relu",
        pre_norm: bool = False,
        pad_idx: int = 0,
        tie_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size

        self.encoder = Encoder(
            src_vocab_size, d_model, num_heads, num_layers, d_ff,
            max_seq_length, dropout, activation, pre_norm, pad_idx,
        )
        self.decoder = Decoder(
            tgt_vocab_size, d_model, num_heads, num_layers, d_ff,
            max_seq_length, dropout, activation, pre_norm, pad_idx,
        )
        self.generator = nn.Linear(d_model, tgt_vocab_size)

        if tie_embeddings:
            self.generator.weight = self.decoder.embedding.weight

        self._init_parameters()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _init_parameters(self) -> None:
        """Xavier-uniform init for all matrices, zeros for biases."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
            if isinstance(m, nn.Embedding) and m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].fill_(0)

    # ------------------------------------------------------------------
    # Forward / helpers
    # ------------------------------------------------------------------
    def encode(self, src: Tensor, src_mask: Optional[Tensor] = None) -> Tensor:
        """Run the encoder stack; returns memory of shape ``(B, L_src, D)``."""
        if src_mask is None:
            src_mask = make_padding_mask(src, self.pad_idx)
        return self.encoder(src, src_mask)

    def decode(
        self,
        tgt: Tensor,
        memory: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Run the decoder stack; returns hidden states ``(B, L_tgt, D)``."""
        if tgt_mask is None:
            tgt_mask = make_target_mask(tgt, self.pad_idx)
        return self.decoder(tgt, memory, src_mask, tgt_mask)

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        """Teacher-forced forward pass returning logits ``(B, L_tgt, V_tgt)``.

        ``tgt`` is expected to be the *shifted* target (i.e. everything but the
        final token); the loss is computed against ``tgt[:, 1:]``.
        """
        src_mask = make_padding_mask(src, self.pad_idx)
        tgt_mask = make_target_mask(tgt, self.pad_idx)

        memory = self.encoder(src, src_mask)
        hidden = self.decoder(tgt, memory, src_mask, tgt_mask)
        return self.generator(hidden)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def num_parameters(self, trainable_only: bool = True) -> int:
        """Total parameter count."""
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad or not trainable_only
        )

    def attention_maps(self) -> List[Tensor]:
        """Collect the most recent attention matrices from every sublayer.

        Only populated for passes run with ``need_weights=True``.
        """
        maps: List[Tensor] = []
        for module in self.modules():
            attn = getattr(module, "last_attention", None)
            if attn is not None:
                maps.append(attn)
        return maps
