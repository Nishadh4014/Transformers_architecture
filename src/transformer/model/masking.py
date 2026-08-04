"""Attention mask construction helpers.

Convention used throughout the project: a mask value of ``True`` means
"attend to this position", ``False`` means "block it". Masks are broadcast
against attention scores of shape ``(B, H, L_q, L_kv)``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor


def make_padding_mask(seq: Tensor, pad_idx: int = 0) -> Tensor:
    """Build a key-padding mask.

    Args:
        seq: Token ids, shape ``(B, L)``.
        pad_idx: Id reserved for padding.

    Returns:
        Bool tensor of shape ``(B, 1, 1, L)`` — broadcasts over heads and
        query positions.
    """
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_length: int, device: Optional[torch.device] = None) -> Tensor:
    """Build a look-ahead (no-peek) mask of shape ``(1, 1, L, L)``.

    Position *i* may attend to positions ``<= i`` only.
    """
    mask = torch.ones(seq_length, seq_length, dtype=torch.bool, device=device).tril()
    return mask.unsqueeze(0).unsqueeze(0)


def make_target_mask(tgt: Tensor, pad_idx: int = 0) -> Tensor:
    """Combine padding and causal masking for the decoder.

    Returns a bool tensor of shape ``(B, 1, L, L)``.
    """
    pad_mask = make_padding_mask(tgt, pad_idx)  # (B, 1, 1, L)
    causal = make_causal_mask(tgt.size(1), tgt.device)  # (1, 1, L, L)
    return pad_mask & causal


def make_masks(
    src: Tensor,
    tgt: Tensor,
    pad_idx: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Convenience wrapper returning ``(src_mask, tgt_mask)``."""
    return make_padding_mask(src, pad_idx), make_target_mask(tgt, pad_idx)
