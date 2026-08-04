"""Loss functions and evaluation metrics."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from ..data.vocab import PAD_IDX


def build_criterion(
    label_smoothing: float = 0.0,
    pad_idx: int = PAD_IDX,
) -> nn.Module:
    """Cross-entropy that ignores padding, optionally with label smoothing.

    Label smoothing (§5.4 of the paper, ``eps_ls = 0.1``) hurts perplexity but
    improves accuracy and BLEU by discouraging over-confident predictions.
    """
    return nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=label_smoothing)


def compute_loss(
    criterion: nn.Module,
    logits: Tensor,
    targets: Tensor,
) -> Tensor:
    """Flatten ``(B, L, V)`` logits and ``(B, L)`` targets, then reduce."""
    return criterion(
        logits.contiguous().view(-1, logits.size(-1)),
        targets.contiguous().view(-1),
    )


@torch.no_grad()
def token_accuracy(
    logits: Tensor,
    targets: Tensor,
    pad_idx: int = PAD_IDX,
) -> float:
    """Fraction of non-padding target tokens predicted correctly."""
    preds = logits.argmax(dim=-1)
    mask = targets != pad_idx
    total = int(mask.sum())
    if total == 0:
        return 0.0
    return float((preds.eq(targets) & mask).sum()) / total


def perplexity(loss: float) -> float:
    """``exp(loss)``, clamped so huge early losses don't overflow."""
    return math.exp(min(loss, 20.0))
