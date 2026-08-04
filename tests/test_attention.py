"""Tests for multi-head attention and masking."""

from __future__ import annotations

import pytest
import torch

from transformer.model import MultiHeadAttention
from transformer.model.masking import (
    make_causal_mask,
    make_padding_mask,
    make_target_mask,
)


def test_output_shape_matches_query():
    attn = MultiHeadAttention(d_model=32, num_heads=4)
    x = torch.randn(2, 7, 32)
    assert attn(x, x, x).shape == (2, 7, 32)


def test_cross_attention_shapes():
    attn = MultiHeadAttention(d_model=32, num_heads=4)
    q = torch.randn(2, 5, 32)
    kv = torch.randn(2, 9, 32)
    assert attn(q, kv, kv).shape == (2, 5, 32)


def test_d_model_must_divide_by_heads():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_model=30, num_heads=4)


def test_attention_probabilities_sum_to_one():
    attn = MultiHeadAttention(d_model=16, num_heads=2)
    q = k = v = torch.randn(2, 2, 6, 8)  # (B, H, L, d_k)
    _, probs = attn.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(probs.sum(dim=-1)), atol=1e-5)


def test_causal_mask_blocks_future_positions():
    attn = MultiHeadAttention(d_model=16, num_heads=2)
    q = k = v = torch.randn(1, 2, 5, 8)  # (B, H, L, d_k)
    mask = make_causal_mask(5)
    _, probs = attn.scaled_dot_product_attention(q, k, v, mask)
    upper = torch.triu(torch.ones(5, 5), diagonal=1).bool()
    assert probs[0, :, upper].abs().max() < 1e-6


def test_padding_mask_shape_and_values():
    seq = torch.tensor([[5, 6, 0, 0], [7, 8, 9, 0]])
    mask = make_padding_mask(seq, pad_idx=0)
    assert mask.shape == (2, 1, 1, 4)
    assert mask[0, 0, 0].tolist() == [True, True, False, False]


def test_target_mask_combines_padding_and_causality():
    tgt = torch.tensor([[2, 5, 6, 0]])
    mask = make_target_mask(tgt, pad_idx=0)
    assert mask.shape == (1, 1, 4, 4)
    assert not bool(mask[0, 0, 0, 1])  # no peeking ahead
    assert not bool(mask[0, 0, 3, 3])  # padded key is blocked


def test_need_weights_records_attention_map():
    attn = MultiHeadAttention(d_model=16, num_heads=2)
    x = torch.randn(1, 4, 16)
    attn(x, x, x, need_weights=True)
    assert attn.last_attention is not None
    assert attn.last_attention.shape == (1, 2, 4, 4)
