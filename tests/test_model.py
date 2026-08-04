"""Tests for the full model, positional encoding and FFN."""

from __future__ import annotations

import pytest
import torch

from transformer.model import (
    PositionalEncoding,
    PositionWiseFeedForward,
    Transformer,
)


def test_forward_output_shape(tiny_model):
    src = torch.randint(4, 40, (3, 8))
    tgt = torch.randint(4, 40, (3, 6))
    assert tiny_model(src, tgt).shape == (3, 6, 40)


def test_gradients_flow_to_all_parameters(tiny_model):
    src = torch.randint(4, 40, (2, 8))
    tgt = torch.randint(4, 40, (2, 8))
    tiny_model(src, tgt).sum().backward()

    missing = [
        name
        for name, p in tiny_model.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert not missing, f"No gradient for: {missing}"


def test_decoder_is_causal(tiny_model):
    """Changing a later target token must not alter earlier-position logits."""
    tiny_model.eval()
    src = torch.randint(4, 40, (1, 8))
    tgt = torch.randint(4, 40, (1, 6))

    with torch.no_grad():
        baseline = tiny_model(src, tgt)
        perturbed_tgt = tgt.clone()
        perturbed_tgt[0, -1] = (perturbed_tgt[0, -1] + 7) % 40
        perturbed = tiny_model(src, perturbed_tgt)

    assert torch.allclose(baseline[:, :-1], perturbed[:, :-1], atol=1e-5)


def test_encode_decode_roundtrip(tiny_model):
    src = torch.randint(4, 40, (2, 8))
    tgt = torch.randint(4, 40, (2, 5))
    memory = tiny_model.encode(src)
    hidden = tiny_model.decode(tgt, memory)
    assert memory.shape == (2, 8, tiny_model.d_model)
    assert hidden.shape == (2, 5, tiny_model.d_model)


def test_parameter_count_is_positive(tiny_model):
    assert tiny_model.num_parameters() > 0


def test_positional_encoding_is_additive_and_bounded():
    pe = PositionalEncoding(d_model=16, max_seq_length=50)
    x = torch.zeros(1, 10, 16)
    out = pe(x)
    assert out.shape == (1, 10, 16)
    assert out.abs().max() <= 1.0 + 1e-6


def test_positional_encoding_rejects_too_long_sequence():
    pe = PositionalEncoding(d_model=16, max_seq_length=4)
    with pytest.raises(ValueError, match="exceeds max_seq_length"):
        pe(torch.zeros(1, 5, 16))


def test_positional_encoding_differs_per_position():
    pe = PositionalEncoding(d_model=16, max_seq_length=10)
    encoded = pe(torch.zeros(1, 10, 16))[0]
    assert not torch.allclose(encoded[0], encoded[1])


def test_feed_forward_shape_preserved():
    ffn = PositionWiseFeedForward(d_model=16, d_ff=32)
    x = torch.randn(2, 5, 16)
    assert ffn(x).shape == x.shape


def test_feed_forward_rejects_unknown_activation():
    with pytest.raises(ValueError, match="Unknown activation"):
        PositionWiseFeedForward(16, 32, activation="banana")


@pytest.mark.parametrize("pre_norm", [False, True])
def test_both_norm_arrangements_run(pre_norm):
    model = Transformer(
        20, 20, d_model=16, num_heads=2, num_layers=1, d_ff=32,
        max_seq_length=16, dropout=0.0, pre_norm=pre_norm,
    )
    src = torch.randint(4, 20, (2, 6))
    tgt = torch.randint(4, 20, (2, 6))
    assert model(src, tgt).shape == (2, 6, 20)


def test_padding_embeddings_are_zero(tiny_model):
    assert torch.allclose(
        tiny_model.encoder.embedding.weight[tiny_model.pad_idx],
        torch.zeros(tiny_model.d_model),
    )
