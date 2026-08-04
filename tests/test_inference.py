"""Tests for the inference pipeline."""

from __future__ import annotations

import torch

from transformer.data.preprocessing import build_dataloaders
from transformer.data.vocab import BOS_IDX, EOS_IDX
from transformer.inference import Predictor, beam_search_decode, greedy_decode
from transformer.training import Trainer


def _src_batch(batch_size: int = 2, length: int = 6, vocab: int = 40) -> torch.Tensor:
    src = torch.randint(4, vocab, (batch_size, length))
    src[:, 0] = BOS_IDX
    src[:, -1] = EOS_IDX
    return src


def test_greedy_decode_shape_and_bos(tiny_model):
    out = greedy_decode(tiny_model, _src_batch(), max_new_tokens=5)
    assert out.shape[0] == 2
    assert out.shape[1] <= 6
    assert bool((out[:, 0] == BOS_IDX).all())


def test_greedy_decode_is_deterministic(tiny_model):
    src = _src_batch()
    a = greedy_decode(tiny_model, src, max_new_tokens=5)
    b = greedy_decode(tiny_model, src, max_new_tokens=5)
    assert torch.equal(a, b)


def test_beam_search_shape(tiny_model):
    out = beam_search_decode(tiny_model, _src_batch(), beam_size=3, max_new_tokens=5)
    assert out.shape[0] == 2
    assert bool((out[:, 0] == BOS_IDX).all())


def test_beam_search_respects_max_new_tokens(tiny_model):
    out = beam_search_decode(tiny_model, _src_batch(1), beam_size=2, max_new_tokens=4)
    assert out.shape[1] <= 5  # BOS + up to 4 generated


def test_predictor_from_checkpoint_roundtrip(tiny_config, tiny_model, tmp_path):
    tiny_config.training.checkpoint_dir = str(tmp_path / "ckpt")
    bundle = build_dataloaders(tiny_config.data)
    Trainer(tiny_model, tiny_config, bundle.train_loader, bundle.valid_loader).fit()

    predictor = Predictor.from_checkpoint(tmp_path / "ckpt" / "best.pt", device="cpu")
    out = predictor.generate(_src_batch(), strategy="greedy", max_new_tokens=5)
    assert out.shape[0] == 2


def test_predictor_decode_ids_without_vocab(tiny_config, tiny_model):
    predictor = Predictor(tiny_model, tiny_config)
    assert predictor.decode_ids([BOS_IDX, 7, 8, EOS_IDX]) == "7 8"
