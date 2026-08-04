"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
import torch

from transformer.config import Config
from transformer.model import Transformer


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(0)


@pytest.fixture
def tiny_config(tmp_path) -> Config:
    cfg = Config()
    cfg.model.d_model = 32
    cfg.model.num_heads = 4
    cfg.model.num_layers = 2
    cfg.model.d_ff = 64
    cfg.model.max_seq_length = 24
    cfg.model.dropout = 0.0

    cfg.data.source = "synthetic"
    cfg.data.task = "copy"
    cfg.data.src_vocab_size = 40
    cfg.data.tgt_vocab_size = 40
    cfg.data.train_samples = 32
    cfg.data.valid_samples = 16
    cfg.data.max_seq_length = 8
    cfg.data.batch_size = 8

    cfg.training.epochs = 1
    cfg.training.device = "cpu"
    cfg.training.log_every = 1000
    cfg.training.warmup_steps = 10
    cfg.training.checkpoint_dir = str(tmp_path / "checkpoints")
    return cfg


@pytest.fixture
def tiny_model(tiny_config: Config) -> Transformer:
    m = tiny_config.model
    return Transformer(
        src_vocab_size=tiny_config.data.src_vocab_size,
        tgt_vocab_size=tiny_config.data.tgt_vocab_size,
        d_model=m.d_model,
        num_heads=m.num_heads,
        num_layers=m.num_layers,
        d_ff=m.d_ff,
        max_seq_length=m.max_seq_length,
        dropout=0.0,
    )
