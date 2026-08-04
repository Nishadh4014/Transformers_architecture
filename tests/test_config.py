"""Tests for the config layer."""

from __future__ import annotations

import pytest

from transformer.config import Config, ModelConfig


def test_defaults_are_paper_base():
    cfg = ModelConfig()
    assert (cfg.d_model, cfg.num_heads, cfg.num_layers, cfg.d_ff) == (512, 8, 6, 2048)


def test_invalid_head_division_raises():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=100, num_heads=8)


def test_invalid_dropout_raises():
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(dropout=1.5)


def test_yaml_roundtrip(tmp_path):
    cfg = Config()
    cfg.experiment_name = "roundtrip"
    cfg.training.epochs = 7
    path = tmp_path / "cfg.yaml"
    cfg.save(path)

    loaded = Config.from_yaml(path)
    assert loaded.experiment_name == "roundtrip"
    assert loaded.training.epochs == 7


def test_dotted_overrides():
    cfg = Config().apply_overrides({"training.lr": 3e-4, "data.batch_size": 8})
    assert cfg.training.lr == 3e-4
    assert cfg.data.batch_size == 8


def test_none_overrides_are_ignored():
    cfg = Config().apply_overrides({"training.lr": None})
    assert cfg.training.lr == 1e-4


def test_unknown_override_key_raises():
    with pytest.raises(KeyError):
        Config().apply_overrides({"training.nonexistent": 1})
