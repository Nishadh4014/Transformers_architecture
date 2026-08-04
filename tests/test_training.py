"""Tests for the training pipeline."""

from __future__ import annotations

import torch
from torch.optim import AdamW

from transformer.data.preprocessing import build_dataloaders
from transformer.training import Trainer, build_scheduler, noam_lambda
from transformer.training.losses import build_criterion, compute_loss, token_accuracy


def test_noam_schedule_peaks_at_warmup():
    fn = noam_lambda(d_model=512, warmup_steps=100)
    assert fn(50) < fn(100)
    assert fn(200) < fn(100)


def test_scheduler_none_returns_none(tiny_model):
    assert build_scheduler(AdamW(tiny_model.parameters()), "none", 32, 10) is None


def test_criterion_ignores_padding():
    """Padded positions must not contribute to the loss."""
    criterion = build_criterion(label_smoothing=0.0, pad_idx=0)
    logits = torch.randn(1, 3, 5)

    with_padding = compute_loss(criterion, logits, torch.tensor([[1, 2, 0]]))
    without_padding = compute_loss(criterion, logits[:, :2], torch.tensor([[1, 2]]))
    assert torch.allclose(with_padding, without_padding, atol=1e-6)


def test_token_accuracy_perfect_prediction():
    targets = torch.tensor([[1, 2, 3]])
    logits = torch.nn.functional.one_hot(targets, num_classes=5).float() * 10
    assert token_accuracy(logits, targets, pad_idx=0) == 1.0


def test_trainer_runs_one_epoch_and_reduces_loss(tiny_config, tiny_model):
    tiny_config.training.epochs = 3
    tiny_config.training.lr = 1e-3
    tiny_config.training.scheduler = "none"

    bundle = build_dataloaders(tiny_config.data)
    trainer = Trainer(tiny_model, tiny_config, bundle.train_loader, bundle.valid_loader)
    history = trainer.fit()

    assert len(history) == 3
    assert history[-1].train_loss < history[0].train_loss


def test_trainer_writes_checkpoints(tiny_config, tiny_model, tmp_path):
    tiny_config.training.checkpoint_dir = str(tmp_path / "ckpt")
    bundle = build_dataloaders(tiny_config.data)
    trainer = Trainer(tiny_model, tiny_config, bundle.train_loader, bundle.valid_loader)
    trainer.fit()

    assert (tmp_path / "ckpt" / "best.pt").exists()
    assert (tmp_path / "ckpt" / "last.pt").exists()


def test_trainer_state_roundtrip(tiny_config, tiny_model, tmp_path):
    tiny_config.training.checkpoint_dir = str(tmp_path / "ckpt")
    bundle = build_dataloaders(tiny_config.data)
    trainer = Trainer(tiny_model, tiny_config, bundle.train_loader, bundle.valid_loader)
    trainer.fit()

    state = trainer.state_dict(epoch=1)
    trainer.load_state_dict(state)
    assert trainer.start_epoch == 2


def test_evaluate_returns_metrics(tiny_config, tiny_model):
    bundle = build_dataloaders(tiny_config.data)
    trainer = Trainer(tiny_model, tiny_config, bundle.train_loader, bundle.valid_loader)
    metrics = trainer.evaluate()
    assert "loss" in metrics and "accuracy" in metrics
