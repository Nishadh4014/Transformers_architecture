"""Training loop: epochs, validation, checkpointing, early stopping."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader

from ..config import Config
from ..utils.checkpoint import CheckpointManager
from ..utils.device import describe_device, resolve_device
from ..utils.logging import MetricTracker, get_logger
from .losses import build_criterion, compute_loss, perplexity, token_accuracy
from .scheduler import build_scheduler

logger = get_logger("transformer.training")


@dataclass
class EpochResult:
    """Metrics for one epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    valid_loss: Optional[float]
    valid_accuracy: Optional[float]
    learning_rate: float
    seconds: float

    def format(self) -> str:
        parts = [
            f"epoch {self.epoch:>3}",
            f"train_loss {self.train_loss:.4f}",
            f"train_ppl {perplexity(self.train_loss):8.2f}",
            f"train_acc {self.train_accuracy:.3f}",
        ]
        if self.valid_loss is not None:
            parts += [
                f"valid_loss {self.valid_loss:.4f}",
                f"valid_ppl {perplexity(self.valid_loss):8.2f}",
                f"valid_acc {self.valid_accuracy:.3f}",
            ]
        parts += [f"lr {self.learning_rate:.2e}", f"{self.seconds:.1f}s"]
        return " | ".join(parts)


class Trainer:
    """Encapsulates the full training pipeline.

    Args:
        model: The Transformer to train.
        config: Root config (training/model sections are consumed here).
        train_loader: Yields ``(src, tgt)`` id tensors.
        valid_loader: Optional validation loader.
        optimizer: Defaults to AdamW with the paper's betas/eps.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Config,
        train_loader: DataLoader,
        valid_loader: Optional[DataLoader] = None,
        optimizer: Optional[Optimizer] = None,
    ) -> None:
        self.config = config
        cfg = config.training

        self.device = resolve_device(cfg.device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader

        self.optimizer = optimizer or AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            betas=tuple(cfg.betas),
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = build_scheduler(
            self.optimizer, cfg.scheduler, config.model.d_model, cfg.warmup_steps
        )
        self.criterion = build_criterion(cfg.label_smoothing, model.pad_idx)

        self.use_amp = cfg.amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.checkpoints = CheckpointManager(cfg.checkpoint_dir, cfg.keep_last, "min")
        self.history: List[EpochResult] = []
        self.global_step = 0
        self.start_epoch = 1

    # ------------------------------------------------------------------
    # Epoch-level
    # ------------------------------------------------------------------
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        tracker = MetricTracker()
        accum = max(1, self.config.training.accumulation_steps)
        self.optimizer.zero_grad(set_to_none=True)

        for step, (src, tgt) in enumerate(self.train_loader, start=1):
            src = src.to(self.device, non_blocking=True)
            tgt = tgt.to(self.device, non_blocking=True)

            # Teacher forcing: feed tgt[:, :-1], predict tgt[:, 1:].
            decoder_input, labels = tgt[:, :-1], tgt[:, 1:]

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(src, decoder_input)
                loss = compute_loss(self.criterion, logits, labels)

            self.scaler.scale(loss / accum).backward()

            if step % accum == 0:
                if self.config.training.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.training.grad_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()
                self.global_step += 1

            tracker.update("loss", loss.item())
            tracker.update("accuracy", token_accuracy(logits, labels, self.model.pad_idx))

            if step % self.config.training.log_every == 0:
                logger.info(
                    "  epoch %d step %d/%d | loss %.4f | acc %.3f",
                    epoch, step, len(self.train_loader),
                    tracker.average("loss"), tracker.average("accuracy"),
                )

        return tracker.summary()

    @torch.no_grad()
    def evaluate(self, loader: Optional[DataLoader] = None) -> Dict[str, float]:
        """Run the model over a loader without gradients."""
        loader = loader or self.valid_loader
        if loader is None:
            return {}

        self.model.eval()
        tracker = MetricTracker()

        for src, tgt in loader:
            src = src.to(self.device, non_blocking=True)
            tgt = tgt.to(self.device, non_blocking=True)
            decoder_input, labels = tgt[:, :-1], tgt[:, 1:]

            logits = self.model(src, decoder_input)
            loss = compute_loss(self.criterion, logits, labels)

            tracker.update("loss", loss.item())
            tracker.update("accuracy", token_accuracy(logits, labels, self.model.pad_idx))

        return tracker.summary()

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------
    def fit(self) -> List[EpochResult]:
        cfg = self.config.training
        logger.info("Device: %s", describe_device(self.device))
        logger.info("Trainable parameters: %s", f"{self.model.num_parameters():,}")

        patience_left = cfg.early_stopping_patience or None

        for epoch in range(self.start_epoch, cfg.epochs + 1):
            started = time.time()
            train_metrics = self.train_epoch(epoch)
            valid_metrics = self.evaluate()

            result = EpochResult(
                epoch=epoch,
                train_loss=train_metrics.get("loss", 0.0),
                train_accuracy=train_metrics.get("accuracy", 0.0),
                valid_loss=valid_metrics.get("loss") if valid_metrics else None,
                valid_accuracy=valid_metrics.get("accuracy") if valid_metrics else None,
                learning_rate=self.optimizer.param_groups[0]["lr"],
                seconds=time.time() - started,
            )
            self.history.append(result)
            logger.info(result.format())

            monitored = result.valid_loss if result.valid_loss is not None else result.train_loss
            improved = self.checkpoints.is_improvement(monitored)

            if epoch % max(1, cfg.save_every) == 0 or improved:
                self.checkpoints.save(self.state_dict(epoch), epoch, monitored)

            if patience_left is not None:
                patience_left = cfg.early_stopping_patience if improved else patience_left - 1
                if patience_left <= 0:
                    logger.info("Early stopping at epoch %d.", epoch)
                    break

        return self.history

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def state_dict(self, epoch: int) -> Dict:
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler else None
            ),
            "config": self.config.to_dict(),
        }

    def load_state_dict(self, state: Dict, resume_optimizer: bool = True) -> None:
        self.model.load_state_dict(state["model_state_dict"])
        if resume_optimizer:
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
            if self.scheduler and state.get("scheduler_state_dict"):
                self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.global_step = state.get("global_step", 0)
        self.start_epoch = state.get("epoch", 0) + 1
