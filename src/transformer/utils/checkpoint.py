"""Checkpoint saving, rotation and loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


class CheckpointManager:
    """Writes ``epoch_XXX.pt``, keeps the last *N*, and tracks ``best.pt``.

    Args:
        directory: Where checkpoints are written.
        keep_last: How many periodic checkpoints to retain (0 = keep all).
        mode: ``min`` if a lower metric is better (loss), ``max`` otherwise.
    """

    def __init__(
        self,
        directory: str | Path,
        keep_last: int = 3,
        mode: str = "min",
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.mode = mode
        self.best_metric: Optional[float] = None
        self._saved: List[Path] = []

    # ------------------------------------------------------------------
    def is_improvement(self, metric: float) -> bool:
        if self.best_metric is None:
            return True
        return (
            metric < self.best_metric if self.mode == "min" else metric > self.best_metric
        )

    def save(
        self,
        state: Dict[str, Any],
        epoch: int,
        metric: Optional[float] = None,
    ) -> Path:
        """Save a checkpoint; also writes ``best.pt`` when the metric improves."""
        path = self.directory / f"epoch_{epoch:03d}.pt"
        torch.save(state, path)
        self._saved.append(path)
        self._rotate()

        if metric is not None and self.is_improvement(metric):
            self.best_metric = metric
            torch.save(state, self.directory / "best.pt")

        torch.save(state, self.directory / "last.pt")
        return path

    def _rotate(self) -> None:
        if self.keep_last <= 0:
            return
        while len(self._saved) > self.keep_last:
            stale = self._saved.pop(0)
            stale.unlink(missing_ok=True)


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint dict from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def load_model_weights(
    model: nn.Module,
    path: str | Path,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Load just the model weights out of a checkpoint."""
    ckpt = load_checkpoint(path, map_location)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=strict)
    return model
