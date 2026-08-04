"""Logging setup and a small metric tracker."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, Optional

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str | Path] = None,
) -> logging.Logger:
    """Configure the root ``transformer`` logger once."""
    logger = logging.getLogger("transformer")
    logger.setLevel(level.upper())
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "transformer") -> logging.Logger:
    """Fetch a child logger."""
    return logging.getLogger(name)


class AverageMeter:
    """Running mean of a scalar metric."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def average(self) -> float:
        return self.total / self.count if self.count else 0.0


class MetricTracker:
    """Collects several :class:`AverageMeter` instances by name."""

    def __init__(self) -> None:
        self._meters: Dict[str, AverageMeter] = {}

    def update(self, name: str, value: float, n: int = 1) -> None:
        self._meters.setdefault(name, AverageMeter()).update(value, n)

    def average(self, name: str) -> float:
        return self._meters[name].average if name in self._meters else 0.0

    def reset(self) -> None:
        for meter in self._meters.values():
            meter.reset()

    def summary(self) -> Dict[str, float]:
        return {name: meter.average for name, meter in self._meters.items()}
