"""Typed configuration objects with YAML loading and CLI overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    """Architecture hyper-parameters."""

    d_model: int = 512
    num_heads: int = 8
    num_layers: int = 6
    d_ff: int = 2048
    max_seq_length: int = 128
    dropout: float = 0.1
    activation: str = "relu"
    pre_norm: bool = False
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class DataConfig:
    """Where the data comes from and how it is turned into tensors."""

    # "synthetic" | "parallel_text"
    source: str = "synthetic"

    # --- parallel_text options -------------------------------------------
    train_src: Optional[str] = None
    train_tgt: Optional[str] = None
    valid_src: Optional[str] = None
    valid_tgt: Optional[str] = None
    vocab_dir: str = "data/processed"
    min_freq: int = 2
    max_vocab_size: int = 32000
    lowercase: bool = True
    tokenizer: str = "whitespace"  # "whitespace" | "char"

    # --- synthetic options ------------------------------------------------
    src_vocab_size: int = 5000
    tgt_vocab_size: int = 5000
    train_samples: int = 2048
    valid_samples: int = 256
    task: str = "copy"  # "copy" | "reverse" | "random"

    # --- shared -----------------------------------------------------------
    max_seq_length: int = 128
    batch_size: int = 64
    num_workers: int = 0
    seed: int = 42


@dataclass
class TrainingConfig:
    """Optimisation and loop control."""

    epochs: int = 10
    lr: float = 1e-4
    # Stored as a list so the config stays YAML-serialisable.
    betas: List[float] = field(default_factory=lambda: [0.9, 0.98])
    eps: float = 1e-9
    weight_decay: float = 0.0
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    accumulation_steps: int = 1

    scheduler: str = "noam"  # "noam" | "none"
    warmup_steps: int = 4000

    amp: bool = False
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "mps"
    seed: int = 42

    log_every: int = 20
    checkpoint_dir: str = "checkpoints"
    save_every: int = 1
    keep_last: int = 3
    early_stopping_patience: int = 0  # 0 disables

    def __post_init__(self) -> None:
        # YAML may hand us a tuple or a 2-element list; normalise both.
        self.betas = [float(b) for b in self.betas]
        if len(self.betas) != 2:
            raise ValueError("training.betas must have exactly two values")


@dataclass
class InferenceConfig:
    """Decoding options."""

    strategy: str = "greedy"  # "greedy" | "beam"
    beam_size: int = 4
    length_penalty: float = 0.6
    max_new_tokens: int = 64
    checkpoint: str = "checkpoints/best.pt"


@dataclass
class Config:
    """Root config object."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    experiment_name: str = "transformer-base"

    # ------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load a config from a YAML file, falling back to defaults."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Config":
        return cls(
            model=ModelConfig(**raw.get("model", {})),
            data=DataConfig(**raw.get("data", {})),
            training=TrainingConfig(**raw.get("training", {})),
            inference=InferenceConfig(**raw.get("inference", {})),
            experiment_name=raw.get("experiment_name", "transformer-base"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8"
        )

    def apply_overrides(self, overrides: Dict[str, Any]) -> "Config":
        """Apply dotted-key overrides, e.g. ``{"training.lr": 3e-4}``."""
        for key, value in overrides.items():
            if value is None:
                continue
            section, _, attr = key.partition(".")
            if not attr or not hasattr(self, section):
                raise KeyError(f"Unknown config key: {key}")
            target = getattr(self, section)
            if not hasattr(target, attr):
                raise KeyError(f"Unknown config key: {key}")
            setattr(target, attr, value)
        return self
