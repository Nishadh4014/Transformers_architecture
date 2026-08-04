"""CLI entry point for the training pipeline.

Usage::

    python -m transformer.training.train --config configs/base.yaml
    python -m transformer.training.train --config configs/small.yaml --epochs 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ..config import Config
from ..data.preprocessing import build_dataloaders
from ..model.transformer import Transformer
from ..utils.checkpoint import load_checkpoint
from ..utils.logging import setup_logging
from ..utils.seed import set_seed
from .trainer import Trainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a Transformer from scratch.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="configs/base.yaml", help="YAML config path")
    parser.add_argument("--epochs", type=int, help="Override training.epochs")
    parser.add_argument("--batch-size", type=int, help="Override data.batch_size")
    parser.add_argument("--lr", type=float, help="Override training.lr")
    parser.add_argument("--device", help="Override training.device (cpu/cuda/mps/auto)")
    parser.add_argument("--checkpoint-dir", help="Override training.checkpoint_dir")
    parser.add_argument("--resume", help="Path to a checkpoint to resume from")
    parser.add_argument("--seed", type=int, help="Override training.seed")
    parser.add_argument("--log-file", help="Also write logs to this file")
    parser.add_argument("--log-level", default="INFO")
    return parser


def build_model(config: Config, src_vocab_size: int, tgt_vocab_size: int) -> Transformer:
    """Instantiate a Transformer from the config plus resolved vocab sizes."""
    m = config.model
    return Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=m.d_model,
        num_heads=m.num_heads,
        num_layers=m.num_layers,
        d_ff=m.d_ff,
        max_seq_length=m.max_seq_length,
        dropout=m.dropout,
        activation=m.activation,
        pre_norm=m.pre_norm,
        tie_embeddings=m.tie_embeddings,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging(args.log_level, args.log_file)

    config = Config.from_yaml(args.config)
    config.apply_overrides(
        {
            "training.epochs": args.epochs,
            "training.lr": args.lr,
            "training.device": args.device,
            "training.checkpoint_dir": args.checkpoint_dir,
            "training.seed": args.seed,
            "data.batch_size": args.batch_size,
        }
    )
    # Keep the two max-length settings in sync.
    config.data.max_seq_length = min(config.data.max_seq_length, config.model.max_seq_length)

    set_seed(config.training.seed)
    logger.info("Experiment: %s", config.experiment_name)
    logger.info("Config: %s", args.config)

    bundle = build_dataloaders(config.data)
    logger.info(
        "Data: %d train batches, %s valid batches | src_vocab=%d tgt_vocab=%d",
        len(bundle.train_loader),
        len(bundle.valid_loader) if bundle.valid_loader else 0,
        bundle.src_vocab_size,
        bundle.tgt_vocab_size,
    )

    model = build_model(config, bundle.src_vocab_size, bundle.tgt_vocab_size)
    trainer = Trainer(model, config, bundle.train_loader, bundle.valid_loader)

    if args.resume:
        trainer.load_state_dict(load_checkpoint(args.resume, trainer.device))
        logger.info("Resumed from %s at epoch %d", args.resume, trainer.start_epoch)

    # Persist the resolved config next to the checkpoints for reproducibility.
    config.save(Path(config.training.checkpoint_dir) / "config.yaml")

    trainer.fit()
    logger.info("Training complete. Best checkpoint: %s/best.pt", config.training.checkpoint_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
