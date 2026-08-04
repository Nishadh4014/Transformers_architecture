"""End-to-end demo: build -> train briefly -> decode.

Run from the repository root::

    python examples/quickstart.py

Takes about a minute on a CPU and should reach high accuracy on the copy task.
"""

from __future__ import annotations

import torch

from transformer.config import Config
from transformer.data.preprocessing import build_dataloaders
from transformer.data.vocab import BOS_IDX, EOS_IDX
from transformer.inference import greedy_decode
from transformer.model import Transformer
from transformer.training import Trainer
from transformer.utils import set_seed, setup_logging


def main() -> None:
    setup_logging("INFO")
    set_seed(42)

    # 1. Configure a small model on the synthetic "copy" task.
    cfg = Config()
    cfg.experiment_name = "quickstart"
    cfg.model.d_model = 128
    cfg.model.num_heads = 4
    cfg.model.num_layers = 2
    cfg.model.d_ff = 256
    cfg.model.max_seq_length = 32
    cfg.model.pre_norm = True

    cfg.data.src_vocab_size = cfg.data.tgt_vocab_size = 100
    cfg.data.train_samples = 1024
    cfg.data.valid_samples = 128
    cfg.data.max_seq_length = 12
    cfg.data.batch_size = 32

    cfg.training.epochs = 8
    cfg.training.lr = 5e-4
    cfg.training.warmup_steps = 200
    cfg.training.checkpoint_dir = "checkpoints/quickstart"
    cfg.training.log_every = 1000

    # 2. Preprocessing pipeline.
    bundle = build_dataloaders(cfg.data)

    # 3. Model.
    model = Transformer(
        src_vocab_size=bundle.src_vocab_size,
        tgt_vocab_size=bundle.tgt_vocab_size,
        d_model=cfg.model.d_model,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        d_ff=cfg.model.d_ff,
        max_seq_length=cfg.model.max_seq_length,
        dropout=cfg.model.dropout,
        pre_norm=cfg.model.pre_norm,
    )
    print(f"Parameters: {model.num_parameters():,}\n")

    # 4. Training pipeline.
    Trainer(model, cfg, bundle.train_loader, bundle.valid_loader).fit()

    # 5. Inference pipeline.
    src, _ = next(iter(bundle.valid_loader))
    generated = greedy_decode(model.cpu(), src[:3].cpu(), max_new_tokens=14)

    print("\nGreedy decoding on three validation examples (task = copy):")
    for i in range(3):
        source = [t for t in src[i].tolist() if t not in (BOS_IDX, EOS_IDX, 0)]
        predicted = [t for t in generated[i].tolist() if t not in (BOS_IDX, EOS_IDX, 0)]
        match = "OK " if source == predicted else "MISS"
        print(f"  [{match}] src={source}")
        print(f"         out={predicted}")


if __name__ == "__main__":
    torch.set_printoptions(linewidth=120)
    main()
