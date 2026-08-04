"""Preprocessing pipeline: raw text -> vocabularies -> DataLoaders."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Optional, Tuple

from torch.utils.data import DataLoader

from ..config import DataConfig
from .dataset import (
    ParallelTextDataset,
    SyntheticSeq2SeqDataset,
    collate_batch,
    _read_lines,
)
from .tokenizer import build_tokenizer
from .vocab import PAD_IDX, Vocabulary


@dataclass
class DataBundle:
    """Everything downstream code needs to train and decode."""

    train_loader: DataLoader
    valid_loader: Optional[DataLoader]
    src_vocab_size: int
    tgt_vocab_size: int
    src_vocab: Optional[Vocabulary] = None
    tgt_vocab: Optional[Vocabulary] = None


# ----------------------------------------------------------------------
# Vocabulary building
# ----------------------------------------------------------------------
def build_vocabularies(cfg: DataConfig) -> Tuple[Vocabulary, Vocabulary]:
    """Build source/target vocabularies from the training corpora."""
    if not cfg.train_src or not cfg.train_tgt:
        raise ValueError(
            "data.train_src and data.train_tgt must be set for parallel_text"
        )

    tokenizer = build_tokenizer(cfg.tokenizer, cfg.lowercase)
    src_corpus = (tokenizer.tokenize(line) for line in _read_lines(cfg.train_src))
    tgt_corpus = (tokenizer.tokenize(line) for line in _read_lines(cfg.train_tgt))

    src_vocab = Vocabulary.build(src_corpus, cfg.min_freq, cfg.max_vocab_size)
    tgt_vocab = Vocabulary.build(tgt_corpus, cfg.min_freq, cfg.max_vocab_size)
    return src_vocab, tgt_vocab


def load_or_build_vocabularies(cfg: DataConfig) -> Tuple[Vocabulary, Vocabulary]:
    """Reuse cached vocab files if present, otherwise build and cache them."""
    vocab_dir = Path(cfg.vocab_dir)
    src_path, tgt_path = vocab_dir / "src_vocab.json", vocab_dir / "tgt_vocab.json"

    if src_path.exists() and tgt_path.exists():
        return Vocabulary.load(src_path), Vocabulary.load(tgt_path)

    src_vocab, tgt_vocab = build_vocabularies(cfg)
    src_vocab.save(src_path)
    tgt_vocab.save(tgt_path)
    return src_vocab, tgt_vocab


# ----------------------------------------------------------------------
# DataLoader assembly
# ----------------------------------------------------------------------
def build_dataloaders(cfg: DataConfig) -> DataBundle:
    """Turn a :class:`DataConfig` into ready-to-iterate loaders."""
    collate = partial(collate_batch, pad_idx=PAD_IDX)
    loader_kwargs = dict(
        batch_size=cfg.batch_size,
        collate_fn=collate,
        num_workers=cfg.num_workers,
        drop_last=False,
    )

    if cfg.source == "synthetic":
        train_ds = SyntheticSeq2SeqDataset(
            cfg.train_samples, cfg.src_vocab_size, cfg.max_seq_length,
            cfg.task, cfg.seed,
        )
        valid_ds = SyntheticSeq2SeqDataset(
            cfg.valid_samples, cfg.src_vocab_size, cfg.max_seq_length,
            cfg.task, cfg.seed + 1,
        )
        return DataBundle(
            train_loader=DataLoader(train_ds, shuffle=True, **loader_kwargs),
            valid_loader=DataLoader(valid_ds, shuffle=False, **loader_kwargs),
            src_vocab_size=cfg.src_vocab_size,
            tgt_vocab_size=cfg.tgt_vocab_size,
        )

    if cfg.source == "parallel_text":
        src_vocab, tgt_vocab = load_or_build_vocabularies(cfg)
        tokenizer = build_tokenizer(cfg.tokenizer, cfg.lowercase)

        train_ds = ParallelTextDataset(
            cfg.train_src, cfg.train_tgt, src_vocab, tgt_vocab,
            tokenizer, cfg.max_seq_length,
        )
        valid_loader = None
        if cfg.valid_src and cfg.valid_tgt:
            valid_ds = ParallelTextDataset(
                cfg.valid_src, cfg.valid_tgt, src_vocab, tgt_vocab,
                tokenizer, cfg.max_seq_length,
            )
            valid_loader = DataLoader(valid_ds, shuffle=False, **loader_kwargs)

        return DataBundle(
            train_loader=DataLoader(train_ds, shuffle=True, **loader_kwargs),
            valid_loader=valid_loader,
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            src_vocab=src_vocab,
            tgt_vocab=tgt_vocab,
        )

    raise ValueError(
        f"Unknown data.source {cfg.source!r}; expected 'synthetic' or 'parallel_text'"
    )
