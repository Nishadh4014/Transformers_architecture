"""Datasets and collation.

Two sources are supported:

* :class:`SyntheticSeq2SeqDataset` — random-token tasks (copy / reverse /
  random) that need no downloads. ``copy`` and ``reverse`` are *learnable*, so
  the loss actually goes down and you can sanity-check the implementation.
* :class:`ParallelTextDataset` — two aligned plain-text files, one sentence
  per line. This is the hook for real translation corpora.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .tokenizer import BaseTokenizer
from .vocab import PAD_IDX, Vocabulary

Example = Tuple[List[int], List[int]]


class SyntheticSeq2SeqDataset(Dataset):
    """Deterministic synthetic parallel data.

    Args:
        num_samples: Number of examples.
        vocab_size: Token id upper bound (ids 4..vocab_size-1 are used).
        max_seq_length: Length of generated sequences, including BOS/EOS.
        task: ``copy`` (target == source), ``reverse`` (target reversed) or
            ``random`` (unlearnable — matches the original practice script).
        seed: RNG seed for reproducibility.
    """

    def __init__(
        self,
        num_samples: int = 2048,
        vocab_size: int = 5000,
        max_seq_length: int = 32,
        task: str = "copy",
        seed: int = 42,
    ) -> None:
        if task not in {"copy", "reverse", "random"}:
            raise ValueError(f"Unknown synthetic task {task!r}")
        if max_seq_length < 3:
            raise ValueError("max_seq_length must be >= 3 to fit BOS/EOS")

        from .vocab import BOS_IDX, EOS_IDX  # local import to avoid cycles

        generator = torch.Generator().manual_seed(seed)
        body_len = max_seq_length - 2
        low, high = 4, max(5, vocab_size)

        self.examples: List[Example] = []
        for _ in range(num_samples):
            body = torch.randint(low, high, (body_len,), generator=generator).tolist()
            if task == "copy":
                target_body = list(body)
            elif task == "reverse":
                target_body = list(reversed(body))
            else:
                target_body = torch.randint(
                    low, high, (body_len,), generator=generator
                ).tolist()

            src = [BOS_IDX] + body + [EOS_IDX]
            tgt = [BOS_IDX] + target_body + [EOS_IDX]
            self.examples.append((src, tgt))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Example:
        return self.examples[idx]


class ParallelTextDataset(Dataset):
    """Aligned source/target text files, one sentence per line.

    Args:
        src_path: Path to the source-language file.
        tgt_path: Path to the target-language file.
        src_vocab: Vocabulary for the source side.
        tgt_vocab: Vocabulary for the target side.
        tokenizer: Tokenizer applied to both sides.
        max_seq_length: Sequences longer than this are truncated.
    """

    def __init__(
        self,
        src_path: str | Path,
        tgt_path: str | Path,
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        tokenizer: BaseTokenizer,
        max_seq_length: int = 128,
    ) -> None:
        src_lines = _read_lines(src_path)
        tgt_lines = _read_lines(tgt_path)
        if len(src_lines) != len(tgt_lines):
            raise ValueError(
                f"Corpora are not aligned: {len(src_lines)} source lines vs "
                f"{len(tgt_lines)} target lines"
            )

        self.examples: List[Example] = []
        for src_line, tgt_line in zip(src_lines, tgt_lines):
            src_ids = src_vocab.encode(
                tokenizer.tokenize(src_line), add_bos=True, add_eos=True
            )[:max_seq_length]
            tgt_ids = tgt_vocab.encode(
                tokenizer.tokenize(tgt_line), add_bos=True, add_eos=True
            )[:max_seq_length]
            if len(src_ids) > 2 and len(tgt_ids) > 2:
                self.examples.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Example:
        return self.examples[idx]


# ----------------------------------------------------------------------
# Collation
# ----------------------------------------------------------------------
def collate_batch(
    batch: Sequence[Example],
    pad_idx: int = PAD_IDX,
) -> Tuple[Tensor, Tensor]:
    """Pad a list of ``(src_ids, tgt_ids)`` into two ``(B, L)`` tensors."""
    src_max = max(len(s) for s, _ in batch)
    tgt_max = max(len(t) for _, t in batch)

    src = torch.full((len(batch), src_max), pad_idx, dtype=torch.long)
    tgt = torch.full((len(batch), tgt_max), pad_idx, dtype=torch.long)

    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    return src, tgt


def _read_lines(path: str | Path) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus file not found: {p}")
    return [line for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
