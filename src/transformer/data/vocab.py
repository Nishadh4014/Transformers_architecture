"""Vocabulary construction and (de)serialisation.

Special token ids are fixed by convention across the project:

===  =======  ===============================================
 id   token    meaning
===  =======  ===============================================
  0   <pad>    padding — masked out of attention and the loss
  1   <unk>    out-of-vocabulary
  2   <bos>    beginning of sequence
  3   <eos>    end of sequence
===  =======  ===============================================
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN)
PAD_IDX, UNK_IDX, BOS_IDX, EOS_IDX = 0, 1, 2, 3


class Vocabulary:
    """Bidirectional token <-> id mapping."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.itos: List[str] = list(SPECIAL_TOKENS) + [
            t for t in tokens if t not in SPECIAL_TOKENS
        ]
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Vocabulary(size={len(self)})"

    # ------------------------------------------------------------------
    def encode(
        self,
        tokens: Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Map tokens to ids, replacing unknowns with ``<unk>``."""
        ids = [self.stoi.get(t, UNK_IDX) for t in tokens]
        if add_bos:
            ids.insert(0, BOS_IDX)
        if add_eos:
            ids.append(EOS_IDX)
        return ids

    def decode(self, ids: Iterable[int], strip_special: bool = True) -> List[str]:
        """Map ids back to tokens."""
        specials = set(range(len(SPECIAL_TOKENS)))
        return [
            self.itos[i]
            for i in ids
            if not (strip_special and i in specials) and 0 <= i < len(self.itos)
        ]

    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        corpus: Iterable[Sequence[str]],
        min_freq: int = 2,
        max_size: int = 32000,
    ) -> "Vocabulary":
        """Build a vocabulary from an iterable of tokenised sentences."""
        counter: Counter = Counter()
        for sentence in corpus:
            counter.update(sentence)

        budget = max(0, max_size - len(SPECIAL_TOKENS))
        kept = [
            token
            for token, freq in counter.most_common()
            if freq >= min_freq
        ][:budget]
        return cls(kept)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"itos": self.itos}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = cls.__new__(cls)
        vocab.itos = data["itos"]
        vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
        return vocab
