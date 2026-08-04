"""Minimal, dependency-free tokenizers.

Deliberately simple: the point of this repo is the architecture, not the
tokenizer. Swap in ``tokenizers`` / SentencePiece by implementing the same
``encode`` / ``decode`` interface.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import List

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class BaseTokenizer(ABC):
    """Interface every tokenizer must satisfy."""

    @abstractmethod
    def tokenize(self, text: str) -> List[str]:
        """Split raw text into token strings."""

    def detokenize(self, tokens: List[str]) -> str:
        """Join tokens back into a (approximately) natural string."""
        return " ".join(tokens)


class WhitespaceTokenizer(BaseTokenizer):
    """Word-level tokenizer that separates punctuation.

    >>> WhitespaceTokenizer().tokenize("Hello, world!")
    ['hello', ',', 'world', '!']
    """

    def __init__(self, lowercase: bool = True) -> None:
        self.lowercase = lowercase

    def tokenize(self, text: str) -> List[str]:
        if self.lowercase:
            text = text.lower()
        return _TOKEN_RE.findall(text.strip())

    def detokenize(self, tokens: List[str]) -> str:
        out = " ".join(tokens)
        return re.sub(r"\s+([,.!?;:'\")\]])", r"\1", out)


class CharTokenizer(BaseTokenizer):
    """Character-level tokenizer — handy for tiny toy datasets."""

    def __init__(self, lowercase: bool = False) -> None:
        self.lowercase = lowercase

    def tokenize(self, text: str) -> List[str]:
        if self.lowercase:
            text = text.lower()
        return list(text.strip())

    def detokenize(self, tokens: List[str]) -> str:
        return "".join(tokens)


def build_tokenizer(name: str, lowercase: bool = True) -> BaseTokenizer:
    """Factory used by the config layer."""
    registry = {"whitespace": WhitespaceTokenizer, "char": CharTokenizer}
    if name not in registry:
        raise ValueError(f"Unknown tokenizer {name!r}; choose from {sorted(registry)}")
    return registry[name](lowercase=lowercase)
