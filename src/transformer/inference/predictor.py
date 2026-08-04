"""High-level inference API.

Wraps checkpoint loading, tokenisation and decoding behind a single object::

    predictor = Predictor.from_checkpoint("checkpoints/best.pt")
    predictor.translate("hello world")
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import torch
from torch import Tensor

from ..config import Config
from ..data.tokenizer import BaseTokenizer, build_tokenizer
from ..data.vocab import BOS_IDX, EOS_IDX, PAD_IDX, Vocabulary
from ..model.transformer import Transformer
from ..utils.checkpoint import load_checkpoint
from ..utils.device import resolve_device
from .decoding import beam_search_decode, greedy_decode


class Predictor:
    """Runs a trained model end to end on raw text or token ids."""

    def __init__(
        self,
        model: Transformer,
        config: Config,
        src_vocab: Optional[Vocabulary] = None,
        tgt_vocab: Optional[Vocabulary] = None,
        tokenizer: Optional[BaseTokenizer] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or resolve_device(config.training.device)
        self.model = model.to(self.device).eval()
        self.config = config
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.tokenizer = tokenizer or build_tokenizer(
            config.data.tokenizer, config.data.lowercase
        )

    # ------------------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        vocab_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
    ) -> "Predictor":
        """Rebuild a predictor from a checkpoint written by :class:`Trainer`."""
        resolved_device = resolve_device(device or "auto")
        ckpt = load_checkpoint(checkpoint_path, resolved_device)

        if "config" not in ckpt:
            raise ValueError(
                "Checkpoint has no embedded config; it was not written by Trainer."
            )
        config = Config.from_dict(ckpt["config"])

        src_vocab = tgt_vocab = None
        vocab_dir = Path(vocab_dir or config.data.vocab_dir)
        if (vocab_dir / "src_vocab.json").exists():
            src_vocab = Vocabulary.load(vocab_dir / "src_vocab.json")
            tgt_vocab = Vocabulary.load(vocab_dir / "tgt_vocab.json")

        state = ckpt["model_state_dict"]
        src_vocab_size = state["encoder.embedding.weight"].shape[0]
        tgt_vocab_size = state["decoder.embedding.weight"].shape[0]

        m = config.model
        model = Transformer(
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
        model.load_state_dict(state)

        return cls(model, config, src_vocab, tgt_vocab, device=resolved_device)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        src: Tensor,
        strategy: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Tensor:
        """Decode from a batch of source id tensors ``(B, L)``."""
        cfg = self.config.inference
        strategy = strategy or cfg.strategy
        max_new_tokens = max_new_tokens or cfg.max_new_tokens
        src = src.to(self.device)

        if strategy == "greedy":
            return greedy_decode(self.model, src, max_new_tokens)
        if strategy == "beam":
            return beam_search_decode(
                self.model, src, cfg.beam_size, max_new_tokens, cfg.length_penalty
            )
        raise ValueError(f"Unknown decoding strategy {strategy!r}")

    def encode_text(self, text: str) -> Tensor:
        """Tokenise and numericalise a single sentence into ``(1, L)`` ids."""
        if self.src_vocab is None:
            raise ValueError(
                "No source vocabulary loaded — text input requires a vocab_dir."
            )
        ids = self.src_vocab.encode(
            self.tokenizer.tokenize(text), add_bos=True, add_eos=True
        )[: self.config.model.max_seq_length]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def decode_ids(self, ids: Sequence[int]) -> str:
        """Turn generated ids back into a string."""
        if self.tgt_vocab is None:
            return " ".join(str(int(i)) for i in ids if int(i) not in
                            {PAD_IDX, BOS_IDX, EOS_IDX})
        return self.tokenizer.detokenize(self.tgt_vocab.decode(ids))

    def translate(self, text: str, strategy: Optional[str] = None) -> str:
        """Full text-in / text-out path."""
        generated = self.generate(self.encode_text(text), strategy)
        return self.decode_ids(generated[0].tolist())

    def translate_batch(
        self, texts: Sequence[str], strategy: Optional[str] = None
    ) -> List[str]:
        """Translate a list of sentences (padded and decoded together)."""
        return [self.translate(t, strategy) for t in texts]
