"""CLI entry point for the inference pipeline.

Usage::

    # single sentence
    python -m transformer.inference.predict --checkpoint checkpoints/best.pt \
        --text "hello world"

    # a file of sentences, one per line
    python -m transformer.inference.predict --checkpoint checkpoints/best.pt \
        --input-file data/raw/test.src --output-file predictions.txt --strategy beam

    # interactive REPL
    python -m transformer.inference.predict --checkpoint checkpoints/best.pt --interactive
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import torch

from ..data.vocab import BOS_IDX, EOS_IDX
from ..utils.logging import setup_logging
from .predictor import Predictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run inference with a trained Transformer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--vocab-dir", help="Directory holding *_vocab.json")
    parser.add_argument("--text", help="A single sentence to translate")
    parser.add_argument("--input-file", help="File with one sentence per line")
    parser.add_argument("--output-file", help="Where to write predictions")
    parser.add_argument("--interactive", action="store_true", help="REPL mode")
    parser.add_argument("--strategy", choices=["greedy", "beam"], default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--demo", action="store_true",
                        help="Decode a random source batch (no vocab needed)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logger = setup_logging()

    predictor = Predictor.from_checkpoint(args.checkpoint, args.vocab_dir, args.device)
    logger.info("Loaded %s", args.checkpoint)

    if args.demo:
        src = torch.randint(4, predictor.model.src_vocab_size, (2, 12))
        src[:, 0], src[:, -1] = BOS_IDX, EOS_IDX
        generated = predictor.generate(src, args.strategy, args.max_new_tokens)
        for i, row in enumerate(generated.tolist()):
            print(f"[{i}] {row}")
        return 0

    if args.text:
        print(predictor.translate(args.text, args.strategy))
        return 0

    if args.input_file:
        lines = [
            line
            for line in Path(args.input_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        predictions = predictor.translate_batch(lines, args.strategy)
        if args.output_file:
            Path(args.output_file).write_text(
                "\n".join(predictions) + "\n", encoding="utf-8"
            )
            logger.info("Wrote %d predictions to %s", len(predictions), args.output_file)
        else:
            print("\n".join(predictions))
        return 0

    if args.interactive:
        print("Interactive mode — blank line or Ctrl-C to exit.\n")
        try:
            while True:
                text = input("src> ").strip()
                if not text:
                    break
                print("tgt>", predictor.translate(text, args.strategy), "\n")
        except (KeyboardInterrupt, EOFError):
            print()
        return 0

    build_parser().print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
