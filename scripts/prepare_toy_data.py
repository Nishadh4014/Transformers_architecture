"""Generate a tiny aligned parallel corpus so ``parallel_text`` can be tried
without downloading anything.

    python scripts/prepare_toy_data.py --out-dir data/raw
    python -m transformer.training.train --config configs/translation.yaml

The "translation" here is a toy number-word task: the source is a sequence of
English number words, the target is the same sequence in Spanish.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

EN = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
ES = ["uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez"]


def generate(n: int, rng: random.Random, min_len: int = 3, max_len: int = 8):
    src_lines, tgt_lines = [], []
    for _ in range(n):
        length = rng.randint(min_len, max_len)
        idxs = [rng.randrange(len(EN)) for _ in range(length)]
        src_lines.append(" ".join(EN[i] for i in idxs))
        tgt_lines.append(" ".join(ES[i] for i in idxs))
    return src_lines, tgt_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a toy parallel corpus.")
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--valid-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    for split, size in (("train", args.train_size), ("valid", args.valid_size)):
        src_lines, tgt_lines = generate(size, rng)
        (out / f"{split}.de").write_text("\n".join(src_lines) + "\n", encoding="utf-8")
        (out / f"{split}.en").write_text("\n".join(tgt_lines) + "\n", encoding="utf-8")
        print(f"Wrote {size} {split} pairs to {out}/{split}.{{de,en}}")


if __name__ == "__main__":
    main()
