"""Plot encoder self-attention maps.

Requires the optional viz extra::

    pip install -e ".[viz]"
    python examples/visualize_attention.py --checkpoint checkpoints/small/best.pt
"""

from __future__ import annotations

import argparse

import torch

from transformer.data.vocab import BOS_IDX, EOS_IDX
from transformer.inference import Predictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualise attention maps.")
    parser.add_argument("--checkpoint", default="checkpoints/small/best.pt")
    parser.add_argument("--text", help="Sentence to encode (needs a vocab dir)")
    parser.add_argument("--vocab-dir")
    parser.add_argument("--layer", type=int, default=0, help="Encoder layer index")
    parser.add_argument("--output", default="assets/attention.png")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise SystemExit('matplotlib is required: pip install -e ".[viz]"') from exc

    predictor = Predictor.from_checkpoint(args.checkpoint, args.vocab_dir, device="cpu")
    model = predictor.model

    if args.text:
        src = predictor.encode_text(args.text)
    else:
        src = torch.randint(4, model.src_vocab_size, (1, 10))
        src[0, 0], src[0, -1] = BOS_IDX, EOS_IDX

    with torch.no_grad():
        src_mask = (src != model.pad_idx).unsqueeze(1).unsqueeze(2)
        model.encoder(src, src_mask, need_weights=True)

    attn = model.encoder.layers[args.layer].self_attn.last_attention
    if attn is None:
        raise SystemExit("No attention captured — check the layer index.")

    num_heads = attn.size(1)
    cols = min(4, num_heads)
    rows = (num_heads + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)

    for head in range(num_heads):
        ax = axes[head // cols][head % cols]
        ax.imshow(attn[0, head].numpy(), cmap="viridis", aspect="auto")
        ax.set_title(f"layer {args.layer} · head {head}")
        ax.set_xlabel("key position")
        ax.set_ylabel("query position")

    for extra in range(num_heads, rows * cols):
        axes[extra // cols][extra % cols].axis("off")

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
