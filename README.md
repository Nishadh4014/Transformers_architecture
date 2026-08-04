<div align="center">

# 🧠 Transformer From Scratch

**A clean, modular, fully-tested PyTorch implementation of *Attention Is All You Need*.**

No `nn.Transformer`. No `nn.MultiheadAttention`. Every matrix multiply is written out.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC.svg)](tests/)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A1706.03762-b31b1b.svg)](https://arxiv.org/abs/1706.03762)

[Quickstart](#-quickstart) · [Architecture](#-architecture) · [Pipelines](#-the-three-pipelines) · [Configuration](#%EF%B8%8F-configuration) · [API](#-python-api) · [Tests](#-testing)

</div>

---

## 📌 What this is

A from-scratch encoder–decoder Transformer, restructured from a single practice script into a
project you can actually train, extend and hand to someone else. The maths matches the 2017
paper; the packaging matches how you'd ship a model in production.

| | |
|---|---|
| 🧩 **Modular** | Attention, FFN, positional encoding, masking, blocks — each in its own file |
| 🔬 **Faithful** | Scaled dot-product attention, sinusoidal encodings, Noam LR schedule, label smoothing |
| 🏗️ **Three pipelines** | Preprocessing → Training → Inference, each independently runnable |
| ⚙️ **Config-driven** | YAML configs with typed dataclasses and CLI overrides |
| 💾 **Production habits** | Checkpoint rotation, resume, early stopping, AMP, grad accumulation, gradient clipping |
| ✅ **Tested** | 50+ pytest cases covering causality, masking, shapes, training convergence and decoding |
| 🚀 **Zero-download demo** | Learnable synthetic tasks — clone and train in 60 seconds |

---

## ⚡ Quickstart

```bash
git clone https://github.com/your-username/transformer-from-scratch.git
cd transformer-from-scratch

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

<table>
<tr><th width="50%">Train</th><th width="50%">Infer</th></tr>
<tr><td>

```bash
# small model, CPU-friendly, ~1 min
python -m transformer.training.train \
  --config configs/small.yaml
```

</td><td>

```bash
# decode from the best checkpoint
python -m transformer.inference.predict \
  --checkpoint checkpoints/small/best.pt --demo
```

</td></tr>
</table>

Or run the whole thing end to end in one file:

```bash
python examples/quickstart.py
```

<details>
<summary><b>📟 Expected output</b> (click to expand)</summary>

```text
14:02:11 | INFO    | transformer | Experiment: transformer-small
14:02:11 | INFO    | transformer | Data: 64 train batches, 8 valid batches | src_vocab=200 tgt_vocab=200
14:02:11 | INFO    | transformer.training | Device: cpu
14:02:11 | INFO    | transformer.training | Trainable parameters: 465,096
14:02:14 | INFO    | transformer.training | epoch   1 | train_loss 4.9312 | train_ppl   138.61 | train_acc 0.041 | valid_loss 4.4180 | ...
14:02:17 | INFO    | transformer.training | epoch   2 | train_loss 3.8104 | train_ppl    45.15 | train_acc 0.208 | valid_loss 3.1002 | ...
...
14:02:41 | INFO    | transformer.training | epoch  10 | train_loss 0.9821 | train_ppl     2.67 | train_acc 0.958 | valid_loss 0.9944 | ...
14:02:41 | INFO    | transformer | Training complete. Best checkpoint: checkpoints/small/best.pt
```

Exact numbers vary by hardware and seed — the shape of the curve is what matters.

</details>

> [!TIP]
> The default synthetic task is **copy** (target = source), which is genuinely learnable. If the
> loss doesn't fall, something is wrong with your changes — that's the point of having it.

---

## 🏛 Architecture

```mermaid
flowchart LR
    subgraph SRC[" "]
        A["Source tokens"] --> B["Embedding × √d_model"]
        B --> C["+ Positional Encoding"]
    end

    subgraph ENC["Encoder × N"]
        C --> D["Multi-Head<br/>Self-Attention"]
        D --> E["Add & Norm"]
        E --> F["Feed Forward"]
        F --> G["Add & Norm"]
    end

    subgraph TGT[" "]
        H["Shifted target tokens"] --> I["Embedding × √d_model"]
        I --> J["+ Positional Encoding"]
    end

    subgraph DEC["Decoder × N"]
        J --> K["Masked Multi-Head<br/>Self-Attention"]
        K --> L["Add & Norm"]
        L --> M["Cross-Attention"]
        G -.->|memory| M
        M --> N["Add & Norm"]
        N --> O["Feed Forward"]
        O --> P["Add & Norm"]
    end

    P --> Q["Linear → Vocab"]
    Q --> R["Softmax"]
```

<details>
<summary><b>🔍 Scaled dot-product attention — the one equation that matters</b></summary>

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Three things worth understanding:

1. **Why the dot product?** $QK^\top$ is a similarity matrix — entry $(i, j)$ scores how much
   query position $i$ cares about key position $j$.
2. **Why $\sqrt{d_k}$?** For large $d_k$, dot products grow in magnitude, pushing softmax into
   saturated regions where gradients vanish. Dividing by $\sqrt{d_k}$ keeps variance at ~1.
3. **Why multiple heads?** One softmax produces one attention distribution. Splitting $d_{model}$
   into $h$ subspaces lets the layer attend to syntax, coreference and position simultaneously —
   at the same total cost, since $d_k = d_{model}/h$.

Implementation: [`src/transformer/model/attention.py`](src/transformer/model/attention.py)

</details>

<details>
<summary><b>🔍 Masking — the part everyone gets wrong</b></summary>

Two masks, combined in the decoder. Convention in this repo: **`True` = attend, `False` = block**.

| Mask | Shape | Purpose |
|------|-------|---------|
| Padding | `(B, 1, 1, L)` | Stop attention flowing into `<pad>` positions |
| Causal | `(1, 1, L, L)` | Stop position *i* from seeing positions > *i* |
| Target | `(B, 1, L, L)` | `padding & causal`, used by decoder self-attention |

Blocked scores are filled with `torch.finfo(dtype).min` rather than a hardcoded `-1e9` — the
latter silently breaks under fp16, where it overflows to `-inf` and produces NaN gradients.

`test_decoder_is_causal` in [`tests/test_model.py`](tests/test_model.py) proves the property
empirically: perturbing the last target token leaves all earlier logits bit-identical.

Implementation: [`src/transformer/model/masking.py`](src/transformer/model/masking.py)

</details>

<details>
<summary><b>🔍 Positional encoding — why sinusoids</b></summary>

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right) \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

Self-attention is permutation-invariant — without this, "dog bites man" and "man bites dog" are
the same input. Sinusoids are chosen over learned embeddings because $PE_{pos+k}$ is a fixed
linear function of $PE_{pos}$, so the model can learn *relative* offsets, and it extrapolates to
sequences longer than any seen in training.

Registered as a non-persistent buffer: it moves with `.to(device)` but doesn't bloat checkpoints.

Implementation: [`src/transformer/model/positional_encoding.py`](src/transformer/model/positional_encoding.py)

</details>

<details>
<summary><b>🔍 Pre-LN vs Post-LN</b></summary>

```text
Post-LN (2017 paper, default):   x = LayerNorm(x + Sublayer(x))
Pre-LN  (modern practice):       x = x + Sublayer(LayerNorm(x))
```

Post-LN reproduces the paper but needs careful LR warmup or it diverges. Pre-LN puts a clean
residual highway from input to output, trains stably without warmup, and is what GPT/LLaMA use.

Toggle with `model.pre_norm` in any config. Both paths are tested.

</details>

---

## 🔧 The three pipelines

```mermaid
flowchart TD
    subgraph P1["1 · Preprocessing"]
        A1["Raw text / synthetic"] --> A2["Tokenizer"] --> A3["Vocabulary"] --> A4["Dataset"] --> A5["Collate + pad"] --> A6["DataLoader"]
    end

    subgraph P2["2 · Training"]
        A6 --> B1["Teacher forcing"] --> B2["Loss + label smoothing"] --> B3["Backward + clip"] --> B4["AdamW + Noam LR"] --> B5["Validate"] --> B6["Checkpoint"]
        B6 -->|next epoch| B1
    end

    subgraph P3["3 · Inference"]
        B6 --> C1["Load checkpoint"] --> C2["Encode source once"] --> C3["Greedy / Beam decode"] --> C4["Detokenize"]
    end
```

### 1 · Preprocessing

```bash
# generate a toy parallel corpus (no download required)
python scripts/prepare_toy_data.py --out-dir data/raw
```

| Component | File | Notes |
|-----------|------|-------|
| Tokenizers | `data/tokenizer.py` | Whitespace (punctuation-aware) and character-level |
| Vocabulary | `data/vocab.py` | Frequency-pruned, JSON-serialisable, fixed special-token ids |
| Datasets | `data/dataset.py` | `SyntheticSeq2SeqDataset` (copy/reverse/random) and `ParallelTextDataset` |
| Collation | `data/dataset.py` | Dynamic per-batch padding — no wasted compute on a global max length |
| Assembly | `data/preprocessing.py` | `build_dataloaders(cfg) -> DataBundle` |

Special token ids are fixed project-wide: `<pad>`=0, `<unk>`=1, `<bos>`=2, `<eos>`=3.

### 2 · Training

```bash
python -m transformer.training.train --config configs/base.yaml
python -m transformer.training.train --config configs/base.yaml --epochs 50 --lr 3e-4
python -m transformer.training.train --config configs/base.yaml --resume checkpoints/base/last.pt
```

<details>
<summary><b>All CLI flags</b></summary>

| Flag | Effect |
|------|--------|
| `--config` | YAML config path (default `configs/base.yaml`) |
| `--epochs` | Override `training.epochs` |
| `--batch-size` | Override `data.batch_size` |
| `--lr` | Override `training.lr` |
| `--device` | `auto` / `cpu` / `cuda` / `mps` |
| `--checkpoint-dir` | Where checkpoints are written |
| `--resume` | Resume model + optimizer + scheduler state |
| `--seed` | Override `training.seed` |
| `--log-file` | Mirror logs to a file |

</details>

What the loop gives you: **Noam LR schedule** (warmup → inverse-sqrt decay), **label smoothing**
(ε=0.1), **gradient clipping**, **gradient accumulation**, **mixed precision** on CUDA,
**early stopping**, and **checkpoint rotation** with `best.pt` / `last.pt` symlinked by metric.
Every checkpoint embeds its own config, so a `.pt` file is enough to rebuild the model.

### 3 · Inference

```bash
# single sentence
python -m transformer.inference.predict --checkpoint checkpoints/best.pt --text "hello world"

# batch a file
python -m transformer.inference.predict --checkpoint checkpoints/best.pt \
  --input-file data/raw/valid.de --output-file predictions.txt --strategy beam

# interactive REPL
python -m transformer.inference.predict --checkpoint checkpoints/best.pt --interactive
```

| Strategy | Behaviour | When to use |
|----------|-----------|-------------|
| `greedy` | Arg-max at each step, batched, EOS-aware | Fast, deterministic, good default |
| `beam` | Beam search + GNMT length normalisation | Higher quality, ~`beam_size`× slower |

---

## ⚙️ Configuration

Three configs ship with the repo:

| Config | Model | Params | Data | Runs on |
|--------|-------|--------|------|---------|
| [`small.yaml`](configs/small.yaml) | d=128, 2 layers, 4 heads | ~0.5M | synthetic copy | Laptop CPU |
| [`base.yaml`](configs/base.yaml) | d=512, 6 layers, 8 heads | ~65M | synthetic copy | GPU |
| [`translation.yaml`](configs/translation.yaml) | d=512, 6 layers, 8 heads | ~65M | your parallel corpus | GPU |

<details>
<summary><b>Full config reference</b></summary>

**`model`**

| Key | Default | Meaning |
|-----|---------|---------|
| `d_model` | 512 | Embedding / residual stream width |
| `num_heads` | 8 | Attention heads (must divide `d_model`) |
| `num_layers` | 6 | Encoder blocks *and* decoder blocks |
| `d_ff` | 2048 | FFN inner width |
| `max_seq_length` | 128 | Positional encoding table size |
| `dropout` | 0.1 | Applied to attention, FFN and residuals |
| `activation` | `relu` | `relu` / `gelu` / `silu` |
| `pre_norm` | `false` | Pre-LN instead of the paper's Post-LN |
| `tie_embeddings` | `false` | Share decoder embedding with output projection |

**`data`**

| Key | Default | Meaning |
|-----|---------|---------|
| `source` | `synthetic` | `synthetic` or `parallel_text` |
| `task` | `copy` | Synthetic task: `copy` / `reverse` / `random` |
| `train_src` / `train_tgt` | — | Aligned text files for `parallel_text` |
| `tokenizer` | `whitespace` | `whitespace` / `char` |
| `min_freq` | 2 | Vocabulary frequency cutoff |
| `max_vocab_size` | 32000 | Vocabulary cap |
| `batch_size` | 64 | Examples per batch |

**`training`**

| Key | Default | Meaning |
|-----|---------|---------|
| `epochs` | 10 | Passes over the training set |
| `lr` | 1e-4 | Base learning rate (scaled by the scheduler) |
| `label_smoothing` | 0.1 | Paper value |
| `grad_clip` | 1.0 | Max gradient norm (0 disables) |
| `accumulation_steps` | 1 | Effective batch = `batch_size × this` |
| `scheduler` | `noam` | `noam` / `none` |
| `warmup_steps` | 4000 | Noam warmup |
| `amp` | `false` | Mixed precision (CUDA only) |
| `early_stopping_patience` | 0 | Epochs without improvement before stopping (0 = off) |

**`inference`**

| Key | Default | Meaning |
|-----|---------|---------|
| `strategy` | `greedy` | `greedy` / `beam` |
| `beam_size` | 4 | Beam width |
| `length_penalty` | 0.6 | GNMT normalisation exponent (0 = off) |
| `max_new_tokens` | 64 | Generation cap |

</details>

---

## 📁 Project structure

```text
transformer-from-scratch/
├── src/transformer/
│   ├── __init__.py                 # public API
│   ├── config.py                   # typed dataclass configs + YAML I/O
│   ├── model/
│   │   ├── attention.py            # MultiHeadAttention
│   │   ├── feed_forward.py         # PositionWiseFeedForward
│   │   ├── positional_encoding.py  # sinusoidal PE
│   │   ├── masking.py              # padding / causal / target masks
│   │   ├── layers.py               # EncoderLayer, DecoderLayer
│   │   └── transformer.py          # Encoder, Decoder, Transformer
│   ├── data/                       # ── preprocessing pipeline
│   │   ├── tokenizer.py
│   │   ├── vocab.py
│   │   ├── dataset.py
│   │   └── preprocessing.py
│   ├── training/                   # ── training pipeline
│   │   ├── trainer.py
│   │   ├── losses.py
│   │   ├── scheduler.py
│   │   └── train.py                # CLI
│   ├── inference/                  # ── inference pipeline
│   │   ├── decoding.py
│   │   ├── predictor.py
│   │   └── predict.py              # CLI
│   └── utils/
│       ├── seed.py  device.py  logging.py  checkpoint.py
├── configs/          small.yaml · base.yaml · translation.yaml
├── examples/         quickstart.py · visualize_attention.py
├── scripts/          prepare_toy_data.py
├── tests/            test_attention · test_model · test_data · test_training · test_inference · test_config
├── pyproject.toml    requirements.txt    LICENSE    .gitignore
```

---

## 🐍 Python API

```python
import torch
from transformer import Transformer

model = Transformer(
    src_vocab_size=5000,
    tgt_vocab_size=5000,
    d_model=512, num_heads=8, num_layers=6,
    d_ff=2048, max_seq_length=128, dropout=0.1,
)

src = torch.randint(1, 5000, (8, 32))
tgt = torch.randint(1, 5000, (8, 32))

logits = model(src, tgt[:, :-1])     # (8, 31, 5000)
print(f"{model.num_parameters():,} parameters")
```

<details>
<summary><b>Training in a script</b></summary>

```python
from transformer.config import Config
from transformer.data.preprocessing import build_dataloaders
from transformer.training import Trainer
from transformer.training.train import build_model

cfg = Config.from_yaml("configs/small.yaml")
bundle = build_dataloaders(cfg.data)
model = build_model(cfg, bundle.src_vocab_size, bundle.tgt_vocab_size)

history = Trainer(model, cfg, bundle.train_loader, bundle.valid_loader).fit()
print(history[-1].format())
```

</details>

<details>
<summary><b>Inference in a script</b></summary>

```python
from transformer.inference import Predictor

predictor = Predictor.from_checkpoint("checkpoints/best.pt", vocab_dir="data/processed")

print(predictor.translate("one two three"))
print(predictor.translate_batch(["four five", "six seven"], strategy="beam"))
```

</details>

<details>
<summary><b>Using individual components</b></summary>

```python
from transformer.model import MultiHeadAttention, PositionalEncoding
from transformer.model.masking import make_causal_mask

attn = MultiHeadAttention(d_model=512, num_heads=8)
x = torch.randn(2, 10, 512)

out = attn(x, x, x, mask=make_causal_mask(10), need_weights=True)
print(out.shape)                    # (2, 10, 512)
print(attn.last_attention.shape)    # (2, 8, 10, 10) — per-head attention maps
```

</details>

---

## 🧪 Testing

```bash
pytest                                  # full suite
pytest -v                               # verbose
pytest --cov=transformer --cov-report=term-missing
pytest tests/test_attention.py -k causal
```

| Suite | Covers |
|-------|--------|
| `test_attention.py` | Shapes, head division, softmax normalisation, causal + padding masks |
| `test_model.py` | Forward shapes, gradient flow, **causality proof**, Pre/Post-LN, PE bounds |
| `test_data.py` | Tokenizers, vocab pruning, synthetic task correctness, dynamic padding |
| `test_training.py` | Noam schedule shape, padding-aware loss, **loss actually decreases**, checkpoints |
| `test_inference.py` | Greedy determinism, beam shapes, checkpoint→predictor roundtrip |
| `test_config.py` | Validation, YAML roundtrip, dotted CLI overrides |

Lint and format:

```bash
ruff check src tests
black src tests
mypy src
```

---

## 🗺 Roadmap

- [ ] KV caching for O(1)-per-step incremental decoding
- [ ] BPE / SentencePiece tokenizer
- [ ] BLEU evaluation script
- [ ] TensorBoard / Weights & Biases logging
- [ ] Rotary position embeddings (RoPE)
- [ ] Multi-GPU training via `DistributedDataParallel`
- [ ] Decoder-only (GPT-style) variant

---

## 📚 References

- Vaswani et al. (2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762)
- Rush (2018), [*The Annotated Transformer*](https://nlp.seas.harvard.edu/2018/04/03/attention.html)
- Xiong et al. (2020), [*On Layer Normalization in the Transformer Architecture*](https://arxiv.org/abs/2002.04745)
- Wu et al. (2016), [*Google's Neural Machine Translation System*](https://arxiv.org/abs/1609.08144) — length penalty

---

## 📄 License

MIT — see [LICENSE](LICENSE).

<div align="center">
<sub>Built for learning. If it helped, a ⭐ is appreciated.</sub>
</div>
