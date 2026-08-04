"""Tests for the preprocessing pipeline."""

from __future__ import annotations

import pytest
import torch

from transformer.data import (
    BOS_IDX,
    EOS_IDX,
    PAD_IDX,
    ParallelTextDataset,
    SyntheticSeq2SeqDataset,
    UNK_IDX,
    Vocabulary,
    WhitespaceTokenizer,
    build_dataloaders,
    build_tokenizer,
    collate_batch,
)


# ----------------------------------------------------------------------
# Tokenizer
# ----------------------------------------------------------------------
def test_whitespace_tokenizer_separates_punctuation():
    assert WhitespaceTokenizer().tokenize("Hello, world!") == ["hello", ",", "world", "!"]


def test_char_tokenizer():
    assert build_tokenizer("char", lowercase=False).tokenize("ab") == ["a", "b"]


def test_unknown_tokenizer_raises():
    with pytest.raises(ValueError, match="Unknown tokenizer"):
        build_tokenizer("bpe")


# ----------------------------------------------------------------------
# Vocabulary
# ----------------------------------------------------------------------
def test_special_tokens_occupy_first_ids():
    vocab = Vocabulary(["a", "b"])
    assert (vocab.stoi["<pad>"], vocab.stoi["<unk>"]) == (PAD_IDX, UNK_IDX)
    assert (vocab.stoi["<bos>"], vocab.stoi["<eos>"]) == (BOS_IDX, EOS_IDX)


def test_build_respects_min_freq():
    corpus = [["a", "a", "b"], ["a", "b"], ["c"]]
    vocab = Vocabulary.build(corpus, min_freq=2)
    assert "a" in vocab and "b" in vocab and "c" not in vocab


def test_encode_adds_bos_eos_and_maps_unknowns():
    vocab = Vocabulary(["a"])
    ids = vocab.encode(["a", "zzz"], add_bos=True, add_eos=True)
    assert ids[0] == BOS_IDX and ids[-1] == EOS_IDX
    assert UNK_IDX in ids


def test_decode_strips_special_tokens():
    vocab = Vocabulary(["a", "b"])
    ids = vocab.encode(["a", "b"], add_bos=True, add_eos=True)
    assert vocab.decode(ids) == ["a", "b"]


def test_vocab_save_load_roundtrip(tmp_path):
    vocab = Vocabulary(["a", "b", "c"])
    path = tmp_path / "vocab.json"
    vocab.save(path)
    assert Vocabulary.load(path).itos == vocab.itos


# ----------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------
def test_synthetic_copy_task_targets_match_source():
    ds = SyntheticSeq2SeqDataset(num_samples=4, vocab_size=50, max_seq_length=8, task="copy")
    src, tgt = ds[0]
    assert src == tgt
    assert src[0] == BOS_IDX and src[-1] == EOS_IDX


def test_synthetic_reverse_task():
    ds = SyntheticSeq2SeqDataset(num_samples=2, vocab_size=50, max_seq_length=8, task="reverse")
    src, tgt = ds[0]
    assert src[1:-1] == list(reversed(tgt[1:-1]))


def test_synthetic_is_reproducible():
    a = SyntheticSeq2SeqDataset(num_samples=4, seed=7, max_seq_length=8)
    b = SyntheticSeq2SeqDataset(num_samples=4, seed=7, max_seq_length=8)
    assert a[0] == b[0]


def test_synthetic_rejects_unknown_task():
    with pytest.raises(ValueError, match="Unknown synthetic task"):
        SyntheticSeq2SeqDataset(task="translate")


def test_parallel_dataset_rejects_misaligned_corpora(tmp_path):
    (tmp_path / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("uno\n", encoding="utf-8")
    vocab = Vocabulary(["one", "two", "uno"])
    with pytest.raises(ValueError, match="not aligned"):
        ParallelTextDataset(
            tmp_path / "a.txt", tmp_path / "b.txt", vocab, vocab, WhitespaceTokenizer()
        )


# ----------------------------------------------------------------------
# Collation / loaders
# ----------------------------------------------------------------------
def test_collate_pads_to_longest_in_batch():
    batch = [([1, 2, 3], [4, 5]), ([1], [4, 5, 6, 7])]
    src, tgt = collate_batch(batch)
    assert src.shape == (2, 3) and tgt.shape == (2, 4)
    assert src[1, 1] == PAD_IDX
    assert src.dtype == torch.long


def test_build_dataloaders_synthetic(tiny_config):
    bundle = build_dataloaders(tiny_config.data)
    src, tgt = next(iter(bundle.train_loader))
    assert src.dim() == 2 and tgt.dim() == 2
    assert bundle.valid_loader is not None


def test_build_dataloaders_rejects_unknown_source(tiny_config):
    tiny_config.data.source = "hdf5"
    with pytest.raises(ValueError, match="Unknown data.source"):
        build_dataloaders(tiny_config.data)
