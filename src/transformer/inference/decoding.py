"""Autoregressive decoding strategies."""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from torch import Tensor

from ..data.vocab import BOS_IDX, EOS_IDX, PAD_IDX
from ..model.masking import make_padding_mask, make_target_mask


@torch.no_grad()
def greedy_decode(
    model,
    src: Tensor,
    max_new_tokens: int = 64,
    bos_idx: int = BOS_IDX,
    eos_idx: int = EOS_IDX,
    pad_idx: int = PAD_IDX,
) -> Tensor:
    """Take the arg-max token at every step.

    Args:
        model: A trained :class:`~transformer.model.Transformer`.
        src: Source ids, shape ``(B, L_src)``.
        max_new_tokens: Hard cap on generated length.

    Returns:
        Generated ids of shape ``(B, L_out)``, starting with BOS.
    """
    model.eval()
    device = src.device
    batch_size = src.size(0)

    src_mask = make_padding_mask(src, pad_idx)
    memory = model.encoder(src, src_mask)

    ys = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        tgt_mask = make_target_mask(ys, pad_idx)
        hidden = model.decoder(ys, memory, src_mask, tgt_mask)
        next_token = model.generator(hidden[:, -1]).argmax(dim=-1)

        # Once a sequence has emitted EOS, keep padding it.
        next_token = next_token.masked_fill(finished, pad_idx)
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)

        finished |= next_token.eq(eos_idx)
        if bool(finished.all()):
            break

    return ys


@torch.no_grad()
def beam_search_decode(
    model,
    src: Tensor,
    beam_size: int = 4,
    max_new_tokens: int = 64,
    length_penalty: float = 0.6,
    bos_idx: int = BOS_IDX,
    eos_idx: int = EOS_IDX,
    pad_idx: int = PAD_IDX,
) -> Tensor:
    """Beam search with GNMT-style length normalisation.

    Processes one source sequence at a time — clear over clever, which suits
    a reference implementation. ``length_penalty`` of 0 disables normalisation.
    """
    model.eval()
    device = src.device
    outputs: List[Tensor] = []

    for i in range(src.size(0)):
        single = src[i : i + 1]
        src_mask = make_padding_mask(single, pad_idx)
        memory = model.encoder(single, src_mask)

        beams = [(torch.tensor([[bos_idx]], device=device), 0.0)]
        completed: List[tuple] = []

        for _ in range(max_new_tokens):
            candidates: List[tuple] = []

            for seq, score in beams:
                if int(seq[0, -1]) == eos_idx:
                    completed.append((seq, score))
                    continue

                tgt_mask = make_target_mask(seq, pad_idx)
                hidden = model.decoder(seq, memory, src_mask, tgt_mask)
                log_probs = F.log_softmax(model.generator(hidden[:, -1]), dim=-1)

                top_scores, top_tokens = log_probs.topk(beam_size, dim=-1)
                for k in range(beam_size):
                    token = top_tokens[0, k].view(1, 1)
                    candidates.append(
                        (torch.cat([seq, token], dim=1), score + float(top_scores[0, k]))
                    )

            if not candidates:
                break

            beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_size]

            if len(completed) >= beam_size:
                break

        completed.extend(beams)
        best = max(completed, key=lambda x: _normalise(x[1], x[0].size(1), length_penalty))
        outputs.append(best[0].squeeze(0))

    return _pad_stack(outputs, pad_idx)


def _normalise(score: float, length: int, penalty: float) -> float:
    """GNMT length normalisation: ``score / ((5 + len) / 6) ** penalty``."""
    if penalty == 0.0:
        return score
    return score / (((5 + length) / 6.0) ** penalty)


def _pad_stack(sequences: List[Tensor], pad_idx: int) -> Tensor:
    max_len = max(int(s.size(0)) for s in sequences)
    out = torch.full(
        (len(sequences), max_len), pad_idx, dtype=torch.long, device=sequences[0].device
    )
    for i, seq in enumerate(sequences):
        out[i, : seq.size(0)] = seq
    return out
