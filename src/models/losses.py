"""Mathematically explicit shifted-target & valid-position masked cross-entropy.

Shared across Base NTP, Standard MTP, and Improved MTP (Seq-MTP) to guarantee
exact loss-definition parity and zero gradient leakage from masked/tail tokens.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def compute_chain_valid_mask(
    attention_mask: torch.Tensor,
    offset: int,
) -> torch.Tensor:
    """Compute cumulative causal chain valid mask ``v_{b,t}^{(i)} = prod_{j=0}^{i} m_{b,t+j}``.

    For sequential MTP (``Seq-MTP``), predicting ``x_{t+i}`` from ``t`` requires every
    intermediate conditioning token ``x_{t+1}, ..., x_{t+i-1}`` as well as source ``x_t``
    and target ``x_{t+i}`` to be non-padded.

    Args:
        attention_mask: Binary mask of shape ``[B, L]`` (1=valid, 0=pad).
        offset: Positive integer prediction offset ``i >= 1``.

    Returns:
        Boolean tensor of shape ``[B, L - offset]``.
    """
    if offset < 1:
        raise ValueError(f"offset must be >= 1, got {offset}")
    seq_len = attention_mask.size(1)
    valid_len = seq_len - offset
    if valid_len <= 0:
        return torch.zeros((attention_mask.size(0), 0), dtype=torch.bool, device=attention_mask.device)

    valid_mask = attention_mask[:, :valid_len].bool()
    for j in range(1, offset + 1):
        valid_mask = valid_mask & attention_mask[:, j : j + valid_len].bool()
    return valid_mask


def compute_shifted_masked_ce(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    offset: int,
    attention_mask: torch.Tensor | None = None,
    require_contiguous_valid: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact masked cross-entropy for predicting token ``t + offset`` from ``t``.

    For a sequence of length ``L`` and future offset ``i >= 1``:
      - Logit slice:  ``logits[:, : L - i, :]``  (source positions ``t = 0 .. L - 1 - i``)
      - Target slice: ``input_ids[:, i :]``      (target positions ``t + i = i .. L - 1``)
      - Valid mask:
          * When ``require_contiguous_valid=False`` (Standard MTP / Base NTP):
            ``v_{b,t}^{(i)} = m_{b,t} * m_{b,t+i}``
          * When ``require_contiguous_valid=True`` (Seq-MTP):
            ``v_{b,t}^{(i)} = prod_{j=0}^{i} m_{b,t+j}``
        so BOTH padding sources/intermediates/targets and tail positions
        ``t + i >= L`` are strictly excluded via ``ignore_index = -100`` and
        contribute exact zero loss and zero gradient.

    Args:
        logits: Tensor of shape ``[B, L, V]`` (or already truncated to ``[B, L - offset, V]``).
        input_ids: Integer token IDs of shape ``[B, L]``.
        offset: Positive integer prediction offset ``i >= 1`` (``1`` for standard NTP).
        attention_mask: Optional binary mask of shape ``[B, L]`` (``1`` valid, ``0`` pad).
        require_contiguous_valid: If True, requires all tokens ``t .. t + offset`` to be valid.

    Returns:
        Tuple ``(mean_loss, num_valid_tokens)`` where ``mean_loss`` is a scalar float32
        tensor (0.0 if zero valid positions exist) and ``num_valid_tokens`` is an int64
        scalar tensor counting all valid ``(b, t)`` pairs.
    """
    if offset < 1:
        raise ValueError(f"offset must be >= 1, got {offset}")

    seq_len = input_ids.size(1)
    valid_len = seq_len - offset
    if valid_len <= 0:
        zero = logits.sum() * 0.0
        return zero.float(), torch.tensor(0, dtype=torch.long, device=logits.device)

    shift_logits = logits[:, :valid_len, :]
    shift_targets = input_ids[:, offset:]

    if attention_mask is not None:
        if require_contiguous_valid:
            valid_mask = compute_chain_valid_mask(attention_mask, offset=offset)
        else:
            src_mask = attention_mask[:, :valid_len].bool()
            tgt_mask = attention_mask[:, offset:].bool()
            valid_mask = src_mask & tgt_mask
    else:
        valid_mask = torch.ones_like(shift_targets, dtype=torch.bool)

    num_valid = valid_mask.sum()
    masked_targets = shift_targets.masked_fill(~valid_mask, -100)

    # Cast logits to fp32 for numerically stable cross-entropy across bf16/fp16/fp32.
    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)).float(),
        masked_targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    denom = num_valid.clamp_min(1).to(loss_sum.dtype)
    mean_loss = loss_sum / denom
    return mean_loss, num_valid.to(torch.long)
