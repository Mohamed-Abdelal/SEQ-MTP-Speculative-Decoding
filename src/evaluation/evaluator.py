"""Unified Head-1 & multi-horizon evaluation shared across Base NTP, Standard MTP, and Seq-MTP.

All mandatory primary metrics are evaluated strictly on Head 1 (offset = +1):
  - Validation / Test Cross-Entropy Loss (exact token-weighted average)
  - Perplexity = exp(loss)
  - Top-1 Next-Token Accuracy (exact token-weighted fraction of argmax == target)

When ``include_all_heads=True`` on MTP models, exact token-weighted per-head
cross-entropy loss and Top-1 accuracy are computed sequentially head-by-head
(never stacking a ``[k, B, L, V]`` tensor) for diagnostic horizon analysis.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.losses import compute_chain_valid_mask, compute_shifted_masked_ce


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_batches: int | None = None,
    include_all_heads: bool = False,
) -> Dict[str, Any]:
    """Evaluate a causal LM on Head 1 (offset = +1) with exact valid-token weighting.

    Args:
        model: ``BaseNTPModel``, ``StandardMTPModel``, or ``ImprovedMTPModel``.
        dataloader: Validation or test DataLoader yielding ``input_ids`` & ``attention_mask``.
        device: Target compute device.
        amp_dtype: Autocast dtype (``torch.bfloat16``, ``torch.float16``, or ``None``).
        max_batches: Optional batch cap for smoke tests.
        include_all_heads: If True and the model has ``num_heads > 1``, also computes
            exact token-weighted Top-1 accuracy (and loss) for every head ``i = 1 .. k``
            sequentially without stacking ``[k, B, L, V]`` logits.

    Returns:
        Dictionary containing exact token-weighted Head-1 loss, perplexity, top-1
        accuracy, valid token count, wall-clock eval time, and per-head diagnostics.
    """
    was_training = model.training
    model.eval()

    total_head1_nll = 0.0
    total_head1_correct = 0
    total_head1_tokens = 0

    head_nll_sums: Dict[int, float] = {}
    head_correct_counts: Dict[int, int] = {}
    head_token_counts: Dict[int, int] = {}

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    use_amp = device.type == "cuda" and amp_dtype is not None
    num_heads = int(getattr(model, "num_heads", 1))

    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        if include_all_heads and num_heads > 1 and (hasattr(model, "aux_heads") or hasattr(model, "step_head")):
            # Memory-safe sequential per-head evaluation (strictly free-running for Seq-MTP!).
            is_seq_mtp = hasattr(model, "step_head")
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                hidden_states = model.get_backbone_hidden(input_ids=input_ids, attention_mask=attention_mask)

            seq_len = input_ids.size(1)
            h_prev = hidden_states
            prev_preds: torch.Tensor | None = None
            for offset in range(1, num_heads + 1):
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if offset == 1:
                        h_i = hidden_states
                    elif is_seq_mtp:
                        assert prev_preds is not None
                        h_i = model.step_head(h_prev, prev_preds, offset=offset)
                    else:
                        h_i = model.aux_heads[offset - 2](hidden_states)
                    logits_i = model.model.lm_head(h_i)

                h_loss, h_valid = compute_shifted_masked_ce(
                    logits=logits_i,
                    input_ids=input_ids,
                    offset=offset,
                    attention_mask=attention_mask,
                    require_contiguous_valid=is_seq_mtp,
                )
                valid_len = seq_len - offset
                if is_seq_mtp:
                    valid_mask = compute_chain_valid_mask(attention_mask, offset=offset)
                else:
                    valid_mask = (attention_mask[:, :valid_len].bool()) & (attention_mask[:, offset:].bool())
                preds_full = logits_i.argmax(dim=-1)
                preds = preds_full[:, :valid_len]
                targets = input_ids[:, offset:]
                correct = int(((preds == targets) & valid_mask).sum().item())
                n_valid = int(h_valid.item())

                head_nll_sums[offset] = head_nll_sums.get(offset, 0.0) + float(h_loss.item()) * n_valid
                head_correct_counts[offset] = head_correct_counts.get(offset, 0) + correct
                head_token_counts[offset] = head_token_counts.get(offset, 0) + n_valid

                if offset == 1:
                    total_head1_nll += float(h_loss.item()) * n_valid
                    total_head1_correct += correct
                    total_head1_tokens += n_valid
                if is_seq_mtp:
                    h_prev = h_i
                    prev_preds = preds_full
                del logits_i
        else:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask, return_logits=True)

            # Accumulate per-head diagnostic losses (token-weighted).
            for head_idx, h_loss in out.head_losses.items():
                h_tokens = int(out.num_valid_tokens[head_idx].item())
                head_nll_sums[head_idx] = head_nll_sums.get(head_idx, 0.0) + float(h_loss.item()) * h_tokens
                head_token_counts[head_idx] = head_token_counts.get(head_idx, 0) + h_tokens

            # Exact Head-1 Top-1 accuracy and loss over valid (t, t+1) positions.
            logits = out.head1_logits
            if logits is None:
                raise RuntimeError("Model must return head1_logits when return_logits=True")

            shift_logits = logits[:, :-1, :]
            shift_targets = input_ids[:, 1:]
            valid_mask = (attention_mask[:, :-1].bool()) & (attention_mask[:, 1:].bool())
            n_valid = int(valid_mask.sum().item())

            preds = shift_logits.argmax(dim=-1)
            correct = int(((preds == shift_targets) & valid_mask).sum().item())

            head1_loss_val = float(out.head_losses[1].item())
            total_head1_nll += head1_loss_val * n_valid
            total_head1_correct += correct
            total_head1_tokens += n_valid
            head_correct_counts[1] = head_correct_counts.get(1, 0) + correct

    if device.type == "cuda":
        torch.cuda.synchronize()
    eval_time_sec = time.perf_counter() - t0

    if was_training:
        model.train()

    mean_loss = total_head1_nll / max(1, total_head1_tokens)
    ppl = math.exp(min(mean_loss, 50.0))
    top1_acc = total_head1_correct / max(1, total_head1_tokens)

    per_head_loss = {
        f"head_{h}": round(head_nll_sums[h] / max(1, head_token_counts[h]), 6)
        for h in sorted(head_nll_sums.keys())
    }
    per_head_ppl = {
        f"head_{h}": round(math.exp(min(head_nll_sums[h] / max(1, head_token_counts[h]), 50.0)), 4)
        for h in sorted(head_nll_sums.keys())
    }
    per_head_top1_acc = {
        f"head_{h}": round(head_correct_counts[h] / max(1, head_token_counts[h]), 6)
        for h in sorted(head_correct_counts.keys())
    }
    per_head_valid_tokens = {
        f"head_{h}": int(head_token_counts[h])
        for h in sorted(head_token_counts.keys())
    }

    result: Dict[str, Any] = {
        "loss": round(mean_loss, 6),
        "perplexity": round(ppl, 4),
        "top1_accuracy": round(top1_acc, 6),
        "valid_tokens": int(total_head1_tokens),
        "eval_time_sec": round(eval_time_sec, 3),
        "per_head_loss": per_head_loss,
        "per_head_ppl": per_head_ppl,
        "per_head_top1_accuracy": per_head_top1_acc,
        "per_head_valid_tokens": per_head_valid_tokens,
    }
    if len(head_correct_counts) > 1:
        future_accs = [
            head_correct_counts[h] / max(1, head_token_counts[h])
            for h in sorted(head_correct_counts.keys())
            if h >= 2
        ]
        result["mean_future_head_top1_accuracy"] = round(sum(future_accs) / len(future_accs), 6)
    return result
