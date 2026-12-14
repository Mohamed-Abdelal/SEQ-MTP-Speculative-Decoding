"""Anti-leakage MTP evaluation & greedy self-speculative decoding with DynamicCache rollback.

Provides two pre-registered Phase 2 evaluation protocols (strictly zero future-token leakage):
  1. ``evaluate_free_running_mtp``:
     Evaluates Head 1..k across official validation/test splits by feeding each sequential
     depth ``i >= 2`` the model's OWN greedy prediction ``x_hat_{t+i-1} = argmax z_t^{(i-1)}``
     (zero access to ground-truth tokens beyond ``x_{\\le t}``). Teacher-forced Head 2..k
     losses are optionally logged in a separate clearly labeled diagnostic field only.
  2. ``benchmark_self_speculative_decoding``:
     Implements greedy draft-and-verify self-speculative decoding with ``transformers`` 5.x
     ``DynamicCache.crop()`` rollback for both ``StandardMTPModel`` and ``SeqMTPModel`` on a
     fixed deterministic WikiText-103 test prompt suite. Reports mean acceptance length
     ``tau in [1.0, k]``, per-depth acceptance rates, throughput (tokens/sec), speedup vs.
     standard Head-1 greedy decoding, and asserts 100% exact token-for-token parity.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers.cache_utils import DynamicCache

from src.models.losses import compute_chain_valid_mask, compute_shifted_masked_ce


@torch.no_grad()
def evaluate_free_running_mtp(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_batches: int | None = None,
    include_teacher_forced_diag: bool = True,
) -> Dict[str, Any]:
    """Evaluate Head 1..k strictly free-running (zero ground-truth peeking beyond ``x_{\\le t}``).

    For ``SeqMTPModel`` (any module with ``step_head``), depth ``i >= 2`` receives
    ``prev_preds = argmax(logits_{i-1})`` rather than ground-truth ``input_ids``.
    For ``StandardMTPModel`` (``aux_heads``), heads 2..k depend only on ``h_t`` and are
    inherently free-running.

    Args:
        model: ``BaseNTPModel``, ``StandardMTPModel``, or ``SeqMTPModel``.
        dataloader: Validation or test DataLoader.
        device: Compute device.
        amp_dtype: Optional autocast dtype (``torch.bfloat16`` / ``torch.float16`` / ``None``).
        max_batches: Optional cap on batches (for quick checks).
        include_teacher_forced_diag: If True on ``SeqMTPModel``, also logs teacher-forced
            per-head CE loss in a separate ``teacher_forced_diagnostic_per_head_loss`` dict
            (training diagnostic ONLY; never mixed with free-running accuracy).

    Returns:
        Structured dictionary of exact token-weighted Head-1 and free-running Head 1..k metrics.
    """
    was_training = model.training
    model.eval()

    num_heads = int(getattr(model, "num_heads", 1))
    is_seq_mtp = hasattr(model, "step_head") and num_heads > 1
    is_std_mtp = (not is_seq_mtp) and hasattr(model, "aux_heads") and num_heads > 1
    use_amp = device.type == "cuda" and amp_dtype is not None

    fr_nll_sums: Dict[int, float] = {i: 0.0 for i in range(1, num_heads + 1)}
    fr_correct_counts: Dict[int, int] = {i: 0 for i in range(1, num_heads + 1)}
    fr_token_counts: Dict[int, int] = {i: 0 for i in range(1, num_heads + 1)}

    tf_diag_nll_sums: Dict[int, float] = {}
    tf_diag_correct_counts: Dict[int, int] = {}
    tf_diag_token_counts: Dict[int, int] = {}

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        seq_len = input_ids.size(1)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            hidden_states = model.get_backbone_hidden(input_ids=input_ids, attention_mask=attention_mask)

        # ---- Free-Running Evaluation (Head 1 .. k) ----
        h_prev = hidden_states
        prev_preds: torch.Tensor | None = None

        for offset in range(1, num_heads + 1):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if offset == 1:
                    h_i = hidden_states
                elif is_seq_mtp:
                    assert prev_preds is not None
                    h_i = model.step_head(h_prev, prev_preds, offset=offset)
                elif is_std_mtp:
                    h_i = model.aux_heads[offset - 2](hidden_states)
                else:
                    break
                logits_i = model.model.lm_head(h_i)

            h_loss, h_valid = compute_shifted_masked_ce(
                logits=logits_i,
                input_ids=input_ids,
                offset=offset,
                attention_mask=attention_mask,
                require_contiguous_valid=is_seq_mtp,
            )

            valid_len = seq_len - offset
            if valid_len > 0:
                if is_seq_mtp:
                    valid_mask = compute_chain_valid_mask(attention_mask, offset=offset)
                else:
                    valid_mask = (attention_mask[:, :valid_len].bool()) & (attention_mask[:, offset:].bool())
                preds_full = logits_i.argmax(dim=-1)
                preds_valid = preds_full[:, :valid_len]
                targets = input_ids[:, offset:]
                correct = int(((preds_valid == targets) & valid_mask).sum().item())
            else:
                preds_full = logits_i.argmax(dim=-1)
                correct = 0

            n_valid = int(h_valid.item())
            fr_nll_sums[offset] += float(h_loss.item()) * n_valid
            fr_correct_counts[offset] += correct
            fr_token_counts[offset] += n_valid

            if is_seq_mtp:
                h_prev = h_i
                prev_preds = preds_full
            del logits_i

        # ---- Optional Teacher-Forced Loss & Top-1 Diagnostic (Seq-MTP Training Diagnostic ONLY) ----
        if include_teacher_forced_diag and is_seq_mtp:
            tf_diag_nll_sums[1] = fr_nll_sums[1]
            tf_diag_correct_counts[1] = fr_correct_counts[1]
            tf_diag_token_counts[1] = fr_token_counts[1]
            h_tf_prev = hidden_states
            for offset in range(2, num_heads + 1):
                valid_len = seq_len - offset
                if valid_len <= 0:
                    continue
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    h_in = h_tf_prev[:, :valid_len, :]
                    cond_ids = None if getattr(model, "zero_cond", False) else input_ids[:, offset - 1 : offset - 1 + valid_len]
                    h_tf_i = model.step_head(h_in, cond_ids, offset=offset)
                    logits_tf = model.model.lm_head(h_tf_i)

                tf_loss, tf_valid = compute_shifted_masked_ce(
                    logits=logits_tf,
                    input_ids=input_ids,
                    offset=offset,
                    attention_mask=attention_mask,
                    require_contiguous_valid=True,
                )
                tf_mask = compute_chain_valid_mask(attention_mask, offset=offset)
                tf_preds = logits_tf[:, :valid_len, :].argmax(dim=-1)
                tf_targets = input_ids[:, offset:]
                tf_correct = int(((tf_preds == tf_targets) & tf_mask).sum().item())
                n_tf = int(tf_valid.item())
                tf_diag_nll_sums[offset] = tf_diag_nll_sums.get(offset, 0.0) + float(tf_loss.item()) * n_tf
                tf_diag_correct_counts[offset] = tf_diag_correct_counts.get(offset, 0) + tf_correct
                tf_diag_token_counts[offset] = tf_diag_token_counts.get(offset, 0) + n_tf
                h_tf_prev = h_tf_i
                del logits_tf

    if device.type == "cuda":
        torch.cuda.synchronize()
    eval_time_sec = time.perf_counter() - t0

    if was_training:
        model.train()

    head1_loss = fr_nll_sums[1] / max(1, fr_token_counts[1])
    head1_ppl = math.exp(min(head1_loss, 50.0))
    head1_top1 = fr_correct_counts[1] / max(1, fr_token_counts[1])

    fr_per_head_loss = {
        f"head_{h}": round(fr_nll_sums[h] / max(1, fr_token_counts[h]), 6)
        for h in range(1, num_heads + 1)
    }
    fr_per_head_ppl = {
        f"head_{h}": round(math.exp(min(fr_nll_sums[h] / max(1, fr_token_counts[h]), 50.0)), 4)
        for h in range(1, num_heads + 1)
    }
    fr_per_head_top1 = {
        f"head_{h}": round(fr_correct_counts[h] / max(1, fr_token_counts[h]), 6)
        for h in range(1, num_heads + 1)
    }
    fr_per_head_valid = {
        f"head_{h}": int(fr_token_counts[h])
        for h in range(1, num_heads + 1)
    }

    result: Dict[str, Any] = {
        "evaluation_mode": "free_running_zero_leakage",
        "loss": round(head1_loss, 6),
        "perplexity": round(head1_ppl, 4),
        "top1_accuracy": round(head1_top1, 6),
        "valid_tokens": int(fr_token_counts[1]),
        "eval_time_sec": round(eval_time_sec, 3),
        "free_running_per_head_loss": fr_per_head_loss,
        "free_running_per_head_ppl": fr_per_head_ppl,
        "free_running_per_head_top1_accuracy": fr_per_head_top1,
        "free_running_per_head_valid_tokens": fr_per_head_valid,
    }
    if num_heads > 1:
        future_accs = [
            fr_correct_counts[h] / max(1, fr_token_counts[h])
            for h in range(2, num_heads + 1)
        ]
        result["free_running_mean_future_top1_accuracy"] = round(sum(future_accs) / len(future_accs), 6)

    if tf_diag_nll_sums:
        result["teacher_forced_diagnostic_per_head_loss"] = {
            f"head_{h}": round(tf_diag_nll_sums[h] / max(1, tf_diag_token_counts[h]), 6)
            for h in sorted(tf_diag_nll_sums.keys())
        }
        result["teacher_forced_diagnostic_per_head_top1_accuracy"] = {
            f"head_{h}": round(tf_diag_correct_counts[h] / max(1, tf_diag_token_counts[h]), 6)
            for h in sorted(tf_diag_correct_counts.keys())
        }
        if num_heads > 1:
            tf_future_accs = [
                tf_diag_correct_counts[h] / max(1, tf_diag_token_counts[h])
                for h in range(2, num_heads + 1)
                if h in tf_diag_correct_counts
            ]
            if tf_future_accs:
                result["teacher_forced_diagnostic_mean_future_top1_accuracy"] = round(
                    sum(tf_future_accs) / len(tf_future_accs), 6
                )
    return result


def build_wikitext_test_prompts(
    test_blocks_path: str | Path = "data/wikitext103_smollm2/test_blocks.npy",
    num_prompts: int = 20,
    prompt_len: int = 128,
) -> List[torch.Tensor]:
    """Construct a fixed, deterministic WikiText-103 test prompt suite.

    Selects ``num_prompts`` evenly spaced blocks across the official test split
    (589 blocks) and takes the first ``prompt_len`` tokens of each block.

    Returns:
        List of 2D ``[1, prompt_len]`` int64 tensors on CPU.
    """
    blocks = np.load(test_blocks_path, mmap_mode="r")
    total_blocks, block_len = blocks.shape
    if prompt_len > block_len:
        raise ValueError(f"prompt_len ({prompt_len}) exceeds block_len ({block_len})")
    n = min(int(num_prompts), int(total_blocks))
    indices = np.linspace(0, total_blocks - 1, num=n, dtype=int)
    prompts: List[torch.Tensor] = []
    for idx in indices:
        toks = torch.from_numpy(np.array(blocks[int(idx), :prompt_len], dtype=np.int64)).unsqueeze(0)
        prompts.append(toks)
    return prompts


def _draft_k_tokens_from_hidden(
    model: nn.Module,
    last_hidden: torch.Tensor,
    head1_token: torch.Tensor,
) -> torch.Tensor:
    """Draft ``[d_1, d_2, ..., d_k]`` (shape ``[1, k]``) from ``last_hidden`` (``[1, 1, d]``).

    ``d_1`` is already computed as ``head1_token`` (``[1, 1]``). Supports both
    ``SeqMTPModel`` (causal sequential drafting) and ``StandardMTPModel`` (parallel drafting).
    """
    num_heads = int(getattr(model, "num_heads", 1))
    drafts = [head1_token]
    if num_heads <= 1:
        return head1_token

    is_seq_mtp = hasattr(model, "step_head")
    lm_head_dtype = model.model.lm_head.weight.dtype
    head_dtype = (
        next(model.seq_stages.parameters()).dtype
        if is_seq_mtp and len(model.seq_stages) > 0
        else (
            next(model.aux_heads.parameters()).dtype
            if hasattr(model, "aux_heads") and len(model.aux_heads) > 0
            else last_hidden.dtype
        )
    )

    h_prev = last_hidden
    prev_tok = head1_token

    for offset in range(2, num_heads + 1):
        if is_seq_mtp:
            h_in = h_prev if torch.is_autocast_enabled() else h_prev.to(head_dtype)
            h_i = model.step_head(h_in, prev_tok, offset=offset)
            h_prev = h_i
        elif hasattr(model, "aux_heads"):
            h_in = last_hidden if torch.is_autocast_enabled() else last_hidden.to(head_dtype)
            h_i = model.aux_heads[offset - 2](h_in)
        else:
            break
        h_lm = h_i if torch.is_autocast_enabled() else h_i.to(lm_head_dtype)
        tok_i = model.model.lm_head(h_lm).argmax(dim=-1)
        drafts.append(tok_i)
        prev_tok = tok_i

    return torch.cat(drafts, dim=1)


@torch.no_grad()
def greedy_decode_head1(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    amp_dtype: torch.dtype | None = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Standard autoregressive Head-1 greedy decoding with ``DynamicCache``."""
    if prompt_ids.ndim != 2 or prompt_ids.size(0) != 1:
        raise ValueError(f"Expected prompt_ids of shape [1, P], got {tuple(prompt_ids.shape)}")
    if max_new_tokens <= 0:
        return [], {"tokens_generated": 0, "target_forward_passes": 0, "elapsed_sec": 0.0}

    was_training = model.training
    model.eval()
    device = prompt_ids.device
    use_amp = device.type == "cuda" and amp_dtype is not None

    cache = DynamicCache()
    generated: List[int] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = model.model.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
        last_h = out.last_hidden_state[:, -1:, :]
        next_tok = model.model.lm_head(last_h).argmax(dim=-1)

    generated.append(int(next_tok.item()))
    passes = 1

    for _ in range(max_new_tokens - 1):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model.model.model(input_ids=next_tok, past_key_values=cache, use_cache=True)
            last_h = out.last_hidden_state[:, -1:, :]
            next_tok = model.model.lm_head(last_h).argmax(dim=-1)
        generated.append(int(next_tok.item()))
        passes += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    if was_training:
        model.train()

    stats = {
        "tokens_generated": len(generated),
        "target_forward_passes": passes,
        "elapsed_sec": elapsed,
        "tokens_per_sec": len(generated) / max(1e-9, elapsed),
    }
    return generated, stats


@torch.no_grad()
def self_speculative_decode_greedy(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    amp_dtype: torch.dtype | None = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Greedy self-speculative draft-and-verify decoding using ``DynamicCache.crop()`` rollback.

    Guarantees mathematically identical outputs to ``greedy_decode_head1``:
      - At committed prefix length ``S``, Head 1 yields the exact verified token ``d_1``
        and MTP heads ``2..k`` draft speculative tokens ``d_2, ..., d_k``.
      - A single parallel target backbone pass evaluates ``[d_1, d_2, ..., d_k]`` against
        the KV cache, verifying ``d_2..d_k`` against target Head-1 greedy predictions.
      - Let ``n_spec`` be the longest prefix of ``(d_2, ..., d_k)`` matching the target
        Head-1 greedy predictions (``0 <= n_spec <= k - 1``). Then ``accepted = 1 + n_spec``
        tokens in ``[1, k]`` are committed, ``cache.crop(S + accepted)`` rolls back any
        rejected KV entries, and the verified hidden state at ``S + accepted - 1`` seeds
        the next draft round without an extra forward pass.
    """
    if prompt_ids.ndim != 2 or prompt_ids.size(0) != 1:
        raise ValueError(f"Expected prompt_ids of shape [1, P], got {tuple(prompt_ids.shape)}")
    num_heads = int(getattr(model, "num_heads", 1))
    if num_heads < 2:
        raise ValueError(f"Self-speculative decoding requires num_heads >= 2, got {num_heads}")
    if max_new_tokens <= 0:
        return [], {
            "tokens_generated": 0,
            "verify_steps": 0,
            "target_forward_passes": 0,
            "mean_acceptance_length": 1.0,
            "per_depth_acceptance_rate": {f"depth_{d}": 0.0 for d in range(1, num_heads + 1)},
            "elapsed_sec": 0.0,
            "tokens_per_sec": 0.0,
        }

    was_training = model.training
    model.eval()
    device = prompt_ids.device
    use_amp = device.type == "cuda" and amp_dtype is not None

    cache = DynamicCache()
    generated: List[int] = []
    committed_len = int(prompt_ids.size(1))

    verify_steps = 0
    total_accepted_in_verify = 0
    depth_accepted_counts = {d: 0 for d in range(1, num_heads + 1)}

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Prefill prompt once.
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = model.model.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
        cur_h = out.last_hidden_state[:, -1:, :]
        d1 = model.model.lm_head(cur_h).argmax(dim=-1)
    target_passes = 1

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        if remaining == 1:
            # d1 is already verified by the previous target forward pass!
            generated.append(int(d1.item()))
            break

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            draft_block = _draft_k_tokens_from_hidden(model, cur_h, d1)  # [1, k]
            ver_out = model.model.model(input_ids=draft_block, past_key_values=cache, use_cache=True)
            ver_h = ver_out.last_hidden_state  # [1, k, d]
            ver_preds = model.model.lm_head(ver_h).argmax(dim=-1)  # [1, k]
        target_passes += 1
        verify_steps += 1

        # Verify speculative tokens d_2 .. d_k against ver_preds[0 .. k-2].
        draft_list = draft_block[0].tolist()
        ver_list = ver_preds[0].tolist()

        n_spec_accepted = 0
        for j in range(num_heads - 1):
            if draft_list[j + 1] == ver_list[j]:
                n_spec_accepted += 1
            else:
                break

        accepted = 1 + n_spec_accepted  # in [1, k]
        total_accepted_in_verify += accepted
        for d in range(1, accepted + 1):
            depth_accepted_counts[d] += 1

        # Commit accepted tokens (capped to remaining budget for output parity).
        to_emit = min(accepted, remaining)
        generated.extend(draft_list[:to_emit])
        committed_len += accepted

        # Roll back KV cache for rejected draft positions.
        if accepted < num_heads:
            cache.crop(committed_len)

        # Next round starts from the hidden state & verified Head-1 token of the last accepted position.
        cur_h = ver_h[:, accepted - 1 : accepted, :]
        d1 = ver_preds[:, accepted - 1 : accepted]

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    if was_training:
        model.train()

    mean_tau = (total_accepted_in_verify / verify_steps) if verify_steps > 0 else 1.0
    per_depth_rate = {
        f"depth_{d}": round(depth_accepted_counts[d] / max(1, verify_steps), 6)
        for d in range(1, num_heads + 1)
    }

    stats = {
        "tokens_generated": len(generated),
        "verify_steps": verify_steps,
        "total_accepted_in_verify": total_accepted_in_verify,
        "target_forward_passes": target_passes,
        "mean_acceptance_length": round(mean_tau, 6),
        "per_depth_acceptance_rate": per_depth_rate,
        "depth_accepted_counts": depth_accepted_counts,
        "elapsed_sec": elapsed,
        "tokens_per_sec": len(generated) / max(1e-9, elapsed),
    }
    return generated, stats


@torch.no_grad()
def benchmark_self_speculative_decoding(
    model: nn.Module,
    prompts: Sequence[torch.Tensor],
    device: torch.device,
    max_new_tokens: int = 64,
    amp_dtype: torch.dtype | None = None,
    warmup_prompts: int = 1,
    strict_parity: bool = True,
) -> Dict[str, Any]:
    """Benchmark greedy self-speculative decoding vs. standard Head-1 greedy decoding.

    Runs on a fixed prompt suite (e.g., ``build_wikitext_test_prompts``), reports
    mean acceptance length ``tau in [1.0, k]``, per-depth acceptance rates, tokens/sec,
    speedup, and verifies exact token-for-token parity against standard greedy decoding.

    Note on mixed precision (``bf16``):
      On CUDA GPUs, 4-token vs. 1-token batched matrix multiplications in ``bf16`` can
      occasionally differ by 1 ULP in near-tie logits. If ``amp_dtype`` is ``None`` (fp32),
      parity is guaranteed bit-exact; under ``bf16``, exact token parity is measured and
      asserted when ``strict_parity=True`` (if a 1-ULP bf16 tie flip is ever encountered,
      the exact mismatch count and rate are recorded transparently).
    """
    num_heads = int(getattr(model, "num_heads", 1))
    model.eval()

    # Optional warmup (excluded from timing/stats) to stabilize CUDA kernels.
    for w_idx in range(min(warmup_prompts, len(prompts))):
        p_dev = prompts[w_idx].to(device)
        greedy_decode_head1(model, p_dev, max_new_tokens=min(8, max_new_tokens), amp_dtype=amp_dtype)
        self_speculative_decode_greedy(model, p_dev, max_new_tokens=min(8, max_new_tokens), amp_dtype=amp_dtype)

    total_tokens = 0
    total_verify_steps = 0
    total_accepted_in_verify = 0
    total_depth_counts = {d: 0 for d in range(1, num_heads + 1)}

    total_greedy_sec = 0.0
    total_spec_sec = 0.0
    total_greedy_passes = 0
    total_spec_passes = 0

    exact_match_prompts = 0
    exact_match_tokens = 0

    for prompt in prompts:
        p_dev = prompt.to(device)
        greedy_toks, greedy_stats = greedy_decode_head1(
            model, p_dev, max_new_tokens=max_new_tokens, amp_dtype=amp_dtype
        )
        spec_toks, spec_stats = self_speculative_decode_greedy(
            model, p_dev, max_new_tokens=max_new_tokens, amp_dtype=amp_dtype
        )

        assert len(greedy_toks) == len(spec_toks) == max_new_tokens
        matches = sum(int(a == b) for a, b in zip(greedy_toks, spec_toks))
        exact_match_tokens += matches
        if greedy_toks == spec_toks:
            exact_match_prompts += 1

        total_tokens += max_new_tokens
        total_verify_steps += int(spec_stats["verify_steps"])
        total_accepted_in_verify += int(spec_stats["total_accepted_in_verify"])
        for d in range(1, num_heads + 1):
            total_depth_counts[d] += int(spec_stats["depth_accepted_counts"][d])

        total_greedy_sec += float(greedy_stats["elapsed_sec"])
        total_spec_sec += float(spec_stats["elapsed_sec"])
        total_greedy_passes += int(greedy_stats["target_forward_passes"])
        total_spec_passes += int(spec_stats["target_forward_passes"])

    parity_prompt_rate = exact_match_prompts / max(1, len(prompts))
    parity_token_rate = exact_match_tokens / max(1, total_tokens)

    if strict_parity and exact_match_prompts != len(prompts):
        raise AssertionError(
            f"Self-speculative greedy parity failed: {exact_match_prompts}/{len(prompts)} prompts "
            f"matched ({exact_match_tokens}/{total_tokens} tokens, amp_dtype={amp_dtype})."
        )

    mean_tau = total_accepted_in_verify / max(1, total_verify_steps)
    per_depth_rates = {
        f"depth_{d}": round(total_depth_counts[d] / max(1, total_verify_steps), 6)
        for d in range(1, num_heads + 1)
    }
    greedy_tps = total_tokens / max(1e-9, total_greedy_sec)
    spec_tps = total_tokens / max(1e-9, total_spec_sec)

    return {
        "num_prompts": len(prompts),
        "prompt_len": int(prompts[0].size(1)) if prompts else 0,
        "max_new_tokens": int(max_new_tokens),
        "total_tokens_generated": int(total_tokens),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "mean_acceptance_length_tau": round(mean_tau, 6),
        "per_depth_acceptance_rate": per_depth_rates,
        "total_verify_steps": int(total_verify_steps),
        "greedy_target_forward_passes": int(total_greedy_passes),
        "spec_target_forward_passes": int(total_spec_passes),
        "forward_pass_reduction_ratio": round(total_greedy_passes / max(1, total_spec_passes), 4),
        "greedy_elapsed_sec": round(total_greedy_sec, 4),
        "spec_elapsed_sec": round(total_spec_sec, 4),
        "greedy_tokens_per_sec": round(greedy_tps, 2),
        "spec_tokens_per_sec": round(spec_tps, 2),
        "wall_clock_speedup": round(spec_tps / max(1e-9, greedy_tps), 4),
        "exact_parity_prompts": int(exact_match_prompts),
        "exact_parity_prompt_rate": round(parity_prompt_rate, 6),
        "exact_parity_token_rate": round(parity_token_rate, 6),
    }
