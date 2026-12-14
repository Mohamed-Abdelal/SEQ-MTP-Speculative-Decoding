"""From-scratch Pure-PyTorch Prompt Lookup / N-Gram Speculative Decoding (Non-MTP Bonus).

Implements training-free, zero-extra-VRAM speculative decoding strictly on ``BaseNTPModel``
without any Multi-Token Prediction heads and without Hugging Face's built-in
``generate(prompt_lookup_num_tokens=...)`` flag.

Algorithm (adapted from Saxena 2023; Leviathan et al. ICML 2023; Chen et al. 2023):
  1. Prefill the prompt once through ``BaseNTPModel`` into a ``transformers`` 5.x
     ``DynamicCache``, yielding the first verified greedy token ``pending_tok`` and exact TTFT.
  2. At each decoding iteration, search the prompt + already-committed prefix for the
     longest matching trailing n-gram (``max_ngram_size`` down to ``min_ngram_size``)
     and draft up to ``gamma`` continuation tokens in microsecond CPU time.
  3. If no n-gram matches, fall back cleanly to a standard 1-token autoregressive step.
  4. Otherwise, verify ``[pending_tok, d_1, ..., d_k]`` in ONE parallel forward pass of
     ``BaseNTPModel``. Accept the longest matching prefix ``n_accepted in [0, k]`` plus
     1 verified correction/bonus token (emitting ``n_accepted + 1`` tokens in 1 pass),
     and roll back rejected KV entries via ``cache.crop(committed_in_cache + 1 + n_accepted)``.
  5. Guarantees 100% mathematically lossless greedy output identical to ``standard_greedy_decode``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache


def find_ngram_draft(
    sequence: Sequence[int],
    max_ngram_size: int = 4,
    min_ngram_size: int = 2,
    gamma: int = 5,
) -> Tuple[List[int], int, int]:
    """Search ``sequence`` for the longest matching trailing n-gram and return its continuation.

    Prioritizes longer n-gram matches (``max_ngram_size`` down to ``min_ngram_size``),
    and within a given n-gram size searches most-recent-first for local context relevance.
    Strictly excludes self-matches at the end of ``sequence`` so at least one continuation
    token is always available when a match is returned.

    Args:
        sequence: Full token ID history (prompt + already-committed tokens, ending with the
            current verified token).
        max_ngram_size: Maximum trailing n-gram length to query.
        min_ngram_size: Minimum trailing n-gram length required for a match.
        gamma: Maximum number of speculative continuation tokens to draft.

    Returns:
        Tuple ``(draft_tokens, matched_ngram_size, match_start_index)``.
        Returns ``([], 0, -1)`` if no match is found or ``gamma <= 0``.
    """
    seq_len = len(sequence)
    if gamma <= 0 or min_ngram_size < 1 or max_ngram_size < min_ngram_size:
        return [], 0, -1
    if seq_len <= min_ngram_size:
        return [], 0, -1

    seq_list = list(sequence)
    upper_n = min(int(max_ngram_size), seq_len - 1)
    lower_n = int(min_ngram_size)

    for n in range(upper_n, lower_n - 1, -1):
        needle = seq_list[seq_len - n :]
        # Latest valid start index with at least 1 continuation token after the n-gram is (seq_len - n - 1).
        last_start = seq_len - n - 1
        for start_idx in range(last_start, -1, -1):
            if seq_list[start_idx : start_idx + n] == needle:
                cont_start = start_idx + n
                # Cap draft strictly before the end of seq_list and within gamma.
                cont_end = min(cont_start + int(gamma), seq_len)
                draft = seq_list[cont_start:cont_end]
                if draft:
                    return draft, n, start_idx

    return [], 0, -1


def _reset_and_read_vram(device: torch.device) -> Tuple[float, float]:
    if device.type == "cuda":
        alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        return round(alloc_mb, 2), round(res_mb, 2)
    return 0.0, 0.0


@torch.no_grad()
def standard_greedy_decode(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    amp_dtype: torch.dtype | None = None,
) -> Dict[str, Any]:
    """Matched standard autoregressive greedy baseline on ``BaseNTPModel`` with ``DynamicCache``.

    Uses the exact same model forward path, ``DynamicCache``, and precision as
    ``PromptLookupDecoder`` so benchmark comparisons isolate the decoding algorithm alone.
    """
    if prompt_ids.ndim != 2 or prompt_ids.size(0) != 1:
        raise ValueError(f"Expected prompt_ids of shape [1, P], got {tuple(prompt_ids.shape)}")
    if max_new_tokens <= 0:
        return {
            "generated_ids": [],
            "tokens_generated": 0,
            "target_forward_passes": 0,
            "total_latency_sec": 0.0,
            "ttft_ms": 0.0,
            "ms_per_token": 0.0,
            "tokens_per_sec": 0.0,
            "peak_vram_allocated_mb": 0.0,
            "peak_vram_reserved_mb": 0.0,
            "final_cache_seq_len": int(prompt_ids.size(1)),
        }

    was_training = model.training
    model.eval()
    device = prompt_ids.device
    use_amp = device.type == "cuda" and amp_dtype is not None

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    cache = DynamicCache()
    generated: List[int] = []
    t0 = time.perf_counter()

    # Prefill prompt -> first token (TTFT).
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = model.model.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
        last_h = out.last_hidden_state[:, -1:, :]
        next_tok = model.model.lm_head(last_h).argmax(dim=-1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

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
    total_sec = time.perf_counter() - t0
    peak_alloc, peak_res = _reset_and_read_vram(device)

    if was_training:
        model.train()

    n_gen = len(generated)
    return {
        "generated_ids": generated,
        "tokens_generated": n_gen,
        "target_forward_passes": passes,
        "total_latency_sec": round(total_sec, 6),
        "ttft_ms": round(ttft_ms, 3),
        "ms_per_token": round((total_sec * 1000.0) / max(1, n_gen), 3),
        "tokens_per_sec": round(n_gen / max(1e-9, total_sec), 2),
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_res,
        "final_cache_seq_len": int(cache.get_seq_length()),
    }


class PromptLookupDecoder:
    """Pure-PyTorch Prompt Lookup / N-Gram Speculative Decoder for ``BaseNTPModel``.

    Accelerates greedy decoding with zero auxiliary heads and zero extra model VRAM by
    drafting token continuations directly from matching trailing n-grams in the prompt
    and previously generated prefix, verifying them in one parallel target forward pass,
    and rolling back rejected KV-cache entries via ``DynamicCache.crop()``.
    """

    def __init__(
        self,
        model: nn.Module,
        max_ngram_size: int = 4,
        min_ngram_size: int = 2,
        gamma: int = 5,
    ) -> None:
        if min_ngram_size < 1 or max_ngram_size < min_ngram_size:
            raise ValueError(
                f"Require 1 <= min_ngram_size <= max_ngram_size, got min={min_ngram_size}, max={max_ngram_size}"
            )
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")

        self.model = model
        self.max_ngram_size = int(max_ngram_size)
        self.min_ngram_size = int(min_ngram_size)
        self.gamma = int(gamma)

    @torch.no_grad()
    def decode(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        amp_dtype: torch.dtype | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        record_trace: bool = False,
    ) -> Dict[str, Any]:
        """Run lossless greedy Prompt Lookup Speculative Decoding with KV-cache rollback.

        Args:
            prompt_ids: Prompt token IDs of shape ``[1, P]``.
            max_new_tokens: Number of new tokens to generate.
            amp_dtype: Optional autocast dtype (``None`` / fp32 recommended for bit-exact parity).
            tokenizer: Optional tokenizer used only when ``record_trace=True`` to decode pills.
            record_trace: If True, returns step-by-step draft/accept trace for live demo UI.

        Returns:
            Dictionary of generated token IDs, latency, TTFT, throughput, VRAM, n-gram hit rate,
            mean accepted tokens per verification step (``tau_pld``), and optional trace.
        """
        if prompt_ids.ndim != 2 or prompt_ids.size(0) != 1:
            raise ValueError(f"Expected prompt_ids of shape [1, P], got {tuple(prompt_ids.shape)}")
        if max_new_tokens <= 0:
            return {
                "generated_ids": [],
                "tokens_generated": 0,
                "target_forward_passes": 0,
                "decode_steps": 0,
                "ngram_match_steps": 0,
                "ngram_match_rate": 0.0,
                "total_drafted_tokens": 0,
                "total_accepted_draft_tokens": 0,
                "draft_acceptance_rate": 0.0,
                "tau_pld": 1.0,
                "total_latency_sec": 0.0,
                "ttft_ms": 0.0,
                "ms_per_token": 0.0,
                "tokens_per_sec": 0.0,
                "peak_vram_allocated_mb": 0.0,
                "peak_vram_reserved_mb": 0.0,
                "final_cache_seq_len": int(prompt_ids.size(1)),
                "steps_trace": [],
            }

        was_training = self.model.training
        self.model.eval()
        device = prompt_ids.device
        use_amp = device.type == "cuda" and amp_dtype is not None

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        cache = DynamicCache()
        full_seq: List[int] = prompt_ids[0].tolist()
        committed_in_cache = len(full_seq)

        t0 = time.perf_counter()

        # 1. Prefill prompt once -> yields first verified greedy token + exact TTFT.
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = self.model.model.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
            last_h = out.last_hidden_state[:, -1:, :]
            first_tok = int(self.model.model.lm_head(last_h).argmax(dim=-1).item())

        if device.type == "cuda":
            torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        generated: List[int] = [first_tok]
        full_seq.append(first_tok)
        pending_tok = first_tok
        target_passes = 1

        decode_steps = 0
        ngram_match_steps = 0
        total_drafted_tokens = 0
        total_accepted_draft_tokens = 0
        total_emitted_in_decode = 0
        steps_trace: List[Dict[str, Any]] = []

        if record_trace:
            tok_txt = tokenizer.decode([first_tok]) if tokenizer is not None else str(first_tok)
            steps_trace.append(
                {
                    "step": 0,
                    "is_prefill": True,
                    "matched_ngram": 0,
                    "emitted": 1,
                    "tokens": [{"id": first_tok, "text": tok_txt, "kind": "prefill"}],
                }
            )

        # 2. Iterative Prompt Lookup Draft + Parallel Verification + DynamicCache.crop() Rollback.
        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            max_draft_now = min(self.gamma, remaining - 1) if remaining > 1 else 0

            draft_toks, matched_n, match_idx = find_ngram_draft(
                full_seq,
                max_ngram_size=self.max_ngram_size,
                min_ngram_size=self.min_ngram_size,
                gamma=max_draft_now,
            )
            k_draft = len(draft_toks)
            decode_steps += 1
            if k_draft > 0:
                ngram_match_steps += 1
                total_drafted_tokens += k_draft

            # Parallel verification input: [pending_tok] + draft_toks (length 1 + k_draft).
            verify_ids = torch.tensor([[pending_tok] + draft_toks], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                ver_out = self.model.model.model(
                    input_ids=verify_ids, past_key_values=cache, use_cache=True
                )
                ver_preds = self.model.model.lm_head(ver_out.last_hidden_state).argmax(dim=-1)[0].tolist()
            target_passes += 1

            # Verify drafted tokens d_0 .. d_{k_draft-1} against ver_preds[0 .. k_draft-1].
            n_accepted = 0
            for j in range(k_draft):
                if draft_toks[j] == ver_preds[j]:
                    n_accepted += 1
                else:
                    break

            bonus_tok = int(ver_preds[n_accepted])
            emitted_tokens = draft_toks[:n_accepted] + [bonus_tok]
            emitted_count = len(emitted_tokens)  # == n_accepted + 1 in [1, gamma + 1]

            total_accepted_draft_tokens += n_accepted
            total_emitted_in_decode += emitted_count
            generated.extend(emitted_tokens)
            full_seq.extend(emitted_tokens)

            # KV cache holds 0..committed_in_cache-1 plus [pending_tok, d_0..d_{k_draft-1}].
            # Valid committed prefix in KV cache is now committed_in_cache + 1 (pending_tok) + n_accepted (d_0..d_{n_accepted-1}).
            committed_in_cache += 1 + n_accepted
            if n_accepted < k_draft:
                cache.crop(committed_in_cache)

            # Next iteration's pending_tok is bonus_tok (verified, not yet in KV cache).
            pending_tok = bonus_tok

            if record_trace:
                pill_items = []
                for idx_d, tid in enumerate(draft_toks):
                    txt = tokenizer.decode([tid]) if tokenizer is not None else str(tid)
                    if idx_d < n_accepted:
                        pill_items.append({"id": tid, "text": txt, "kind": "draft_accepted"})
                    else:
                        pill_items.append({"id": tid, "text": txt, "kind": "draft_rejected"})
                b_txt = tokenizer.decode([bonus_tok]) if tokenizer is not None else str(bonus_tok)
                pill_items.append(
                    {
                        "id": bonus_tok,
                        "text": b_txt,
                        "kind": "bonus" if k_draft > 0 else "fallback",
                    }
                )
                steps_trace.append(
                    {
                        "step": decode_steps,
                        "is_prefill": False,
                        "matched_ngram": matched_n,
                        "match_pos": match_idx,
                        "k_draft": k_draft,
                        "n_accepted": n_accepted,
                        "emitted": emitted_count,
                        "tokens": pill_items,
                    }
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_sec = time.perf_counter() - t0
        peak_alloc, peak_res = _reset_and_read_vram(device)

        if was_training:
            self.model.train()

        n_gen = len(generated)
        tau_pld = (total_emitted_in_decode / decode_steps) if decode_steps > 0 else 1.0
        ngram_match_rate = (ngram_match_steps / decode_steps) if decode_steps > 0 else 0.0
        draft_accept_rate = (
            total_accepted_draft_tokens / total_drafted_tokens if total_drafted_tokens > 0 else 0.0
        )

        return {
            "generated_ids": generated,
            "tokens_generated": n_gen,
            "target_forward_passes": target_passes,
            "decode_steps": decode_steps,
            "ngram_match_steps": ngram_match_steps,
            "ngram_match_rate": round(ngram_match_rate, 6),
            "total_drafted_tokens": total_drafted_tokens,
            "total_accepted_draft_tokens": total_accepted_draft_tokens,
            "draft_acceptance_rate": round(draft_accept_rate, 6),
            "tau_pld": round(tau_pld, 6),
            "total_latency_sec": round(total_sec, 6),
            "ttft_ms": round(ttft_ms, 3),
            "ms_per_token": round((total_sec * 1000.0) / max(1, n_gen), 3),
            "tokens_per_sec": round(n_gen / max(1e-9, total_sec), 2),
            "peak_vram_allocated_mb": peak_alloc,
            "peak_vram_reserved_mb": peak_res,
            "final_cache_seq_len": int(cache.get_seq_length()),
            "steps_trace": steps_trace if record_trace else [],
        }
