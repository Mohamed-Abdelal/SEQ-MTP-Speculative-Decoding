"""VRAM-safe live inference & self-speculative racing engine for the Streamlit demo.

Strict 8 GB VRAM Safeguard:
  Never holds more than ONE 135M checkpoint on CUDA at any time. Switching the
  active model offloads the previous model to CPU and calls ``gc.collect()`` +
  ``torch.cuda.empty_cache()``, keeping peak demo VRAM well below 3,500 MB.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache

from scripts.train import build_model_from_config
from src.evaluation.mtp_eval import _draft_k_tokens_from_hidden, greedy_decode_head1
from src.utils.reproducibility import get_device, load_yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DemoModelSpec:
    key: str
    display_name: str
    short_name: str
    config_path: str
    checkpoint_path: str
    is_mtp: bool
    accent_color: str


MODEL_SPECS: Dict[str, DemoModelSpec] = {
    "base_ntp": DemoModelSpec(
        key="base_ntp",
        display_name="Base NTP (k=1, Seed 42)",
        short_name="Base NTP",
        config_path="configs/base_ntp.yaml",
        checkpoint_path="checkpoints/phase1/base_ntp_seed42/best.pt",
        is_mtp=False,
        accent_color="#1f5a99",
    ),
    "std_mtp": DemoModelSpec(
        key="std_mtp",
        display_name="Standard Parallel MTP (k=4, Seed 42)",
        short_name="Standard MTP",
        config_path="configs/std_mtp.yaml",
        checkpoint_path="checkpoints/phase1/std_mtp_seed42/best.pt",
        is_mtp=True,
        accent_color="#d95f02",
    ),
    "seq_mtp": DemoModelSpec(
        key="seq_mtp",
        display_name="Seq-MTP Full (k=4, Seed 42)",
        short_name="Seq-MTP (Full)",
        config_path="configs/improved_mtp.yaml",
        checkpoint_path="checkpoints/phase2/seq_mtp_seed42/best.pt",
        is_mtp=True,
        accent_color="#1b9e77",
    ),
    "seq_mtp_tied": DemoModelSpec(
        key="seq_mtp_tied",
        display_name="Seq-MTP Weight-Tied (Ablation 2, Seed 42)",
        short_name="Seq-MTP (Tied)",
        config_path="configs/ablations/seq_mtp_tied.yaml",
        checkpoint_path="checkpoints/phase2/seq_mtp_tied_seed42/best.pt",
        is_mtp=True,
        accent_color="#e7298a",
    ),
}


def load_local_tokenizer() -> PreTrainedTokenizerBase:
    """Load SmolLM2 tokenizer from local pretrained mirror (or HF hub fallback)."""
    local_dir = PROJECT_ROOT / "data/pretrained/SmolLM2-135M"
    src = str(local_dir) if local_dir.exists() else "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(src, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def get_preset_wikitext_prompts(tokenizer: PreTrainedTokenizerBase) -> Dict[str, str]:
    """Build deterministic WikiText-103 test excerpts for instant presentation demos."""
    presets: Dict[str, str] = {}
    test_npy = PROJECT_ROOT / "data/wikitext103_smollm2/test_blocks.npy"
    if test_npy.exists():
        blocks = np.load(test_npy, mmap_mode="r")
        pick_indices = [0, 120, 290, 480]
        labels = [
            "WikiText-103 Test Excerpt #1 (Opening Block)",
            "WikiText-103 Test Excerpt #2 (History / Biography)",
            "WikiText-103 Test Excerpt #3 (Arts / Culture)",
            "WikiText-103 Test Excerpt #4 (Science / Geography)",
        ]
        for lbl, idx in zip(labels, pick_indices):
            if idx < len(blocks):
                ids = blocks[idx, :96].tolist()
                text = tokenizer.decode(ids, skip_special_tokens=True).strip()
                presets[lbl] = text
    presets["Custom Prompt (Type Below)"] = (
        "The Transformer architecture revolutionized natural language processing because self-attention allows the model to"
    )
    return presets


class SingleActiveGPULoader:
    """Strict single-model GPU manager keeping peak VRAM safely under 3.5 GB."""

    def __init__(self) -> None:
        self.device = get_device()
        self._active_key: str | None = None
        self._active_model: torch.nn.Module | None = None

    def release(self) -> None:
        """Unload active model from GPU and clear CUDA cache."""
        if self._active_model is not None:
            try:
                self._active_model.to("cpu")
            except Exception:
                pass
            self._active_model = None
            self._active_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, model_key: str) -> torch.nn.Module:
        """Load the requested Seed-42 checkpoint onto CUDA in fp32 (releasing any prior model)."""
        if self._active_key == model_key and self._active_model is not None:
            return self._active_model

        self.release()
        spec = MODEL_SPECS[model_key]
        cfg = load_yaml(PROJECT_ROOT / spec.config_path)
        ckpt_path = PROJECT_ROOT / spec.checkpoint_path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        model = build_model_from_config(cfg)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        # Cast to fp32 on device for bit-exact speculative parity and faster BS=1 decoding.
        model = model.float().to(self.device).eval()

        self._active_key = model_key
        self._active_model = model
        return model

    def peak_vram_mb(self) -> float:
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 1)
        return 0.0

    def current_vram_mb(self) -> float:
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated(self.device) / (1024 ** 2), 1)
        return 0.0


@torch.no_grad()
def inspect_next_and_future_tokens(
    loader: SingleActiveGPULoader,
    tokenizer: PreTrainedTokenizerBase,
    prompt_text: str,
    model_keys: Sequence[str],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compare Head-1 top-k probabilities and free-running Heads 1..4 drafts across models."""
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_ids_cpu = enc["input_ids"]
    if input_ids_cpu.size(1) == 0:
        raise ValueError("Prompt must contain at least 1 token.")
    if input_ids_cpu.size(1) > 480:
        input_ids_cpu = input_ids_cpu[:, -480:]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(loader.device)

    results: Dict[str, Any] = {}
    for key in model_keys:
        spec = MODEL_SPECS[key]
        model = loader.load(key)
        input_ids = input_ids_cpu.to(loader.device)

        t0 = time.perf_counter()
        hidden = model.get_backbone_hidden(input_ids=input_ids)
        last_h = hidden[:, -1:, :]  # [1, 1, d]
        logits_1 = model.model.lm_head(last_h)[0, 0]  # [V]
        probs_1 = F.softmax(logits_1.float(), dim=-1)
        top_probs, top_ids = torch.topk(probs_1, k=top_k)

        head1_top5 = [
            {
                "token_id": int(tid.item()),
                "token_str": tokenizer.decode([int(tid.item())]),
                "prob_pct": round(float(prob.item()) * 100.0, 2),
            }
            for tid, prob in zip(top_ids, top_probs)
        ]

        # Strictly free-running Heads 1..k drafting from last prompt position
        d1 = top_ids[0].view(1, 1)
        draft_ids_tensor = _draft_k_tokens_from_hidden(model, last_h, d1)
        draft_ids = draft_ids_tensor[0].tolist()
        draft_tokens = [
            {
                "head": idx + 1,
                "token_id": int(tid),
                "token_str": tokenizer.decode([int(tid)]),
            }
            for idx, tid in enumerate(draft_ids)
        ]

        if loader.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        results[key] = {
            "display_name": spec.display_name,
            "short_name": spec.short_name,
            "is_mtp": spec.is_mtp,
            "head1_top5": head1_top5,
            "free_running_drafts": draft_tokens,
            "latency_ms": latency_ms,
        }
        loader.release()

    return {
        "prompt_tokens": int(input_ids_cpu.size(1)),
        "peak_vram_mb": loader.peak_vram_mb(),
        "models": results,
    }


@torch.no_grad()
def _traced_self_speculative_decode(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
) -> Dict[str, Any]:
    """Run greedy self-speculative decoding with DynamicCache.crop() and return full step trace."""
    num_heads = int(getattr(model, "num_heads", 1))
    device = prompt_ids.device
    cache = DynamicCache()
    generated: List[int] = []
    committed_len = int(prompt_ids.size(1))

    steps_trace: List[Dict[str, Any]] = []
    depth_counts = {d: 0 for d in range(1, num_heads + 1)}
    total_accepted = 0
    verify_steps = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = model.model.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
    cur_h = out.last_hidden_state[:, -1:, :]
    d1 = model.model.lm_head(cur_h).argmax(dim=-1)
    target_passes = 1

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        if remaining == 1:
            tok_id = int(d1.item())
            generated.append(tok_id)
            steps_trace.append(
                {
                    "step": len(steps_trace) + 1,
                    "final_flush": True,
                    "accepted": 1,
                    "drafts": [{"id": tok_id, "text": tokenizer.decode([tok_id]), "accepted": True}],
                }
            )
            break

        draft_block = _draft_k_tokens_from_hidden(model, cur_h, d1)
        ver_out = model.model.model(input_ids=draft_block, past_key_values=cache, use_cache=True)
        ver_h = ver_out.last_hidden_state
        ver_preds = model.model.lm_head(ver_h).argmax(dim=-1)
        target_passes += 1
        verify_steps += 1

        draft_list = draft_block[0].tolist()
        ver_list = ver_preds[0].tolist()

        n_spec_accepted = 0
        for j in range(num_heads - 1):
            if draft_list[j + 1] == ver_list[j]:
                n_spec_accepted += 1
            else:
                break

        accepted = 1 + n_spec_accepted
        total_accepted += accepted
        for d in range(1, accepted + 1):
            depth_counts[d] += 1

        to_emit = min(accepted, remaining)
        generated.extend(draft_list[:to_emit])
        committed_len += accepted
        if accepted < num_heads:
            cache.crop(committed_len)

        steps_trace.append(
            {
                "step": len(steps_trace) + 1,
                "final_flush": False,
                "accepted": accepted,
                "emitted": to_emit,
                "drafts": [
                    {
                        "id": int(tid),
                        "text": tokenizer.decode([int(tid)]),
                        "accepted": idx < accepted,
                        "is_head1": idx == 0,
                    }
                    for idx, tid in enumerate(draft_list)
                ],
            }
        )

        cur_h = ver_h[:, accepted - 1 : accepted, :]
        d1 = ver_preds[:, accepted - 1 : accepted]

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    mean_tau = total_accepted / max(1, verify_steps)

    return {
        "generated_ids": generated,
        "generated_text": tokenizer.decode(generated, skip_special_tokens=False),
        "tokens_generated": len(generated),
        "verify_steps": verify_steps,
        "target_forward_passes": target_passes,
        "mean_tau": round(mean_tau, 4),
        "per_depth_acceptance_pct": {
            f"depth_{d}": round(100.0 * depth_counts[d] / max(1, verify_steps), 1)
            for d in range(1, num_heads + 1)
        },
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(len(generated) / max(1e-9, elapsed), 2),
        "steps_trace": steps_trace,
    }


@torch.no_grad()
def run_live_speculative_race(
    loader: SingleActiveGPULoader,
    tokenizer: PreTrainedTokenizerBase,
    prompt_text: str,
    model_keys: Sequence[str],
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Run greedy self-speculative decoding + greedy parity verification sequentially per model."""
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_ids_cpu = enc["input_ids"]
    if input_ids_cpu.size(1) == 0:
        raise ValueError("Prompt must contain at least 1 token.")
    if input_ids_cpu.size(1) > 400:
        input_ids_cpu = input_ids_cpu[:, -400:]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(loader.device)

    race: Dict[str, Any] = {}
    for key in model_keys:
        spec = MODEL_SPECS[key]
        if not spec.is_mtp:
            continue
        model = loader.load(key)
        prompt_ids = input_ids_cpu.to(loader.device)

        # Warmup 2 tokens so CUDA kernels are initialized fairly
        greedy_decode_head1(model, prompt_ids, max_new_tokens=2, amp_dtype=None)

        greedy_ids, greedy_stats = greedy_decode_head1(
            model, prompt_ids, max_new_tokens=max_new_tokens, amp_dtype=None
        )
        spec_res = _traced_self_speculative_decode(
            model, tokenizer, prompt_ids, max_new_tokens=max_new_tokens
        )
        exact_parity = spec_res["generated_ids"] == greedy_ids
        speedup = round(spec_res["tokens_per_sec"] / max(1e-9, greedy_stats["tokens_per_sec"]), 3)

        race[key] = {
            "display_name": spec.display_name,
            "short_name": spec.short_name,
            "accent_color": spec.accent_color,
            "greedy_tokens_per_sec": round(float(greedy_stats["tokens_per_sec"]), 2),
            "greedy_elapsed_sec": round(float(greedy_stats["elapsed_sec"]), 4),
            "spec_tokens_per_sec": spec_res["tokens_per_sec"],
            "spec_elapsed_sec": spec_res["elapsed_sec"],
            "speedup": speedup,
            "mean_tau": spec_res["mean_tau"],
            "verify_steps": spec_res["verify_steps"],
            "target_forward_passes": spec_res["target_forward_passes"],
            "greedy_forward_passes": int(greedy_stats["target_forward_passes"]),
            "per_depth_acceptance_pct": spec_res["per_depth_acceptance_pct"],
            "exact_parity": exact_parity,
            "generated_text": spec_res["generated_text"],
            "steps_trace": spec_res["steps_trace"],
        }
        loader.release()

    return {
        "prompt_tokens": int(input_ids_cpu.size(1)),
        "max_new_tokens": int(max_new_tokens),
        "peak_vram_mb": loader.peak_vram_mb(),
        "models": race,
    }
