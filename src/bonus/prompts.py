"""Deterministic Dual-Suite WikiText-103 prompts for the Phase 3 Bonus PLD benchmark & demo.

Shared verbatim between ``scripts/benchmark_bonus_pld.py`` and ``src/bonus/demo_tab.py``:
  - **Suite A (Context-Grounded / Extractive):** 8 deterministic WikiText-103 test passages
    paired with extractive quote / span-continuation cues from the passage, representing
    RAG grounding, quoting, and local editing where context n-grams recur naturally.
  - **Suite B (Open-Ended Continuation):** 8 deterministic raw 128-token WikiText-103 test
    prefixes with no repeated cues, honestly measuring PLD behavior when n-gram hits are rare.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from transformers import PreTrainedTokenizerBase


def build_dual_suite_prompts(
    tokenizer: PreTrainedTokenizerBase,
    test_blocks_path: str | Path = "data/wikitext103_smollm2/test_blocks.npy",
    num_prompts_per_suite: int = 8,
    suite_a_context_len: int = 140,
    suite_a_cue_len: int = 16,
    suite_b_prompt_len: int = 128,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build deterministic Suite A (Extractive) and Suite B (Open-Ended) prompt lists."""
    blocks = np.load(test_blocks_path, mmap_mode="r")
    total_blocks = int(blocks.shape[0])

    # Suite A: 8 evenly spaced passages across the official test split
    idx_a = np.linspace(15, total_blocks - 25, num=num_prompts_per_suite, dtype=int)
    suite_a: List[Dict[str, Any]] = []
    # Alternate extractive anchor offsets (start-of-passage quoting vs. mid-passage span copy)
    cue_offsets = [0, 32, 0, 48, 0, 24, 0, 40]
    for i, blk_idx in enumerate(idx_a):
        ctx_ids = blocks[int(blk_idx), :suite_a_context_len].tolist()
        off = cue_offsets[i % len(cue_offsets)]
        cue_ids = ctx_ids[off : off + suite_a_cue_len]

        ctx_text = tokenizer.decode(ctx_ids, skip_special_tokens=True).strip()
        cue_text = tokenizer.decode(cue_ids, skip_special_tokens=True).strip()
        prompt_text = f"{ctx_text}\n\n{cue_text}"
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"]

        suite_a.append(
            {
                "id": f"suite_a_{i+1}",
                "suite": "A_extractive",
                "block_index": int(blk_idx),
                "label": f"Suite A #{i+1} (WikiText Test Block {int(blk_idx)}, offset={off})",
                "prompt_text": prompt_text,
                "prompt_ids": encoded,
                "prompt_len": int(encoded.size(1)),
            }
        )

    # Suite B: 8 evenly spaced raw open-ended WikiText-103 prefixes (no repeated cues)
    idx_b = np.linspace(5, total_blocks - 10, num=num_prompts_per_suite, dtype=int)
    suite_b: List[Dict[str, Any]] = []
    for i, blk_idx in enumerate(idx_b):
        raw_ids = blocks[int(blk_idx), :suite_b_prompt_len].tolist()
        prompt_text = tokenizer.decode(raw_ids, skip_special_tokens=True).strip()
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        suite_b.append(
            {
                "id": f"suite_b_{i+1}",
                "suite": "B_open_ended",
                "block_index": int(blk_idx),
                "label": f"Suite B #{i+1} (WikiText Test Block {int(blk_idx)}, open-ended)",
                "prompt_text": prompt_text,
                "prompt_ids": encoded,
                "prompt_len": int(encoded.size(1)),
            }
        )

    return {"A_extractive": suite_a, "B_open_ended": suite_b}
