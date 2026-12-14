"""Lightweight (<45 s) GPU smoke test for demo/app.py and demo/engine.py.

Verifies:
  1. ``demo/app.py`` compiles cleanly with zero syntax/import errors.
  2. ``inspect_next_and_future_tokens`` runs across all 4 Seed-42 checkpoints
     (Base NTP, Std MTP, Seq-MTP Full, Seq-MTP Tied) with strict single-model offloading.
  3. ``run_live_speculative_race`` generates 8 tokens per MTP model with 100% exact
     greedy parity and peak demo VRAM strictly under 3,500 MB.
"""

from __future__ import annotations

import json
import py_compile
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.engine import (
    SingleActiveGPULoader,
    get_preset_wikitext_prompts,
    inspect_next_and_future_tokens,
    load_local_tokenizer,
    run_live_speculative_race,
)
from src.bonus.prompt_lookup import PromptLookupDecoder, standard_greedy_decode


def main() -> None:
    t0 = time.perf_counter()

    # 1. Syntax-compile demo/app.py and src/bonus/demo_tab.py cleanly without starting Streamlit.
    py_compile.compile(str(PROJECT_ROOT / "demo/app.py"), doraise=True)
    py_compile.compile(str(PROJECT_ROOT / "src/bonus/demo_tab.py"), doraise=True)
    import src.bonus.demo_tab  # noqa: F401
    print("[Smoke] demo/app.py & src/bonus/demo_tab.py syntax/import check PASSED.", flush=True)

    tokenizer = load_local_tokenizer()
    presets = get_preset_wikitext_prompts(tokenizer)
    prompt = next(iter(presets.values()))
    loader = SingleActiveGPULoader()

    # 2. Live next-token & multi-horizon inspection across all 4 Seed-42 checkpoints.
    insp = inspect_next_and_future_tokens(
        loader,
        tokenizer,
        prompt,
        model_keys=["base_ntp", "std_mtp", "seq_mtp", "seq_mtp_tied"],
        top_k=5,
    )
    assert len(insp["models"]) == 4
    assert insp["peak_vram_mb"] < 3500.0, f"Demo inspector VRAM exceeded 3500 MB: {insp['peak_vram_mb']}"
    print(f"[Smoke] Multi-horizon inspector PASSED (peak VRAM: {insp['peak_vram_mb']} MB).", flush=True)

    # 3. Live 8-token self-speculative decoding race with 100% exact parity check.
    race = run_live_speculative_race(
        loader,
        tokenizer,
        prompt,
        model_keys=["std_mtp", "seq_mtp", "seq_mtp_tied"],
        max_new_tokens=8,
    )
    for k, m in race["models"].items():
        assert m["exact_parity"], f"Greedy parity failed in demo race for {k}!"
        assert 1.0 <= m["mean_tau"] <= 4.0
    assert race["peak_vram_mb"] < 3500.0, f"Demo race VRAM exceeded 3500 MB: {race['peak_vram_mb']}"

    # 4. Live 8-token Bonus Prompt Lookup Decoding verification on Base NTP (zero MTP heads).
    base_model = loader.load("base_ntp")
    assert base_model.num_heads == 1
    p_ids = tokenizer(prompt + "\n\n" + prompt[:60], return_tensors="pt", add_special_tokens=False)["input_ids"].to(
        loader.device
    )
    std_b = standard_greedy_decode(base_model, p_ids, max_new_tokens=8, amp_dtype=None)
    pld_b = PromptLookupDecoder(base_model, max_ngram_size=4, min_ngram_size=2, gamma=5).decode(
        p_ids, max_new_tokens=8, amp_dtype=None, tokenizer=tokenizer, record_trace=True
    )
    assert pld_b["generated_ids"] == std_b["generated_ids"], "Bonus PLD greedy parity failed in demo smoke test!"
    assert pld_b["peak_vram_allocated_mb"] < 3500.0
    loader.release()

    dt = time.perf_counter() - t0
    summary = {
        "elapsed_sec": round(dt, 2),
        "inspector_peak_vram_mb": insp["peak_vram_mb"],
        "race_peak_vram_mb": race["peak_vram_mb"],
        "race_results": {
            k: {
                "mean_tau": v["mean_tau"],
                "speedup": v["speedup"],
                "exact_parity": v["exact_parity"],
            }
            for k, v in race["models"].items()
        },
        "bonus_pld_smoke": {
            "tau_pld": pld_b["tau_pld"],
            "peak_vram_allocated_mb": pld_b["peak_vram_allocated_mb"],
            "exact_parity": pld_b["generated_ids"] == std_b["generated_ids"],
        },
    }
    print("[Smoke] Live 8-token speculative race PASSED:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
