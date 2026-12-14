"""Live Streamlit Bonus Tab (Tab 4 of demo/app.py): From-Scratch Prompt Lookup Decoding.

Operates strictly on ``BaseNTPModel`` (``checkpoints/phase1/base_ntp_seed42/best.pt``)
with zero MTP heads and zero Hugging Face ``prompt_lookup_num_tokens`` usage, reusing
``SingleActiveGPULoader`` to stay safely below 3.5 GB VRAM.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from src.bonus.prompt_lookup import PromptLookupDecoder, standard_greedy_decode
from src.bonus.prompts import build_dual_suite_prompts

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _render_pld_trace_html(steps_trace: list) -> str:
    """Render color-coded step-by-step Prompt Lookup Decoding draft/accept/rollback trace."""
    blocks = []
    for step in steps_trace:
        if step.get("is_prefill"):
            t = step["tokens"][0]
            txt = html.escape(t["text"]).replace(" ", "&nbsp;").replace("\n", "↵")
            blocks.append(
                f"<div style='margin-bottom:4px;padding:4px 6px;border-left:3px solid #1f5a99;'>"
                f"<span style='font-size:11px;color:#555;margin-right:6px;'>Prefill (+1 tok):</span>"
                f"<span style='display:inline-block;padding:2px 6px;border-radius:4px;"
                f"background:#cfe2ff;border:1px solid #1f5a99;font-family:monospace;font-size:12px;color:#111;'>"
                f"<b>Prefill</b> {txt}</span></div>"
            )
            continue

        pills = []
        for t in step["tokens"]:
            txt = html.escape(t["text"]).replace(" ", "&nbsp;").replace("\n", "↵") or "&lt;empty&gt;"
            kind = t["kind"]
            if kind == "draft_accepted":
                pills.append(
                    f"<span style='display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;"
                    f"background:#d4f5e4;border:1px solid #1b9e77;font-family:monospace;font-size:12px;color:#111;'>"
                    f"<b>✓ Draft</b> {txt}</span>"
                )
            elif kind == "draft_rejected":
                pills.append(
                    f"<span style='display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;"
                    f"background:#fde8e8;border:1px solid #d9534f;font-family:monospace;font-size:12px;"
                    f"color:#9b1c1c;text-decoration:line-through;'>✗ {txt}</span>"
                )
            elif kind == "bonus":
                pills.append(
                    f"<span style='display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;"
                    f"background:#cfe2ff;border:1px solid #1f5a99;font-family:monospace;font-size:12px;color:#111;'>"
                    f"<b>+Bonus</b> {txt}</span>"
                )
            else:
                pills.append(
                    f"<span style='display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;"
                    f"background:#f1f3f5;border:1px solid #868e96;font-family:monospace;font-size:12px;color:#333;'>"
                    f"1-tok {txt}</span>"
                )

        n_tag = f"{step['matched_ngram']}-gram hit" if step["matched_ngram"] > 0 else "no match (fallback)"
        blocks.append(
            f"<div style='margin-bottom:4px;padding:4px 6px;border-left:3px solid #ddd;'>"
            f"<span style='font-size:11px;color:#666;margin-right:6px;'>"
            f"Step {step['step']} (+{step['emitted']} tok, {n_tag}):</span>{''.join(pills)}</div>"
        )
    return "<div style='max-height:360px;overflow-y:auto;'>" + "".join(blocks) + "</div>"


def render_bonus_tab(tokenizer, loader) -> None:
    """Render Tab 4: Bonus Non-MTP Prompt Lookup Decoding Benchmark & Live Race."""
    st.subheader("Phase 3 Bonus (+5 Marks): From-Scratch Prompt Lookup / N-Gram Speculative Decoding")
    st.caption(
        "Pure-PyTorch implementation strictly on Base NTP (checkpoints/phase1/base_ntp_seed42/best.pt) — "
        "ZERO MTP heads, ZERO auxiliary draft model VRAM, ZERO Hugging Face prompt_lookup_num_tokens flag."
    )

    bench_path = PROJECT_ROOT / "results/bonus/bonus_benchmark.json"
    fig_path = PROJECT_ROOT / "results/bonus/figures/fig_bonus_pld_benchmark.png"

    if bench_path.exists():
        with open(bench_path, "r", encoding="utf-8") as f:
            report: Dict[str, Any] = json.load(f)

        sa = report["suites"]["A_extractive"]
        sb = report["suites"]["B_open_ended"]
        ov = report["overall"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Suite A Speedup (Extractive)",
            f"{sa['comparison']['measured_speedup']:.2f}×",
            f"τ_PLD = {sa['prompt_lookup']['mean_tau_pld']:.2f} (hit {sa['prompt_lookup']['ngram_match_rate_pct']:.1f}%)",
        )
        c2.metric(
            "Suite B Speedup (Open-Ended)",
            f"{sb['comparison']['measured_speedup']:.2f}×",
            f"τ_PLD = {sb['prompt_lookup']['mean_tau_pld']:.2f} (hit {sb['prompt_lookup']['ngram_match_rate_pct']:.1f}%)",
        )
        c3.metric(
            "Overall Speedup (16 Prompts)",
            f"{ov['comparison']['measured_speedup']:.2f}×",
            f"{ov['prompt_lookup']['tokens_per_sec']:.1f} vs {ov['standard']['tokens_per_sec']:.1f} tok/s",
        )
        c4.metric(
            "Extra Model VRAM",
            f"{ov['comparison']['vram_alloc_delta_mb']:+.1f} MB",
            f"Peak: {ov['prompt_lookup']['peak_vram_allocated_mb']:.0f} MB alloc",
        )
        c5.metric(
            "Greedy Parity",
            f"{ov['comparison']['exact_parity_prompt_rate']*100:.0f}%",
            f"{ov['comparison']['exact_parity_prompts']}/{ov['num_prompts']} prompts exact",
        )

        st.markdown("#### 1. Fair Dual-Suite Benchmark Results (`BaseNTPModel`, fp32 Greedy, 64 New Tokens/Prompt)")
        rows = []
        for label, s in [
            ("Suite A — Context-Grounded / Extractive (8 prompts)", sa),
            ("Suite B — Open-Ended Continuation (8 prompts)", sb),
            ("Overall (16 prompts, 1,024 tokens)", ov),
        ]:
            rows.append(
                {
                    "Workload Suite": label,
                    "Std Latency (s)": f"{s['standard']['total_latency_sec']:.2f}",
                    "PLD Latency (s)": f"{s['prompt_lookup']['total_latency_sec']:.2f}",
                    "Std (tok/s)": f"{s['standard']['tokens_per_sec']:.1f}",
                    "PLD (tok/s)": f"{s['prompt_lookup']['tokens_per_sec']:.1f}",
                    "Speedup": f"{s['comparison']['measured_speedup']:.2f}×",
                    "N-Gram Hit (%)": f"{s['prompt_lookup']['ngram_match_rate_pct']:.1f}%",
                    "Mean τ_PLD": f"{s['prompt_lookup']['mean_tau_pld']:.2f}",
                    "Peak Alloc VRAM (MB)": f"{s['prompt_lookup']['peak_vram_allocated_mb']:.0f}",
                    "Greedy Parity": f"{s['comparison']['exact_parity_prompt_rate']*100:.0f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if fig_path.exists():
            st.image(str(fig_path), caption="Bonus Benchmark: Standard Base NTP vs. From-Scratch Prompt Lookup Decoding", use_container_width=True)
    else:
        st.warning("Saved benchmark `results/bonus/bonus_benchmark.json` not found yet. Run `python -u scripts/benchmark_bonus_pld.py`.")

    st.divider()
    st.markdown("#### 2. Live Side-by-Side Race: Standard Base NTP vs. Prompt Lookup Base NTP")

    dual = build_dual_suite_prompts(
        tokenizer=tokenizer,
        test_blocks_path=PROJECT_ROOT / "data/wikitext103_smollm2/test_blocks.npy",
        num_prompts_per_suite=4,
    )
    preset_map: Dict[str, str] = {}
    for p in dual["A_extractive"][:3]:
        preset_map[f"[Suite A — Extractive] {p['label']}"] = p["prompt_text"]
    for p in dual["B_open_ended"][:3]:
        preset_map[f"[Suite B — Open-Ended] {p['label']}"] = p["prompt_text"]
    preset_map["Custom Prompt (Type Below)"] = (
        "Alamein International University offers Selected Topics in AI covering Multi-Token Prediction, "
        "causal sequential heads, and speculative decoding with KV-cache rollback.\n\n"
        "Alamein International University offers Selected Topics in AI"
    )

    choice = st.selectbox("Select Benchmark Prompt or Custom Input:", list(preset_map.keys()), key="bonus_preset")
    prompt_text = st.text_area("Input Prompt:", value=preset_map[choice], height=120, key="bonus_prompt")

    c_len, c_ng, c_gam = st.columns(3)
    with c_len:
        max_new = st.slider("Tokens to Generate:", 16, 64, 40, step=8, key="bonus_max_new")
    with c_ng:
        max_ngram = st.slider("Max N-Gram Size:", 2, 6, 4, step=1, key="bonus_max_ng")
    with c_gam:
        gamma = st.slider("Draft Window (γ):", 2, 8, 5, step=1, key="bonus_gamma")

    if st.button("Run Live Prompt Lookup Race on Base NTP", type="primary"):
        with st.spinner("Loading Base NTP (zero MTP heads) and running Standard vs. Prompt Lookup..."):
            model = loader.load("base_ntp")
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if enc.size(1) > 400:
                enc = enc[:, -400:]
            prompt_ids = enc.to(loader.device)

            # Warmup 2 tokens
            standard_greedy_decode(model, prompt_ids, max_new_tokens=2, amp_dtype=None)

            std_res = standard_greedy_decode(model, prompt_ids, max_new_tokens=max_new, amp_dtype=None)
            pld = PromptLookupDecoder(model, max_ngram_size=max_ngram, min_ngram_size=2, gamma=gamma)
            pld_res = pld.decode(
                prompt_ids, max_new_tokens=max_new, amp_dtype=None, tokenizer=tokenizer, record_trace=True
            )
            loader.release()

        exact = std_res["generated_ids"] == pld_res["generated_ids"]
        speedup = pld_res["tokens_per_sec"] / max(1e-9, std_res["tokens_per_sec"])

        if exact:
            st.success(
                f"100% EXACT GREEDY PARITY ({max_new}/{max_new} tokens bit-identical) | "
                f"Measured Speedup: **{speedup:.2f}×** | Peak VRAM: **{pld_res['peak_vram_allocated_mb']:.0f} MB**"
            )
        else:
            st.error("Parity mismatch detected!")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Standard Base NTP", f"{std_res['tokens_per_sec']:.1f} tok/s", f"{std_res['total_latency_sec']:.2f} s ({std_res['target_forward_passes']} passes)")
        k2.metric("Prompt Lookup (Base NTP)", f"{pld_res['tokens_per_sec']:.1f} tok/s", f"{pld_res['total_latency_sec']:.2f} s ({pld_res['target_forward_passes']} passes)")
        k3.metric("Speedup & τ_PLD", f"{speedup:.2f}×", f"τ_PLD = {pld_res['tau_pld']:.2f} (hit {pld_res['ngram_match_rate']*100:.1f}%)")
        k4.metric("VRAM Delta", f"{pld_res['peak_vram_allocated_mb'] - std_res['peak_vram_allocated_mb']:+.1f} MB", f"TTFT: {pld_res['ttft_ms']:.1f} ms")

        with st.expander("Generated Continuation (Identical Output)", expanded=True):
            st.write(tokenizer.decode(pld_res["generated_ids"], skip_special_tokens=False))
        with st.expander("Step-by-Step N-Gram Draft & DynamicCache Rollback Trace", expanded=True):
            st.markdown(_render_pld_trace_html(pld_res["steps_trace"]), unsafe_allow_html=True)
