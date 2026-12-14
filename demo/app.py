"""AIE417 Final Project — Interactive Live 3-Model Comparison Demo (Streamlit).

Launch from the repository root:
    streamlit run demo/app.py

Tabs:
  1. Final 3-Model & Ablation Dashboard (instant load from results/phase2/final_summary.json)
  2. Live Next-Token & Multi-Horizon Inspector (Base NTP vs. Std MTP vs. Seq-MTP Full & Tied)
  3. Live Self-Speculative Decoding Race (token-level accepted/rejected draft visualization + 100% parity)
  4. Bonus: Non-MTP Acceleration (modular hook for Phase 3 Prompt Lookup Decoding)
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.engine import (
    MODEL_SPECS,
    SingleActiveGPULoader,
    get_preset_wikitext_prompts,
    inspect_next_and_future_tokens,
    load_local_tokenizer,
    run_live_speculative_race,
)

st.set_page_config(
    page_title="AIE417 — Seq-MTP 3-Model Comparison Demo",
    page_icon="⚡",
    layout="wide",
)


@st.cache_data
def load_final_summary() -> Dict[str, Any]:
    path = PROJECT_ROOT / "results/phase2/final_summary.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def get_tokenizer():
    return load_local_tokenizer()


@st.cache_resource
def get_gpu_loader() -> SingleActiveGPULoader:
    return SingleActiveGPULoader()


def _render_trace_html(steps_trace: list) -> str:
    """Render color-coded step-by-step draft acceptance/rejection pills."""
    blocks = []
    for step in steps_trace:
        pills = []
        for d in step["drafts"]:
            txt = html.escape(d["text"]).replace(" ", "&nbsp;").replace("\n", "↵")
            if not txt:
                txt = "&lt;empty&gt;"
            if d["accepted"]:
                bg = "#d4f5e4" if not d.get("is_head1") else "#cfe2ff"
                border = "#1b9e77" if not d.get("is_head1") else "#1f5a99"
                tag = "H1" if d.get("is_head1") else "✓"
                pills.append(
                    f"<span style='display:inline-block;padding:2px 6px;margin:2px;"
                    f"border-radius:4px;background:{bg};border:1px solid {border};"
                    f"font-family:monospace;font-size:12px;color:#111;'>"
                    f"<b>{tag}</b> {txt}</span>"
                )
            else:
                pills.append(
                    f"<span style='display:inline-block;padding:2px 6px;margin:2px;"
                    f"border-radius:4px;background:#fde8e8;border:1px solid #d9534f;"
                    f"font-family:monospace;font-size:12px;color:#9b1c1c;"
                    f"text-decoration:line-through;'>✗ {txt}</span>"
                )
        acc_n = step["accepted"]
        blocks.append(
            f"<div style='margin-bottom:4px;padding:4px 6px;border-left:3px solid #ddd;'>"
            f"<span style='font-size:11px;color:#666;margin-right:6px;'>"
            f"Step {step['step']} (+{acc_n} tok):</span>{''.join(pills)}</div>"
        )
    return "<div style='max-height:360px;overflow-y:auto;'>" + "".join(blocks) + "</div>"


def render_tab1_dashboard(summary: Dict[str, Any]) -> None:
    st.subheader("Controlled Multi-Seed Benchmark & Parameter-Controlled Ablations")
    core = summary["multiseed_core"]
    deltas = summary["comparisons"]["multiseed_core_deltas"]
    abl = summary["seed42_ablations"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Head-1 Test PPL Recovery",
        f"{core['seq_mtp']['test_ppl']['mean']:.2f}",
        f"{deltas['seq_minus_std_test_ppl']:+.2f} vs Std MTP ({deltas['ppl_gap_recovered_pct']:.1f}% closed)",
        delta_color="inverse",
    )
    c2.metric(
        "Seq-MTP Acceptance τ (3-Seed)",
        f"{core['seq_mtp']['self_speculative_decoding']['mean_tau']['mean']:.3f}",
        f"+{deltas['seq_vs_std_extra_draft_tokens_rel_gain_pct']:.1f}% draft tokens",
    )
    c3.metric(
        "Weight-Tied Ablation τ",
        f"{abl['seq_mtp_tied']['self_speculative_decoding']['mean_tau']['mean']:.3f}",
        "-665K params vs Std MTP",
    )
    c4.metric(
        "Speculative Speedup (3-Seed)",
        f"{core['seq_mtp']['self_speculative_decoding']['wall_clock_speedup']['mean']:.2f}×",
        "100% Exact Greedy Parity",
    )
    c5.metric(
        "Peak Reserved VRAM",
        f"{core['seq_mtp']['peak_vram_reserved_mb']['mean']:.0f} MB",
        "Cap: 6,500 MB (8 GB GPU)",
    )

    st.markdown("#### 1. Three-Model Comparison (Mean ± Std across Seeds 42, 123, 456)")
    core_rows = []
    for label, key in [("Base NTP (k=1)", "base_ntp"), ("Standard MTP (k=4)", "std_mtp"), ("Seq-MTP Full (k=4)", "seq_mtp")]:
        m = core[key]
        has_mtp = "self_speculative_decoding" in m
        core_rows.append(
            {
                "Model": label,
                "Total Params": f"{m['parameters']['total']:,}",
                "Val PPL (H1)": f"{m['val_ppl']['mean']:.2f} ± {m['val_ppl']['std']:.3f}",
                "Test PPL (H1)": f"{m['test_ppl']['mean']:.2f} ± {m['test_ppl']['std']:.3f}",
                "Test Top-1 (%)": f"{m['test_top1_acc_pct']['mean']:.2f} ± {m['test_top1_acc_pct']['std']:.2f}",
                "Train Time (min)": f"{m['train_wall_time_min']['mean']:.2f} ± {m['train_wall_time_min']['std']:.2f}",
                "Peak VRAM Res. (MB)": f"{m['peak_vram_reserved_mb']['mean']:.0f}",
                "FR Future Top-1 (%)": (
                    f"{m['free_running_test']['mean_future_top1_acc_pct']['mean']:.2f} ± "
                    f"{m['free_running_test']['mean_future_top1_acc_pct']['std']:.2f}"
                    if has_mtp
                    else "—"
                ),
                "Self-Spec. τ": (
                    f"{m['self_speculative_decoding']['mean_tau']['mean']:.3f} ± "
                    f"{m['self_speculative_decoding']['mean_tau']['std']:.3f}"
                    if has_mtp
                    else "1.000"
                ),
                "Speedup (100% Parity)": (
                    f"{m['self_speculative_decoding']['wall_clock_speedup']['mean']:.2f}×" if has_mtp else "1.00×"
                ),
            }
        )
    st.dataframe(pd.DataFrame(core_rows), use_container_width=True, hide_index=True)

    st.markdown("#### 2. Seed-42 Parameter-Controlled Ablation Study")
    abl_rows = []
    for label, key in [
        ("Base NTP (k=1)", "base_ntp"),
        ("Standard MTP (Parallel)", "std_mtp"),
        ("Seq-MTP (Full)", "seq_mtp"),
        ("Ablation 1: No-Cond (Param-Matched)", "seq_mtp_no_cond"),
        ("Ablation 2: Weight-Tied (Recurrent)", "seq_mtp_tied"),
    ]:
        m = abl[key]
        has_mtp = "self_speculative_decoding" in m
        abl_rows.append(
            {
                "Variant (Seed 42)": label,
                "MTP Head Params": f"{m['parameters']['mtp_head_total']:,} (+{m['parameters']['overhead_pct_vs_base']:.2f}%)",
                "Test PPL (H1)": f"{m['test_ppl']['mean']:.2f}",
                "Test H1 Top-1 (%)": f"{m['test_top1_acc_pct']['mean']:.2f}%",
                "FR Future Top-1 (%)": f"{m['free_running_test']['mean_future_top1_acc_pct']['mean']:.2f}%" if has_mtp else "—",
                "TF Future Top-1* (Diag.)": (
                    f"{m['teacher_forced_diagnostic_ONLY']['test_mean_future_top1_acc_pct']['mean']:.2f}%"
                    if has_mtp
                    else "—"
                ),
                "Self-Spec. τ": f"{m['self_speculative_decoding']['mean_tau']['mean']:.4f}" if has_mtp else "1.0000",
                "Speedup": f"{m['self_speculative_decoding']['wall_clock_speedup']['mean']:.2f}×" if has_mtp else "1.00×",
            }
        )
    st.dataframe(pd.DataFrame(abl_rows), use_container_width=True, hide_index=True)
    st.caption(
        "*Teacher-Forced (TF) Future Top-1 feeds ground-truth x_{t+i-1} and is shown strictly as a training diagnostic "
        "to quantify exposure bias; all deployment comparisons use zero-leakage free-running & self-speculative τ."
    )

    st.markdown("#### 3. Publication-Grade Phase 2 Figures")
    fig_dir = PROJECT_ROOT / "results/phase2/figures"
    col_a, col_b = st.columns(2)
    with col_a:
        st.image(str(fig_dir / "fig1_multiseed_comparison.png"), caption="Fig. 1: 3-Seed Core Comparison (Head-1 PPL & Self-Speculative τ)", use_container_width=True)
        st.image(str(fig_dir / "fig3_horizon_and_acceptance.png"), caption="Fig. 3: Per-Depth Acceptance & Exposure-Bias Gap", use_container_width=True)
    with col_b:
        st.image(str(fig_dir / "fig2_ablation_isolation.png"), caption="Fig. 2: Seed-42 Parameter-Controlled Ablations", use_container_width=True)
        st.image(str(fig_dir / "fig4_val_curves_and_compute.png"), caption="Fig. 4: Validation PPL Learning Curves, Peak VRAM & Throughput", use_container_width=True)


def render_tab2_inspector(tokenizer, loader: SingleActiveGPULoader) -> None:
    st.subheader("Live Next-Token & Multi-Horizon Free-Running Inspector")
    st.caption(
        "Runs sequentially with strict 1-model-on-GPU offloading (peak VRAM < 3.5 GB). "
        "All MTP drafts (Heads 1–4) are 100% free-running with zero ground-truth peeking."
    )

    presets = get_preset_wikitext_prompts(tokenizer)
    preset_choice = st.selectbox("Select a WikiText-103 Test Excerpt or Custom Prompt:", list(presets.keys()), key="insp_preset")
    prompt_text = st.text_area("Input Prompt:", value=presets[preset_choice], height=110, key="insp_prompt")

    selected_keys = st.multiselect(
        "Models to Compare (Seed-42 best.pt):",
        options=list(MODEL_SPECS.keys()),
        default=["base_ntp", "std_mtp", "seq_mtp", "seq_mtp_tied"],
        format_func=lambda k: MODEL_SPECS[k].display_name,
    )

    if st.button("Run Live Multi-Horizon Inspection", type="primary", disabled=not selected_keys):
        with st.spinner("Running single-model sequential GPU inspection..."):
            res = inspect_next_and_future_tokens(loader, tokenizer, prompt_text, selected_keys, top_k=5)

        st.success(
            f"Inspected {len(selected_keys)} models on {res['prompt_tokens']} prompt tokens "
            f"(Peak Demo VRAM: {res['peak_vram_mb']:.0f} MB)."
        )
        cols = st.columns(len(selected_keys))
        for col, key in zip(cols, selected_keys):
            m = res["models"][key]
            with col:
                st.markdown(f"##### {m['short_name']}")
                st.caption(f"Latency: {m['latency_ms']:.1f} ms")
                st.markdown("**Free-Running Draft (Heads 1–4):**")
                draft_str = " → ".join(
                    f"`H{d['head']}:{repr(d['token_str'])}`" for d in m["free_running_drafts"]
                )
                st.markdown(draft_str)

                st.markdown("**Head-1 Top-5 Probabilities:**")
                df_top5 = pd.DataFrame(
                    [
                        {"Token": repr(item["token_str"]), "Prob (%)": item["prob_pct"]}
                        for item in m["head1_top5"]
                    ]
                )
                st.dataframe(df_top5, use_container_width=True, hide_index=True)


def render_tab3_race(tokenizer, loader: SingleActiveGPULoader) -> None:
    st.subheader("Live Greedy Self-Speculative Decoding Race (DynamicCache.crop() Rollback)")
    st.caption(
        "Compares Standard Parallel MTP vs. Seq-MTP (Full & Weight-Tied) token-by-token against "
        "each model's own standard Head-1 greedy baseline to prove 100% exact greedy parity live."
    )

    presets = get_preset_wikitext_prompts(tokenizer)
    preset_choice = st.selectbox("Select Race Prompt:", list(presets.keys()), key="race_preset")
    prompt_text = st.text_area("Race Prompt:", value=presets[preset_choice], height=100, key="race_prompt")

    c1, c2 = st.columns([2, 1])
    with c1:
        race_models = st.multiselect(
            "MTP Models to Race:",
            options=["std_mtp", "seq_mtp", "seq_mtp_tied"],
            default=["std_mtp", "seq_mtp", "seq_mtp_tied"],
            format_func=lambda k: MODEL_SPECS[k].display_name,
        )
    with c2:
        max_new_tokens = st.slider("Tokens to Generate:", min_value=16, max_value=64, value=32, step=8)

    if st.button("Start Live Self-Speculative Race", type="primary", disabled=not race_models):
        with st.spinner("Running greedy baseline + self-speculative draft-and-verify race on GPU..."):
            res = run_live_speculative_race(loader, tokenizer, prompt_text, race_models, max_new_tokens=max_new_tokens)

        st.info(
            f"Generated {res['max_new_tokens']} tokens from {res['prompt_tokens']}-token prompt | "
            f"Peak Demo VRAM: **{res['peak_vram_mb']:.0f} MB** (< 3,500 MB safeguard)."
        )

        cols = st.columns(len(race_models))
        for col, key in zip(cols, race_models):
            m = res["models"][key]
            with col:
                st.markdown(f"#### {m['short_name']}")
                if m["exact_parity"]:
                    st.success("100% EXACT GREEDY PARITY")
                else:
                    st.error("PARITY MISMATCH DETECTED")

                k1, k2 = st.columns(2)
                k1.metric("Mean τ", f"{m['mean_tau']:.3f}", f"{m['target_forward_passes']}/{m['greedy_forward_passes']} passes")
                k2.metric("Speedup", f"{m['speedup']:.2f}×", f"{m['spec_tokens_per_sec']:.1f} tok/s")

                st.caption(
                    "Per-depth acceptance: "
                    + " | ".join(f"d{d}={m['per_depth_acceptance_pct'][f'depth_{d}']}%" for d in (1, 2, 3, 4))
                )
                with st.expander("Generated Continuation", expanded=True):
                    st.write(m["generated_text"])
                with st.expander("Step-by-Step Draft Trace (Blue=H1, Green=Accepted, Red=Rejected)", expanded=True):
                    st.markdown(_render_trace_html(m["steps_trace"]), unsafe_allow_html=True)


def render_tab4_bonus_hook() -> None:
    """Modular hook for Phase 3 Bonus (+5 marks): From-Scratch Prompt Lookup Decoding."""
    bonus_ui_path = PROJECT_ROOT / "src/bonus/demo_tab.py"
    if bonus_ui_path.exists():
        from src.bonus.demo_tab import render_bonus_tab

        render_bonus_tab(get_tokenizer(), get_gpu_loader())
    else:
        st.subheader("Phase 3 Bonus (+5 Marks): Non-MTP Prompt Lookup / N-Gram Speculative Decoding")
        st.info(
            "Modular Phase 3 hook ready (`src/bonus/`). Once Phase 2C is approved, this tab will display the "
            "from-scratch pure-PyTorch Prompt Lookup Speculative Decoding benchmark on Base NTP (zero MTP heads, "
            "zero HF `prompt_lookup_num_tokens` flag) across context-grounded and open-ended prompts."
        )


def main() -> None:
    st.title("AIE417 — Multi-Token Prediction & Causal Sequential MTP (`Seq-MTP`)")
    st.caption(
        "SmolLM2-135M • WikiText-103-raw-v1 • Controlled 3-Seed Benchmark (Seeds 42, 123, 456) • "
        "RTX 5070 8 GB (T4-Feasible)"
    )

    with st.sidebar:
        st.header("System & VRAM Status")
        if torch.cuda.is_available():
            st.success(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            st.warning("Running on CPU (CUDA unavailable)")
        st.markdown("**8 GB VRAM Safeguard:** Active (1 model on CUDA at a time; auto-offload + `empty_cache`).")
        st.divider()
        st.markdown("**Local Seed-42 Checkpoints:**")
        for spec in MODEL_SPECS.values():
            exists = (PROJECT_ROOT / spec.checkpoint_path).exists()
            badge = "Ready" if exists else "Missing"
            st.markdown(f"- `{spec.short_name}`: **{badge}**")

    summary = load_final_summary()
    tokenizer = get_tokenizer()
    loader = get_gpu_loader()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Final 3-Model & Ablation Dashboard",
            "2. Live Next-Token & Multi-Horizon Inspector",
            "3. Live Self-Speculative Decoding Race",
            "4. Bonus: Non-MTP Acceleration (Phase 3)",
        ]
    )

    with tab1:
        render_tab1_dashboard(summary)
    with tab2:
        render_tab2_inspector(tokenizer, loader)
    with tab3:
        render_tab3_race(tokenizer, loader)
    with tab4:
        render_tab4_bonus_hook()


if __name__ == "__main__":
    main()
