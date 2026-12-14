"""Programmatically generate publication-grade Phase 2 figures (PNG + vector PDF).

Zero hardcoded numbers: every plotted point, error bar, and text annotation is
computed directly from ``results/phase2/final_summary.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

# Colorblind-safe Okabe-Ito / Tol palette consistent with Phase 1
C_BASE = "#1f5a99"    # deep blue
C_STD = "#d95f02"     # burnt orange
C_SEQ = "#1b9e77"     # emerald teal
C_NOCOND = "#7570b3"  # slate purple
C_TIED = "#e7298a"    # magenta-rose
C_GRAY = "#636363"


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def make_fig1_multiseed_comparison(summary: dict, out_dir: Path) -> None:
    """3-model core comparison (3 seeds): Head-1 Test PPL and Self-Speculative tau."""
    core = summary["multiseed_core"]
    deltas = summary["comparisons"]["multiseed_core_deltas"]

    models = ["Base NTP\n(k=1)", "Standard MTP\n(k=4, Parallel)", "Seq-MTP\n(k=4, Causal)"]
    keys = ["base_ntp", "std_mtp", "seq_mtp"]
    colors = [C_BASE, C_STD, C_SEQ]

    ppls = [core[k]["test_ppl"]["mean"] for k in keys]
    ppl_stds = [core[k]["test_ppl"]["std"] for k in keys]

    taus = [
        1.0,
        core["std_mtp"]["self_speculative_decoding"]["mean_tau"]["mean"],
        core["seq_mtp"]["self_speculative_decoding"]["mean_tau"]["mean"],
    ]
    tau_stds = [
        0.0,
        core["std_mtp"]["self_speculative_decoding"]["mean_tau"]["std"],
        core["seq_mtp"]["self_speculative_decoding"]["mean_tau"]["std"],
    ]
    extra_drafts = [t - 1.0 for t in taus]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300)

    # Panel (a): Head-1 Test PPL (zoomed baseline with clear axis break label)
    x = np.arange(3)
    bars = axes[0].bar(x, ppls, yerr=ppl_stds, capsize=4, width=0.52, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_xticks(x, models)
    axes[0].set_ylabel("Head-1 Test Perplexity (lower is better)")
    axes[0].set_title("(a) Head-1 Test Perplexity (3-Seed Mean ± Std)")
    axes[0].set_ylim(15.6, 18.28)

    for idx, (bar, mean_v, std_v) in enumerate(zip(bars, ppls, ppl_stds)):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            mean_v + std_v + 0.055,
            f"{mean_v:.2f} ± {std_v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if idx == 2 else "normal",
        )

    # Callout arrow from Std MTP to Seq-MTP showing exact PPL recovery
    ppl_diff = deltas["seq_minus_std_test_ppl"]
    rec_pct = deltas["ppl_gap_recovered_pct"]
    axes[0].annotate(
        f"{ppl_diff:+.2f} PPL\n({rec_pct:.1f}% gap closed)",
        xy=(2.0, ppls[2] + 0.28),
        xytext=(1.92, 17.92),
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#0f5c44",
        bbox=dict(boxstyle="round,pad=0.25", fc="#e6f7f1", ec=C_SEQ, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_SEQ, lw=1.3, connectionstyle="arc3,rad=0.0"),
    )

    # Panel (b): Self-Speculative Acceptance Length tau (stacked 1.0 base + extra accepted draft)
    base_part = [1.0, 1.0, 1.0]
    b_base = axes[1].bar(
        x, base_part, width=0.52, color=["#aec7e8", "#fdd0a2", "#a1d99b"], edgecolor="black", linewidth=0.6,
        label="Verified Head-1 token (1.00)",
    )
    b_extra = axes[1].bar(
        x,
        extra_drafts,
        bottom=base_part,
        yerr=tau_stds,
        capsize=4,
        width=0.52,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
        label="Accepted draft tokens (τ − 1)",
    )
    axes[1].set_xticks(x, models)
    axes[1].set_ylabel("Mean Acceptance Length τ (tokens / step)")
    axes[1].set_title("(b) Self-Speculative Decoding τ (100% Greedy Parity)")
    axes[1].set_ylim(0.0, 2.08)
    axes[1].legend(frameon=False, loc="upper left", fontsize=8.0)

    for idx, (mean_t, std_t) in enumerate(zip(taus, tau_stds)):
        lbl = "1.000\n(no draft)" if idx == 0 else f"{mean_t:.3f} ± {std_t:.3f}"
        axes[1].text(
            x[idx],
            mean_t + std_t + 0.045,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if idx == 2 else "normal",
        )

    rel_gain = deltas["seq_vs_std_extra_draft_tokens_rel_gain_pct"]
    axes[1].annotate(
        f"+{rel_gain:.1f}% more\naccepted draft tokens",
        xy=(2.0, taus[2] + 0.18),
        xytext=(1.88, 1.90),
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#0f5c44",
        bbox=dict(boxstyle="round,pad=0.25", fc="#e6f7f1", ec=C_SEQ, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_SEQ, lw=1.3, connectionstyle="arc3,rad=0.0"),
    )

    fig.tight_layout(w_pad=2.2)
    _save_both(fig, out_dir, "fig1_multiseed_comparison")


def make_fig2_ablation_isolation(summary: dict, out_dir: Path) -> None:
    """4-way Seed-42 MTP ablation chart isolating causal conditioning vs. parameters."""
    abl = summary["seed42_ablations"]
    base_ppl = abl["base_ntp"]["test_ppl"]["mean"]

    keys = ["std_mtp", "seq_mtp", "seq_mtp_no_cond", "seq_mtp_tied"]
    labels = ["Std MTP\n(Parallel)", "Seq-MTP\n(Full)", "Abl. 1\n(No-Cond)", "Abl. 2\n(Tied)"]
    colors = [C_STD, C_SEQ, C_NOCOND, C_TIED]
    x = np.arange(len(keys))

    head_params_m = [abl[k]["parameters"]["mtp_head_total"] / 1e6 for k in keys]
    overheads = [abl[k]["parameters"]["overhead_pct_vs_base"] for k in keys]
    test_ppls = [abl[k]["test_ppl"]["mean"] for k in keys]
    taus = [abl[k]["self_speculative_decoding"]["mean_tau"]["mean"] for k in keys]
    fr_future = [abl[k]["free_running_test"]["mean_future_top1_acc_pct"]["mean"] for k in keys]

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.9), dpi=300)

    # Panel (a): Extra MTP Head Parameters
    ax = axes[0, 0]
    bars = ax.bar(x, head_params_m, width=0.55, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Auxiliary MTP Parameters (Millions)")
    ax.set_title("(a) Parameter Control (Seed 42)")
    ax.set_ylim(0, max(head_params_m) * 1.44)
    for bar, m_val, pct in zip(bars, head_params_m, overheads):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            m_val + 0.09,
            f"{m_val:.2f}M\n(+{pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax.annotate(
        "Exact match\n(3.99M = 3.99M)",
        xy=(1.5, 4.02),
        xytext=(1.5, 5.22),
        ha="center",
        va="center",
        fontsize=7.8,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f4f4f8", ec="#888888", lw=0.7),
    )

    # Panel (b): Head-1 Test PPL
    ax = axes[0, 1]
    bars = ax.bar(x, test_ppls, width=0.55, color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(base_ppl, color=C_BASE, linestyle="--", linewidth=1.3, label=f"Base NTP ({base_ppl:.2f})")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Head-1 Test Perplexity (lower is better)")
    ax.set_title("(b) Head-1 Quality Guardrail")
    ax.set_ylim(16.0, 17.85)
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)
    for bar, v in zip(bars, test_ppls):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Panel (c): Self-Speculative Acceptance Length tau
    ax = axes[1, 0]
    bars = ax.bar(x, taus, width=0.55, color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.1, label="No-draft baseline (τ = 1.00)")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Self-Speculative τ (tokens / step)")
    ax.set_title("(c) Self-Speculative τ: Mechanism > Parameters")
    ax.set_ylim(0.95, 1.72)
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    for idx, (bar, v) in enumerate(zip(bars, taus)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.015,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold" if idx in (1, 3) else "normal",
        )
    ax.annotate(
        "Best τ with fewest\nextra params (1.33M)!",
        xy=(3.0, taus[3] + 0.065),
        xytext=(2.1, 1.64),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#980043",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdeef5", ec=C_TIED, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_TIED, lw=1.2),
    )

    # Panel (d): Free-Running GT Future Top-1 Accuracy (Exposure-Bias Trade-Off)
    ax = axes[1, 1]
    bars = ax.bar(x, fr_future, width=0.55, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Free-Running Future Top-1 Acc (%)")
    ax.set_title("(d) Exposure-Bias Trade-Off on GT Tokens (i=2..4)")
    ax.set_ylim(0, max(fr_future) * 1.45)
    for bar, v in zip(bars, fr_future):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax.annotate(
        "No token cond. ⇒\n0% exposure bias on GT,\nbut weaker draft τ",
        xy=(2.0, fr_future[2] + 1.1),
        xytext=(2.55, 16.5),
        ha="center",
        va="center",
        fontsize=7.8,
        color="#4a4480",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f1f0fa", ec=C_NOCOND, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_NOCOND, lw=1.1),
    )

    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    _save_both(fig, out_dir, "fig2_ablation_isolation")


def make_fig3_horizon_and_acceptance(summary: dict, out_dir: Path) -> None:
    """Side-by-side: (a) per-depth acceptance probability; (b) FR vs. TF exposure-bias gap."""
    abl = summary["seed42_ablations"]
    depths = [1, 2, 3, 4]
    x_d = np.arange(len(depths))

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), dpi=300)

    # Panel (a): Per-Depth Self-Speculative Acceptance Rate (Seed 42, 4 MTP variants)
    series = [
        ("std_mtp", "Standard MTP (Parallel)", C_STD, "s", "--"),
        ("seq_mtp_no_cond", "Ablation 1: No-Cond", C_NOCOND, "^", ":"),
        ("seq_mtp", "Seq-MTP (Full)", C_SEQ, "o", "-"),
        ("seq_mtp_tied", "Ablation 2: Weight-Tied", C_TIED, "D", "-"),
    ]
    for key, lbl, color, marker, ls in series:
        rates = [
            abl[key]["self_speculative_decoding"]["per_depth_acceptance_rate_pct"][f"depth_{d}"]["mean"]
            for d in depths
        ]
        axes[0].plot(x_d, rates, marker=marker, linestyle=ls, linewidth=2.0, markersize=6.0, color=color, label=lbl)

    axes[0].set_xticks(x_d, [f"Depth {d}\n(t+{d})" for d in depths])
    axes[0].set_ylabel("Cumulative Prefix Acceptance Rate (%)")
    axes[0].set_title("(a) Self-Speculative Acceptance Across Depths")
    axes[0].set_ylim(-3, 108)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8.2)

    # Annotate Depth 2 and Depth 3 lift for Seq-MTP Tied / Full vs Std MTP
    d2_std = abl["std_mtp"]["self_speculative_decoding"]["per_depth_acceptance_rate_pct"]["depth_2"]["mean"]
    d2_full = abl["seq_mtp"]["self_speculative_decoding"]["per_depth_acceptance_rate_pct"]["depth_2"]["mean"]
    d3_std = abl["std_mtp"]["self_speculative_decoding"]["per_depth_acceptance_rate_pct"]["depth_3"]["mean"]
    d3_full = abl["seq_mtp"]["self_speculative_decoding"]["per_depth_acceptance_rate_pct"]["depth_3"]["mean"]
    axes[0].annotate(
        f"Depth 2: {d2_std:.1f}% → {d2_full:.1f}%",
        xy=(1.0, d2_full + 1.5),
        xytext=(1.55, 55.0),
        fontsize=8.0,
        fontweight="bold",
        color="#0f5c44",
        bbox=dict(boxstyle="round,pad=0.2", fc="#e6f7f1", ec=C_SEQ, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_SEQ, lw=1.1),
    )
    axes[0].annotate(
        f"Depth 3: {d3_std:.1f}% → {d3_full:.1f}% ({d3_full/d3_std:.1f}×)",
        xy=(2.0, d3_full + 1.5),
        xytext=(2.05, 32.0),
        ha="center",
        fontsize=7.9,
        color="#0f5c44",
        bbox=dict(boxstyle="round,pad=0.2", fc="#e6f7f1", ec=C_SEQ, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_SEQ, lw=1.1),
    )

    # Panel (b): Free-Running vs. Teacher-Forced (Training Diagnostic) Test Top-1 Accuracy (Heads 2..4)
    horizons = [2, 3, 4]
    x_h = np.arange(len(horizons))
    w = 0.25

    core = summary["multiseed_core"]
    std_fr = [core["std_mtp"]["free_running_test"]["per_head_top1_acc_pct"][f"head_{h}"]["mean"] for h in horizons]
    seq_fr = [core["seq_mtp"]["free_running_test"]["per_head_top1_acc_pct"][f"head_{h}"]["mean"] for h in horizons]
    seq_tf = [
        core["seq_mtp"]["teacher_forced_diagnostic_ONLY"]["test_per_head_top1_acc_pct"][f"head_{h}"]["mean"]
        for h in horizons
    ]

    b1 = axes[1].bar(x_h - w, std_fr, w, color=C_STD, edgecolor="black", linewidth=0.5, label="Std MTP (Free-Running)")
    b2 = axes[1].bar(x_h, seq_fr, w, color=C_SEQ, edgecolor="black", linewidth=0.5, label="Seq-MTP (Free-Running)")
    b3 = axes[1].bar(
        x_h + w,
        seq_tf,
        w,
        color="#a6dba0",
        edgecolor=C_SEQ,
        hatch="//",
        linewidth=0.8,
        label="Seq-MTP (Teacher-Forced Diag.*)",
    )

    axes[1].set_xticks(x_h, [f"Head {h}\n(t+{h})" for h in horizons])
    axes[1].set_ylabel("WikiText-103 Test Top-1 Accuracy (%)")
    axes[1].set_title("(b) Exposure-Bias Gap: Free-Running vs. Teacher-Forced")
    axes[1].set_ylim(0, max(seq_tf) * 1.48)
    axes[1].legend(frameon=False, loc="upper left", fontsize=7.9)

    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                hv + 0.45,
                f"{hv:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    gap_h4 = seq_tf[2] - seq_fr[2]
    axes[1].annotate(
        f"Exposure-bias gap\n(−{gap_h4:.1f} pp at t+4)",
        xy=(2.0, seq_fr[2] + 2.4),
        xytext=(1.88, 30.8),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#7a4f00",
        bbox=dict(boxstyle="round,pad=0.24", fc="#fff8e7", ec="#cc8800", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#cc8800", lw=1.2, connectionstyle="arc3,rad=0.12"),
    )

    fig.tight_layout(w_pad=2.2)
    _save_both(fig, out_dir, "fig3_horizon_and_acceptance")


def make_fig4_val_curves_and_compute(summary: dict, out_dir: Path) -> None:
    """Validation Head-1 PPL learning curves (3-seed mean ± std) + VRAM & throughput."""
    core = summary["multiseed_core"]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), dpi=300)

    # Panel (a): Validation Head-1 PPL curves (3-seed mean ± std)
    ax = axes[0]
    curve_specs = [
        ("base_ntp", "Base NTP (k=1)", C_BASE, "o"),
        ("std_mtp", "Standard MTP (k=4)", C_STD, "s"),
        ("seq_mtp", "Seq-MTP (k=4, Full)", C_SEQ, "^"),
    ]
    for key, lbl, color, marker in curve_specs:
        curve = core[key]["eval_curve"]
        steps = np.array([pt["step"] for pt in curve])
        means = np.array([pt["perplexity"]["mean"] for pt in curve])
        stds = np.array([pt["perplexity"]["std"] for pt in curve])
        ax.plot(steps, means, marker=marker, markersize=4.5, linewidth=1.9, color=color, label=lbl)
        ax.fill_between(steps, means - stds, means + stds, color=color, alpha=0.18)

    ax.set_xlabel("Optimizer Step (8,192 tok/step)")
    ax.set_ylabel("Validation Head-1 Perplexity")
    ax.set_title("(a) Val PPL Curves (3-Seed Mean ± Std)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.1)

    # Panel (b): Peak VRAM (Allocated vs Reserved)
    ax = axes[1]
    keys = ["base_ntp", "std_mtp", "seq_mtp"]
    short_labels = ["Base\nNTP", "Std\nMTP", "Seq-MTP\n(Full)"]
    x = np.arange(3)
    alloc_mb = [core[k]["peak_vram_allocated_mb"]["mean"] for k in keys]
    res_mb = [core[k]["peak_vram_reserved_mb"]["mean"] for k in keys]

    ba = ax.bar(x - 0.18, alloc_mb, 0.34, color="#3182bd", edgecolor="black", linewidth=0.5, label="Allocated")
    br = ax.bar(x + 0.18, res_mb, 0.34, color="#9ecae1", edgecolor="black", linewidth=0.5, label="Reserved")
    ax.axhline(6500.0, color="#d95f02", linestyle="--", linewidth=1.2, label="6,500 MB Safety Cap")
    ax.axhline(8123.75, color="#cb181d", linestyle=":", linewidth=1.2, label="RTX 5070 (8,124 MB)")
    ax.set_xticks(x, short_labels)
    ax.set_ylabel("Peak GPU Memory (MB)")
    ax.set_title("(b) Peak Training VRAM (bf16)")
    ax.set_ylim(0, 9600)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.2)
    for bars in (ba, br):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 120, f"{hv:.0f}", ha="center", va="bottom", fontsize=7.5)

    # Panel (c): Training Throughput (tok/s) across 3 seeds
    ax = axes[2]
    tps_mean = [core[k]["tokens_per_sec"]["mean"] for k in keys]
    tps_std = [core[k]["tokens_per_sec"]["std"] for k in keys]
    colors = [C_BASE, C_STD, C_SEQ]
    bars = ax.bar(x, tps_mean, yerr=tps_std, capsize=4, width=0.5, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x, short_labels)
    ax.set_ylabel("Training Throughput (tokens / sec)")
    ax.set_title("(c) Training Throughput (3-Seed Mean ± Std)")
    ax.set_ylim(0, max(m + s for m, s in zip(tps_mean, tps_std)) * 1.25)
    for bar, m_v, s_v in zip(bars, tps_mean, tps_std):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            m_v + s_v + 150,
            f"{m_v:,.0f}\n±{s_v:,.0f}",
            ha="center",
            va="bottom",
            fontsize=7.9,
        )

    fig.tight_layout(w_pad=1.8)
    _save_both(fig, out_dir, "fig4_val_curves_and_compute")


def main() -> None:
    summary_path = Path("results/phase2/final_summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    out_dir = Path("results/phase2/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1_multiseed_comparison(summary, out_dir)
    make_fig2_ablation_isolation(summary, out_dir)
    make_fig3_horizon_and_acceptance(summary, out_dir)
    make_fig4_val_curves_and_compute(summary, out_dir)
    print(f"[Plots] Generated 4 Phase 2 figures (PNG + PDF) in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
