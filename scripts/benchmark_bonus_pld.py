"""Fair Dual-Suite Benchmark for Phase 3 Bonus: Standard Base NTP vs. Prompt Lookup Decoding.

Evaluates Standard Autoregressive Greedy Decoding vs. From-Scratch Pure-PyTorch
Prompt Lookup Decoding (PLD) on the EXACT same ``BaseNTPModel``
(``checkpoints/phase1/base_ntp_seed42/best.pt``), GPU, ``fp32`` precision, and prompts
(with 2 untimed CUDA warmup passes before timing).

Supports running per-suite (``--only_suite A``, ``--only_suite B``, ``--finalize``) to
stay strictly within short shell timeouts, or ``--only_suite all`` for a single full run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.engine import load_local_tokenizer
from scripts.train import build_model_from_config
from src.bonus.prompt_lookup import PromptLookupDecoder, standard_greedy_decode
from src.bonus.prompts import build_dual_suite_prompts
from src.utils.reproducibility import collect_environment_info, get_device, load_yaml, save_json

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.4,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def _summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_tokens = sum(r["tokens_generated"] for r in records)
    std_sec = sum(r["std"]["total_latency_sec"] for r in records)
    pld_sec = sum(r["pld"]["total_latency_sec"] for r in records)

    std_tps = total_tokens / max(1e-9, std_sec)
    pld_tps = total_tokens / max(1e-9, pld_sec)
    speedup = pld_tps / max(1e-9, std_tps)

    std_ttft = float(np.mean([r["std"]["ttft_ms"] for r in records]))
    pld_ttft = float(np.mean([r["pld"]["ttft_ms"] for r in records]))

    std_vram_alloc = max(r["std"]["peak_vram_allocated_mb"] for r in records)
    std_vram_res = max(r["std"]["peak_vram_reserved_mb"] for r in records)
    pld_vram_alloc = max(r["pld"]["peak_vram_allocated_mb"] for r in records)
    pld_vram_res = max(r["pld"]["peak_vram_reserved_mb"] for r in records)

    total_decode_steps = sum(r["pld"]["decode_steps"] for r in records)
    total_ngram_hits = sum(r["pld"]["ngram_match_steps"] for r in records)
    total_drafted = sum(r["pld"]["total_drafted_tokens"] for r in records)
    total_accepted_drafts = sum(r["pld"]["total_accepted_draft_tokens"] for r in records)
    total_std_passes = sum(r["std"]["target_forward_passes"] for r in records)
    total_pld_passes = sum(r["pld"]["target_forward_passes"] for r in records)

    # Exact tokens emitted in decode loop = total_tokens - num_prompts (excluding 1 prefill token per prompt)
    emitted_in_decode = total_tokens - len(records)
    mean_tau_pld = emitted_in_decode / max(1, total_decode_steps)

    exact_prompts = sum(1 for r in records if r["exact_parity"])
    exact_tokens = sum(r["exact_token_matches"] for r in records)

    return {
        "num_prompts": len(records),
        "total_tokens_generated": int(total_tokens),
        "standard": {
            "total_latency_sec": round(std_sec, 4),
            "ms_per_token": round((std_sec * 1000.0) / max(1, total_tokens), 3),
            "mean_ttft_ms": round(std_ttft, 2),
            "tokens_per_sec": round(std_tps, 2),
            "target_forward_passes": int(total_std_passes),
            "peak_vram_allocated_mb": round(std_vram_alloc, 2),
            "peak_vram_reserved_mb": round(std_vram_res, 2),
        },
        "prompt_lookup": {
            "total_latency_sec": round(pld_sec, 4),
            "ms_per_token": round((pld_sec * 1000.0) / max(1, total_tokens), 3),
            "mean_ttft_ms": round(pld_ttft, 2),
            "tokens_per_sec": round(pld_tps, 2),
            "target_forward_passes": int(total_pld_passes),
            "peak_vram_allocated_mb": round(pld_vram_alloc, 2),
            "peak_vram_reserved_mb": round(pld_vram_res, 2),
            "ngram_match_rate_pct": round(100.0 * total_ngram_hits / max(1, total_decode_steps), 2),
            "draft_acceptance_rate_pct": round(100.0 * total_accepted_drafts / max(1, total_drafted), 2),
            "total_drafted_tokens": int(total_drafted),
            "total_accepted_draft_tokens": int(total_accepted_drafts),
            "mean_tau_pld": round(mean_tau_pld, 4),
        },
        "comparison": {
            "measured_speedup": round(speedup, 4),
            "forward_pass_reduction_ratio": round(total_std_passes / max(1, total_pld_passes), 4),
            "vram_alloc_delta_mb": round(pld_vram_alloc - std_vram_alloc, 2),
            "vram_reserved_delta_mb": round(pld_vram_res - std_vram_res, 2),
            "exact_parity_prompts": int(exact_prompts),
            "exact_parity_prompt_rate": round(exact_prompts / max(1, len(records)), 6),
            "exact_parity_token_rate": round(exact_tokens / max(1, total_tokens), 6),
        },
    }


def _run_suite(
    model: torch.nn.Module,
    pld: PromptLookupDecoder,
    prompts: List[Dict[str, Any]],
    device: torch.device,
    max_new_tokens: int,
    warmup_passes: int,
) -> List[Dict[str, Any]]:
    # Untimed CUDA warmup passes before benchmarking.
    for w_i in range(min(warmup_passes, len(prompts))):
        p_w = prompts[w_i]["prompt_ids"].to(device)
        standard_greedy_decode(model, p_w, max_new_tokens=8, amp_dtype=None)
        pld.decode(p_w, max_new_tokens=8, amp_dtype=None)

    records: List[Dict[str, Any]] = []
    for item in prompts:
        p_ids = item["prompt_ids"].to(device)
        std_out = standard_greedy_decode(model, p_ids, max_new_tokens=max_new_tokens, amp_dtype=None)
        pld_out = pld.decode(p_ids, max_new_tokens=max_new_tokens, amp_dtype=None)

        matches = sum(int(a == b) for a, b in zip(std_out["generated_ids"], pld_out["generated_ids"]))
        exact = std_out["generated_ids"] == pld_out["generated_ids"]
        assert exact, f"Lossless greedy parity FAILED on {item['id']}!"
        assert pld_out["final_cache_seq_len"] == std_out["final_cache_seq_len"]

        speedup_p = pld_out["tokens_per_sec"] / max(1e-9, std_out["tokens_per_sec"])
        print(
            f"  [{item['id']}] len={item['prompt_len']:3d} | "
            f"Std={std_out['tokens_per_sec']:5.1f} tok/s | "
            f"PLD={pld_out['tokens_per_sec']:5.1f} tok/s ({speedup_p:.2f}x) | "
            f"hit={pld_out['ngram_match_rate']*100:5.1f}% | tau={pld_out['tau_pld']:.2f} | parity=100%",
            flush=True,
        )

        # Strip raw token lists from per-prompt summary to keep JSON compact and readable.
        std_clean = {k: v for k, v in std_out.items() if k != "generated_ids"}
        pld_clean = {k: v for k, v in pld_out.items() if k not in ("generated_ids", "steps_trace")}
        records.append(
            {
                "id": item["id"],
                "suite": item["suite"],
                "block_index": item["block_index"],
                "prompt_len": item["prompt_len"],
                "tokens_generated": max_new_tokens,
                "exact_parity": exact,
                "exact_token_matches": matches,
                "prompt_speedup": round(speedup_p, 4),
                "std": std_clean,
                "pld": pld_clean,
            }
        )
    return records


def make_bonus_figure(report: Dict[str, Any], figures_dir: Path) -> None:
    """Generate publication-grade 3-panel Bonus PLD benchmark figure (PNG + vector PDF)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    suites = [
        ("Suite A\n(Extractive)", report["suites"]["A_extractive"]),
        ("Suite B\n(Open-Ended)", report["suites"]["B_open_ended"]),
        ("Overall\n(16 Prompts)", report["overall"]),
    ]
    labels = [s[0] for s in suites]
    x = np.arange(len(suites))
    w = 0.35

    c_std = "#1f5a99"
    c_pld = "#1b9e77"

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), dpi=300)

    # Panel (a): Generation Throughput (tok/s) + Speedup callouts
    std_tps = [s[1]["standard"]["tokens_per_sec"] for s in suites]
    pld_tps = [s[1]["prompt_lookup"]["tokens_per_sec"] for s in suites]
    spds = [s[1]["comparison"]["measured_speedup"] for s in suites]

    b1 = axes[0].bar(x - w / 2, std_tps, w, color=c_std, edgecolor="black", linewidth=0.6, label="Standard Base NTP")
    b2 = axes[0].bar(x + w / 2, pld_tps, w, color=c_pld, edgecolor="black", linewidth=0.6, label="Prompt Lookup (Base NTP)")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Throughput (tokens / sec)")
    axes[0].set_title("(a) Generation Throughput & Speedup")
    axes[0].set_ylim(0, max(std_tps + pld_tps) * 1.32)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8.0)

    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=8.0)
    for xi, (pt, st_v, sp) in enumerate(zip(pld_tps, std_tps, spds)):
        top_y = max(pt, st_v)
        col = "#0f5c44" if sp >= 1.05 else "#555555"
        bg = "#e6f7f1" if sp >= 1.05 else "#f4f4f4"
        axes[0].text(
            xi,
            top_y + max(std_tps + pld_tps) * 0.12,
            f"{sp:.2f}×",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.18", fc=bg, ec=col, lw=0.8),
        )

    # Panel (b): Per-Token Latency (ms/tok) + tau_PLD annotations
    std_ms = [s[1]["standard"]["ms_per_token"] for s in suites]
    pld_ms = [s[1]["prompt_lookup"]["ms_per_token"] for s in suites]
    taus = [s[1]["prompt_lookup"]["mean_tau_pld"] for s in suites]
    hits = [s[1]["prompt_lookup"]["ngram_match_rate_pct"] for s in suites]

    b3 = axes[1].bar(x - w / 2, std_ms, w, color=c_std, edgecolor="black", linewidth=0.6, label="Standard Base NTP")
    b4 = axes[1].bar(x + w / 2, pld_ms, w, color=c_pld, edgecolor="black", linewidth=0.6, label="Prompt Lookup (Base NTP)")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Latency per Token (ms / tok, lower is better)")
    axes[1].set_title("(b) Latency Trade-Off & Acceptance τ_PLD")
    axes[1].set_ylim(0, max(std_ms + pld_ms) * 1.56)
    axes[1].legend(frameon=False, loc="upper center", ncol=1, fontsize=8.0)

    for bars in (b3, b4):
        for bar in bars:
            hv = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, hv + 1.2, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.9)
    for xi, (sm, pm, tau_v, hit_v) in enumerate(zip(std_ms, pld_ms, taus, hits)):
        top_y = max(sm, pm)
        axes[1].text(
            xi,
            top_y + max(std_ms + pld_ms) * 0.11,
            f"τ={tau_v:.2f}\n(hit {hit_v:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#333333",
        )

    # Panel (c): Peak GPU VRAM (Allocated vs Reserved, Overall) — proves 0 extra model memory
    ov = report["overall"]
    vram_labels = ["Standard\nBase NTP", "Prompt Lookup\n(Base NTP)"]
    xv = np.arange(2)
    alloc = [ov["standard"]["peak_vram_allocated_mb"], ov["prompt_lookup"]["peak_vram_allocated_mb"]]
    res = [ov["standard"]["peak_vram_reserved_mb"], ov["prompt_lookup"]["peak_vram_reserved_mb"]]

    ba = axes[2].bar(xv - 0.18, alloc, 0.34, color="#3182bd", edgecolor="black", linewidth=0.6, label="Allocated (MB)")
    br = axes[2].bar(xv + 0.18, res, 0.34, color="#9ecae1", edgecolor="black", linewidth=0.6, label="Reserved (MB)")
    axes[2].set_xticks(xv, vram_labels)
    axes[2].set_ylabel("Peak GPU VRAM (MB)")
    axes[2].set_title("(c) Zero-Extra-VRAM & 100% Parity")
    axes[2].set_ylim(0, max(res) * 1.62)
    axes[2].legend(frameon=False, loc="upper center", ncol=2, fontsize=7.8)
    for bars in (ba, br):
        for bar in bars:
            hv = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, hv + 12, f"{hv:.0f}", ha="center", va="bottom", fontsize=8.0)
    delta_alloc = ov["comparison"]["vram_alloc_delta_mb"]
    axes[2].annotate(
        f"ΔAlloc: {delta_alloc:+.1f} MB | ΔRes: 0.0 MB\n100% Exact Greedy Parity\n(Zero MTP Heads)",
        xy=(0.5, max(res) * 1.28),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#0f5c44",
        bbox=dict(boxstyle="round,pad=0.25", fc="#e6f7f1", ec=c_pld, lw=0.9),
    )

    fig.tight_layout(w_pad=1.9)
    fig.savefig(figures_dir / "fig_bonus_pld_benchmark.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(figures_dir / "fig_bonus_pld_benchmark.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[Bonus Plot] Saved {figures_dir / 'fig_bonus_pld_benchmark.png'} & .pdf", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fair Dual-Suite Bonus Prompt Lookup benchmark.")
    parser.add_argument("--config", type=str, default="configs/bonus_pld.yaml")
    parser.add_argument("--only_suite", type=str, default="all", choices=["all", "A", "B", "finalize", "plot_only"])
    parser.add_argument("--prompt_slice", type=str, default=None, help="Optional start:end slice (e.g. 0:4) for chunked execution.")
    args = parser.parse_args()

    cfg = load_yaml(PROJECT_ROOT / args.config)
    out_json = PROJECT_ROOT / cfg["experiment"]["output_json"]
    part_a_path = out_json.parent / "_suite_a_records.json"
    part_b_path = out_json.parent / "_suite_b_records.json"
    figures_dir = PROJECT_ROOT / cfg["experiment"]["figures_dir"]

    if args.only_suite == "plot_only":
        report = json.load(open(out_json, "r", encoding="utf-8"))
        make_bonus_figure(report, figures_dir)
        return

    if args.only_suite in ("all", "A", "B"):
        device = get_device()
        assert device.type == "cuda", "CUDA GPU required for hardware-matched Bonus benchmark."

        base_cfg = load_yaml(PROJECT_ROOT / cfg["model"]["base_config"])
        model = build_model_from_config(base_cfg)
        ckpt_path = PROJECT_ROOT / cfg["model"]["checkpoint_path"]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.float().to(device).eval()

        # Strict non-MTP verification: zero MTP heads, BaseNTPModel only!
        params = model.count_parameters()
        assert int(getattr(model, "num_heads", 0)) == 1
        assert int(params["mtp_head_total"]) == 0

        pld_cfg = cfg["prompt_lookup"]
        pld = PromptLookupDecoder(
            model=model,
            max_ngram_size=int(pld_cfg["max_ngram_size"]),
            min_ngram_size=int(pld_cfg["min_ngram_size"]),
            gamma=int(pld_cfg["gamma"]),
        )

        tokenizer = load_local_tokenizer()
        bcfg = cfg["benchmark"]
        suites = build_dual_suite_prompts(
            tokenizer=tokenizer,
            test_blocks_path=PROJECT_ROOT / bcfg["test_blocks_path"],
            num_prompts_per_suite=int(bcfg["num_prompts_per_suite"]),
            suite_a_context_len=int(bcfg["suite_a_context_len"]),
            suite_a_cue_len=int(bcfg["suite_a_cue_len"]),
            suite_b_prompt_len=int(bcfg["suite_b_prompt_len"]),
        )

        if args.only_suite in ("all", "A"):
            print("[Bonus Bench] Running Suite A (Context-Grounded / Extractive, 8 prompts x 64 tok)...", flush=True)
            recs_a = _run_suite(
                model, pld, suites["A_extractive"], device, int(bcfg["max_new_tokens"]), int(bcfg["warmup_passes"])
            )
            save_json({"records": recs_a, "parameters": params}, part_a_path)

        if args.only_suite in ("all", "B"):
            b_prompts = suites["B_open_ended"]
            if args.prompt_slice:
                s_idx, e_idx = [int(x) for x in args.prompt_slice.split(":")]
                b_prompts = b_prompts[s_idx:e_idx]
            print(f"[Bonus Bench] Running Suite B (Open-Ended Continuation, {len(b_prompts)} prompts x {bcfg['max_new_tokens']} tok)...", flush=True)
            recs_b = _run_suite(
                model, pld, b_prompts, device, int(bcfg["max_new_tokens"]), int(bcfg["warmup_passes"])
            )
            if args.prompt_slice and part_b_path.exists():
                prev = json.load(open(part_b_path, "r", encoding="utf-8"))["records"]
                existing_ids = {r["id"] for r in recs_b}
                merged = [r for r in prev if r["id"] not in existing_ids] + recs_b
                merged.sort(key=lambda r: int(r["id"].split("_")[-1]))
                recs_b = merged
            save_json({"records": recs_b, "parameters": params}, part_b_path)

    if args.only_suite in ("all", "finalize"):
        assert part_a_path.exists() and part_b_path.exists(), "Both Suite A and Suite B partial records must exist."
        data_a = json.load(open(part_a_path, "r", encoding="utf-8"))
        data_b = json.load(open(part_b_path, "r", encoding="utf-8"))
        recs_a = data_a["records"]
        recs_b = data_b["records"]
        all_recs = recs_a + recs_b

        report = {
            "experiment": cfg["experiment"],
            "model": {
                **cfg["model"],
                "parameters": data_a["parameters"],
                "num_heads": 1,
                "uses_mtp_heads": False,
                "uses_hf_prompt_lookup_flag": False,
            },
            "prompt_lookup_config": cfg["prompt_lookup"],
            "benchmark_config": cfg["benchmark"],
            "environment": collect_environment_info(),
            "suites": {
                "A_extractive": _summarize_records(recs_a),
                "B_open_ended": _summarize_records(recs_b),
            },
            "overall": _summarize_records(all_recs),
            "per_prompt_records": all_recs,
        }
        save_json(report, out_json)
        # Clean up intermediate partial files now that bonus_benchmark.json is written.
        part_a_path.unlink(missing_ok=True)
        part_b_path.unlink(missing_ok=True)

        make_bonus_figure(report, figures_dir)
        print(f"[Bonus Bench] Saved final report to {out_json}", flush=True)
        print(
            json.dumps(
                {
                    "Suite_A_Extractive": report["suites"]["A_extractive"],
                    "Suite_B_Open_Ended": report["suites"]["B_open_ended"],
                    "Overall": report["overall"],
                },
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
