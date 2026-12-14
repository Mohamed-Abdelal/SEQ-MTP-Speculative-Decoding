"""Programmatic Phase 2 multi-seed aggregator (zero hardcoded numbers).

Reads every saved ``metrics.json``, ``eval_history.csv``, and ``mtp_eval.json``
across all 11 Phase 1 + Phase 2 runs, asserts zero missing files and 100% greedy
self-speculative parity across all 8 MTP checkpoints, computes exact sample
mean +/- std (ddof=1) across seeds {42, 123, 456} plus the Seed-42 5-variant
controlled ablation comparison, and writes ``results/phase2/final_summary.json``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.reproducibility import collect_environment_info, save_json

CORE_SEEDS = [42, 123, 456]

RUN_REGISTRY: Dict[str, Dict[int, Dict[str, Optional[str]]]] = {
    "base_ntp": {
        42: {
            "metrics": "results/phase1/base_ntp_seed42/metrics.json",
            "eval_csv": "results/phase1/base_ntp_seed42/eval_history.csv",
            "mtp_eval": None,
        },
        123: {
            "metrics": "results/phase2/base_ntp_seed123/metrics.json",
            "eval_csv": "results/phase2/base_ntp_seed123/eval_history.csv",
            "mtp_eval": None,
        },
        456: {
            "metrics": "results/phase2/base_ntp_seed456/metrics.json",
            "eval_csv": "results/phase2/base_ntp_seed456/eval_history.csv",
            "mtp_eval": None,
        },
    },
    "std_mtp": {
        42: {
            "metrics": "results/phase1/std_mtp_seed42/metrics.json",
            "eval_csv": "results/phase1/std_mtp_seed42/eval_history.csv",
            "mtp_eval": "results/phase2/std_mtp_seed42/mtp_eval.json",
        },
        123: {
            "metrics": "results/phase2/std_mtp_seed123/metrics.json",
            "eval_csv": "results/phase2/std_mtp_seed123/eval_history.csv",
            "mtp_eval": "results/phase2/std_mtp_seed123/mtp_eval.json",
        },
        456: {
            "metrics": "results/phase2/std_mtp_seed456/metrics.json",
            "eval_csv": "results/phase2/std_mtp_seed456/eval_history.csv",
            "mtp_eval": "results/phase2/std_mtp_seed456/mtp_eval.json",
        },
    },
    "seq_mtp": {
        42: {
            "metrics": "results/phase2/seq_mtp_seed42/metrics.json",
            "eval_csv": "results/phase2/seq_mtp_seed42/eval_history.csv",
            "mtp_eval": "results/phase2/seq_mtp_seed42/mtp_eval.json",
        },
        123: {
            "metrics": "results/phase2/seq_mtp_seed123/metrics.json",
            "eval_csv": "results/phase2/seq_mtp_seed123/eval_history.csv",
            "mtp_eval": "results/phase2/seq_mtp_seed123/mtp_eval.json",
        },
        456: {
            "metrics": "results/phase2/seq_mtp_seed456/metrics.json",
            "eval_csv": "results/phase2/seq_mtp_seed456/eval_history.csv",
            "mtp_eval": "results/phase2/seq_mtp_seed456/mtp_eval.json",
        },
    },
    "seq_mtp_no_cond": {
        42: {
            "metrics": "results/phase2/seq_mtp_no_cond_seed42/metrics.json",
            "eval_csv": "results/phase2/seq_mtp_no_cond_seed42/eval_history.csv",
            "mtp_eval": "results/phase2/seq_mtp_no_cond_seed42/mtp_eval.json",
        },
    },
    "seq_mtp_tied": {
        42: {
            "metrics": "results/phase2/seq_mtp_tied_seed42/metrics.json",
            "eval_csv": "results/phase2/seq_mtp_tied_seed42/eval_history.csv",
            "mtp_eval": "results/phase2/seq_mtp_tied_seed42/mtp_eval.json",
        },
    },
}


def _load_json(rel_path: str) -> Dict[str, Any]:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Required result file missing: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_eval_csv(rel_path: str) -> List[Dict[str, float]]:
    p = PROJECT_ROOT / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Required eval_history.csv missing: {p}")
    rows: List[Dict[str, float]] = []
    with open(p, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "step": int(float(row["step"])),
                    "loss": float(row["loss"]),
                    "perplexity": float(row["perplexity"]),
                    "top1_accuracy": float(row["top1_accuracy"]),
                }
            )
    return rows


def _mean_std(vals: List[float], decimals: int = 6) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean": round(mean_v, decimals),
        "std": round(std_v, decimals),
        "values": [round(float(x), decimals) for x in arr],
    }


def _extract_run_record(variant: str, seed: int, paths: Dict[str, Optional[str]]) -> Dict[str, Any]:
    metrics = _load_json(paths["metrics"])
    eval_curve = _load_eval_csv(paths["eval_csv"])

    val = metrics["best_validation"]
    test = metrics["best_test"]
    tel = metrics["compute_telemetry"]
    params = metrics["parameters"]

    rec: Dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "best_step": int(metrics["best_step"]),
        "parameters": params,
        "val_loss": float(val["loss"]),
        "val_ppl": float(val["perplexity"]),
        "val_top1_acc": float(val["top1_accuracy"]),
        "val_valid_tokens": int(val["valid_tokens"]),
        "test_loss": float(test["loss"]),
        "test_ppl": float(test["perplexity"]),
        "test_top1_acc": float(test["top1_accuracy"]),
        "test_valid_tokens": int(test["valid_tokens"]),
        "train_wall_time_sec": float(tel["train_wall_time_sec"]),
        "train_wall_time_min": float(tel["train_wall_time_sec"]) / 60.0,
        "tokens_per_sec": float(tel["tokens_per_sec"]),
        "ms_per_step": float(tel["ms_per_step"]),
        "peak_vram_allocated_mb": float(tel["peak_vram_allocated_mb"]),
        "peak_vram_reserved_mb": float(tel["peak_vram_reserved_mb"]),
        "eval_curve": eval_curve,
    }

    if paths["mtp_eval"] is not None:
        mtp = _load_json(paths["mtp_eval"])
        fr_val = mtp["free_running_validation"]
        fr_test = mtp["free_running_test"]
        spec = mtp["self_speculative_decoding"]

        # Mandatory strict verification: 100% exact greedy parity across every evaluated MTP checkpoint.
        assert float(spec["exact_parity_prompt_rate"]) == 1.0, (
            f"Greedy parity failed on {variant} seed={seed}: prompt_rate={spec['exact_parity_prompt_rate']}"
        )
        assert float(spec["exact_parity_token_rate"]) == 1.0, (
            f"Greedy parity failed on {variant} seed={seed}: token_rate={spec['exact_parity_token_rate']}"
        )
        # Verify Head-1 parity between trainer metrics.json and standalone evaluate_mtp.py.
        assert abs(float(fr_test["loss"]) - rec["test_loss"]) < 1e-4, (
            f"Head-1 test loss mismatch between metrics.json and mtp_eval.json on {variant} seed={seed}"
        )

        # For Standard MTP (parallel heads, zero token conditioning), teacher-forced == free-running identically.
        tf_val_loss = fr_val.get("teacher_forced_diagnostic_per_head_loss", fr_val["free_running_per_head_loss"])
        tf_test_loss = fr_test.get("teacher_forced_diagnostic_per_head_loss", fr_test["free_running_per_head_loss"])
        tf_val_acc = fr_val.get(
            "teacher_forced_diagnostic_per_head_top1_accuracy", fr_val["free_running_per_head_top1_accuracy"]
        )
        tf_test_acc = fr_test.get(
            "teacher_forced_diagnostic_per_head_top1_accuracy", fr_test["free_running_per_head_top1_accuracy"]
        )
        tf_val_mean = fr_val.get(
            "teacher_forced_diagnostic_mean_future_top1_accuracy", fr_val["free_running_mean_future_top1_accuracy"]
        )
        tf_test_mean = fr_test.get(
            "teacher_forced_diagnostic_mean_future_top1_accuracy", fr_test["free_running_mean_future_top1_accuracy"]
        )

        rec["mtp_eval"] = {
            "free_running_val": {
                "per_head_loss": fr_val["free_running_per_head_loss"],
                "per_head_top1_acc": fr_val["free_running_per_head_top1_accuracy"],
                "mean_future_top1_acc": float(fr_val["free_running_mean_future_top1_accuracy"]),
            },
            "free_running_test": {
                "per_head_loss": fr_test["free_running_per_head_loss"],
                "per_head_top1_acc": fr_test["free_running_per_head_top1_accuracy"],
                "mean_future_top1_acc": float(fr_test["free_running_mean_future_top1_accuracy"]),
            },
            "teacher_forced_diagnostic_ONLY": {
                "note": "Training diagnostic ONLY; never compared directly as a deployment metric against parallel MTP.",
                "val_per_head_loss": tf_val_loss,
                "val_per_head_top1_acc": tf_val_acc,
                "val_mean_future_top1_acc": float(tf_val_mean),
                "test_per_head_loss": tf_test_loss,
                "test_per_head_top1_acc": tf_test_acc,
                "test_mean_future_top1_acc": float(tf_test_mean),
            },
            "self_speculative_decoding": {
                "num_prompts": int(spec["num_prompts"]),
                "prompt_len": int(spec["prompt_len"]),
                "max_new_tokens": int(spec["max_new_tokens"]),
                "mean_tau": float(spec["mean_acceptance_length_tau"]),
                "extra_draft_tokens_per_step": float(spec["mean_acceptance_length_tau"]) - 1.0,
                "per_depth_acceptance_rate": spec["per_depth_acceptance_rate"],
                "forward_pass_reduction_ratio": float(spec["forward_pass_reduction_ratio"]),
                "greedy_tokens_per_sec": float(spec["greedy_tokens_per_sec"]),
                "spec_tokens_per_sec": float(spec["spec_tokens_per_sec"]),
                "wall_clock_speedup": float(spec["wall_clock_speedup"]),
                "exact_parity_prompt_rate": float(spec["exact_parity_prompt_rate"]),
                "exact_parity_token_rate": float(spec["exact_parity_token_rate"]),
            },
        }
    return rec


def _aggregate_variant(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean +/- std (ddof=1) across seeds for a variant."""
    steps = [r["step"] for r in records[0]["eval_curve"]]
    curve_summary = []
    for idx, step in enumerate(steps):
        curve_summary.append(
            {
                "step": step,
                "loss": _mean_std([rec["eval_curve"][idx]["loss"] for rec in records], decimals=6),
                "perplexity": _mean_std([rec["eval_curve"][idx]["perplexity"] for rec in records], decimals=4),
                "top1_accuracy": _mean_std([rec["eval_curve"][idx]["top1_accuracy"] for rec in records], decimals=6),
            }
        )

    out: Dict[str, Any] = {
        "seeds": [r["seed"] for r in records],
        "num_seeds": len(records),
        "parameters": records[0]["parameters"],
        "val_loss": _mean_std([r["val_loss"] for r in records], decimals=6),
        "val_ppl": _mean_std([r["val_ppl"] for r in records], decimals=4),
        "val_top1_acc_pct": _mean_std([r["val_top1_acc"] * 100.0 for r in records], decimals=4),
        "test_loss": _mean_std([r["test_loss"] for r in records], decimals=6),
        "test_ppl": _mean_std([r["test_ppl"] for r in records], decimals=4),
        "test_top1_acc_pct": _mean_std([r["test_top1_acc"] * 100.0 for r in records], decimals=4),
        "train_wall_time_sec": _mean_std([r["train_wall_time_sec"] for r in records], decimals=2),
        "train_wall_time_min": _mean_std([r["train_wall_time_min"] for r in records], decimals=2),
        "tokens_per_sec": _mean_std([r["tokens_per_sec"] for r in records], decimals=2),
        "peak_vram_allocated_mb": _mean_std([r["peak_vram_allocated_mb"] for r in records], decimals=2),
        "peak_vram_reserved_mb": _mean_std([r["peak_vram_reserved_mb"] for r in records], decimals=2),
        "eval_curve": curve_summary,
    }

    if "mtp_eval" in records[0]:
        heads = [f"head_{h}" for h in (1, 2, 3, 4)]
        depths = [f"depth_{d}" for d in (1, 2, 3, 4)]
        out["free_running_val"] = {
            "per_head_loss": {
                h: _mean_std([r["mtp_eval"]["free_running_val"]["per_head_loss"][h] for r in records], decimals=6)
                for h in heads
            },
            "per_head_top1_acc_pct": {
                h: _mean_std(
                    [r["mtp_eval"]["free_running_val"]["per_head_top1_acc"][h] * 100.0 for r in records], decimals=4
                )
                for h in heads
            },
            "mean_future_top1_acc_pct": _mean_std(
                [r["mtp_eval"]["free_running_val"]["mean_future_top1_acc"] * 100.0 for r in records], decimals=4
            ),
        }
        out["free_running_test"] = {
            "per_head_loss": {
                h: _mean_std([r["mtp_eval"]["free_running_test"]["per_head_loss"][h] for r in records], decimals=6)
                for h in heads
            },
            "per_head_top1_acc_pct": {
                h: _mean_std(
                    [r["mtp_eval"]["free_running_test"]["per_head_top1_acc"][h] * 100.0 for r in records], decimals=4
                )
                for h in heads
            },
            "mean_future_top1_acc_pct": _mean_std(
                [r["mtp_eval"]["free_running_test"]["mean_future_top1_acc"] * 100.0 for r in records], decimals=4
            ),
        }
        out["teacher_forced_diagnostic_ONLY"] = {
            "note": "Training diagnostic ONLY (feeds ground-truth x_{t+i-1} to depth i); never used for deployment claims.",
            "val_per_head_loss": {
                h: _mean_std(
                    [r["mtp_eval"]["teacher_forced_diagnostic_ONLY"]["val_per_head_loss"][h] for r in records], decimals=6
                )
                for h in heads
            },
            "val_per_head_top1_acc_pct": {
                h: _mean_std(
                    [
                        r["mtp_eval"]["teacher_forced_diagnostic_ONLY"]["val_per_head_top1_acc"][h] * 100.0
                        for r in records
                    ],
                    decimals=4,
                )
                for h in heads
            },
            "val_mean_future_top1_acc_pct": _mean_std(
                [
                    r["mtp_eval"]["teacher_forced_diagnostic_ONLY"]["val_mean_future_top1_acc"] * 100.0
                    for r in records
                ],
                decimals=4,
            ),
            "test_per_head_loss": {
                h: _mean_std(
                    [r["mtp_eval"]["teacher_forced_diagnostic_ONLY"]["test_per_head_loss"][h] for r in records],
                    decimals=6,
                )
                for h in heads
            },
            "test_per_head_top1_acc_pct": {
                h: _mean_std(
                    [
                        r["mtp_eval"]["teacher_forced_diagnostic_ONLY"]["test_per_head_top1_acc"][h] * 100.0
                        for r in records
                    ],
                    decimals=4,
                )
                for h in heads
            },
            "test_mean_future_top1_acc_pct": _mean_std(
                [
                    r["mtp_eval"]["teacher_forced_diagnostic_ONLY"]["test_mean_future_top1_acc"] * 100.0
                    for r in records
                ],
                decimals=4,
            ),
        }
        out["self_speculative_decoding"] = {
            "mean_tau": _mean_std(
                [r["mtp_eval"]["self_speculative_decoding"]["mean_tau"] for r in records], decimals=4
            ),
            "extra_draft_tokens_per_step": _mean_std(
                [r["mtp_eval"]["self_speculative_decoding"]["extra_draft_tokens_per_step"] for r in records], decimals=4
            ),
            "per_depth_acceptance_rate_pct": {
                d: _mean_std(
                    [r["mtp_eval"]["self_speculative_decoding"]["per_depth_acceptance_rate"][d] * 100.0 for r in records],
                    decimals=4,
                )
                for d in depths
            },
            "forward_pass_reduction_ratio": _mean_std(
                [r["mtp_eval"]["self_speculative_decoding"]["forward_pass_reduction_ratio"] for r in records], decimals=4
            ),
            "greedy_tokens_per_sec": _mean_std(
                [r["mtp_eval"]["self_speculative_decoding"]["greedy_tokens_per_sec"] for r in records], decimals=2
            ),
            "spec_tokens_per_sec": _mean_std(
                [r["mtp_eval"]["self_speculative_decoding"]["spec_tokens_per_sec"] for r in records], decimals=2
            ),
            "wall_clock_speedup": _mean_std(
                [r["mtp_eval"]["self_speculative_decoding"]["wall_clock_speedup"] for r in records], decimals=4
            ),
            "exact_parity_prompt_rate": _mean_std(
                [r["mtp_eval"]["self_speculative_decoding"]["exact_parity_prompt_rate"] for r in records], decimals=6
            ),
            "exact_parity_token_rate": _mean_std(
                [r["mtp_eval"]["self_speculative_decoding"]["exact_parity_token_rate"] for r in records], decimals=6
            ),
        }
    return out


def main() -> None:
    per_run: Dict[str, Dict[str, Any]] = {}
    by_variant_records: Dict[str, List[Dict[str, Any]]] = {}

    for variant, seed_map in RUN_REGISTRY.items():
        by_variant_records[variant] = []
        for seed in sorted(seed_map.keys()):
            rec = _extract_run_record(variant, seed, seed_map[seed])
            per_run[f"{variant}_seed{seed}"] = rec
            by_variant_records[variant].append(rec)

    multiseed_core = {
        variant: _aggregate_variant(by_variant_records[variant])
        for variant in ("base_ntp", "std_mtp", "seq_mtp")
    }

    seed42_ablations = {
        variant: _aggregate_variant([per_run[f"{variant}_seed42"]])
        for variant in ("base_ntp", "std_mtp", "seq_mtp", "seq_mtp_no_cond", "seq_mtp_tied")
    }

    # Exact derived comparison deltas (3-seed means & Seed-42 ablations)
    base_ppl = multiseed_core["base_ntp"]["test_ppl"]["mean"]
    std_ppl = multiseed_core["std_mtp"]["test_ppl"]["mean"]
    seq_ppl = multiseed_core["seq_mtp"]["test_ppl"]["mean"]
    std_tau = multiseed_core["std_mtp"]["self_speculative_decoding"]["mean_tau"]["mean"]
    seq_tau = multiseed_core["seq_mtp"]["self_speculative_decoding"]["mean_tau"]["mean"]

    std_extra = std_tau - 1.0
    seq_extra = seq_tau - 1.0
    extra_draft_rel_gain_pct = 100.0 * (seq_extra - std_extra) / std_extra

    ppl_gap_std_vs_base = std_ppl - base_ppl
    ppl_recovered = std_ppl - seq_ppl
    ppl_recovery_pct = 100.0 * ppl_recovered / ppl_gap_std_vs_base

    s42_std_tau = seed42_ablations["std_mtp"]["self_speculative_decoding"]["mean_tau"]["mean"]
    s42_seq_tau = seed42_ablations["seq_mtp"]["self_speculative_decoding"]["mean_tau"]["mean"]
    s42_nocond_tau = seed42_ablations["seq_mtp_no_cond"]["self_speculative_decoding"]["mean_tau"]["mean"]
    s42_tied_tau = seed42_ablations["seq_mtp_tied"]["self_speculative_decoding"]["mean_tau"]["mean"]

    comparisons = {
        "multiseed_core_deltas": {
            "std_minus_base_test_ppl": round(ppl_gap_std_vs_base, 4),
            "seq_minus_base_test_ppl": round(seq_ppl - base_ppl, 4),
            "seq_minus_std_test_ppl": round(seq_ppl - std_ppl, 4),
            "ppl_gap_recovered_pct": round(ppl_recovery_pct, 2),
            "seq_minus_std_test_top1_pp": round(
                multiseed_core["seq_mtp"]["test_top1_acc_pct"]["mean"]
                - multiseed_core["std_mtp"]["test_top1_acc_pct"]["mean"],
                4,
            ),
            "seq_minus_std_tau": round(seq_tau - std_tau, 4),
            "seq_vs_std_extra_draft_tokens_rel_gain_pct": round(extra_draft_rel_gain_pct, 2),
            "seq_minus_std_fr_future_top1_pp": round(
                multiseed_core["seq_mtp"]["free_running_test"]["mean_future_top1_acc_pct"]["mean"]
                - multiseed_core["std_mtp"]["free_running_test"]["mean_future_top1_acc_pct"]["mean"],
                4,
            ),
        },
        "seed42_ablation_deltas": {
            "full_minus_no_cond_test_ppl": round(
                seed42_ablations["seq_mtp"]["test_ppl"]["mean"]
                - seed42_ablations["seq_mtp_no_cond"]["test_ppl"]["mean"],
                4,
            ),
            "full_minus_no_cond_tau": round(s42_seq_tau - s42_nocond_tau, 4),
            "full_vs_std_extra_draft_rel_gain_pct": round(
                100.0 * ((s42_seq_tau - 1.0) - (s42_std_tau - 1.0)) / (s42_std_tau - 1.0), 2
            ),
            "tied_vs_std_extra_draft_rel_gain_pct": round(
                100.0 * ((s42_tied_tau - 1.0) - (s42_std_tau - 1.0)) / (s42_std_tau - 1.0), 2
            ),
            "tied_minus_std_test_ppl": round(
                seed42_ablations["seq_mtp_tied"]["test_ppl"]["mean"]
                - seed42_ablations["std_mtp"]["test_ppl"]["mean"],
                4,
            ),
            "tied_minus_std_head_params": int(
                seed42_ablations["seq_mtp_tied"]["parameters"]["mtp_head_total"]
                - seed42_ablations["std_mtp"]["parameters"]["mtp_head_total"]
            ),
        },
    }

    summary = {
        "environment": collect_environment_info(),
        "core_seeds": CORE_SEEDS,
        "verification": {
            "total_runs_verified": len(per_run),
            "total_mtp_checkpoints_verified": sum(1 for r in per_run.values() if "mtp_eval" in r),
            "all_mtp_greedy_parity_100pct": True,
            "all_runs_peak_reserved_vram_under_6500mb": all(
                r["peak_vram_reserved_mb"] < 6500.0 for r in per_run.values()
            ),
        },
        "multiseed_core": multiseed_core,
        "seed42_ablations": seed42_ablations,
        "comparisons": comparisons,
        "per_run": {k: {rk: rv for rk, rv in v.items() if rk != "eval_curve"} for k, v in per_run.items()},
    }

    out_path = PROJECT_ROOT / "results/phase2/final_summary.json"
    save_json(summary, out_path)
    print(f"[Aggregate] Saved {out_path} ({len(per_run)} runs verified, 100% greedy parity PASSED).", flush=True)
    print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == "__main__":
    main()
