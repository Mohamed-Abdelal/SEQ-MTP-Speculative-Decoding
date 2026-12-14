"""Standalone anti-leakage MTP & self-speculative decoding evaluator CLI.

Loads a saved checkpoint (``StandardMTPModel`` or ``SeqMTPModel``), runs:
  1. Free-running Head 1..4 evaluation on official WikiText-103 val & test splits
     (zero ground-truth peeking beyond ``x_{\\le t}``; teacher-forced losses logged
     separately as training diagnostics only).
  2. Greedy self-speculative decoding with ``DynamicCache.crop()`` rollback on a
     fixed deterministic WikiText-103 test prompt suite, reporting ``tau in [1.0, 4.0]``,
     per-depth acceptance rates, tokens/sec, and exact greedy parity.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import build_model_from_config
from src.data.wikitext103 import build_dataloaders
from src.evaluation.mtp_eval import (
    benchmark_self_speculative_decoding,
    build_wikitext_test_prompts,
    evaluate_free_running_mtp,
)
from src.utils.reproducibility import (
    collect_environment_info,
    get_device,
    load_yaml,
    resolve_amp_dtype,
    save_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run free-running MTP eval & self-speculative benchmark.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved best.pt checkpoint.")
    parser.add_argument("--output_json", type=str, required=True, help="Output JSON report path.")
    parser.add_argument("--num_prompts", type=int, default=10, help="Number of deterministic WikiText test prompts.")
    parser.add_argument("--prompt_len", type=int, default=128, help="Prompt token length.")
    parser.add_argument("--max_new_tokens", type=int, default=64, help="Tokens generated per prompt.")
    parser.add_argument(
        "--spec_precision",
        type=str,
        default="fp32",
        choices=["fp32", "bf16", "auto"],
        help="Precision for self-speculative decoding benchmark (fp32 guarantees 100%% exact parity).",
    )
    parser.add_argument("--skip_spec", action="store_true", help="Skip self-speculative decoding benchmark.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = get_device()
    amp_dtype, _ = resolve_amp_dtype(cfg["training"].get("precision", "auto"), device=device)

    _, val_loader, test_loader, _ = build_dataloaders(cfg, seed=int(cfg["experiment"]["seed"]))
    model = build_model_from_config(cfg).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"[MTP Eval] Free-running validation on {args.checkpoint} ...", flush=True)
    val_fr = evaluate_free_running_mtp(
        model, val_loader, device=device, amp_dtype=amp_dtype, include_teacher_forced_diag=True
    )
    print(f"[MTP Eval] Free-running test on {args.checkpoint} ...", flush=True)
    test_fr = evaluate_free_running_mtp(
        model, test_loader, device=device, amp_dtype=amp_dtype, include_teacher_forced_diag=True
    )

    spec_report = None
    if not args.skip_spec and int(getattr(model, "num_heads", 1)) > 1:
        test_blocks_path = Path(cfg["data"]["cache_dir"]) / "test_blocks.npy"
        prompts = build_wikitext_test_prompts(
            test_blocks_path=test_blocks_path,
            num_prompts=args.num_prompts,
            prompt_len=args.prompt_len,
        )
        if args.spec_precision == "fp32":
            model = model.float()
            spec_amp = None
        elif args.spec_precision == "bf16":
            spec_amp = torch.bfloat16 if device.type == "cuda" else None
        else:
            spec_amp = amp_dtype

        print(
            f"[MTP Eval] Self-speculative benchmark ({len(prompts)} prompts x {args.max_new_tokens} tok, "
            f"precision={args.spec_precision}) ...",
            flush=True,
        )
        spec_report = benchmark_self_speculative_decoding(
            model=model,
            prompts=prompts,
            device=device,
            max_new_tokens=args.max_new_tokens,
            amp_dtype=spec_amp,
            warmup_prompts=1,
            strict_parity=True,
        )

    report = {
        "config_path": args.config,
        "checkpoint_path": args.checkpoint,
        "checkpoint_step": ckpt.get("step"),
        "seed": ckpt.get("seed", cfg["experiment"]["seed"]),
        "model_config": cfg["model"],
        "parameters": model.count_parameters(),
        "environment": collect_environment_info(),
        "eval_amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "free_running_validation": val_fr,
        "free_running_test": test_fr,
        "self_speculative_decoding": spec_report,
    }
    save_json(report, args.output_json)
    print(f"[MTP Eval] Saved report to {args.output_json}", flush=True)
    summary_view = {
        "val_head1_ppl": val_fr["perplexity"],
        "test_head1_ppl": test_fr["perplexity"],
        "val_fr_mean_future_top1": val_fr.get("free_running_mean_future_top1_accuracy"),
        "test_fr_mean_future_top1": test_fr.get("free_running_mean_future_top1_accuracy"),
        "spec_tau": spec_report["mean_acceptance_length_tau"] if spec_report else None,
        "spec_exact_parity_prompt_rate": spec_report["exact_parity_prompt_rate"] if spec_report else None,
    }
    print(json.dumps(summary_view, indent=2), flush=True)


if __name__ == "__main__":
    main()
