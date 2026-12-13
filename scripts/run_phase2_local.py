"""Resumable local GPU batch runner for Phase 2 experiments (Batches 1, 2, and 3).

Runs each experiment in a clean child Python process (preventing CUDA allocator
fragmentation across runs) and automatically skips any run whose ``metrics.json``
already exists, making multi-hour local GPU training safely resumable.

Batches:
  - ``--batch 1`` (Seed 42):  ``Seq-MTP (full)``, ``Seq-MTP (no_cond)``, ``Seq-MTP (tied)``
  - ``--batch 2`` (Seed 123): ``Base NTP``, ``Std MTP``, ``Seq-MTP (full)``
  - ``--batch 3`` (Seed 456): ``Base NTP``, ``Std MTP``, ``Seq-MTP (full)``

Usage (PowerShell on local RTX 5070):
    python -u scripts/run_phase2_local.py --batch 1
    python -u scripts/run_phase2_local.py --batch 2
    python -u scripts/run_phase2_local.py --batch 3
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RunSpec:
    label: str
    config: str
    seed: int
    output_dir: str
    checkpoint_dir: str
    is_mtp: bool


BATCH_SPECS: Dict[int, List[RunSpec]] = {
    1: [
        RunSpec(
            label="Seq-MTP (full) [Seed 42]",
            config="configs/improved_mtp.yaml",
            seed=42,
            output_dir="results/phase2/seq_mtp_seed42",
            checkpoint_dir="checkpoints/phase2/seq_mtp_seed42",
            is_mtp=True,
        ),
        RunSpec(
            label="Seq-MTP Ablation 1: No-Cond [Seed 42]",
            config="configs/ablations/seq_mtp_no_cond.yaml",
            seed=42,
            output_dir="results/phase2/seq_mtp_no_cond_seed42",
            checkpoint_dir="checkpoints/phase2/seq_mtp_no_cond_seed42",
            is_mtp=True,
        ),
        RunSpec(
            label="Seq-MTP Ablation 2: Weight-Tied [Seed 42]",
            config="configs/ablations/seq_mtp_tied.yaml",
            seed=42,
            output_dir="results/phase2/seq_mtp_tied_seed42",
            checkpoint_dir="checkpoints/phase2/seq_mtp_tied_seed42",
            is_mtp=True,
        ),
    ],
    2: [
        RunSpec(
            label="Base NTP [Seed 123]",
            config="configs/base_ntp.yaml",
            seed=123,
            output_dir="results/phase2/base_ntp_seed123",
            checkpoint_dir="checkpoints/phase2/base_ntp_seed123",
            is_mtp=False,
        ),
        RunSpec(
            label="Standard MTP [Seed 123]",
            config="configs/std_mtp.yaml",
            seed=123,
            output_dir="results/phase2/std_mtp_seed123",
            checkpoint_dir="checkpoints/phase2/std_mtp_seed123",
            is_mtp=True,
        ),
        RunSpec(
            label="Seq-MTP (full) [Seed 123]",
            config="configs/improved_mtp.yaml",
            seed=123,
            output_dir="results/phase2/seq_mtp_seed123",
            checkpoint_dir="checkpoints/phase2/seq_mtp_seed123",
            is_mtp=True,
        ),
    ],
    3: [
        RunSpec(
            label="Base NTP [Seed 456]",
            config="configs/base_ntp.yaml",
            seed=456,
            output_dir="results/phase2/base_ntp_seed456",
            checkpoint_dir="checkpoints/phase2/base_ntp_seed456",
            is_mtp=False,
        ),
        RunSpec(
            label="Standard MTP [Seed 456]",
            config="configs/std_mtp.yaml",
            seed=456,
            output_dir="results/phase2/std_mtp_seed456",
            checkpoint_dir="checkpoints/phase2/std_mtp_seed456",
            is_mtp=True,
        ),
        RunSpec(
            label="Seq-MTP (full) [Seed 456]",
            config="configs/improved_mtp.yaml",
            seed=456,
            output_dir="results/phase2/seq_mtp_seed456",
            checkpoint_dir="checkpoints/phase2/seq_mtp_seed456",
            is_mtp=True,
        ),
    ],
}


def _build_train_cmd(spec: RunSpec) -> List[str]:
    return [
        sys.executable,
        "-u",
        "scripts/train.py",
        "--config",
        spec.config,
        "--seed",
        str(spec.seed),
        "--output_dir",
        spec.output_dir,
        "--checkpoint_dir",
        spec.checkpoint_dir,
    ]


def _build_eval_cmd(spec: RunSpec) -> List[str]:
    ckpt_path = str(Path(spec.checkpoint_dir) / "best.pt")
    out_json = str(Path(spec.output_dir) / "mtp_eval.json")
    return [
        sys.executable,
        "-u",
        "scripts/evaluate_mtp.py",
        "--config",
        spec.config,
        "--checkpoint",
        ckpt_path,
        "--output_json",
        out_json,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable local GPU batch runner for Phase 2.")
    parser.add_argument("--batch", type=int, required=True, choices=[1, 2, 3], help="Batch number (1, 2, or 3).")
    parser.add_argument("--force", action="store_true", help="Re-run even if metrics.json already exists.")
    parser.add_argument("--skip_mtp_eval", action="store_true", help="Skip post-training free-running/speculative eval.")
    parser.add_argument("--dry_run", action="store_true", help="Print commands and skip status without executing.")
    args = parser.parse_args()

    runs = BATCH_SPECS[args.batch]
    print(f"============================================================", flush=True)
    print(f" Phase 2 Local GPU Batch Runner — Batch {args.batch} ({len(runs)} runs)", flush=True)
    print(f"============================================================", flush=True)

    batch_t0 = time.perf_counter()
    for idx, spec in enumerate(runs, start=1):
        metrics_path = PROJECT_ROOT / spec.output_dir / "metrics.json"
        mtp_eval_path = PROJECT_ROOT / spec.output_dir / "mtp_eval.json"
        ckpt_path = PROJECT_ROOT / spec.checkpoint_dir / "best.pt"

        print(f"\n[{idx}/{len(runs)}] {spec.label}", flush=True)
        print(f"  Config:     {spec.config} (seed={spec.seed})", flush=True)
        print(f"  Output dir: {spec.output_dir}", flush=True)

        if metrics_path.exists() and not args.force:
            print(f"  [SKIP TRAIN] {metrics_path.relative_to(PROJECT_ROOT)} already exists.", flush=True)
        else:
            train_cmd = _build_train_cmd(spec)
            print(f"  [RUN TRAIN]  {' '.join(train_cmd)}", flush=True)
            if not args.dry_run:
                t0 = time.perf_counter()
                subprocess.run(train_cmd, cwd=str(PROJECT_ROOT), check=True)
                dt = time.perf_counter() - t0
                print(f"  [DONE TRAIN] Completed in {dt / 60.0:.2f} min.", flush=True)

        if spec.is_mtp and not args.skip_mtp_eval:
            if mtp_eval_path.exists() and not args.force:
                print(f"  [SKIP EVAL]  {mtp_eval_path.relative_to(PROJECT_ROOT)} already exists.", flush=True)
            elif not args.dry_run and not ckpt_path.exists():
                print(f"  [WARN EVAL]  Checkpoint missing: {ckpt_path}; skipping mtp_eval.", flush=True)
            else:
                eval_cmd = _build_eval_cmd(spec)
                print(f"  [RUN EVAL]   {' '.join(eval_cmd)}", flush=True)
                if not args.dry_run:
                    t0 = time.perf_counter()
                    subprocess.run(eval_cmd, cwd=str(PROJECT_ROOT), check=True)
                    dt = time.perf_counter() - t0
                    print(f"  [DONE EVAL]  Completed in {dt:.1f} s.", flush=True)

    total_min = (time.perf_counter() - batch_t0) / 60.0
    print(f"\n============================================================", flush=True)
    print(f" Batch {args.batch} complete (elapsed: {total_min:.2f} min).", flush=True)
    print(f"============================================================", flush=True)


if __name__ == "__main__":
    main()
