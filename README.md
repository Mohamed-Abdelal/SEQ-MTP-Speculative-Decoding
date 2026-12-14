# AIE417 — Multi-Token Prediction (MTP) & Causal Sequential MTP (`Seq-MTP`)

Controlled multi-seed PyTorch implementation, 30-test verification suite, parameter-controlled ablation study, IEEE research paper, and interactive live 3-model Streamlit demo for **AIE417: Selected Topics in AI** (*Multi-Token Prediction Implementation and Student-Designed Model Improvement*).

> **Current Milestone — Phase 2 & Optional Bonus (+5 Marks) Complete:**  
> Matched 3-seed comparison (`42, 123, 456`) of **Base NTP ($k=1$)** vs. **Standard Parallel MTP ($k=4$)** vs. **Causal Sequential MTP (`Seq-MTP`, $k=4$)** plus two Seed-42 controlled ablations (**`No-Cond`** and **`Weight-Tied`**) on **`HuggingFaceTB/SmolLM2-135M`** and locked **`WikiText-103-raw-v1`** splits (`800` optimizer steps / `6,553,600` single-pass tokens, `bf16` on RTX 5070 8 GB — T4-feasible, peak reserved VRAM `<= 6,116 MB`), **PLUS** from-scratch pure-PyTorch **Prompt Lookup / N-Gram Speculative Decoding** on Base NTP (**`4.11×`** extractive speedup, **`2.24×`** overall speedup, `+0.0 MB` extra reserved VRAM, `100%` exact greedy parity).

### Project Team (AIE417 — Alamein International University)

| Team Member | Student ID |
| :--- | :---: |
| **Mohamed Adel Abdelal** | `20100337` |
| **Mohamed Abdelmegeed Mohamed** | `20100221` |
| **Eslam Ali Abouelwafa** | `20100419` |
| **Hessein Ahmed Nassar** | `22100597` |

---

## 1. Headline Phase 2 Results (`results/phase2/final_summary.json`)

### 1.1 Controlled Three-Model Comparison (3-Seed Mean ± Std, Seeds `42, 123, 456`)

| Model | Total Params | Val PPL (H1) | Test Loss / PPL (H1) | Test Top-1 (H1) | Train Time (min) | Peak VRAM Res. (MB) | FR Future Top-1 ($i=2..4$) | Self-Spec. $\tau$ (Speedup) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base NTP ($k=1$)** | `134,515,008` | `17.17 ± 0.007` | **`2.8018 / 16.47 ± 0.004`** | **`45.41 ± 0.01%`** | `16.05 ± 3.26` | `5,356` | — | `1.000` (`1.00×`) |
| **Standard MTP ($k=4$)** | `136,509,120` | `18.18 ± 0.009` | `2.8612 / 17.48 ± 0.005` | `44.61 ± 0.01%` | `20.02 ± 4.00` | `5,714` | `11.90 ± 0.02%` | `1.288 ± 0.006` (`1.33×`) |
| **Seq-MTP (Full, $k=4$)** | `138,503,232` | `17.28 ± 0.002` | `2.8078 / 16.57 ± 0.001` | `45.30 ± 0.00%` | `21.75 ± 0.43` | `6,116` | `10.56 ± 0.07%` | **`1.467 ± 0.031`** (**`1.48×`**) |

- **90.2% Head-1 Perplexity Gap Recovery:** `Seq-MTP` lowers Test PPL by **`−0.9101`** vs. Standard MTP (`17.48 -> 16.57`), nearly matching Base NTP (`16.47`).
- **+62.1% More Accepted Draft Tokens (100% Exact Greedy Parity):** Mean $\tau$ rises from `1.288` to **`1.467`** across 3 seeds (`1.48×` wall-clock speedup; `100%` token-for-token greedy parity verified across all `8/8` evaluated MTP checkpoints).

### 1.2 Seed-42 Parameter-Controlled Ablation Study

| Variant (Seed 42) | MTP Head Params (+% Base) | Val PPL | Test PPL | Test H1 Top-1 | FR Future Top-1 ($i=2..4$) | TF Future Top-1* (Diag. ONLY) | Self-Spec. $\tau$ | Speedup (100% Parity) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base NTP ($k=1$)** | `0 (+0.00%)` | `17.16` | **`16.47`** | **`45.40%`** | — | — | `1.0000` | `1.00×` |
| **Standard MTP (Parallel)** | `1,994,112 (+1.48%)` | `18.17` | `17.48` | `44.61%` | `11.89%` | `11.89%` | `1.2939` | `1.43×` |
| **Seq-MTP (Full)** | `3,988,224 (+2.96%)` | `17.27` | `16.57` | `45.30%` | `10.48%` | `23.20%` | `1.5012` | **`1.60×`** |
| **Ablation 1: No-Cond** | `3,988,224 (+2.96%)` | `17.38` | `16.68` | `45.23%` | `12.82%` | `12.82%` | `1.3707` | `1.39×` |
| **Ablation 2: Weight-Tied** | `1,329,408 (+0.99%)` | `17.27` | `16.57` | `45.30%` | `9.95%` | `22.50%` | **`1.5351`** | `1.48×` |

*\*Teacher-Forced (TF) Future Top-1 feeds ground-truth $x_{t+i-1}$ and is logged strictly as a training diagnostic to quantify exposure bias.*

### 1.3 Programmatic Phase 2 Figures

| 3-Seed Core Comparison | Seed-42 Controlled Ablations |
| :---: | :---: |
| ![3-Seed Comparison](results/phase2/figures/fig1_multiseed_comparison.png) | ![Ablation Isolation](results/phase2/figures/fig2_ablation_isolation.png) |
| **Per-Depth Acceptance & Exposure-Bias Gap** | **Learning Curves, Peak VRAM & Throughput** |
| ![Horizon & Acceptance](results/phase2/figures/fig3_horizon_and_acceptance.png) | ![Curves & Compute](results/phase2/figures/fig4_val_curves_and_compute.png) |

### 1.4 Optional Bonus (+5 Marks): From-Scratch Prompt Lookup Decoding (`results/bonus/bonus_benchmark.json`)

Implemented strictly from scratch in pure PyTorch (`src/bonus/prompt_lookup.py`) on **`BaseNTPModel`** (`checkpoints/phase1/base_ntp_seed42/best.pt`, **zero MTP heads**, **zero HF `prompt_lookup_num_tokens` flag**), verified on 16 deterministic WikiText-103 test prompts (`1,024` generated tokens, `fp32` greedy, 2 untimed CUDA warmups; full report in [results/bonus/bonus_report.md](results/bonus/bonus_report.md)):

| Workload Suite (`BaseNTPModel`, Zero MTP Heads) | Std Latency (s) | PLD Latency (s) | Std (tok/s) | PLD (tok/s) | **Measured Speedup** | N-Gram Hit | Mean $\tau_{\text{PLD}}$ | Peak VRAM Alloc/Res (MB) | **Greedy Parity** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Suite A — Context-Grounded / Extractive (8 prompts)** | `55.69` | **`13.57`** | `9.19` | **`37.74`** | **`4.11×`** | `79.66%` | **`4.27`** | `540.9 / 550.0` | **`100%` (8/8)** |
| **Suite B — Open-Ended Continuation (8 prompts)** | `49.68` | **`33.38`** | `10.31` | **`15.34`** | **`1.49×`** | `26.30%` | **`1.54`** | `539.5 / 546.0` | **`100%` (8/8)** |
| **Overall (16 prompts, 1,024 tokens)** | **`105.38`** | **`46.95`** | **`9.72`** | **`21.81`** | **`2.24×`** | **`40.45%`** | **`2.27`** | **`540.9 / 550.0` (`+0.0` res)** | **`100%` (16/16)** |

![Bonus Prompt Lookup Benchmark](results/bonus/figures/fig_bonus_pld_benchmark.png)

---

## 2. Architecture & Anti-Leakage Design

```mermaid
flowchart LR
    IN["Input IDs x_0..x_{L-1}"] --> TRUNK["Shared SmolLM2-135M Trunk\n30 Layers, d=576 (Final RMSNorm)"]
    TRUNK --> H1["h_t^(1) -> Direct W_U\n(NO Double-Norm) -> z^(1)"]
    H1 --> S2["SeqMTPStage_2\nW_proj([RMSNorm(h^(1)); RMSNorm(Emb(x_{t+1}))])\n-> Locked MTPResidualBlock -> h_t^(2) -> W_U"]
    S2 --> S3["SeqMTPStage_3 -> h_t^(3) -> W_U"]
    S3 --> S4["SeqMTPStage_4 -> h_t^(4) -> W_U"]
```

- **Strict Causality & Cumulative Masking (`src/models/losses.py`):** $v_{b,t}^{(i)} = \prod_{j=0}^{i} m_{b,t+j}$ guarantees tail positions ($t+i \ge L$) and padded sources/intermediates/targets contribute exact `0.0` loss and `0.0` gradient.
- **Zero-Leakage Free-Running & Self-Speculative Eval (`src/evaluation/mtp_eval.py`):** Free-running evaluation feeds each depth the model's own greedy $\hat{x}_{t+i-1} = \arg\max z_t^{(i-1)}$; greedy self-speculative decoding verifies $k=4$ draft tokens in parallel with `transformers` 5.3 `DynamicCache.crop()` rollback and asserts `100%` exact greedy parity.

---

## 3. Repository Structure

```text
.
├── configs/
│   ├── base_ntp.yaml                   # Locked Base NTP (k=1) 800-step config
│   ├── std_mtp.yaml                    # Locked Standard Parallel MTP (k=4) config
│   ├── improved_mtp.yaml               # Locked Seq-MTP (full) config
│   ├── bonus_pld.yaml                  # Phase 3 Bonus Prompt Lookup Decoding config
│   └── ablations/
│       ├── seq_mtp_no_cond.yaml        # Ablation 1: Parameter-matched No-Cond (3.99M head params)
│       └── seq_mtp_tied.yaml           # Ablation 2: Weight-Tied Recurrent (1.33M head params)
├── src/
│   ├── data/wikitext103.py             # Deterministic WikiText-103-raw-v1 pipeline + SHA-256 manifest
│   ├── models/
│   │   ├── losses.py                   # Shifted masked fp32 CE + cumulative chain valid mask
│   │   ├── mtp_blocks.py               # Shared locked MTPResidualBlock
│   │   ├── base_ntp.py                 # BaseNTPModel (no double-norm on Head 1)
│   │   ├── standard_mtp.py             # StandardMTPModel (k=4, checkpointed sequential head loss)
│   │   └── improved_mtp.py             # SeqMTPModel (full / no_cond / tied)
│   ├── training/trainer.py             # Unified step-budget trainer + VRAM/time telemetry
│   ├── evaluation/
│   │   ├── evaluator.py                # Unified Head-1 & free-running per-head evaluator
│   │   └── mtp_eval.py                 # Anti-leakage free-running & DynamicCache self-speculative eval
│   ├── bonus/
│   │   ├── prompt_lookup.py            # Pure-PyTorch from-scratch Prompt Lookup Decoder (non-MTP)
│   │   ├── prompts.py                  # Deterministic Suite A (Extractive) & Suite B (Open-Ended)
│   │   └── demo_tab.py                 # Live Streamlit Tab 4 (Bonus benchmark & live race)
│   └── utils/reproducibility.py        # Seeding, auto bf16/fp16 resolution, environment logging
├── demo/
│   ├── app.py                          # Interactive 3-model + Bonus Streamlit demo (8 GB VRAM safe)
│   └── engine.py                       # Single-active-GPU checkpoint manager & live race tracer
├── tests/
│   ├── test_base_ntp.py                # Base NTP parity & padding masking tests (2 tests)
│   ├── test_mtp.py                     # Standard MTP shifting, masking, grad & parity tests (7 tests)
│   ├── test_improved_mtp.py            # Seq-MTP leakage, chain mask, grad, params & spec parity (21 tests)
│   └── test_bonus_pld.py               # Bonus n-gram lookup, KV rollback & lossless parity (9 tests)
├── scripts/
│   ├── prepare_data.py                 # Build fixed splits, cache SmolLM2-135M, write data_manifest.json
│   ├── train.py                        # Unified CLI training entrypoint
│   ├── evaluate.py / evaluate_mtp.py   # Standalone Head-1 & anti-leakage MTP/speculative evaluators
│   ├── run_phase2_local.py             # Resumable local GPU batch runner (--batch 1 / 2 / 3)
│   ├── collect_tf_diag.py              # Teacher-forced Top-1 diagnostic collector
│   ├── aggregate_phase2.py             # Programmatic 3-seed & ablation aggregator -> final_summary.json
│   ├── make_phase2_plots.py            # Programmatic 300-DPI PNG + vector PDF Phase 2 plots
│   ├── export_latex_tables.py          # Auto-generated IEEEtran LaTeX tables -> paper/tables/
│   ├── benchmark_bonus_pld.py          # Fair Dual-Suite Bonus benchmark & figure generator
│   └── smoke_demo.py                   # Fast (<50 s) live GPU verification for demo/app.py + Tab 4
├── results/
│   ├── data_manifest.json              # Exact HF revision, split counts & SHA-256 hashes
│   ├── phase1/                         # Phase 1 logs, comparison JSON & figures
│   ├── phase2/
│   │   ├── final_summary.json          # Master programmatic 3-seed & ablation aggregation
│   │   ├── figures/                    # fig1..fig4 (.png & vector .pdf)
│   │   └── *_seed{42,123,456}/         # Per-run metrics.json, mtp_eval.json, train/eval CSVs
│   └── bonus/
│       ├── bonus_benchmark.json        # Dual-Suite Bonus benchmark JSON (16 prompts, 1,024 tokens)
│       ├── bonus_report.md             # Full Bonus algorithm, results & workload trade-off analysis
│       └── figures/                    # fig_bonus_pld_benchmark (.png & vector .pdf)
├── paper/
│   ├── main.pdf / main.tex             # Final compiled IEEE two-column research paper (6 body pp + refs)
│   ├── tables/                         # Auto-generated tab_main_3model, tab_ablations, tab_per_head_detail
│   ├── phase1_draft.pdf / .tex         # Phase 1 checkpoint draft
│   └── references.bib                  # Verified BibTeX bibliography
└── docs/
    ├── AI_DISCLOSURE.md                # Full code attribution & AI-assisted development disclosure
    └── DISCUSSION2_PREP.md             # 4-member oral defense script & Q&A bank
```

---

## 4. Verification, Demo & Reproduction Commands

### Quick Verification & Live Demo (`100% Offline`)
```powershell
# 1. Run full automated verification suite (39/39 pytest PASSED)
python -u -m pytest -v

# 2. Run fast (<50s) GPU smoke test for the live Streamlit demo (including Bonus Tab 4)
python -u scripts/smoke_demo.py

# 3. Launch the interactive 3-model + Bonus Streamlit demo
streamlit run demo/app.py

# 4. Reproduce the full Dual-Suite Phase 3 Bonus benchmark & figure
python -u scripts/benchmark_bonus_pld.py
```

### Full End-to-End Phase 1 + Phase 2 Reproduction
```powershell
# 1. Install dependencies & prepare locked WikiText-103 splits + SmolLM2-135M cache
pip install -r requirements.txt
python -u scripts/prepare_data.py --config configs/base_ntp.yaml --cache_model

# 2. Train Phase 1 Seed-42 baselines (Base NTP & Standard MTP)
python -u scripts/train.py --config configs/base_ntp.yaml --summary_copy results/phase1/base_ntp_metrics.json
python -u scripts/train.py --config configs/std_mtp.yaml --summary_copy results/phase1/std_mtp_metrics.json
python -u scripts/evaluate_mtp.py --config configs/std_mtp.yaml --checkpoint checkpoints/phase1/std_mtp_seed42/best.pt --output_json results/phase2/std_mtp_seed42/mtp_eval.json

# 3. Run resumable Phase 2 local GPU batches (Batches 1, 2, 3)
python -u scripts/run_phase2_local.py --batch 1
python -u scripts/run_phase2_local.py --batch 2
python -u scripts/run_phase2_local.py --batch 3

# 4. Programmatically aggregate multi-seed metrics, figures, and IEEE LaTeX tables
python -u scripts/aggregate_phase2.py
python -u scripts/make_phase2_plots.py
python -u scripts/export_latex_tables.py
```

---

## 5. Academic Integrity & Attribution
See [docs/AI_DISCLOSURE.md](docs/AI_DISCLOSURE.md) for full provenance of reused pretrained assets, literature-adapted PyTorch modules, original engineering scripts, and AI-assisted development disclosure. All tables, plots, and numbers in `paper/main.pdf` are generated programmatically from saved GPU logs with zero fabricated values.
