# Code Attribution & AI-Assisted Development Disclosure

In accordance with Section 6 (*Engineering and Academic Rules*) of the AIE417 Final Project specification, this document transparently records the provenance of all code, pretrained assets, paper-inspired methods, and AI assistance used across Phase 1, Phase 2, and Phase 3 (Bonus) of this repository.

## Project Team (Alamein International University — AIE417)
| Team Member | Student ID |
| :--- | :---: |
| **Mohamed Adel Abdelal** | `20100337` |
| **Mohamed Abdelmegeed Mohamed** | `20100221` |
| **Eslam Ali Abouelwafa** | `20100419` |
| **Hessein Ahmed Nassar** | `22100597` |

## 1. Reused Pretrained Models, Datasets & Libraries
- **Pretrained Backbone & Tokenizer:** `HuggingFaceTB/SmolLM2-135M` (Allal et al., `arXiv:2502.02737`), loaded unmodified via Hugging Face `transformers` (`AutoModelForCausalLM`, `AutoTokenizer`).
- **Dataset:** `Salesforce/wikitext` (`wikitext-103-raw-v1`, Hub revision `b08601e04326c79dfdd32d625aee71d232d685c3`; Merity et al., 2017), downloaded verbatim from the Hugging Face Hub using `huggingface_hub` and read via `pyarrow.parquet`.
- **Core Frameworks:** PyTorch (`torch`), Hugging Face (`transformers`, `tokenizers`, `huggingface_hub`), NumPy, PyArrow, Pandas, PyYAML, Matplotlib, Streamlit, PyMuPDF, and Pytest.

## 2. Research Methods Adapted from Literature (Implemented from Scratch in PyTorch)
Every model architecture, loss, and speculative decoder is implemented from scratch in clean PyTorch rather than copied from external codebases, following the mathematical formulations in:
- **Standard Parallel MTP (Phase 1 — `src/models/standard_mtp.py`, `src/models/mtp_blocks.py`):** Parallel $k$-head multi-token prediction with shared tied unembedding and sequential checkpointed head loss, adapted from Gloeckle et al. (ICML 2024, `arXiv:2404.19737`) and Cai et al. (Medusa, ICML 2024, `arXiv:2401.10774`).
- **Causal Sequential MTP / `Seq-MTP` (Phase 2 — `src/models/improved_mtp.py`):** Causal sequential MTP chain fusing `RMSNorm(h_t^(i-1))` with `RMSNorm(Emb(x_{t+i-1}))` into our locked `MTPResidualBlock` (supporting `full`, parameter-matched `no_cond`, and recurrent `tied` modes), adapted from DeepSeek-AI (DeepSeek-V3, `arXiv:2412.19437`) and Li et al. (EAGLE, ICML 2024, `arXiv:2401.15077`).
- **Greedy Self-Speculative Decoding with KV-Cache Rollback (Phase 2 — `src/evaluation/mtp_eval.py`):** Draft-and-verify decoding using `transformers` 5.3 `DynamicCache.crop()` rollback with exact greedy parity verification, adapted from Leviathan et al. (ICML 2023, `arXiv:2211.17192`), Chen et al. (`arXiv:2302.01318`), and Stern et al. (NeurIPS 2018, `arXiv:1811.03115`).
- **Bonus Inference Acceleration (Phase 3 — `src/bonus/prompt_lookup.py`, `src/bonus/prompts.py`, `src/bonus/demo_tab.py`):** Pure-PyTorch from-scratch Prompt Lookup / N-Gram Assisted Speculative Decoding with `DynamicCache.crop()` rollback strictly on `BaseNTPModel` (zero MTP heads, zero Hugging Face `prompt_lookup_num_tokens` flag), adapted from Saxena (2023, *Prompt Lookup Decoding*), Leviathan et al. (ICML 2023, `arXiv:2211.17192`), Chen et al. (`arXiv:2302.01318`), and Fu et al. (ICML 2024, `arXiv:2402.02057`).

## 3. Original Project Engineering (Phase 1 & Phase 2)
The following components were authored specifically for this project:
- **Deterministic Data & Manifest Pipeline:** Article-boundary `<eos>` tokenization, block packing, and SHA-256 manifest logger (`src/data/wikitext103.py`, `scripts/prepare_data.py`).
- **Shared Losses, Masking & Models:** Shifted fp32 cross-entropy with explicit pair and cumulative causal chain valid-position masking $v_{b,t}^{(i)} = \prod_{j=0}^{i} m_{b,t+j}$ (`src/models/losses.py`), Base NTP wrapper with no double-norm on Head 1 (`src/models/base_ntp.py`), and deduplicated tied-weight parameter accounting.
- **Unified Training & Resumable Local Batch Runner:** Step-budget trainer with auto `bf16`/`fp16` precision, CUDA assertions, and peak VRAM/wall-clock telemetry (`src/training/trainer.py`, `src/utils/reproducibility.py`, `scripts/train.py`, `scripts/run_phase2_local.py`).
- **Anti-Leakage Evaluation & Programmatic Reporting:** Unified Head-1 evaluator (`src/evaluation/evaluator.py`), zero-leakage free-running & self-speculative evaluator (`src/evaluation/mtp_eval.py`, `scripts/evaluate_mtp.py`, `scripts/collect_tf_diag.py`), programmatic 3-seed aggregator (`scripts/aggregate_phase2.py`), 300-DPI PNG + vector PDF plotting scripts (`scripts/make_phase1_plots.py`, `scripts/make_phase1_diagrams.py`, `scripts/make_phase2_plots.py`), and auto-generated IEEEtran LaTeX table exporter (`scripts/export_latex_tables.py`).
- **Automated Verification Suite (39/39 `pytest`):** `tests/test_base_ntp.py`, `tests/test_mtp.py`, `tests/test_improved_mtp.py`, and `tests/test_bonus_pld.py`.
- **Interactive Live 3-Model + Bonus Demo & Reports:** VRAM-safe single-active-GPU Streamlit comparison, live speculative race, and Tab 4 Prompt Lookup Decoding benchmark/race (`demo/app.py`, `demo/engine.py`, `src/bonus/demo_tab.py`, `scripts/benchmark_bonus_pld.py`, `scripts/smoke_demo.py`), final 6-body-page IEEE paper (`paper/main.tex` -> `paper/main.pdf`), Bonus report (`results/bonus/bonus_report.md`), and oral defense guide (`docs/DISCUSSION2_PREP.md`).

## 4. AI-Assisted Development Disclosure
- **Tool Used:** Google Antigravity (AI coding assistant) was used collaboratively for software architecture planning, code scaffolding, unit test authoring, plotting/table scripts, Streamlit UI scaffolding, LaTeX formatting, and documentation drafting.
- **Human Verification & Empirical Integrity:** All architectural decisions, fairness controls, hyperparameter locks, local GPU training executions (all 11 runs on our local RTX 5070 Laptop GPU), and phase gates (2A -> 2B -> 2C) were explicitly reviewed and approved by the team. **Zero metrics, timings, tables, or plots are fabricated or estimated** — every empirical number in this repository, `demo/app.py`, and `paper/main.pdf` is generated programmatically from saved GPU run logs.
