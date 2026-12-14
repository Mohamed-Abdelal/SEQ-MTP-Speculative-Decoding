# AIE417 — Discussion 2 Oral Defense & Live Demo Preparation Guide

This guide structures a balanced **4-member Discussion 2 presentation (~9–10 minutes including live Streamlit demo)** and prepares every team member to defend any mathematical, implementation, or experimental question individually.

---

## 1. Team Presentation Script (~9.5 Minutes Total)

### Member 1 — Problem, Experimental Controls & Phase 1 Baseline (~2.0 min)
- **Hook:** Autoregressive NTP optimizes only $P(x_{t+1} \mid x_{\le t})$. Standard Parallel MTP ($k=4$) forecasts $x_{t+1 \dots t+4}$ simultaneously from one trunk hidden state $h_t$, enabling KV-cache-free self-speculative drafting.
- **Locked Fairness Controls (`results/data_manifest.json`):**
  - `SmolLM2-135M` (`134,515,008` deduplicated tied params, $d=576$), locked `WikiText-103-raw-v1` (Hub rev `b08601e0`, SHA-256 verified), 800 steps × 8,192 tok = 6.55M single-pass tokens, 3 random seeds (`42, 123, 456`), RTX 5070 8 GB `bf16` (T4-feasible, peak reserved VRAM $\le 6,116$ MB).
  - No double-norm on Head 1 guarantees identical Step-0 validation PPL (`21.9479`) across all 5 model variants.
- **Phase 1 Empirical Bottleneck (Why Phase 2 Was Needed):**
  - Standard Parallel MTP degraded Head-1 Test PPL by **`+1.01`** (`17.48` vs. `16.47`) and suffered an **82% relative Top-1 accuracy collapse** across horizons (`44.61% -> 17.15% -> 10.58% -> 7.93%`) due to multi-modal feature uncertainty.

### Member 2 — `Seq-MTP` Design, Strict Causality & 30/30 Verification (~2.25 min)
- **What Changed and Why (`src/models/improved_mtp.py`):**
  - Instead of 3 independent parallel heads branching from $h_t$, `Seq-MTP` chains depths $i \in \{2,3,4\}$ sequentially:
    $$u_t^{(i)} = W_{\text{proj},i}\big([\text{RMSNorm}(h_t^{(i-1)});\; \text{RMSNorm}(\text{Emb}(x_{t+i-1}))]\big), \quad h_t^{(i)} = \text{MTPResidualBlock}_i(u_t^{(i)}).$$
  - Reuses the **exact locked `MTPResidualBlock`** from Standard MTP (zero extra post-block `RMSNorm`, KV-cache-free heads).
- **Zero-Leakage & Masking Guarantees (`src/models/losses.py`, `tests/test_improved_mtp.py`):**
  - Enforces cumulative chain mask $v_{b,t}^{(i)} = \prod_{j=0}^{i} m_{b,t+j}$ (tail + right/internal padding -> `-100`).
  - Memory-safe non-reentrant checkpointed sequential head loss (`use_reentrant=False`) keeps peak allocated VRAM at `5,291 MB` (`+76 MB` over Standard MTP).
  - **30/30 `pytest` unit tests** verify bit-identical invariance to perturbing $x_{t+i}$, sensitivity to $x_{t+i-1}$ in `full`/`tied` vs. bit-invariance in `no_cond`, exact checkpointed=plain gradients, and `100%` self-speculative greedy parity.
- **Two Controlled Ablations:**
  - **Ablation 1 (`No-Cond`):** Exact integer parameter match to `Full` (`138,503,232`), zeroing out $\text{Emb}(x_{t+i-1})$.
  - **Ablation 2 (`Weight-Tied`):** Shares ONE `(W_proj, MTPResidualBlock)` across $i=2,3,4$ (`1,329,408` head params — `664,704` **fewer** than Standard MTP!).

### Member 3 — 3-Seed Results, Ablation Proof & Exposure-Bias Discovery (~2.5 min)
- **Show Tab 1 of `demo/app.py` (or Figs. 1–4 from `paper/main.pdf`):**
- **3-Seed Core Comparison (`results/phase2/final_summary.json`):**
  - **Head-1 Test PPL:** `Base NTP = 16.47 ± 0.004`, `Std MTP = 17.48 ± 0.005`, **`Seq-MTP = 16.57 ± 0.001`** -> recovers **`-0.91 PPL`** (**90.2% of the MTP degradation gap closed!**) and `+0.69 pp` Head-1 Top-1 (`44.61% -> 45.30%`).
  - **Self-Speculative Decoding ($\tau$, 100% Exact Greedy Parity across 8/8 checkpoints):** `Std MTP = 1.288 ± 0.006` (`1.33×`) vs. **`Seq-MTP = 1.467 ± 0.031`** (`1.48×`) -> **`+62.1%` more accepted draft tokens per step** (Depth 2: `23.9% -> 32.5%`, Depth 3: `3.9% -> 10.4%`, Depth 4: `1.0% -> 3.9%`).
- **Mechanism > Parameters (Seed-42 Ablations):**
  - `No-Cond` (same `3.99M` head params as `Full`) drops $\tau$ from `1.5012 -> 1.3707` (`-0.1305`) and worsens PPL (`16.57 -> 16.68`).
  - **`Weight-Tied`** (`1.33M` head params — **33% fewer** than Standard MTP!) achieves the **best overall balance**: Test PPL `16.57` and **highest $\tau = 1.5351$** (`+82.1%` more accepted draft tokens than Standard MTP on Seed 42) because sharing one stage gives 3× gradient updates per step, acting as a strong regularizer under 800 steps.
- **Exposure-Bias Trade-Off (The Scientific Insight):**
  - Teacher-Forced diagnostic Top-1 (`23.26%`) vs. Free-Running GT Top-1 (`10.56%`, `-16.5 pp` gap at $t+4$), whereas `No-Cond` scores `12.82%` on GT (zero exposure bias) yet much lower $\tau$ (`1.371`).
  - Explain clearly: when Head 1 picks a plausible alternative token $\hat{x}_{t+1} \neq x_{t+1}$ (~55% of tokens), `Seq-MTP` coherently continues *its own* $\hat{x}_{t+1}$, which hurts human ground-truth string match while directly maximizing self-consistent verification $\tau$!

### Member 4 — Live Streamlit Demo + Limitations & Honest Engineering Lessons (~2.5 min)
- **Live Demo (`streamlit run demo/app.py`):**
  1. Show **Tab 1** KPI cards & 3-seed tables briefly.
  2. Switch to **Tab 2 (Live Multi-Horizon Inspector)**: pick a WikiText-103 test excerpt, run all 4 models (`Base NTP`, `Std MTP`, `Seq-MTP Full`, `Seq-MTP Tied`), highlight how `Seq-MTP` drafts coherent multi-word phrases while peak demo VRAM stays `< 1.5 GB` via 1-model-at-a-time GPU offloading.
  3. Switch to **Tab 3 (Live Self-Speculative Race)**: race `Std MTP` vs. `Seq-MTP Full` vs. `Seq-MTP Tied` on 32 tokens, point out the green accepted draft chains, higher live $\tau$, speedup, and the **`100% EXACT GREEDY PARITY`** badges!
- **Transparent Limitations & Negative Observations:**
  - Residual `+0.10` Test PPL gap vs. Base NTP (`16.57` vs `16.47`) at 135M scale.
  - Lower free-running GT future accuracy (`10.56%` vs `11.90%` / `12.82%`) from pure teacher-forced training exposure bias.
  - Real `bf16` vs. `fp32` speculative parity engineering lesson + laptop thermal throttling variance (`±3.26–4.00m` wall time vs. `±0.001–0.005` PPL).

---

## 2. High-Probability Professor Q&A Bank

**Q1: How do you prove the improvement comes from causal token conditioning and not simply from adding 2M extra parameters (`3.99M` vs. `1.99M`)?**
> Two independent ablations answer this decisively: (1) **Ablation 1 (`No-Cond`)** has the *exact same* `138,503,232` parameters and sequential depth as `Seq-MTP (Full)` to the single integer, only zeroing out the $\text{Emb}(x_{t+i-1})$ slice—and its acceptance length $\tau$ drops sharply from `1.5012` to `1.3707` while Test PPL degrades from `16.57` to `16.68`. (2) **Ablation 2 (`Weight-Tied`)** uses only `1,329,408` auxiliary head parameters—**664,704 FEWER than Standard MTP (`1,994,112`)**—yet achieves the highest $\tau = 1.5351$ and lowest MTP Test PPL (`16.57`). That proves mechanism beats parameter count.

**Q2: Wait—why did `Seq-MTP` score LOWER than `Standard MTP` and `No-Cond` on Free-Running Future Top-1 (`10.56%` vs. `11.90%` vs. `12.82%`), yet MUCH HIGHER on Self-Speculative $\tau$ (`1.467` / `1.535` vs. `1.288` / `1.371`)?**
> This is the classic **exposure-bias vs. self-consistency trade-off**. On WikiText-103, Head 1 matches the human ground-truth token $x_{t+1}$ only ~45.3% of the time; on the other ~54.7% of positions, the model chooses a different valid word $\hat{x}_{t+1} \neq x_{t+1}$. `Seq-MTP` conditions Head 2 on $\hat{x}_{t+1}$ and predicts the natural continuation of *its own* chosen token $\hat{x}_{t+1}$—so against the *human* text $x_{t+2}, x_{t+3}, x_{t+4}$ it diverges (compounding exposure bias: `23.26%` teacher-forced $\to$ `10.56%` free-running). In contrast, during self-speculative decoding, the verifier IS the model itself conditioned on $\hat{x}_{t+1}$—so `Seq-MTP`'s conditional alignment with its own prefix directly boosts accepted draft tokens by `+62.1%` (`Full`) to `+82.1%` (`Tied`). `No-Cond` ignores $\hat{x}_{t+1}$, so it has 0% exposure bias against human text (`12.82%` both TF & FR), but cannot track the model's own trajectory during generation.

**Q3: Why did `Seq-MTP` recover 90.2% of Standard MTP's Head-1 PPL penalty (`17.48 -> 16.57`) without changing Head 1 at all?**
> In Standard Parallel MTP, heads 2–4 must predict $x_{t+2 \dots t+4}$ solely from the shared $d=576$ trunk vector $h_t$, forcing backpropagation to cram high-entropy multi-step information into $h_t$ and distorting Head-1 representations (trunk capacity contention). In `Seq-MTP`, conditioning depth $i$ on $\text{Emb}(x_{t+i-1})$ and routing sequentially through `SeqMTPStage` offloads local token-to-token transitions onto the conditioning embedding and auxiliary block, drastically lowering auxiliary-head CE loss (`5.01–5.38` vs. `5.48–6.61` in Standard MTP) and reducing destructive gradient interference on the trunk.

**Q4: Why did `Weight-Tied` (`1.33M` params) beat `Full` (`3.99M` params) on $\tau$ (`1.5351` vs. `1.5012`)?**
> Under our fixed 800-step (6.55M-token) fine-tuning budget, `Full` splits its auxiliary updates across 3 separate stages (`stage_2`, `stage_3`, `stage_4`), where `stage_4` receives only weight $\tilde{w}_4 = 0.0667$. `Weight-Tied` shares one single transition operator $(h^{(i-1)}, \text{Emb}(x_{t+i-1})) \mapsto h^{(i)}$ across all three depths, giving it **3× more gradient signal per step** (`0.2667 + 0.1333 + 0.0667 = 0.4667` combined weight) and acting as a strong inductive regularizer for one-step latent rollouts. At larger data budgets (billions of tokens), per-depth capacity in `Full` would likely overtake `Tied`, but at 6.55M tokens weight sharing wins cleanly.

**Q5: How does your self-speculative decoder guarantee 100% lossless greedy output, and how does `DynamicCache` rollback work?**
> At committed prefix length $S$ (KV cache length $S$), Head 1 yields the already-verified greedy token $d_1$, and heads 2–4 draft $(d_2, d_3, d_4)$. One parallel backbone pass processes $[d_1, d_2, d_3, d_4]$, appending 4 KV entries (length $S+4$) and outputting exact target Head-1 greedy predictions $[v_0, v_1, v_2, v_3]$. We find the longest prefix $n_{\text{spec}} \in \{0,1,2,3\}$ where $d_{j+2} == v_j$, commit $a = 1 + n_{\text{spec}} \in \{1,2,3,4\}$ tokens, and call `cache.crop(S + a)` (`transformers` 5.3 `DynamicCache`), which slices every layer's key/value tensors cleanly back to length $S+a$. The target hidden state at index $a-1$ and its already-computed $v_{a-1}$ seed the next round with zero wasted passes. Every emitted token is mathematically identical to standard greedy Head-1 decoding.

**Q6: Why did you run self-speculative verification in `fp32` instead of `bf16`?**
> During Phase 2A GPU testing on `std_mtp_seed42/best.pt`, we discovered two facts: (1) under `bf16`, cuBLAS uses slightly different kernels for 1-token vs. 4-token matrix multiplications, causing rare 1-ULP argmax tie-break flips (`4/5` prompts matched in `bf16` vs. `5/5` in `fp32`); and (2) at batch size 1 on a 135M model, `fp32` actually ran *faster* than `bf16` autocast (`11.85` vs. `10.32 tok/s`) because per-token Python autocast dispatch overhead outweighed tensor-core savings. Locking `fp32` (`model.float()`) gave us **100.0% exact parity across all 8 MTP checkpoints** and higher throughput.

**Q7: Why does training wall-clock time have large standard deviation (`±3.26m` / `±4.00m`) while Test PPL has `±0.001–0.005`?**
> Seed 42 `Base NTP` (`12.50m`) and `Standard MTP` (`15.41m`) ran individually on a cold laptop GPU in Phase 1, whereas Seeds 123 and 456 ran back-to-back in sustained multi-hour overnight batches on our RTX 5070 Laptop GPU, causing clock throttling (`16.74–18.91m` and `22.20–22.47m`). Importantly, all deterministic metrics—loss, PPL, Top-1 accuracy, and peak VRAM (`5,356 / 5,714 / 6,116 MB`, `±0.0 MB` std)—remained completely invariant across seeds.

**Q8: How did you prevent future-token leakage in `Seq-MTP` during training and evaluation?**
> Three layers of defense: (1) In training, depth $i$ receives ONLY $h_t^{(i-1)}$ and $\text{Emb}(x_{t+i-1})$ (never $x_{t+i}$), with cumulative valid mask $v_{b,t}^{(i)} = \prod_{j=0}^{i} m_{b,t+j}$ excluding tails and any padded intermediate token; (2) In `tests/test_improved_mtp.py`, automated unit tests perturb $x_{t+i:}$ and assert `torch.equal` (bit-identical logits) on $z_t^{(i)}$ across all 3 modes; (3) In evaluation (`src/evaluation/mtp_eval.py`), free-running accuracy and self-speculative $\tau$ NEVER read ground-truth $x_{t+i-1}$—they feed the model's own greedy $\hat{x}_{t+i-1} = \arg\max z_t^{(i-1)}$, while teacher-forced metrics are segregated and labeled strictly as training diagnostics.

---

## 3. Phase 3 Bonus (+5 Marks) Q&A — Non-MTP Prompt Lookup Decoding

**Q9: How does your Bonus method satisfy the rule that it must NOT use MTP or MTP heads, and didn't you just flip a Hugging Face flag?**
> Our Bonus (`src/bonus/prompt_lookup.py`) runs exclusively on `BaseNTPModel` (`checkpoints/phase1/base_ntp_seed42/best.pt`, `num_heads = 1`, `mtp_head_total = 0`—asserted in code). We never call `model.generate(prompt_lookup_num_tokens=...)`; we implemented the longest-match trailing $n$-gram suffix search (`find_ngram_draft`, $n \in [2,4]$, $\gamma=5$), parallel target verification, and `DynamicCache.crop()` KV-cache rollback completely from scratch in pure PyTorch, verified by 9 dedicated tests in `tests/test_bonus_pld.py`.

**Q10: What are the real trade-offs between your Phase 2 `Seq-MTP` and your Phase 3 Bonus Prompt Lookup Decoding?**
> They are cleanly complementary:
> - **Prompt Lookup Decoding (Bonus):** Zero training, zero extra parameters, `+0.0 MB` extra reserved VRAM (`550 MB` total), and massive **`4.11×` speedup** ($\tau_{\text{PLD}} = 4.27$, `79.7%` hit rate) on context-grounded/extractive tasks (Suite A) with `100%` exact greedy parity. However, its speedup depends entirely on $n$-gram overlap with the prompt/prefix—dropping to `1.49×` overall on open-ended WikiText continuations (Suite B) and `1.04×` (`~1.0×`) on low-overlap prompts (`suite_b_4`).
> - **`Seq-MTP` (Phase 2):** Requires training lightweight auxiliary heads (`+1.33M–3.99M` params), but accelerates *arbitrary* open-ended generation (`1.48×–1.60×`) even when zero prompt $n$-grams repeat.

