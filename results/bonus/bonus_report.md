# Phase 3 Bonus (+5 Marks): From-Scratch Prompt Lookup / N-Gram Speculative Decoding

## 1. Objective & Strict Non-MTP Compliance
In accordance with Section 5 (*Bonus — Alternative LLM Inference Optimization*) of the AIE417 Final Project specification, we researched, implemented from scratch in pure PyTorch, verified, and benchmarked **Prompt Lookup / N-Gram Speculative Decoding (PLD)** with `DynamicCache` KV-cache rollback ([src/bonus/prompt_lookup.py](../../src/bonus/prompt_lookup.py)).

- **Strictly Non-MTP:** Runs exclusively on our trained **`BaseNTPModel`** checkpoint (`checkpoints/phase1/base_ntp_seed42/best.pt`, `134,515,008` parameters, `num_heads = 1`, `mtp_head_total = 0`). Zero MTP heads are instantiated or invoked.
- **Implemented from Scratch:** Does **not** use Hugging Face's built-in `generate(prompt_lookup_num_tokens=...)` flag. Both the longest-match trailing $n$-gram lookup (`find_ngram_draft`), the parallel verification pass, and `transformers` 5.3.0 `DynamicCache.crop()` KV-cache rollback are written explicitly in pure PyTorch.
- **Distinct from Phase 2 (`Seq-MTP`):** Phase 2 accelerates inference via *learned* causal sequential MTP heads (`Seq-MTP`), whereas this Bonus accelerates inference via a *training-free, zero-parameter* CPU $n$-gram suffix lookup drafter grounded in Saxena (2023), Leviathan et al. (ICML 2023), Chen et al. (2023), and Fu et al. (ICML 2024).

---

## 2. Algorithm Summary (`src/bonus/prompt_lookup.py`, `configs/bonus_pld.yaml`)
1. **Prefill:** Run `prompt_ids` (`[1, P]`) once through `BaseNTPModel` into a `DynamicCache`, emitting the first verified greedy token (`pending_tok`) and recording exact Time-To-First-Token (TTFT).
2. **CPU N-Gram Drafting (`find_ngram_draft`):** Search the prompt + already-committed token sequence for the longest matching trailing $n$-gram (`max_ngram_size = 4` down to `min_ngram_size = 2`, most-recent-first, strictly excluding self-matches at the tail) and extract up to $\gamma = 5$ continuation tokens in microseconds on CPU (zero extra model VRAM).
3. **Graceful Fallback:** When no $n$-gram matches, fall back cleanly to a 1-token autoregressive step (`[pending_tok]`).
4. **Parallel Verification & KV-Cache Rollback:** Feed `[pending_tok, d_1, ..., d_k]` into `BaseNTPModel` in **one** parallel forward pass, find the longest prefix $n_{\text{accepted}} \in [0, k]$ matching the target greedy predictions, emit `d_1..d_{n_accepted}` plus 1 verified correction/bonus token ($n_{\text{accepted}} + 1 \in [1, \gamma+1]$ tokens in one pass), and call `cache.crop(committed_in_cache + 1 + n_accepted)` to discard any rejected KV entries cleanly.
5. **Mathematical Losslessness:** Every emitted token is verified against the exact greedy prediction of `BaseNTPModel`, guaranteeing **100% bit-for-bit greedy parity** with standard autoregressive decoding.

---

## 3. Fair Dual-Suite Benchmark Results (`results/bonus/bonus_benchmark.json`)

Both **Standard Base NTP** and **Prompt Lookup Base NTP** were benchmarked back-to-back on the exact same `base_ntp_seed42/best.pt` checkpoint, RTX 5070 Laptop GPU, `fp32` greedy precision, and deterministic WikiText-103 test prompt suites (`64` generated tokens/prompt, `2` untimed CUDA warmup passes before timing):

| Workload Suite | Prompts / Tokens | Std Latency (s) | PLD Latency (s) | Std ms/tok | PLD ms/tok | Std TTFT (ms) | PLD TTFT (ms) | Std (tok/s) | PLD (tok/s) | **Measured Speedup** | N-Gram Hit Rate | Mean $\tau_{\text{PLD}}$ | Peak VRAM Alloc / Res (MB) | **Greedy Parity** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Suite A — Extractive / Context-Grounded** | 8 / 512 | `55.69` | **`13.57`** | `108.78` | **`26.50`** | `120.05` | `128.69` | `9.19` | **`37.74`** | **`4.11×`** | `79.66%` | **`4.27`** | `540.9 / 550.0` (`+0.36 / +0.0`) | **`100%` (8/8)** |
| **Suite B — Open-Ended Continuation** | 8 / 512 | `49.68` | **`33.38`** | `97.04` | **`65.19`** | `112.03` | `112.58` | `10.31` | **`15.34`** | **`1.49×`** | `26.30%` | **`1.54`** | `539.5 / 546.0` (`+0.66 / +0.0`) | **`100%` (8/8)** |
| **Overall (All 16 Prompts)** | **16 / 1,024** | **`105.38`** | **`46.95`** | **`102.91`** | **`45.85`** | **`116.04`** | **`120.63`** | **`9.72`** | **`21.81`** | **`2.24×`** | **`40.45%`** | **`2.27`** | **`540.9 / 550.0` (`+0.36 / +0.0`)** | **`100%` (16/16)** |

![Bonus Benchmark](figures/fig_bonus_pld_benchmark.png)

---

## 4. Scientific Analysis & Honest Trade-Offs

1. **Zero Training Cost & Zero Extra Reserved VRAM:** Unlike MTP heads (which require retraining and `+1.33M–3.99M` parameters) or draft-model speculative decoding (which loads a second model into VRAM), Prompt Lookup Decoding requires **0 extra weights**, **0 training steps**, and **`+0.0 MB` extra reserved GPU VRAM** (`550.0 MB` vs. `550.0 MB`, `+0.36 MB` peak allocated for temporary `[1, 6]` verification activations).
2. **Dramatic Speedup on Context-Grounded Workloads (`4.11×` on Suite A):** Whenever generation quotes, extracts, copies, or edits spans present in the input prompt (RAG, summarization, code editing, document Q&A), trailing $2$–$4$-grams match at `79.66%` of steps with `85.02%` draft acceptance, slashing target forward passes from `512` down to `126` (`4.06×` pass reduction, `4.11×` wall-clock speedup, per-prompt speedups `2.04×–7.49×`).
3. **Workload-Dependent Behavior on Open-Ended Text (`1.49×` on Suite B; `1.04×` worst case):** On raw open-ended WikiText-103 continuations with no repeated cues, $n$-gram hit rate drops to `26.30%` (`43.60%` draft acceptance). Prompts with minimal entity/phrase overlap (e.g., `suite_b_4`: `14.8%` hit, $\tau_{\text{PLD}} = 1.03$) drop cleanly to `1.04×` (near-parity with negligible CPU lookup overhead), while prompts where Wikipedia proper nouns or greedy phrasing recur still gain `1.69×–2.14×`. On purely novel creative text with zero $n$-gram recurrence, PLD provides no speedup (`~1.00×`), whereas Phase 2's learned `Seq-MTP` heads accelerate *any* open-ended continuation (`1.48×` / `1.60×`) without needing prompt overlap.
4. **Complementary Nature with Phase 2 (`Seq-MTP`):** PLD and `Seq-MTP` are orthogonal—PLD excels at high-overlap grounded/extractive generation with zero extra parameters, while `Seq-MTP` accelerates general open-ended generation via learned conditional lookahead heads. Both share the exact same `DynamicCache.crop()` verification mechanism and guarantee **100% lossless greedy parity**.

---

## 5. References
- A. Saxena, *Prompt Lookup Decoding*, 2023. [https://github.com/apoorvumang/prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding)
- Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via Speculative Decoding," *ICML*, 2023 (`arXiv:2211.17192`).
- C. Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling," `arXiv:2302.01318`, 2023.
- Y. Fu, P. Bailis, I. Stoica, and H. Zhang, "Break the Sequential Dependency of LLM Inference Using Lookahead Decoding," *ICML*, 2024 (`arXiv:2402.02057`).
