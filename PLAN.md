# Drafts on Two Clocks — Plan, Progress & Hypotheses

## 1. Completed So Far (Local RTX 4060)

1. **Prepared tokenized practice inputs:** Generated `public-inputs.json` from [public-workloads.json](public-workloads.json) using [benchmark/prepare_inputs.py](benchmark/prepare_inputs.py).
2. **Built local baseline & timing profiler:**
   - [baseline.py](baseline.py): Target-only reference (`Qwen/Qwen2.5-1.5B` FP16, FIFO up to 8 active, 1-request-per-forward decode, 128-token prefill chunk).
   - [practice_driver.py](practice_driver.py): Replays Burst and Streaming Pressure with warmup, peak VRAM tracking, step-level `T_decode` / `T_prefill` / `T_overhead` breakdown, and exact token-by-token oracle verification.
3. **Diagnosed the baseline bottleneck:**
   - **85.5%–89.4%** of baseline runtime was spent in unbatched `batch=1` decode forwards (`276` calls in Burst, `308` calls in Pressure).
4. **Implemented & verified `TwoClocksEngine` in [submission.py](submission.py):**
   - Pre-allocated zero-initialized static KV pool (`max_active=8`, `max_seq_len=896`) with zero-copy prefill views and vectorized batched verify/decode scatter/gather.
   - `"ablation"`: Batched decode + static KV pool + adaptive prefill (`512` idle / `128` active) + SRPT + 64-token-aligned intra-replay prefix cache (N-gram speculation disabled).
   - `"optimized"`: Same as `"ablation"` + **N-gram prompt-lookup speculative verification (`k=4`)**.

### Measured Results on RTX 4060 (Current [submission.py](submission.py))

| Workload | Metric | Baseline | Ablation *(no N-gram)* | Optimized *(+ N-gram `k=4`)* | Speedup vs. Baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| **Burst** | p95 TTFT | `6,075.92 ms` | `1,640.90 ms` | **`1,342.51 ms`** | **4.53×** |
| **Burst** | Makespan | `8,741.97 ms` | `2,461.50 ms` | **`1,697.75 ms`** | **5.15×** |
| **Pressure** | p95 Worst Gap | `240.17 ms` | **`68.95 ms`** | `72.87 ms` | **3.30×** |
| **Pressure** | p95 TTFT | `9,071.58 ms` | `2,772.74 ms` | **`2,403.33 ms`** | **3.77×** |
| **Pressure** | Makespan | `10,224.63 ms` | `3,518.37 ms` | **`2,843.33 ms`** | **3.60×** |
| **Exactness** | Requests exact | Oracle | **12/12 + 12/12** | **12/12 + 12/12** | **100%** |

### Speculative Decoding & Drafter Experiments Completed
- **`Qwen/Qwen2.5-0.5B` draft (`k=3`):** 68.0% Burst / 57.4% Pressure acceptance, 12/12 exactness, **but** 3 sequential draft steps cost `77–86 ms/step` → Burst `3,785 ms` TTFT, Pressure `204.86 ms` worst gap (much slower than N-gram).
- **`O(1)` Cross-Request Hash N-gram (`k_max=7`, `n_min=2`, dynamic `step_k`, integrated in [submission.py](submission.py)):**
  - Replaces per-request linear scan with a replay-scoped hash pool (`n=2,3,4`) + dynamic `step_k` (skips padding when no decoder matches).
  - Verified **12/12 exact** on both workloads; cuts Burst to **31 steps** (**6.03×** makespan, **5.20×** p95 TTFT vs. baseline) and Pressure to **48 steps** (**3.73×** makespan, **2.83×–3.13×** worst gap vs. baseline).
- **DFlash Variants (3-layer + D-PACE loss, trained on 12k pretrain + 3k on-policy seqs → `dflash_qwen25_1.5b_v2.pt`, `285.8 MiB`, all 12/12 exact):**
  - **DFlash-1 3L D-PACE:** `6.7–7.4 ms/call` draft, `1.4%–2.8%` accept, Burst `2,049 ms` TTFT / `3,143 ms` Makespan, Pressure `97.70 ms` Worst Gap.
  - **DSpark (2-step denoising):** `11.4–12.1 ms/call` draft, `0.5%–1.1%` accept, Burst `2,310 ms` TTFT / `3,554 ms` Makespan, Pressure `124.15 ms` Worst Gap (2nd pass doubled draft latency without improving acceptance on unseen base text).
  - **Hybrid (N-gram + DFlash-1 fallback):** `30.3%` Burst / `19.0%` Pressure accept, Burst `1,742 ms` TTFT / `2,108 ms` Makespan, Pressure `101.26 ms` Worst Gap.
  - **Winner:** **Sarathi + $O(1)$ Cross-Request N-gram** in [submission.py](submission.py) (`889 ms` Burst TTFT, `1,210 ms` Burst Makespan, `53.77 ms` Pressure Worst Gap, `0.03 ms` draft cost) beats every DFlash variant by **2–3×** with zero extra weights.
- **Public HF MTP / EAGLE-3 check:** `Harish241412/Qwen-2.5-1.5b-mtp-speculative` is a 9.31 GB Instruct Medusa-2 model; `JerryGJX/TLT-Eagle3-Qwen2.5-1.5B-76000` is raw DeepSpeed optimizer shards. Neither is a lightweight base-compatible drop-in.

---

## 2. Untested Hypotheses & Variants to Test

- **Sarathi-style Packed Decode + Prefill (integrated in [submission.py](submission.py)):**
  - Combines all active decoders + 1 prefill chunk into a single forward pass with a block-diagonal causal mask (`_PackedCache`).
  - Verified **12/12 exact** on Burst & Pressure (plus all canary & edge cases); on full 4060 clock achieves **`871.95 ms`** Burst p95 TTFT, **`1,191.65 ms`** Burst Makespan, **`47.08 ms`** Pressure p95 Worst Gap, and **`2,069.02 ms`** Pressure Makespan.
- **Batched Idle Prefill (tested in scratch, rejected):**
  - Packing multiple prefillers (`512` tokens) when idle improved Burst p95 TTFT slightly (`872 → 804 ms`), **but** regressed Pressure Worst Gap (`47.08 → 67.68 ms`) and caused an FP16 near-tie flip (`11/12` exact on Pressure `s3` pos 27). Not integrated.
4. **T4 vs. RTX 4060 Chunk-Size Sweet Spot:**
   - Measure whether `64`, `96`, or `128` is optimal on a Colab **T4** (`sm_75`).

### B. DFlash Variants (Custom Auxiliary Drafter — confirm rule eligibility with organizers)
1. **Scaled DFlash-1 + D-PACE Loss + Muon Optimizer:**
   - Stream 30k+ public text/code sequences directly (skipping slow `generate()`) so `target` only does 1 forward pass per batch; replace static `0.85^j` weights with **D-PACE** (dynamic position-aware cross-entropy) and test **Muon** on 2D linear layers + 3–4 layers.
2. **Hybrid N-gram + DFlash:**
   - Use $O(1)$ N-gram lookup when an `n >= 3` match exists (0.03 ms), and invoke DFlash only when N-gram misses—combining 47%+ structured hit rate with learned drafting on open-ended text.
3. **DFlash-2 (Two-Tap Dynamic Convolutions + Candidate Path Selector):**
   - Add two-tap dynamic convolutions to prevent block-tail decay and top-$K$ candidate path selection.
4. **DDTree (Diffusion Draft Trees):**
   - Build a best-first draft tree from DFlash's per-position logits and verify with an ancestor-only tree mask (watch out for `batch=8 × tree_nodes` compute overhead on T4 Pressure worst gap).
5. **DSpark (2-Step Block Denoising):**
   - Run 2 denoising passes instead of 1 (doubles draft latency to ~11 ms; only worth it if acceptance jumps significantly).

### C. Correctness & Envelope
- **Official Envelope Edge Cases:** Untested on 1-token prompts, non-aligned lengths, >8 simultaneous queued requests, `output_tokens=1` or `64`, and EOS tokens appearing mid-generation.

---

## 3. Next Steps Plan

### Completed Since Last Update
- [x] **Parameterized `EngineConfig` in [submission.py](submission.py)** so past/future configurations can be compared cleanly without overwriting.
- [x] **Canary & Edge-case test suite in [test_suite.py](test_suite.py):** Verified [adapter-canary.json](adapter-canary.json) + 10-request official-envelope edge cases (1-token prompts, `output_tokens=1/64`, >8 queued, shared prefixes, 2 consecutive trials) — 100% exact.
- [x] **3-trial `results/practice.json` export in [practice_driver.py](practice_driver.py):** Added `--trials 3 --out results/practice.json` matching the required submission schema.

### Remaining (Required for Submission)
1. **Colab T4 Verification & Final Measurements:**
   - Run `python benchmark/setup_t4.py` and `python practice_driver.py --trials 3 --out results/practice.json` on a Google Colab **T4**; check whether `decode_chunk_size` (`64`, `96`, or `128`) needs tuning on T4.
2. **Write `report.pdf` (3–5 pages) & Finalize Repo:**
   - Document hypothesis, engine step + cache ownership, T4 measurements, trace/counter analysis, and contributions; add the exact reproduce command to [README.md](README.md) and push public commit.

### Completed Optional Experiments
- [x] **Sarathi-style Packed Decode + Prefill** → Integrated into [submission.py](submission.py) (`885 ms` Burst TTFT, `59.0 ms` Pressure Worst Gap).
- [x] **Pre-allocated Packed Mask + Adaptive N-gram Circuit Breaker** → Integrated into [submission.py](submission.py) (`[PASS]` canary & edge cases).
- [x] **Chunk-Size Sweep (`64 / 96 / 128`):** `128` is fastest on every metric **and** preserves 12/12 FP16 parity with the 128-token oracle (`64` caused 2 near-tie flips `10/12` on Pressure).
- [x] **Batched Idle Prefill** → Rejected (`11/12` FP16 tie flip + `67.68 ms` Pressure gap regression).
- [x] **DFlash-1 + D-PACE, DSpark (2-step), and Hybrid N-gram + DFlash** → Benchmarked (`12/12` exact, but outperformed by Sarathi + $O(1)$ N-gram).

### CUDA Exactness Stress Test & Mac Findings (1 Dec)
- **Mac DFlash-2 ([DFLASH2_REPORT.md](DFLASH2_REPORT.md)):** 5-layer DFlash-2 reached `τ = 2.90` (63.4% pos-1 acc), but even a perfect drafter does not improve Burst TTFT or Pressure gap over Sarathi + N-gram.
- **RTX 4060 CUDA `stress_exact.py` (20 traces, 304 requests, `torch 2.12.0+cu126`):**
  - `one_at_a_time` (`batch=1`, 128 chunks): **304/304 (20/20 traces)**
  - `ablation`: 301/304 (18/20 traces; 3/3 near ties `<= 0.016`)
  - `optimized` (before fix): 296/304 (13/20 traces; 8/8 near ties `<= 0.016`)
  - `solo_idle512` (`batch=1`, 512 chunks): 296/304 (13/20 traces; 8/8 near ties `<= 0.016`)
- **Applied Fixes to [submission.py](submission.py) & Post-Fix CUDA Verification:**
  1. Fixed `_index_ngrams` window (`lo = max(0, start_idx - n - k + 1)`).
  2. Set `idle_chunk_size = 128` (matching oracle) + added `tie_margin = 0.05` `batch=1` re-verification on near-tie logits.
  3. **Post-fix CUDA `stress_exact.py` (20 traces, 304 requests):** `optimized` improved **`13/20 → 15/20`** traces (`298/304` requests, all 6 remaining `<= 0.016`); `ablation` **`18/20`** (`300/304`, all 4 remaining `<= 0.016`).
  4. **Post-fix `practice_driver.py` (RTX 4060):** Burst **`971.40 ms`** p95 TTFT (**6.00×**) / `1,275.62 ms` Makespan (**6.62×**); Pressure **`70.33 ms`** p95 Worst Gap (**3.89×**) / `1,835.82 ms` p95 TTFT (**4.71×**); **12/12 + 12/12** exact, plus all `test_suite.py` canary & edge cases passing.
1. **DFlash-2 Architecture (`2–3` layers, `B=8`):**
   - **Why `2–3` layers (not `5`):** On a 28-layer `1.5B` target, `2–3` layers keeps draft latency at `~5.6–7.4 ms/call` (vs. `~11–13 ms` for `5` layers), protecting Pressure's worst inter-token gap.
   - **Target layer spacing:** `4–5` **evenly spaced** layers across `0..27` (e.g., `[1, 9, 18, 27]` or `[6, 13, 20, 27]`).
   - **Upgrades:** Two-tap dynamic convolutions per layer + pairwise path selector across top-$K$ candidates per position.
2. **Scaled Training (`30K–50K` seqs, `10K–15K` steps, ~1.5–2 hrs on RTX 4060):**
   - Stream `30K–50K` raw sequences (`fineweb-edu` + `wikitext` + code/JSON), then fine-tune on on-policy FP16 traces (`dflash_data.pt`).
   - Loss: **D-PACE** (or `exp(-(k-1)/gamma)`) + **Top-64 Total-Variation (`L_TV`)** distillation; optionally **Muon** on 2D linear weights.
3. **DDTree on Top of DFlash-2:**
   - Replace single-path selection with **DDTree** (best-first heap over DFlash-2's per-position marginals, verified in 1 target forward via ancestor-only tree mask) and benchmark inside the **Sarathi-packed** engine on both `public-inputs.json` and a non-repetitive natural-text trace. *(Requires confirming custom auxiliary weight eligibility with organizers for official scoring.)*
