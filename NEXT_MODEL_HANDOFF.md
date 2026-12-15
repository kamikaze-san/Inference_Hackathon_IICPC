# Handoff Context for Stronger Model (`pro` / `/boost`)

## 1. Problem & Hard Rules
- **Task:** *Drafts on Two Clocks* — local inference engine for `Qwen/Qwen2.5-1.5B` (FP16, rev `8faed761d45a263340a0528343f099c05c9a4323`) on **Tesla T4** (`torch 2.12.0+cu126`, `transformers 5.15.1`).
- **Metrics & Scoring (`evaluation.md`):**
  - **Exact greedy output (30 pts, hard gate):** Must match per-position target argmax (lowest ID wins ties). Any single-token mismatch on a trace scores **0** latency points for that trace.
  - **Burst p95 TTFT (20 pts) + Pressure p95 Worst Gap (20 pts):** Normalized as `20 * min(1, B / (2 * T))` — **`>= 2×` speedup with 100% exactness already maxes out 70/70.**
- **Constraints (`problem-statement.md`):**
  - Target weights (`context.target`) **must stay FP16** (no target quantization).
  - Custom kernels (Triton, CUDA C++, FlashInfer) are allowed if dependencies are in `requirements.txt` and cold-start doesn't time out.
  - `make_engine(context, variant)` in `submission.py` must handle both real `Qwen2ForCausalLM` and synthetic canary targets (`test_suite.py`), and support `"optimized"` and `"ablation"`.

---

## 2. Current State (Branch `main` @ `1494613`)
All variants are preserved separately without overwriting prior checkpoints:
- **`submission.py` (`make_engine`):**
  - `"ablation"` → `TwoClocksEngine(context, "ablation")`
  - `"two_clocks"` → `TwoClocksEngine(context, "optimized")` (original HF-based Sarathi+N-gram engine; `results/practice.json` has `70.00/70.00` on T4)
  - `"optimized"` → `FastSarathiEngine` in `fast_qwen2.py` (flat weights, fused `qkv_w`/`gate_up_w`, `F.rms_norm`, precomputed RoPE, contiguous KV slicing, `B=1` mask-free SDPA, T4 `repeat_kv` SDPA fallback, `tie_margin=0.03` solo oracle check)
  - `"fast_qwen2_triton"` → `FastSarathiEngine` with custom Triton `_rope_kv_scatter_kernel` (guarded by `_HAS_TRITON`)
  - `"fast_qwen2_compiled"` → `FastSarathiEngine` with single-layer `torch.compile(self._decode_layer, mode="default", dynamic=True)`
  - Synthetic canary targets automatically fall back to `TwoClocksEngine` via `_is_real_qwen2(context.target)`.

### Verified Benchmarks
- **Local RTX 4060 (`practice_driver.py`):**
  - `optimized` (`FastQwen2`): Burst **`898.49 ms`** p95 TTFT (**9.25×** vs baseline `8307.96 ms`), Pressure **`66.95 ms`** p95 Worst Gap (**4.40×** vs baseline `294.68 ms`), **12/12 + 12/12 exact** (`results/practice_fast_qwen2.json`).
  - `test_suite.py`: **PASS** (canary + official envelope edge cases).
- **Colab Tesla T4 (`torch 2.14.1+cu130`, `triton 3.8.0`):**
  - `FastQwen2` (`tie_margin=0.03`/`0.02`): Burst **`914.04 ms`** p95 TTFT, Pressure **`86.04 ms`** p95 Worst Gap, **12/12 + 12/12 exact**.
  - `FlashInfer 0.7.7 + Triton RoPE/PagedKV + F.rms_norm + CUDAGraph` (`b=4, q=8, kv=256`): **`19.46 ms`** GPU body time (vs `28.62 ms` eager `FastQwen2`, `20.53 ms` `torch.compile + CUDAGraph`, and `~12 ms` T4 FP16 memory-bandwidth floor). See `T4_KERNEL_PLAN.md` & `LOW_LEVEL_PLAN.md`.
- **Out-of-sample `stress_exact.py` (`3 traces, 30 requests, 959 tokens, seed 0`):**
  - Both `FastQwen2` and `TwoClocksEngine` score **`29/30`** (`6 s` vs `7 s`), with 1 mismatch at `margin = 0.016` (1 FP16 ULP) because `stress_exact.py`'s reference decodes token-by-token.

---

## 3. High-Leverage Tasks for Stronger Model
1. **Eliminate the remaining `29/30` (`margin = 0.016`) out-of-sample tie mismatch without adding `~350 ms` overhead:**
   - Why `chunked_solo` and `tie_margin=0.08` still hit `29/30`: the reference executes every decode step as `q_len=1` with `DynamicCache`, whereas `FastQwen2` batches/packs and `FastQwen2`'s batched GEMM can shift a `0.016` tie past `0.03`—or `use_cache=False` differs by 1 ULP from token-by-token `DynamicCache`. Design a fast per-request KV-cached solo tie verifier (or identify why `FastQwen2`'s `qkv_w` GEMM shifts `0.016` ties) to hit **`30/30`** across 10+ stress traces.
2. **If pushing low-level T4 kernels past `19.46 ms` toward `~12 ms` (`T4_KERNEL_PLAN.md`):**
   - Implement `CUTLASS` / `sm_75` (`hmma.1688`) Split-K Tensor Core GEMM with `float4` 128-bit loads, software double-buffering, and fused `+ ResidualAdd` epilogue for `O_proj` / `Down_proj` (`N=1536`, where 64-wide tiles only use 24 of T4's 40 SMs), or a persistent layer-loop kernel.
3. **If improving speculative acceptance on non-repetitive private traces (`PLAN.md`):**
   - Evaluate `DFlash` / `DFlash2` drafter (`dflash2.py`, `train_dflash2.py`) or `Qwen2.5-0.5B` draft inside `FastSarathiEngine` on out-of-sample prompts where N-gram lookup has low hit rate.
4. **Final submission packaging:**
   - Update `README.md` with one command reproducing `results/practice.json` (`--trials 3`), Design/cache-ownership write-up, and 3-trial T4 `results/practice.json`.
