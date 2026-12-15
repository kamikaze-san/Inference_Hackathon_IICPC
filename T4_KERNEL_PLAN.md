# T4 Custom Kernel Optimization Plan (`FlashInfer + Triton + CUDA/CUTLASS`)

**Target:** Push `Qwen/Qwen2.5-1.5B` (FP16) decode latency on **Tesla T4 (`sm_75`)** from our **`19.68 ms`** (`FlashInfer 0.7.7 + Triton + CUDAGraph` at `b=4, q=8, kv=256`) down toward T4's `~12 ms` physical FP16 memory-bandwidth ceiling (`~3.0 GB` weights / `~250 GB/s`).

> **Scope & Safety:** Pure-PyTorch `FastQwen2` (`optimized`) and `TwoClocksEngine` (`two_clocks`) remain untouched as competition-safe `12/12` checkpoints. Custom `nvcc`/CUTLASS/FlashInfer experiments are isolated and benchmark-gated per op.

---

## Baseline Reference (Colab Tesla T4, `b=4, q=8, kv=256`)
- Eager `FastQwen2`: **`28.62 ms`**
- `TritonFastQwen2` (eager, fused RoPE+KV scatter): **`23.68 ms`**
- `torch.compile(mode="default") + CUDAGraph`: **`20.53 ms`**
- `FlashInfer 0.7.7 + Triton (RoPE+PagedKV + ResRMSNorm) + CUDAGraph`: **`19.68 ms`** *(+ `1.17 ms` `.plan()`)*

---

## Staged Plan

### Step 1 — Per-Op Breakdown of `19.68 ms` on T4
Measure exact GPU time (under `CUDAGraph` / CUDA events) for each op across 28 layers at `(M = 32)` (`b=4, q=8`) and `(M = 4)` (`b=4, q=1`):
- `QKV` linear (`[M, 1536] x [2048, 1536]^T`) × 28
- `O_proj` linear (`[M, 1536] x [1536, 1536]^T`) × 28
- `GateUp` linear (`[M, 1536] x [17920, 1536]^T`) × 28
- `Down` linear (`[M, 8960] x [1536, 8960]^T`) × 28
- `lm_head` linear (`[M, 1536] x [151936, 1536]^T`) × 1 (`466 MB` weights!)
- `FlashInfer` paged attention × 28 (`2.095 ms` measured)
- `Triton` `RoPE + PagedKV`, `ResRMSNorm`, and PyTorch `SiLU(g)*u`

### Step 2 — Epilogue & Non-GEMM Fusions
1. **Fused `lm_head + argmax` kernel:** Compute `[M, 151936]` dot products + block/warp-level `argmax` without materializing `[M, 151936]` logits (`~9.7 MB` at `M=32`) in global VRAM.
2. **Vectorized Triton `SiLU(gate) * up`:** Replace unfused `.chunk(2) + F.silu(g) * u`.
3. **Larger FlashInfer `page_size` (`64` or `896`) + GPU metadata:** Reduce `.plan()` overhead (`1.17 ms` → `<0.3 ms`).

### Step 3 — Custom `sm_75` Split-K Skinny-GEMM (CUDA C++ / CUTLASS via `load_inline`)
- T4 has 40 SMs; `O_proj` and `Down_proj` (`N = 1536`) only launch ~24 CTAs with 64-wide tiles (leaving 40% of SMs idle at small `M`).
- Write/tune `sm_75` (`hmma.1688.f16`) Split-K Tensor Core GEMMs + fused `+ ResidualAdd` epilogue for `M = 1..32`, keeping only shapes that measurably beat `F.linear` (`cuBLAS`).

### Step 4 — Persistent Mega-Kernel (Optional)
- Only if Steps 2–3 leave `>2 ms` of inter-kernel activation/barrier overhead: fuse layer blocks into a persistent 40-SM kernel with software grid barriers.

---

## Measurements Log (Colab Tesla T4)

### Step 1 — Per-Op Breakdown (`Mjtti69y6RIy`, `OhPq3zUm6WLq`)
- **Inside `CUDAGraph` at `(b=4, q=8, M=32, kv=256)`:**
  - `FlashInfer 0.7.7 + Triton RoPE/PagedKV + F.rms_norm + Triton SiLU*up (+CUDAGraph)`: **`19.46 ms`** (down from `19.68 ms` with Triton ResRMSNorm and `28.62 ms` eager `FastQwen2`).
  - `F.rms_norm (x + x) × 57`: **`2.55 ms`** (beat Triton `_res_rms_norm_kernel` `3.09 ms`).
  - `PyTorch silu*up × 28`: **`0.80 ms`** (beat Triton `_silu_mul_fast_kernel` `0.95 ms`).
  - `FlashInfer BatchPrefillPaged × 28`: **`2.095 ms`** (+ `1.17 ms` `.plan()`).
  - `lm_head` (`M=32`): `2.47 ms` (`+argmax`: `2.60 ms` — `argmax` is only `0.13 ms`).
- **L2-warm per-GEMM times (×28, `M=32` / `M=4`):**
  - `QKV`: `4.72 ms` / `1.16 ms` | `O_proj`: `3.05 ms` / `0.72 ms` | `GateUp`: `8.68 ms` / `6.66 ms` | `Down`: `4.66 ms` / `3.36 ms`.

### Step 3 — Custom CUDA C++ `sm_75` Split-K WMMA Probe (`FR9H4Seu6d3W`)
- Compiled via `torch.utils.cpp_extension.load_inline` (`-O3 -arch=sm_75`):
  - `(4, 1536, 8960)` (`Down_proj`, `splits=8`): `max_diff=0.00049` | `cuBLAS: 0.1360 ms` vs `Split-K WMMA: 0.2772 ms`
  - `(4, 151936, 1536)` (`lm_head`, `splits=4`): `max_diff=0.00024` | `cuBLAS: 2.0552 ms` vs `Split-K WMMA: 4.0561 ms`
- **Takeaway:** Naive scalar-load `wmma` is ~2× slower than `cuBLAS` on T4; beating `cuBLAS` on `sm_75` requires 128-bit `float4` vectorized global loads, software double-buffering, and bank-conflict-free shared-memory swizzling (or `CUTLASS` templates). Meanwhile, **`FlashInfer + Triton RoPE + F.rms_norm + CUDAGraph`** already reaches **`19.46 ms`** on T4.
