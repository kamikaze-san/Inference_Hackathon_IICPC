# Low-Level Optimization Plan (`FastQwen2` + CUDA Graphs)

## Portability
- **100% portable to Colab T4 (`sm_75`):** Uses pure PyTorch `2.12.0+cu126` primitives (`F.linear`, `F.rms_norm`, `F.scaled_dot_product_attention(..., enable_gqa=True)`, `torch.cuda.CUDAGraph`)—no SM89-specific SASS or MSVC/Triton compilation required.

## Bottlenecks Attacked in HuggingFace `Qwen2ForCausalLM`
1. **Unfused Linear Projections:**
   - HF runs `q_proj`, `k_proj`, `v_proj` (with Qwen2 biases) as 3 separate `F.linear` calls (84 launches) and `gate_proj`, `up_proj` as 2 calls (56 launches).
   - **Fix:** Pack `qkv_w = cat([q_w, k_w, v_w])`, `qkv_b = cat([q_b, k_b, v_b])`, and `gate_up_w = cat([gate_w, up_w])` once at init → 56 launches instead of 140.
2. **GQA `repeat_interleave` Overhead:**
   - HF expands `num_kv_heads=2` → `num_heads=12` via `repeat_interleave(6)` on K and V (56 copy kernels/step).
   - **Fix:** Use `F.scaled_dot_product_attention(..., enable_gqa=True)` (zero K/V expansion copies).
3. **Python RMSNorm + Dynamic RoPE:**
   - **Fix:** Use `F.rms_norm(x, (H,), w, eps)` (single fused CUDA kernel) and precomputed `[max_seq_len, head_dim]` `cos_table`/`sin_table` sliced by `position_ids`.
4. **HF Cache & Mask Wrapper Overhead:**
   - **Fix:** Write directly into `k_pool` / `v_pool` inside the flat layer loop (no `DynamicCache` / `create_causal_mask` dispatch).
5. **CUDA Graph Capture (Decode Buckets):**
   - Capture static-shape decode graphs for `B ∈ {1, 2, 4, 8}`, `q_len ∈ {1, 8}` against fixed-address static buffers (`static_input_ids`, `static_pos_ids`, `static_slots`, `static_pos_idx`, `static_mask`, `static_logits`) reading `max_kv_len = 896`, replaying ~170 kernels in 1 CPU call.

## Verification Criteria
- Must match `BaselineEngine` **12/12** on Burst and **12/12** on Streaming Pressure.
- Measure `Decode ms/call`, `Prefill ms/chunk`, `Makespan`, `Burst p95 TTFT`, and `Pressure p95 Worst Gap` vs. `submission.py` on RTX 4060.

## Measured Results (RTX 4060, `task-596`)

| Variant | Burst p95 TTFT | Burst Makespan | Pressure p95 Worst Gap | Pressure Makespan | Peak VRAM | Exactness |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`submission.py`** *(with `tie_margin=0.05`)* | `1,303.53 ms` | `1,609.99 ms` | `110.82 ms` | `2,483.02 ms` | `3,351 MiB` | **12/12 + 12/12** |
| **`FastQwen2` (fused QKV/MLP + `enable_gqa` + `F.rms_norm`)** | `947.17 ms` | `1,238.31 ms` | **`54.91 ms`** | `2,235.55 ms` | `4,979 MiB` | **12/12 + 12/12** |
| **`FastQwen2` (+ CUDA Graphs)** | **`906.75 ms`** | **`1,214.13 ms`** | `56.87 ms` | **`2,213.71 ms`** | `5,091 MiB` | **12/12 + 12/12** |

- **Takeaway:** `FastQwen2 + CUDA Graphs` cut Burst p95 TTFT by **30%** (`1,304 → 907 ms`) and Pressure Worst Gap by **~2×** (`110.8 → 54.9–56.9 ms`) with **12/12 exactness** on both workloads. (Note: `FastQwen2` omitted `tie_margin=0.05` solo re-checks, which also removed `~270–379 ms` of step overhead, and fused weight copies added `~1.7 GiB` VRAM.)

### Follow-up (`lm_head` Slicing + `kv_len` Bucketing, `task-613`)
- **`FastQwen2 (fused+gqa + lm_head slice)`:** Burst **`877.52 ms`** p95 TTFT / `1,200.97 ms` Makespan; Pressure **`52.90 ms`** p95 Worst Gap / `2,065.85 ms` Makespan (`12/12 + 12/12` exact).
- **`FastQwen2 (+ 32 CUDA Graphs)`:** Burst **`865.64 ms`** p95 TTFT / `1,159.88 ms` Makespan; Pressure hit **`48.6 ms`** on 2 streams but `387.1 ms` on 2 streams because 32 captured graphs (`5,388 MiB` PyTorch + Windows display) exceeded the 8 GiB WDDM VRAM limit and triggered paging.

### Split-Attention + 4-Graph CUDA Graphs (`task-630`)
- **`FastQwen2 (Split-Attention, eager)`:** Burst **`919.89 ms`** p95 TTFT / `1,237.34 ms` Makespan; Pressure **`65.33 ms`** p95 Worst Gap / `2,201.20 ms` Makespan (`4,968 MiB` VRAM, **12/12 + 12/12** exact).
- **`FastQwen2 (+ 4 CUDA Graphs)`:** Eliminated WDDM paging completely (`5,034 MiB` VRAM, Pressure **`67.97 ms`** vs `387 ms`), though snapping `B <= 4` and `kv_len = 896` in decode-only graphs added slightly more work than eager.
- **Conclusion:** Pure-PyTorch `FastQwen2` (fused QKV/MLP + `enable_gqa` + `F.rms_norm` + `lm_head` slicing) hits the practical pure-PyTorch floor (`~40 ms/call` on 4060); breaking past `~40 ms` toward the `~11 ms` bandwidth floor requires custom Triton / FlashInfer / CUTLASS kernels on Linux.

### Contiguous KV Slicing + `B=1` Mask-Free SDPA + `kv_len`-Bucketed CUDA Graphs (`task-666`)
- **`submission.py`:** Burst `1,040.42 ms` p95 TTFT / `1,362.41 ms` Makespan (`3,264.0 MiB`); Pressure `79.90 ms` p95 Worst Gap / `2,339.21 ms` Makespan (`3,351.0 MiB`).
- **`FastQwen2 (eager+contig+b1nomask)`:** Burst **`891.84 ms`** p95 TTFT / **`1,209.69 ms`** Makespan (`4,913.8 MiB`); Pressure `65.69 ms` p95 Worst Gap / `2,243.71 ms` Makespan (`4,967.5 MiB`), **12/12 + 12/12 exact**.
- **`FastQwen2 (+kv-bucket CUDA Graphs)`** (`(4, 8) x (1, 8) x (256, 512, 896)` = 12 graphs, no WDDM paging): Burst `923.72 ms` p95 TTFT / `1,266.80 ms` Makespan (`5,114.2 MiB`); Pressure **`58.53 ms`** p95 Worst Gap (`[58.5, 58.5, 58.5, 58.5]`) / **`2,136.89 ms`** Makespan (`5,161.5 MiB`), **12/12 + 12/12 exact**.
- **Takeaway:** `kv_len` bucketing cut Pressure Worst Gap by **-26.7%** vs `submission.py` (`79.90 → 58.53 ms`) and **-13.9%** vs fixed-896 CUDA graphs (`67.97 → 58.53 ms`), while keeping Peak VRAM at `5,161.5 MiB` (no WDDM paging). Also added `_sdpa()` with automatic `repeat_interleave` fallback on `sm < 8.0` (Colab T4) to avoid `MATH` SDPA fallback.

### Hybrid `b >= 3` CUDA Graphs + Redundant Weight Reclamation (`task-686`)
- Deleted `target`'s redundant `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj` after packing `qkv_w`/`gate_up_w`, dropping Peak VRAM by `~1.6 GiB` (`5,161.5 → 3,349.9–3,550.5 MiB`, matching `submission.py`'s `3,351.0 MiB`).
- **`submission.py`:** Burst `1,247.10 ms` p95 TTFT / `1,626.55 ms` Makespan (`3,261.4 MiB`); Pressure `99.78 ms` p95 Worst Gap / `2,348.68 ms` Makespan (`3,351.0 MiB`).
- **`FastQwen2 (eager+contig+b1nomask)`:** Burst **`846.12 ms`** p95 TTFT / **`1,138.05 ms`** Makespan (`3,296.1 MiB`); Pressure **`53.29 ms`** p95 Worst Gap (`[53.3, 53.3, 53.3, 53.3]`) / `2,042.66 ms` Makespan (`3,349.9 MiB`), **12/12 + 12/12 exact**.
- **`FastQwen2 (+kv-bucket CUDA Graphs, b >= 3)`:** Burst `861.74 ms` p95 TTFT / `1,178.36 ms` Makespan (`3,496.5 MiB`); Pressure `54.30 ms` p95 Worst Gap / **`2,022.55 ms`** Makespan (`3,550.5 MiB`), **12/12 + 12/12 exact**.
