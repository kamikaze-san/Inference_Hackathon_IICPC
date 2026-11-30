# Handoff & Technical Specification (For Mac / Next Agent)

This document captures everything built, measured, and planned so another agent on the **48 GB M4 Pro Mac** (or later on A100 / Colab T4) can pick up seamlessly—especially for the **DFlash-2 / DDTree** side experiment without breaking the working competition submission.

---

## 1. Competition Context & Working Submission (Do Not Break)

- **Problem:** [problem-statement.md](problem-statement.md) & [evaluation.md](evaluation.md) ("Drafts on Two Clocks").
- **Fixed Target Model:** `Qwen/Qwen2.5-1.5B` (base, **FP16**, revision `8faed761d45a263340a0528343f099c05c9a4323`).
- **Official Runtime:** Single Google Colab **NVIDIA T4** (`torch==2.12.0+cu126`, `transformers==5.15.1`, enforced by [benchmark/setup_t4.py](benchmark/setup_t4.py)).
- **Adapter Contract:** [submission.py](submission.py) exports `make_engine(context, variant)` supporting `"optimized"` and `"ablation"`.
- **Rule Caveat for DFlash/DFlash-2:** [problem-statement.md](problem-statement.md) explicitly permits `Qwen/Qwen2.5-0.5B` as an optional draft. Before using custom-trained DFlash-2 auxiliary weights for official judging, confirm eligibility with the organizers.

### Current Working Engine in [submission.py](submission.py)
Already complete, tested, and **100% exact** (12/12 on Burst & Pressure, plus [test_suite.py](test_suite.py) canary & 10-request edge cases):
- **Static zero-initialized KV pool** (`max_active=8`, `max_seq_len=896`) with zero-copy `_SinglePrefillCache`, `_BatchedVerifyCache`, and `_PackedCache`. *(Important: must be `torch.zeros`, NOT `torch.empty`—uninitialized `NaN`s in the masked KV tail cause `NaN` in batched SDPA!)*
- **Sarathi-style packed decode + prefill** (`use_packed=True` in `"optimized"`, `False` in `"ablation"`): packs all active decoders + one `128`-token prefill chunk into a **single** forward pass using a pre-allocated `packed_mask_buf` + `tril_buf`.
- **$O(1)$ Cross-Request Hash N-gram (`k_max=7`, `n_min=2`, dynamic `step_k`) + adaptive circuit breaker** (3-step cooldown after 3 consecutive 0-accept proposals).
- **64-token-aligned intra-replay prefix cache** (stored once when a prefill finishes) + **SRPT** admission/prefill ordering.
- **Keep `decode_chunk_size=128`:** The oracle uses 128-token chunks. On RTX 4060, `chunk=64` caused 2 FP16 near-tie flips (`10/12` exact on Pressure).

---

## 2. Summary of Prior Experiments (RTX 4060)

Do not repeat failed/rejected approaches without a new hypothesis:

| Variant | Burst p95 TTFT | Burst Makespan | Pressure p95 Worst Gap | Pressure Makespan | Exactness | Notes |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **Baseline** (unbatched decode, 128 FIFO) | `7,618–10,574 ms`* | `8,415–10,827 ms` | `239–435 ms` | `9,904–12,133 ms` | Oracle | 85–89% time in `batch=1` decode |
| **Sarathi + $O(1)$ N-gram ([submission.py](submission.py))** | **`872–889 ms`** | **`1,192–1,239 ms`** | **`47.1–59.0 ms`** | **`2,040–2,069 ms`** | **12/12 + 12/12** | **Current winner**; `0.03 ms` draft cost |
| **`Qwen2.5-0.5B` Draft (`k=3`)** | `3,785 ms` | `4,603 ms` | `204.9 ms` | `6,821 ms` | 12/12 + 12/12 | 3 AR draft steps cost `77–86 ms/step` (too slow) |
| **Batched Idle Prefill** | `804 ms` | `1,155 ms` | `67.7 ms` | `2,040 ms` | **11/12** Pressure | Rejected: FP16 tie flip on `s3` pos 27 + gap regression |
| **DFlash-1 2L (`B=8`, 3K on-policy, 2K steps)** | `1,730 ms` | `2,644 ms` | `75.4 ms` | `3,762 ms` | 12/12 + 12/12 | `5.6–6.3 ms/call` draft; `2.7%–4.4%` accept (under-trained) |
| **DFlash-1 3L + D-PACE (12K raw + 3K on-policy)** | `2,049 ms` | `3,143 ms` | `97.7 ms` | `4,359 ms` | 12/12 + 12/12 | `6.7–7.4 ms/call` draft; `1.4%–2.8%` accept (unpacked engine) |
| **DSpark 2-step denoising (3L)** | `2,310 ms` | `3,554 ms` | `124.2 ms` | `4,572 ms` | 12/12 + 12/12 | Rejected: step-2 OOD on MASK-only trained model (`0.5–1.1%`) |
| **Hybrid (N-gram + DFlash-1 fallback)** | `1,742 ms` | `2,108 ms` | `101.3 ms` | `3,085 ms` | 12/12 + 12/12 | `19%–30%` accept; `6.6–7.5 ms` on misses (unpacked engine) |

*\*Absolute ms varied slightly across runs due to laptop power state; relative speedups of `submission.py` vs. baseline are ~6–9×.*

---

## 3. Porting & Running on Mac (48 GB M4 Pro)

Current files [dflash.py](dflash.py) and [train_dflash.py](train_dflash.py) target CUDA (`"cuda"`). On the 48 GB M4 Pro:
1. **Option A — Apple MLX (`mlx` + `mlx-lm`):** Port `DFlashDraftModel` and the training loop to `mlx.nn` + `mlx.optimizers.AdamW` (fast unified-memory matmuls, no VRAM cap), then export trained weights back to FP16 `.pt`/`.safetensors` for CUDA inference.
2. **Option B — PyTorch MPS (`device="mps"`):** Replace `.to("cuda")` with `device="mps"` (or `device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"`) and use `torch.float16` / `torch.bfloat16` (verify `F.scaled_dot_product_attention` + `bfloat16` on your macOS PyTorch build).
3. **Important Precision Rule:** Do **not** generate on-policy data or extract target hidden states using quantized (4-bit/GGUF) weights—the judge runs `Qwen/Qwen2.5-1.5B` **base** in **FP16**, and quantization shifts both greedy argmax and hidden states.

---

## 4. Full Specification: DFlash-2 + DDTree Side Experiment

### 4.1 Target Model Dimensions (`Qwen/Qwen2.5-1.5B`)
- `num_hidden_layers = 28` (`0..27`)
- `hidden_size = 1536`, `intermediate_size = 8960`
- `num_attention_heads = 12`, `num_key_value_heads = 2`, `head_dim = 128`
- `vocab_size = 151936`, `rms_norm_eps = 1e-6`, `rope_theta = 1000000.0`

### 4.2 Architecture (`dflash2.py`)
1. **Draft Depth & Block Size:**
   - `num_layers = 2` or `3` (do **not** use 5 layers for `1.5B`—5 layers adds `~11–13 ms/call`, which hurts Streaming Pressure's worst inter-token gap).
   - `block_size = 8` (1 anchor token + 7 `<m>` mask embeddings; matches the benchmark's 8-commit/step cap).
   - `target_layer_ids`: 4 evenly spaced layers across `0..27`, e.g., `(6, 13, 20, 27)` or `(1, 9, 18, 27)`.
2. **Persistent KV Injection (from [dflash.py](dflash.py)):**
   - Concatenate `target_layer_ids` hidden states → `Linear(4 * 1536, 1536, bias=False)` + `RMSNorm`.
   - Project fused features through each draft layer's `k_proj, v_proj` (with RoPE) and inject into the layer's context KV.
   - Share `context.target`'s frozen `embed_tokens` and `lm_head`.
3. **Critical Conditioning Mask Invariant (Already Fixed in [train_dflash.py](train_dflash.py)):**
   - Context mask **must** be `ctx_range < q_anchor_pos.unsqueeze(1)` (**strictly `< anchor_t`**, never `<= anchor_t`).
   - Why: at real inference time, `last_token` at `anchor_t` is the block's position-0 input and has **not** been run through `target` yet; `target` KV/hidden states only exist for `0 .. anchor_t - 1`.
4. **DFlash-2 Upgrade 1 — Two-Tap Dynamic Convolutions:**
   - Add a lightweight two-tap dynamic conv in each draft block layer that mixes adjacent block tokens `(h_{t-1}, h_t)` using input-conditioned weights/gates (causal within the 8-token block) to prevent acceptance decay toward positions 4–7.
5. **DFlash-2 Upgrade 2 — Pairwise Path Selector:**
   - Instead of independent per-position `argmax` over `[B, 7, V]`, take top-$K$ (`K=4`) candidates at each position `1..7` and score adjacent transitions `(cand_j, cand_{j+1})` with a lightweight pairwise transition scorer (trained with the block) to select the highest-scoring coherent 7-token path.
6. **Optional DDTree (Diffusion Draft Tree):**
   - Build a multi-branch tree (budget ~12–16 nodes) from DFlash-2's per-position marginal distributions using a best-first heap, and verify in 1 target forward using an ancestor-only tree attention mask. *(Check whether `batch × tree_nodes` verify compute hurts Pressure Worst Gap on T4.)*

### 4.3 Training Recipe, Scale & Loss
- **Data Scale (Before Paying for A100):**
  - Stream `50K` raw sequences (`len=256`, `fineweb-edu` + `wikitext` + code/structured text) + `10K+` on-policy FP16 `Qwen2.5-1.5B` sequences (`dflash_data.pt` already has 3,072).
  - Sample `14` non-overlapping anchor blocks per 256-token sequence (gives 1.75× more supervised tokens/step than `8` blocks).
  - Hold out `256` unseen on-policy sequences for validation.
- **Loss Function:**
  - Use **D-PACE** (`dpace_weights` in [train_dflash.py](train_dflash.py)) or exponential decay `exp(-(k-1)/gamma)`.
  - Optionally add **Top-64 Total-Variation Distance (`L_TV`)** or **Top-64 Forward/Reverse KL** distillation from `target` logits (truncate to target's top-64 tokens per position so you don't materialize `[B*M*7, 151936]` FP32 target distributions).
- **LR Schedule & Optimizer:**
  - For fixed `50K` run (`~12.5K` steps at `bs=8`, or `~3K` steps at `bs=32`): **Warmup + Cosine** is simplest.
  - For resumable scaling (`50K → 100K → 200K+`): use **WSD (Warmup–Stable–Decay)**—save the **stable** checkpoint + `optim.state_dict()` *before* decay, and always resume from the stable checkpoint.
  - Optimizer: `AdamW(lr=2e-4, weight_decay=0.05)` (or **Muon** on 2D hidden linear matrices + `AdamW` on norms/convs/projections).
- **Metrics to Log (`dflash2_metrics.jsonl`) & Plot (`dflash2_curves.png`):**
  1. `val_loss`
  2. `val_pos1_acc`
  3. **Mean Accepted Length ($\tau \in [1.0, 8.0]$):** `1 + count_consecutive_matches(pred[0..6] == label[0..6])` on held-out validation blocks.
  4. Per-position accuracy (`pos1, pos2, pos4, pos7`) to verify dynamic convs reduce suffix decay.
- **A100 Decision Gate:** Only rent an A100 if `50K` scaling shows $\tau$ climbing steadily toward `~1.8–2.5+` and `val_pos1_acc` rising toward `45–55%+`.

### 4.4 Fair Inference Evaluation
- Always benchmark DFlash-2 **inside the Sarathi-packed engine** (not unpacked!) so it's compared fairly against `submission.py`:
  1. Test on `public-inputs.json` (`Sarathi + N-gram` vs. `Sarathi + DFlash-2` vs. `Sarathi + Hybrid(N-gram + DFlash-2)`).
  2. Test on a **non-repetitive natural-text trace** (where N-gram has ~0% hits) to measure DFlash-2's true generalization speedup.
