# DFlash 2 drafter and exactness experiments on the Mac (30 Nov to 1 Dec 2026)

AI-written working notes. These are **not** `report.pdf`: the problem statement requires the technical
narrative to be the team's own writing, and AI-assisted coding (including this drafter code) must be
listed under Contributions.

## Bottom line

- A 5-layer DFlash 2 drafter trained on the Mac accepts **2.90** tokens per verification on held-out
  text, against **2.61** for a single-request n-gram.
- Inside the real engine it complements n-gram: n-gram is better at copying repeated text, the drafter
  helps where there is nothing to copy.
- It is **unlikely to add score**. Even a perfect, free drafter did not improve Burst p95 time to first
  token over the existing n-gram on practice or code text, and the Pressure worst gap stayed at 1 step.
- The test exposed an indexing bug in the engine's n-gram (not fixed in `submission.py`).

## Setup

| Item | Value |
| --- | --- |
| Machine | Apple M4 Pro, 48 GB, PyTorch MPS |
| Software | torch 2.15.0, transformers 5.22.2 (the T4 pins are torch 2.12.0, transformers 5.15.1) |
| Target | Qwen2.5-1.5B base, pinned revision, FP16, frozen |
| Drafter | 5 layers, 327.6M parameters, block size 8, taps layers 1, 9, 17, 25, top-16 candidate selector |
| Data | Web (fineweb-edu) and wikitext prompts of 32 to 768 tokens, plus 128 greedy target tokens |
| Data size | 20,000 sequences, 10.45M tokens (2.56M generated); 11,826 looping continuations dropped |
| Recipe | Based on NVIDIA Model-Optimizer `dflash2.yaml`: AdamW 6e-4, no weight decay, clip 1.0, 4% warmup, linear decay, D-PACE, cross-entropy to total-variation blend plus selector loss |
| Batch | 4 sequences x 32 anchors, 4 epochs, 19,744 steps (pilot: 4,000 sequences, 3 epochs, 2,808 steps) |
| Time | Pilot training about 2.1 h; full data about 2.7 h more; full training about 14 h |

"Accepted length" or "tokens per verification" is 1 + the number of leading draft tokens that match,
so it ranges from 1 to 8.

## Training results

| Run | Accepted length | N-gram (same positions) | First-token accuracy |
| --- | ---: | ---: | ---: |
| Pilot | 1.76 | 2.61 | 41.3% |
| Full | **2.90** | 2.61 | **63.4%** |

The two runs use different held-out sets.

| Full-run step | 1,000 | 5,000 | 10,000 | 15,000 | 19,744 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accepted length | 1.44 | 1.84 | 2.35 | 2.73 | 2.90 |
| First-token accuracy | 31.0% | 44.7% | 55.7% | 61.2% | 63.4% |

Gains slowed near the end while the learning rate was decaying to zero, so this does not show where a
longer run would level off. Final per-position accuracy: 63, 48, 38, 31, 26, 22, 18% for draft tokens
1 to 7. The selector adds 0.10 (2.80 without it).

### Held-out positions split by what n-gram finds (8,192 positions, full model)

| N-gram finds | Share | N-gram | Drafter |
| --- | ---: | ---: | ---: |
| 4-token match | 28.9% | 5.47 | 4.25 |
| 3-token match only | 7.2% | 2.93 | 2.86 |
| 2-token match only | 14.5% | 2.23 | 2.44 |
| No match | 49.4% | 1.00 | 2.25 |
| All | 100% | 2.61 | 2.90 |

Choosing n-gram on 3 to 4 token matches and the drafter otherwise gives 3.26 (computed per position).
The pilot drafter scored about the same in every row (1.72 to 1.81).

## Inside the engine

The real `TwoClocksEngine` ran closed-loop on the Mac with each draft source, using a virtual clock
(25 ms per step) and treating the drafter as free. Three workloads with the practice shapes (24
requests each): the practice prompts, unrelated held-out web/wiki text, and Python standard-library
code.

### Tokens per verification

| Draft source | Practice | Web/wiki | Code |
| --- | ---: | ---: | ---: |
| No drafting | 1.00 | 1.00 | 1.00 |
| Own-request n-gram | 2.49 | 1.16 | 1.33 |
| Engine n-gram, as written | 2.14 | 1.18 | 1.33 |
| Engine n-gram, index fixed | 2.38 | 1.19 | 1.38 |
| Drafter alone | 2.26 | 1.84 | 1.23 |
| Fixed n-gram on any match, else drafter | 3.40 | 1.77 | 1.60 |
| Fixed n-gram on 3-4 token match, else drafter | 3.40 | 1.90 | 1.54 |
| Fixed n-gram on 4 token match, else drafter | 3.36 | 1.90 | 1.45 |
| Perfect drafter (ceiling) | 5.73 | 6.87 | 7.68 |

The perfect drafter proposes the reference output. It stays below 8 because short output budgets cap
the last steps.

### Practice prompts, fixed index, both sources compared at the same positions

| N-gram finds | Share | N-gram | Drafter |
| --- | ---: | ---: | ---: |
| 4-token match | 26.6% | 6.39 | 3.66 |
| 3-token match | 4.1% | 4.80 | 3.20 |
| 2-token match | 17.8% | 1.16 | 1.47 |
| No match | 51.5% | 1.00 | 1.69 |

At least one draft token accepted: both 24%, only n-gram 8%, only drafter 32%, neither 36%.

### Latency measures, in engine steps (lower is better)

Cells are Burst p95 TTFT / Pressure worst gap. Burst TTFT and Pressure gap are the scored measures.

| Draft source | Practice | Web/wiki | Code |
| --- | ---: | ---: | ---: |
| No drafting | 25 / 1 | 25 / 1 | 25 / 1 |
| Engine n-gram, as written | 20 / 1 | 24 / 1 | 20 / 1 |
| Engine n-gram, index fixed | 20 / 1 | 21 / 1 | 20 / 1 |
| Drafter alone | 20 / 1 | 20 / 1 | 23 / 1 |
| N-gram (3-4) + drafter | 20 / 1 | 20 / 1 | 20 / 1 |
| Perfect drafter | 20 / 1 | 20 / 1 | 20 / 1 |

### Makespan in steps, Burst / Pressure (not scored; guarded at 125% of baseline time)

| Draft source | Practice | Web/wiki | Code |
| --- | ---: | ---: | ---: |
| Engine n-gram, as written | 35 / 50 | 51 / 66 | 52 / 62 |
| N-gram (3-4) + drafter | 31 / 42 | 47 / 61 | 48 / 62 |
| Perfect drafter | 30 / 45 | 33 / 36 | 33 / 33 |

## Why the drafter is unlikely to add score

1. **Burst TTFT is already at its floor in this test.** Drafting only speeds up tokens after a
   request's first one. It helps TTFT indirectly, by finishing requests sooner and freeing one of the
   8 slots. On practice and code n-gram already gets that (25 to 20 steps), and a perfect drafter gets
   no further. On web/wiki the fixed n-gram reaches 21, one step short.
2. **The Pressure gap is the length of one step.** Every active stream commits at least one token each
   step, so better drafts cannot shorten the gap. A drafter adds compute to each step, which can only
   lengthen it.
3. **The latency score is capped.** A trace scores full points at 2x better than baseline. The
   recorded RTX 4060 runs (`HANDOFF.md`) are about 8x on Burst TTFT and at least 4x on the Pressure
   gap. T4 ratios have not been measured.
4. **Cost.** N-gram costs about 0.03 ms per call. `PLAN.md` estimates 11 to 13 ms per call for a
   5-layer drafter on the RTX 4060, against a recorded worst gap of 47 to 59 ms. If that estimate
   held, the 4060 gap ratio would stay above 2x, so the likely effect there is no change in score; on
   a T4 it could differ. This model's cost has not been measured.

So **more data or a bigger model is not the fix.** It would probably raise acceptance (it did from
pilot to full run), and weak results on code probably reflect training only on web and wikitext. But
the perfect-drafter row shows what maximum acceptance buys on the scored measures.

Where a drafter would matter: total decoding time on long, non-repetitive outputs. The scoring rules
do not reward that, and outputs are at most 64 tokens.

## N-gram indexing bug

`TwoClocksEngine._index_ngrams` re-indexes from `start_idx - n`. An entry for newly generated text is
first written when only one or a few following tokens exist, and is never revisited, so its
continuation stays short. Adding one token per call, an entry held 1 following token instead of 7.

Tested change (in a subclass, not in `submission.py`):

```python
lo = max(0, start_idx - n - k + 1)   # was: max(0, start_idx - n)
```

Practice tokens per verification went from 2.14 to 2.38, web/wiki from 1.18 to 1.19, code from 1.33
to 1.38. The extra dictionary writes per step have not been timed.

The shared cross-request table did not beat an own-request lookup on practice prompts even after the
fix (2.38 vs 2.49). A likely cause, not tested: the newest entry wins, so one request can overwrite
another's more useful continuation.

## Exactness stress test (engine without the drafter, 1 Dec)

`stress_exact.py` builds random traces inside the official limits (5 to 24 requests, edge-case
lengths, shared and repeated prompts, irregular arrivals), replays them through `TwoClocksEngine` on a
step-count clock, and compares every output with greedy decoding of that request alone (128-token
prefill chunks) on the same machine. Mac run: seed 0, 20 traces, 304 requests. The reference gave the
same output on all 10 requests it was asked to repeat.

| Setup | Requests at once | Exact requests | Fully exact traces |
| --- | ---: | ---: | ---: |
| Plain: no packing, drafting or prefix cache, 128-token idle chunks | 1 | 304/304 | 20/20 |
| Plain, plus drafting only | 1 | 298/304 | 15/20 |
| Plain, plus 512-token idle chunks only | 1 | 297/304 | 15/20 |
| All features on | 1 | 295/304 | 13/20 |
| Batching only (other features off) | up to 8 | 291/304 | 13/20 |
| Engine as submitted | up to 8 | 296/304 | 13/20 |
| Submitted, no drafting | up to 8 | 297/304 | 15/20 |
| Submitted, 128-token idle chunks | up to 8 | 296/304 | 13/20 |
| Submitted, no prefix cache | up to 8 | 292/304 | 11/20 |
| Submitted, unpacked | up to 8 | 294/304 | 13/20 |

- Every first wrong token was a near tie: the reference's top two logits differed by at most 0.016
  (5.1% of reference positions have a margin of 0.125 or less). No logic bug showed up.
- Batching, drafting and large idle chunks each cause mismatches on their own. The inferred cause is
  that FP16 results round differently when the shape of a forward pass differs from the reference.
- The differences between the failing setups are small, so they do not rank the features.
- At the submitted engine's rate (about 2.6% of requests), 24 requests would all be exact about half
  the time. `HANDOFF.md` also records near-tie flips on the RTX 4060 (64-token chunks, and batched
  idle prefill), so passing 12 + 12 practice requests there does not rule this out.
- Scoring effect, only if the T4 behaved like the Mac: most requests stay exact, but a trace with any
  wrong request is not eligible for latency points (13 of 20 traces were fully exact).
- Not done: a T4 run, and any fix.

## Limits

- Nothing here ran on a T4, and no real speedup was measured. The engine has no drafter inference
  code beyond the test harness.
- Step counts treat all steps as equal. Real step time varies with draft length and batch size.
- 24 requests per workload. The hybrid thresholds were compared on these same runs.
- Exactness in the draft-source tests was 21 to 24 of 24 (22 to 24 with no drafting). See the stress
  test above; exactness must be checked on the T4.
- Custom drafter weights have not been confirmed as eligible with the organizers.

## Files and reproduction

| Path | Content |
| --- | --- |
| `dflash2.py`, `make_dflash2_data.py`, `train_dflash2.py` | Model, data generator, trainer |
| `test_dflash2.py` | Offline CPU tests |
| `stress_exact.py` | Exactness stress test (logs of the Mac run in `runs/stress/`) |
| `runs/full.sh`, `runs/pilot.sh` | Run scripts (re-running resumes) |
| `runs/full_5l/draft_fp16.pt` | Trained drafter, 655 MB |
| `runs/full_5l/metrics.jsonl` | Training and validation metrics |
| `runs/analysis/` | Scripts and logs for the position split, engine test, ceiling test and index check |

`runs/` and `data_dflash2/` are ignored by git, so they exist only on this Mac.

```bash
./runs/full.sh
```

```bash
python runs/analysis/drafter_ceiling.py "$PWD"
```

`drafter_in_engine.py` produces the draft-source comparison (log `drafter_in_engine_v2.log`);
`drafter_ceiling.py` adds the perfect-drafter row.

The stress test needs only the repository and the target model:

```bash
python stress_exact.py --traces 20 --out results/stress.json
```
