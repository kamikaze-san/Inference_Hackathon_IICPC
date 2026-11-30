"""Local practice driver & timing profiler for Drafts on Two Clocks."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

from baseline import BaselineEngine
from submission import make_engine

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


@dataclass
class Context:
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int = 8


def nearest_rank_p95(values: list[float]) -> float:
    s = sorted(values)
    idx = math.ceil(0.95 * len(s)) - 1
    return s[max(0, min(idx, len(s) - 1))]


def _wait_until(target_ms: float, start_perf: float) -> float:
    t0 = time.perf_counter()
    while True:
        now_ms = (time.perf_counter() - start_perf) * 1000.0
        rem = target_ms - now_ms
        if rem <= 0:
            break
        if rem > 2.0:
            time.sleep((rem - 1.5) / 1000.0)
    return (time.perf_counter() - t0) * 1000.0


def run_warmup(context: Context, engine_factory) -> None:
    engine = engine_factory(context)
    warmup_reqs = [
        {"request_id": "warmup-0", "arrival_ms": 0.0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "warmup-1", "arrival_ms": 0.0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    counts = {r["request_id"]: 0 for r in warmup_reqs}

    def emit(rid: str, tok: int) -> None:
        counts[rid] += 1

    first = True
    while any(v < 3 for v in counts.values()):
        engine.step(warmup_reqs if first else [], emit)
        first = False


def run_replay(context: Context, engine_factory, workload: list[dict], is_pressure: bool):
    engine = engine_factory(context)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    steady_ids = {r["request_id"] for r in workload if r.get("steady", False)}
    if is_pressure:
        pending = [
            (float(r["arrival_ms"]), i, {k: r[k] for k in ("request_id", "arrival_ms", "prompt_ids", "output_tokens")})
            for i, r in enumerate(workload)
            if r.get("steady", False)
        ]
        delayed_templates = [
            (float(r["arrival_ms"]), i, r)
            for i, r in enumerate(workload)
            if not r.get("steady", False)
        ]
    else:
        pending = [
            (float(r["arrival_ms"]), i, {k: r[k] for k in ("request_id", "arrival_ms", "prompt_ids", "output_tokens")})
            for i, r in enumerate(workload)
        ]
        delayed_templates = []

    pending.sort(key=lambda x: (x[0], x[1]))

    token_ids: dict[str, list[int]] = {r["request_id"]: [] for r in workload}
    commit_ms: dict[str, list[float]] = {r["request_id"]: [] for r in workload}
    scheduled_arrival_ms: dict[str, float] = {}
    budgets = {r["request_id"]: r["output_tokens"] for r in workload}
    triggered = False
    wait_ms = 0.0

    start_perf = time.perf_counter()

    def emit(rid: str, tok: int) -> None:
        nonlocal triggered
        now_ms = (time.perf_counter() - start_perf) * 1000.0
        token_ids[rid].append(int(tok))
        commit_ms[rid].append(now_ms)
        if is_pressure and not triggered and rid in steady_ids and len(token_ids[rid]) == 4:
            triggered = True
            for offset_ms, orig_idx, r in delayed_templates:
                sched = now_ms + offset_ms
                req_copy = {
                    "request_id": r["request_id"],
                    "arrival_ms": sched,
                    "prompt_ids": r["prompt_ids"],
                    "output_tokens": r["output_tokens"],
                }
                pending.append((sched, orig_idx, req_copy))
            pending.sort(key=lambda x: (x[0], x[1]))

    while any(len(token_ids[rid]) < budgets[rid] for rid in budgets):
        now_ms = (time.perf_counter() - start_perf) * 1000.0
        due = []
        while pending and pending[0][0] <= now_ms:
            sched, _, req = pending.pop(0)
            scheduled_arrival_ms[req["request_id"]] = sched
            due.append(req)

        if not due and not engine.has_work():
            if pending:
                wait_ms += _wait_until(pending[0][0], start_perf)
                continue
            break

        engine.step(due, emit)

    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (2**20)
    return {
        "token_ids": token_ids,
        "commit_ms": commit_ms,
        "scheduled_arrival_ms": scheduled_arrival_ms,
        "peak_allocated_mib": peak_mib,
        "wait_ms": wait_ms,
        "stats": engine.stats,
    }


def summarize_run(name: str, res: dict, steady_ids: set[str] | None = None) -> None:
    sched = res["scheduled_arrival_ms"]
    commits = res["commit_ms"]
    ttfts = [commits[rid][0] - sched[rid] for rid in sched]
    makespan = max(t for ts in commits.values() for t in ts) - min(sched.values())
    st = res["stats"]

    print(f"\n=== {name} ===")
    print(f"  Makespan       : {makespan:8.2f} ms (idle wait: {res['wait_ms']:.2f} ms)")
    print(f"  p95 TTFT       : {nearest_rank_p95(ttfts):8.2f} ms")
    if steady_ids:
        max_gaps = [
            max(commits[rid][i + 1] - commits[rid][i] for i in range(len(commits[rid]) - 1))
            for rid in steady_ids
        ]
        print(f"  p95 Worst Gap  : {nearest_rank_p95(max_gaps):8.2f} ms  (per-stream maxima: {[round(g, 1) for g in sorted(max_gaps)]})")
    print(f"  Peak VRAM      : {res['peak_allocated_mib']:8.1f} MiB")
    print(f"  Steps          : {st.steps}")
    print(
        f"  Decode         : {st.decode_ms:8.2f} ms across {st.decode_calls:4d} calls "
        f"({st.decode_ms / max(1, st.decode_calls):.2f} ms/call)"
    )
    print(
        f"  Prefill        : {st.prefill_ms:8.2f} ms across {st.prefill_calls:4d} chunks "
        f"({st.prefill_tokens} tokens, {st.prefill_ms / max(1, st.prefill_calls):.2f} ms/chunk)"
    )
    if getattr(st, "prefix_hits", 0) > 0:
        print(f"  Prefix Cache   : {st.prefix_hits} hits ({st.prefix_saved_tokens} tokens skipped)")
    print(f"  Step Overhead  : {st.overhead_ms:8.2f} ms ({st.overhead_ms / max(1, st.steps):.2f} ms/step)")


def check_exact(ref: dict, cand: dict, label: str) -> bool:
    exact_reqs = 0
    total_reqs = len(ref["token_ids"])
    for rid, ref_toks in ref["token_ids"].items():
        got = cand["token_ids"][rid]
        if got == ref_toks:
            exact_reqs += 1
        else:
            for idx, (a, b) in enumerate(zip(ref_toks, got)):
                if a != b:
                    print(f"  [MISMATCH {label}] {rid} first diff at pos {idx}: ref={a}, got={b}")
                    break
            else:
                print(f"  [MISMATCH {label}] {rid} len diff: ref={len(ref_toks)}, got={len(got)}")
    print(f"  Exactness ({label}): {exact_reqs}/{total_reqs} requests exact")
    return exact_reqs == total_reqs


def main() -> None:
    import transformers

    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    data = json.loads(args.inputs.read_text(encoding="utf-8"))
    print(f"Loading {TARGET} ({TARGET_REVISION}) on cuda in fp16...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16
    ).to("cuda").eval()
    context = Context(target=model, device="cuda", eos_id=int(tokenizer.eos_token_id), max_active=8)

    steady_ids = {r["request_id"] for r in data["pressure"] if r.get("steady", False)}
    variants = [
        ("baseline", lambda ctx: BaselineEngine(ctx, chunk_size=args.chunk_size)),
        ("ablation", lambda ctx: make_engine(ctx, "ablation")),
        ("optimized", lambda ctx: make_engine(ctx, "optimized")),
    ]

    output_doc = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION,
        },
        "workloads": {
            "burst": {v: {"trials": []} for v, _ in variants},
            "pressure": {v: {"trials": []} for v, _ in variants},
        },
    }

    refs = {}
    for vname, factory in variants:
        print(f"\n--- Variant: {vname} ({args.trials} trial(s)) ---")
        run_warmup(context, factory)
        for t_idx in range(args.trials):
            b_res = run_replay(context, factory, data["burst"], is_pressure=False)
            p_res = run_replay(context, factory, data["pressure"], is_pressure=True)
            if t_idx == 0:
                summarize_run(f"Burst ({vname}, trial 1)", b_res)
                summarize_run(f"Streaming Pressure ({vname}, trial 1)", p_res, steady_ids=steady_ids)

            for wname, res in (("burst", b_res), ("pressure", p_res)):
                output_doc["workloads"][wname][vname]["trials"].append(
                    {
                        "peak_allocated_mib": round(res["peak_allocated_mib"], 3),
                        "token_ids": res["token_ids"],
                        "scheduled_arrival_ms": res["scheduled_arrival_ms"],
                        "commit_ms": res["commit_ms"],
                    }
                )

            if vname == "baseline" and t_idx == 0:
                refs["burst"] = b_res
                refs["pressure"] = p_res
            elif vname != "baseline":
                ok_b = check_exact(refs["burst"], b_res, f"Burst/{vname}/t{t_idx+1}")
                ok_p = check_exact(refs["pressure"], p_res, f"Pressure/{vname}/t{t_idx+1}")
                if not (ok_b and ok_p):
                    raise AssertionError(f"Exactness mismatch in {vname} trial {t_idx+1}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output_doc, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

