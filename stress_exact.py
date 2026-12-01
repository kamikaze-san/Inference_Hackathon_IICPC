"""Exactness stress test: random traces inside the official envelope, checked against solo greedy.

Each engine configuration replays the same traces on a step-count clock (arrival order matters here,
timing does not). The reference runs every request alone with 128-token prefill chunks. For each
wrong request the report gives the reference's top-1/top-2 logit margin at the first wrong token:
a tiny margin points to floating-point differences, a large one to a bug.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer, DynamicCache, Qwen2ForCausalLM

from practice_driver import TARGET, TARGET_REVISION, Context
from submission import EngineConfig, TwoClocksEngine

ROOT = Path(__file__).resolve().parent
# Kit files that do not change, so every machine generates the same traces for a seed.
TEXT_FILES = ["problem-statement.md", "evaluation.md", "public-workloads.json", "benchmark/prepare_inputs.py"]
EDGE_PROMPTS = [1, 2, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 767, 768]
EDGE_OUTPUTS = [1, 2, 8, 9, 63, 64]
NEAR_TIE = 0.125  # logit margin treated as a near tie

_PLAIN = {"use_packed": False, "draft_k": 0, "idle_chunk_size": 128, "use_prefix_cache": False, "tie_margin": 0.0}
# name -> (EngineConfig overrides, max_active)
CONFIGS: dict[str, tuple[dict, int]] = {
    "optimized": ({}, 8),
    "no_spec": ({"draft_k": 0}, 8),
    "idle512": ({"idle_chunk_size": 512}, 8),
    "no_recheck": ({"tie_margin": 0.0}, 8),
    "ablation_no_recheck": ({"use_packed": False, "tie_margin": 0.0}, 8),
    "no_prefix": ({"use_prefix_cache": False}, 8),
    "ablation": ({"use_packed": False}, 8),
    "batched_only": (_PLAIN, 8),
    "one_at_a_time": (_PLAIN, 1),
    "one_at_a_time_all_on": ({}, 1),  # engine defaults (drafting, prefix cache), but never two requests
    "solo_drafting": ({**_PLAIN, "draft_k": 7}, 1),
    "solo_idle512": ({**_PLAIN, "idle_chunk_size": 512}, 1),
}


def make_traces(sources: list[list[int]], vocab: int, count: int, seed: int) -> list[list[dict]]:
    """Each trace: 5-24 requests with edge lengths, shared prefixes, repeats and irregular arrivals."""
    rng = random.Random(seed)

    def text(length: int) -> list[int]:
        doc = rng.choice(sources)
        start = rng.randrange(len(doc))
        return (doc[start:] + doc * (length // len(doc) + 1))[:length]

    traces = []
    for t in range(count):
        shared = text(rng.choice([64, 65, 128, 200, 256, 384, 512]))
        arrivals = rng.choice(["burst", "spread", "waves"])
        trace: list[dict] = []
        for i in range(rng.randint(5, 24)):
            length = rng.choice(EDGE_PROMPTS) if rng.random() < 0.3 else rng.randint(1, 768)
            kind = rng.choices(["text", "shared", "repeat", "near", "random"], [45, 25, 10, 15, 5])[0]
            if kind == "repeat" and trace:
                prompt = list(rng.choice(trace)["prompt_ids"])
            elif kind == "near" and trace:  # same prompt except one token near the end
                prompt = list(rng.choice(trace)["prompt_ids"])
                prompt[-rng.randint(1, min(4, len(prompt)))] = rng.randrange(vocab)
            elif kind == "shared":
                length = min(768, max(length, len(shared) + 1))
                prompt = shared + text(length - len(shared))
            elif kind == "random":
                prompt = [rng.randrange(vocab) for _ in range(length)]
            else:
                prompt = text(length)
            output = rng.choice(EDGE_OUTPUTS) if rng.random() < 0.25 else rng.randint(1, 64)
            step = {"burst": 0, "spread": rng.randint(0, 40), "waves": 8 * rng.randint(0, 3)}[arrivals]
            trace.append({"request_id": f"t{t}r{i}", "arrival_step": step,
                          "prompt_ids": prompt, "output_tokens": output})
        traces.append(trace)
    return traces


@torch.inference_mode()
def solo_greedy(model, device: str, prompt: list[int], count: int, chunk: int = 128):
    """Reference tokens plus, per position, the ten highest logits as [(token, logit)]."""
    past, out = DynamicCache(), None
    for start in range(0, len(prompt), chunk):
        ids = torch.tensor([prompt[start : start + chunk]], device=device)
        out = model(input_ids=ids, past_key_values=past, use_cache=True)
    tokens, tops = [], []
    for i in range(count):
        logits = out.logits[0, -1]
        tok = int(logits.argmax())
        values, ids = logits.float().topk(10)
        tokens.append(tok)
        tops.append(list(zip(ids.tolist(), values.tolist())))
        if i < count - 1:
            out = model(input_ids=torch.tensor([[tok]], device=device), past_key_values=past, use_cache=True)
    return tokens, tops


def replay(engine, trace: list[dict]) -> dict[str, list[int]]:
    keys = ("request_id", "prompt_ids", "output_tokens")
    pending = sorted(trace, key=lambda r: r["arrival_step"])  # stable: ties keep fixture order
    budgets = {r["request_id"]: r["output_tokens"] for r in trace}
    out: dict[str, list[int]] = {rid: [] for rid in budgets}
    this_step: dict[str, int] = {}

    def emit(rid: str, tok: int) -> None:
        assert isinstance(tok, int), "token is not a Python int"
        this_step[rid] = this_step.get(rid, 0) + 1
        assert this_step[rid] <= 8, f"{rid}: more than 8 commits in one step"
        out[rid].append(tok)
        assert len(out[rid]) <= budgets[rid], f"{rid}: committed past its budget"

    clock = steps = 0
    while any(len(out[rid]) < budgets[rid] for rid in budgets):
        due = []
        while pending and pending[0]["arrival_step"] <= clock:
            r = pending.pop(0)
            due.append({**{k: r[k] for k in keys}, "arrival_ms": 25.0 * r["arrival_step"]})
        if not due and not engine.has_work():
            assert pending, "engine went idle with unfinished requests"
            clock = pending[0]["arrival_step"]
            continue
        this_step.clear()
        engine.step(due, emit)
        clock += 1
        steps += 1
        assert steps < 5000, "engine stalled"
    return out


def compare(trace: list[dict], got: dict[str, list[int]], refs: dict) -> list[dict]:
    wrong = []
    for r in trace:
        expected, tops = refs[tuple(r["prompt_ids"])]
        expected = expected[: r["output_tokens"]]
        actual = got.get(r["request_id"], [])
        if actual == expected:
            continue
        pos = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), min(len(expected), len(actual)))
        info = {"request_id": r["request_id"], "prompt_len": len(r["prompt_ids"]), "position": pos}
        if pos < min(len(expected), len(actual)):
            top = tops[pos]
            info["margin"] = top[0][1] - top[1][1]
            info["got_below_top"] = next((top[0][1] - v for t, v in top if t == actual[pos]), None)
        wrong.append(info)
    return wrong


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, help="write the full report as JSON")
    args = p.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
    model = model.to(device).eval()
    sources = [tok.encode((ROOT / f).read_text(encoding="utf-8"), add_special_tokens=False) for f in TEXT_FILES]
    traces = make_traces(sources, len(tok), args.traces, args.seed)
    total = sum(len(t) for t in traces)

    longest: dict[tuple[int, ...], int] = {}
    for trace in traces:
        for r in trace:
            key = tuple(r["prompt_ids"])
            longest[key] = max(longest.get(key, 0), r["output_tokens"])
    t0 = time.perf_counter()
    refs = {key: solo_greedy(model, device, list(key), n) for key, n in longest.items()}
    margins = [top[0][1] - top[1][1] for _, tops in refs.values() for top in tops]
    again = list(longest)[:10]
    repeatable = sum(solo_greedy(model, device, list(k), longest[k])[0] == refs[k][0] for k in again)
    print(f"device={device} | {len(traces)} traces, {total} requests, seed {args.seed} | reference "
          f"{time.perf_counter() - t0:.0f} s | repeat check {repeatable}/{len(again)} identical", flush=True)
    print(f"reference positions with margin <= {NEAR_TIE}: "
          f"{100 * sum(m <= NEAR_TIE for m in margins) / len(margins):.1f}% of {len(margins)}", flush=True)

    report = {"device": device, "seed": args.seed, "traces": args.traces, "configs": {}}
    for name in args.configs:
        overrides, max_active = CONFIGS[name]
        ctx = Context(target=model, device=device, eos_id=int(tok.eos_token_id), max_active=max_active)
        wrong, clean, errors = [], 0, []
        t0 = time.perf_counter()
        for i, trace in enumerate(traces):
            config = EngineConfig(**overrides)
            try:
                got = replay(TwoClocksEngine(ctx, "optimized" if config.use_packed else "ablation", config), trace)
            except Exception as exc:  # a crash or callback violation loses the whole trace
                errors.append(f"trace {i}: {type(exc).__name__}: {exc}")
                traceback.print_exc()
                got = {}
            bad = compare(trace, got, refs)
            wrong += bad
            clean += not bad
        near = [w for w in wrong if w.get("margin") is not None]
        line = (f"{name:14s} exact requests {total - len(wrong)}/{total} | fully exact traces {clean}/{len(traces)}")
        if near:
            ms = [w["margin"] for w in near]
            line += (f" | margin at first wrong token: median {statistics.median(ms):.3f}, max {max(ms):.3f}, "
                     f"near ties {sum(m <= NEAR_TIE for m in ms)}/{len(ms)}")
        if errors:
            line += f" | ERRORS {len(errors)}: {errors[0]}"
        print(f"{line} | {time.perf_counter() - t0:.0f} s", flush=True)
        report["configs"][name] = {"exact": total - len(wrong), "total": total, "clean_traces": clean,
                                   "wrong": wrong, "errors": errors}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
