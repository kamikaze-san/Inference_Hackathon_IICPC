"""How much latency could better drafting buy? Real-clock replays on random traces.

Arms, all timed by the practice driver on the same traces:
  baseline  target-only reference engine
  none      submitted engine with drafting off
  ngram     submitted engine as it is
  perfect   submitted engine, drafts copied from the reference output: always right and free to
            produce, but still verified by the target like any other draft

"perfect" bounds draft quality for this scheduler and draft length, not the engine: the scheduler
reacts to what it emits, so another draft source can occasionally finish a trace sooner.

Traces follow the official bounds. Arm order is shuffled in every trial. Results are saved after
each trace, and rerunning the same command continues from the last saved one.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sysconfig
import time
import traceback
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

from baseline import BaselineEngine
from practice_driver import TARGET, TARGET_REVISION, Context, nearest_rank_p95, run_replay, run_warmup
from stress_exact import EDGE_OUTPUTS, EDGE_PROMPTS, solo_greedy
from submission import EngineConfig, TwoClocksEngine, make_engine

ROOT = Path(__file__).resolve().parent
ARMS = ["baseline", "none", "ngram", "perfect"]
FAMILIES = ["burst", "pressure"]
CODE_FILES = ["argparse.py", "calendar.py", "csv.py", "difflib.py", "fractions.py", "heapq.py", "ipaddress.py",
              "shlex.py", "shutil.py", "statistics.py", "tarfile.py", "textwrap.py", "configparser.py",
              "dataclasses.py", "enum.py", "functools.py", "gzip.py", "locale.py", "pprint.py", "queue.py",
              "random.py", "tempfile.py"]
DEADLINE_MS = 90_000


class PerfectDraftEngine(TwoClocksEngine):
    """Drafts the reference's next tokens. `truth` maps request ID to its reference output."""

    truth: dict[str, list[int]] = {}

    def _index_ngrams(self, seq, start_idx: int = 0) -> None:
        pass  # no lookup table to maintain

    def _prepare_ngram_batch(self, decoders):
        cands = [self.truth.get(r.request_id, [])[r.emitted : r.emitted + self.draft_k] for r in decoders]
        longest = max(len(c) for c in cands)
        max_rem = max(min(8, r.output_tokens - r.emitted) for r in decoders)
        step_k = min(self.draft_k, longest, max(0, max_rem - 1))
        drafts = [(c[:step_k] + [r.last_token] * max(0, step_k - len(c))) if step_k > 0 else []
                  for r, c in zip(decoders, cands)]
        return cands, drafts, step_k


def factory(arm: str, truth: dict[str, list[int]]):
    if arm == "baseline":
        return BaselineEngine
    if arm == "none":
        return lambda ctx: TwoClocksEngine(ctx, "optimized", EngineConfig(draft_k=0))
    if arm == "ngram":
        return lambda ctx: make_engine(ctx, "optimized")

    def perfect(ctx):
        engine = PerfectDraftEngine(ctx, "optimized")
        engine.truth = truth
        return engine

    return perfect


def load_sources(tok, prose: Path | None) -> dict[str, list[list[int]]]:
    """Token documents per content kind."""

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    public = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    sources = {
        "practice": [encode(f"{public['common']} {record}\n") * 40 for record in public["records"]],
        "code": [encode((stdlib / f).read_text(encoding="utf-8")) for f in CODE_FILES if (stdlib / f).is_file()],
    }
    if prose:
        sources["prose"] = [d for d in json.loads(prose.read_text(encoding="utf-8")) if len(d) >= 32]
    return sources


def make_trace(rng: random.Random, family: str, docs: list[list[int]], vocab: int, name: str) -> list[dict]:
    """One trace inside the official bounds, with its text drawn from one content kind."""

    def text(length: int) -> list[int]:
        out: list[int] = []
        while len(out) < length:
            doc = rng.choice(docs)
            out += doc[rng.randrange(max(1, len(doc) - length)) :][: length - len(out)]
        return out

    shared = text(rng.choice([64, 65, 128, 200, 256, 384, 512]))
    arrivals = rng.choice(["together", "waves", "close", "spread"])

    def offset() -> int:
        if arrivals == "together":
            return 0
        if arrivals == "waves":
            return 80 * rng.randrange(4)
        return rng.randint(0, 500 if arrivals == "close" else 5000)

    count = rng.randint(1, 24) if family == "burst" else rng.randint(5, 24)
    trace: list[dict] = []
    for i in range(count):
        steady = family == "pressure" and i < 4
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
        low = 12 if steady else 1
        edges = [n for n in EDGE_OUTPUTS if n >= low]
        output = rng.choice(edges) if rng.random() < 0.25 else rng.randint(low, 64)
        row = {"request_id": f"{name}r{i}", "arrival_ms": 0 if steady else offset(),
               "prompt_ids": prompt, "output_tokens": output}
        if family == "pressure":
            row["steady"] = steady
        trace.append(row)
    if family == "pressure":
        trace[4]["arrival_ms"] = 0  # at least one delayed request is released at the trigger
    else:
        trace[0]["arrival_ms"] = 0
    return trace


def measure(context, arm: str, trace: list[dict], family: str, truth: dict) -> dict:
    result = run_replay(context, factory(arm, truth), trace, is_pressure=family == "pressure")
    scheduled, commits = result["scheduled_arrival_ms"], result["commit_ms"]
    ttft = nearest_rank_p95([commits[r][0] - scheduled[r] for r in scheduled])
    row = {
        "ttft": ttft,
        "makespan": max(t for ts in commits.values() for t in ts) - min(scheduled.values()),
        "exact": sum(result["token_ids"][r["request_id"]] == truth[r["request_id"]] for r in trace),
        "total": len(trace),
    }
    if family == "pressure":
        steady = [commits[r["request_id"]] for r in trace if r["steady"]]
        row["gap"] = nearest_rank_p95([max(b - a for a, b in zip(ts, ts[1:])) for ts in steady])
    row["primary"] = row["ttft"] if family == "burst" else row["gap"]
    forwards = getattr(result["stats"], "decode_tokens", 0)
    if arm != "baseline" and forwards:
        row["decode_tokens"] = sum(r["output_tokens"] - 1 for r in trace)
        row["decode_forwards"] = forwards
    return row


def geomean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(max(v, 1e-3)) for v in values))


def interval(values: list[float]) -> tuple[float, float]:
    """95% bootstrap interval of the geometric mean, resampling traces."""
    rng = random.Random(0)
    means = sorted(geomean(rng.choices(values, k=len(values))) for _ in range(2000))
    return means[49], means[1949]


def per_trace(entry: dict, arm: str) -> dict:
    """Median of each metric over the trials, as the judge does, plus the worst exactness."""
    trials = entry["trials"][arm]
    out = {k: statistics.median(t[k] for t in trials) for k in ("primary", "ttft", "makespan")}
    out["exact"] = min(t["exact"] for t in trials)
    out["total"] = trials[0]["total"]
    return out


def points(base: dict, run: dict, family: str) -> float:
    """Latency points (out of 20) for one trace under the official scoring rules."""
    eligible = run["exact"] == run["total"] and run["makespan"] <= 1.25 * base["makespan"]
    if family == "pressure":
        eligible = eligible and run["ttft"] <= 1.25 * base["ttft"]
    return 20 * min(1.0, base["primary"] / (2 * max(0.001, run["primary"]))) if eligible else 0.0


def summarize(report: dict) -> None:
    arms = report["settings"]["arms"]
    for family in FAMILIES:
        entries = [e for e in report["traces"] if e["family"] == family and not e.get("error")]
        if not entries:
            continue
        runs = {arm: [per_trace(e, arm) for e in entries] for arm in arms}
        label = "Burst p95 first-token time" if family == "burst" else "Pressure p95 worst gap"
        print(f"\n## {label}: {len(entries)} traces (ms, geometric mean over traces)")
        print(f"{'arm':9s} {'metric':>8s} {'TTFT':>8s} {'makespan':>9s} {'vs base':>8s} {'at 2x':>6s} "
              f"{'points':>7s} {'exact':>11s} {'tok/verify':>10s}")
        for arm in arms:
            rs = runs[arm]
            line = (f"{arm:9s} {geomean([r['primary'] for r in rs]):8.1f} {geomean([r['ttft'] for r in rs]):8.1f} "
                    f"{geomean([r['makespan'] for r in rs]):9.1f}")
            if "baseline" in arms:
                ratios = [b["primary"] / max(r["primary"], 1e-3) for b, r in zip(runs["baseline"], rs)]
                score = statistics.fmean(points(b, r, family) for b, r in zip(runs["baseline"], rs))
                line += f" {geomean(ratios):7.2f}x {sum(x >= 2 for x in ratios):3d}/{len(rs):<2d} {score:7.2f}"
            else:
                line += f" {'-':>8s} {'-':>6s} {'-':>7s}"
            # every trial counts toward the totals here; the per-trace score above uses the worst trial
            trials = [t for e in entries for t in e["trials"][arm]]
            line += f" {sum(t['exact'] for t in trials):5d}/{sum(t['total'] for t in trials):<5d}"
            forwards = sum(t.get("decode_forwards", 0) for t in trials)
            line += f" {sum(t.get('decode_tokens', 0) for t in trials) / forwards:10.2f}" if forwards else f" {'-':>10s}"
            print(line)

        for better, worse in (("perfect", "ngram"), ("ngram", "none")):
            if better not in arms or worse not in arms:
                continue
            print(f"  {better} against {worse} (above 1.00 means {better} is faster; 95% interval)")
            groups = [("all", range(len(entries)))] + [
                (c, [i for i, e in enumerate(entries) if e["content"] == c])
                for c in sorted({e["content"] for e in entries})]
            for metric in ("primary", "ttft", "makespan") if family == "pressure" else ("primary", "makespan"):
                for group, idx in groups:
                    gains = [runs[worse][i][metric] / max(runs[better][i][metric], 1e-3) for i in idx]
                    low, high = interval(gains)
                    name = {"primary": "gap" if family == "pressure" else "TTFT"}.get(metric, metric)
                    print(f"    {name:8s} {group:8s} {geomean(gains):5.2f}x [{low:.2f}, {high:.2f}] | faster by >10% on "
                          f"{sum(g > 1.1 for g in gains)}/{len(gains)}, slower by >10% on "
                          f"{sum(g < 1 / 1.1 for g in gains)}/{len(gains)}")

        if "ngram" in arms:
            spreads = [(max(v) - min(v)) / max(statistics.median(v), 1e-3)
                       for e in entries for v in [[t["primary"] for t in e["trials"]["ngram"]]]]
            print(f"  timing noise: ngram's metric varies by {100 * statistics.median(spreads):.0f}% across trials "
                  f"on the median trace")
    errors = [e for e in report["traces"] if e.get("error")]
    if errors:
        print(f"\n{len(errors)} traces failed, first: {errors[0]['family']} {errors[0]['index']}: {errors[0]['error']}")
    late = sum(t["makespan"] > DEADLINE_MS for e in report["traces"] for ts in e.get("trials", {}).values() for t in ts)
    if late:
        print(f"{late} replays ran past the 90 s deadline")


def save(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(report) + "\n", encoding="utf-8")
    partial.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", type=int, default=24, help="traces per family")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--prose", type=Path, help="optional JSON list of token-ID documents, added as a third content kind")
    p.add_argument("--device", default="cuda", help="cuda for real measurements; mps only to check the script")
    p.add_argument("--out", type=Path, default=Path("runs/draft_headroom.json"))
    p.add_argument("--summarize", type=Path, help="print the tables of a saved report and exit")
    args = p.parse_args()
    if args.summarize:
        summarize(json.loads(args.summarize.read_text(encoding="utf-8")))
        return

    if args.device == "mps":  # the practice driver calls torch.cuda; these timings are not T4 results
        torch.cuda.synchronize = torch.mps.synchronize
        torch.cuda.reset_peak_memory_stats = lambda *a: None
        torch.cuda.max_memory_allocated = lambda *a: 0

    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
    model = model.to(args.device).eval()
    context = Context(target=model, device=args.device, eos_id=int(tok.eos_token_id), max_active=8)
    sources = load_sources(tok, args.prose)
    contents = sorted(sources)
    device_name = torch.cuda.get_device_name(0) if args.device == "cuda" else args.device
    settings = {"traces": args.traces, "trials": args.trials, "seed": args.seed, "arms": args.arms,
                "contents": contents, "device": device_name, "torch": torch.__version__}

    report = {"settings": settings, "traces": []}
    if args.out.exists():
        report = json.loads(args.out.read_text(encoding="utf-8"))
        if report["settings"] != settings:
            raise SystemExit(f"{args.out} was made with other settings: {report['settings']}")
    done = {(e["family"], e["index"]) for e in report["traces"]}
    print(f"{device_name} | {settings} | {len(done)} traces already saved", flush=True)

    for arm in args.arms:
        run_warmup(context, factory(arm, {}))

    # families alternate, so an interrupted run still covers both
    jobs = [(family, i) for i in range(args.traces) for family in FAMILIES]
    start = time.perf_counter()
    for number, (family, index) in enumerate(jobs, 1):
        if (family, index) in done:
            continue
        # each trace has its own seed, so it does not depend on which other traces ran
        rng = random.Random(f"{args.seed}/{family}/{index}")
        content = contents[index % len(contents)]
        trace = make_trace(rng, family, sources[content], len(tok), f"{family[0]}{index}")
        entry = {"family": family, "index": index, "content": content, "requests": len(trace),
                 "trials": {arm: [] for arm in args.arms}}
        try:
            truth = {r["request_id"]: solo_greedy(model, args.device, r["prompt_ids"], r["output_tokens"])[0]
                     for r in trace}
            for _ in range(args.trials):
                for arm in rng.sample(args.arms, len(args.arms)):
                    entry["trials"][arm].append(measure(context, arm, trace, family, truth))
        except Exception as exc:  # keep the other traces
            traceback.print_exc()
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["traces"].append(entry)
        save(report, args.out)
        shown = "" if entry.get("error") else " | ".join(
            f"{arm} {per_trace(entry, arm)['primary']:.0f}" for arm in args.arms)
        print(f"[{number}/{len(jobs)}] {family} {index} {content} {len(trace)} req | {shown} | "
              f"{time.perf_counter() - start:.0f} s", flush=True)

    summarize(report)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
