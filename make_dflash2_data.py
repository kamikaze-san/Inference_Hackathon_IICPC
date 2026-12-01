"""Generate on-policy DFlash 2 training data: real-text prompt + greedy target continuation.

Writes shards (tokens, lengths, gen_start) into --out. Re-running with the same --out
resumes after the existing shards.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DEFAULT_SOURCES = [
    "HuggingFaceFW/fineweb-edu:sample-10BT:text",
    "Salesforce/wikitext:wikitext-103-raw-v1:text",
]


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class TextSource:
    """One streamed dataset; `used` counts consumed rows so a later run can skip them."""

    def __init__(self, spec: str, tokenizer, skip: int = 0) -> None:
        from datasets import load_dataset

        name, config, self.column = spec.split(":")
        ds = load_dataset(name, config or None, split="train", streaming=True)
        self.rows, self.tokenizer, self.used = iter(ds.skip(skip)), tokenizer, skip

    def next_doc(self) -> list[int]:
        for row in self.rows:
            self.used += 1
            text = row[self.column].strip()
            if len(text) >= 200:
                # Cut very long documents before tokenizing.
                return self.tokenizer.encode(text[:8000], add_special_tokens=False)
        raise RuntimeError("a text source ran out; add another --source")


def make_prompt(source, length: int) -> list[int]:
    """Exactly `length` tokens, joining consecutive documents when one is too short."""
    tokens: list[int] = []
    while len(tokens) < length:
        tokens.extend(source.next_doc())
    return tokens[:length]


def is_degenerate(tokens: list[int], min_unique: float, n: int = 4) -> bool:
    """True when the continuation mostly repeats itself (greedy base models often loop)."""
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return bool(grams) and len(set(grams)) / len(grams) < min_unique


@torch.inference_mode()
def greedy_continue(target, prompts: torch.Tensor, new_tokens: int) -> torch.Tensor:
    """Batched greedy decoding of equal-length prompts -> [B, new_tokens]."""
    head = target.lm_head.weight
    out_tokens, past, inputs = [], None, prompts
    for _ in range(new_tokens):
        out = target.model(input_ids=inputs, past_key_values=past, use_cache=True)
        past = out.past_key_values
        inputs = F.linear(out.last_hidden_state[:, -1], head).argmax(dim=-1, keepdim=True)
        out_tokens.append(inputs)
    return torch.cat(out_tokens, dim=1)


def shard_paths(out: Path) -> list[Path]:
    return sorted(out.glob("shard_*.pt"))


def save_shard(out: Path, index: int, rows: list[tuple[list[int], int]], rows_used: list[int] | None = None) -> None:
    longest = max(len(r) for r, _ in rows)
    tokens = torch.zeros((len(rows), longest), dtype=torch.int32)
    for i, (r, _) in enumerate(rows):
        tokens[i, : len(r)] = torch.tensor(r, dtype=torch.int32)
    shard = {
        "tokens": tokens,
        "lengths": torch.tensor([len(r) for r, _ in rows]),
        "gen_start": torch.tensor([g for _, g in rows]),
        "rows_used": torch.tensor(rows_used or [], dtype=torch.long),
    }
    tmp = out / f"shard_{index:05d}.tmp"
    torch.save(shard, tmp)
    tmp.rename(out / f"shard_{index:05d}.pt")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data_dflash2"))
    p.add_argument("--num-seqs", type=int, default=20000)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--min-prompt", type=int, default=32)
    p.add_argument("--max-prompt", type=int, default=768)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--shard-size", type=int, default=512)
    p.add_argument("--min-unique", type=float, default=0.5, help="drop looping continuations (0 keeps all)")
    p.add_argument("--source", action="append", help="dataset:config:column, repeatable")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    from transformers import AutoTokenizer, Qwen2ForCausalLM

    device = pick_device(args.device)
    shards = shard_paths(args.out)
    done, rows_used = count_done(shards)
    if done >= args.num_seqs:
        print(f"{args.out} already holds {done} sequences.")
        return

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    target = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
    target = target.to(device).eval()

    specs = args.source or DEFAULT_SOURCES
    if rows_used and len(rows_used) != len(specs):
        raise ValueError("resume with the same --source list that created the existing shards")
    sources = [TextSource(s, tokenizer, skip) for s, skip in zip(specs, rows_used or [0] * len(specs))]
    generate(args, target, sources, device)


def count_done(shards: list[Path]) -> tuple[int, list[int]]:
    """(sequences already written, rows consumed per source as of the last shard)."""
    done, rows_used = 0, []
    for path in shards:
        shard = torch.load(path, weights_only=True)
        done += len(shard["lengths"])
        rows_used = shard["rows_used"].tolist()
    return done, rows_used


def generate(args, target, sources, device: str) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    shard_idx = len(shard_paths(args.out))
    done, _ = count_done(shard_paths(args.out))
    rng = random.Random(args.seed + done)
    rows: list[tuple[list[int], int]] = []
    dropped, batches, t0, start_done = 0, 0, time.perf_counter(), done
    while done + len(rows) < args.num_seqs:
        # One prompt length per generation batch, so no padding is needed.
        length = rng.randint(args.min_prompt, args.max_prompt)
        source = sources[(shard_idx + batches) % len(sources)]
        batches += 1
        batch = [make_prompt(source, length) for _ in range(args.batch_size)]
        prompts = torch.tensor(batch, dtype=torch.long, device=device)
        generated = greedy_continue(target, prompts, args.new_tokens).tolist()
        for prompt, cont in zip(batch, generated):
            if args.min_unique > 0 and is_degenerate(cont, args.min_unique):
                dropped += 1
                continue
            rows.append((prompt + cont, len(prompt)))
        if batches >= 20 and dropped == batches * args.batch_size:
            raise RuntimeError("every continuation was dropped as looping; lower --min-unique")
        while len(rows) >= args.shard_size or (rows and done + len(rows) >= args.num_seqs):
            take = min(args.shard_size, args.num_seqs - done)
            chunk, rows = rows[:take], rows[take:]
            save_shard(args.out, shard_idx, chunk, [s.used for s in sources])
            shard_idx += 1
            done += len(chunk)
            rate = (done - start_done) / (time.perf_counter() - t0)
            print(
                f"{done}/{args.num_seqs} sequences | {rate:.2f} seq/s | dropped as looping: {dropped} | "
                f"ETA {max(0, args.num_seqs - done) / max(rate, 1e-9) / 60:.0f} min",
                flush=True,
            )
            if done >= args.num_seqs:
                return


if __name__ == "__main__":
    main()
    # Streaming datasets can hang in pyarrow's thread-pool destructor at interpreter exit.
    # Every shard is already on disk, so flush and skip the C-level teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
