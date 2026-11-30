"""Canary and official-envelope edge-case verification suite."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

from baseline import BaselineEngine
from practice_driver import Context
from submission import make_engine

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


class _SyntheticTarget:
    """Minimal synthetic target matching adapter-canary.json logits contract."""

    def __init__(self, rows: list[list[float]], device: str = "cpu") -> None:
        self.rows = rows
        self.device = device
        self.config = SimpleNamespace(
            num_hidden_layers=1,
            num_key_value_heads=1,
            hidden_size=4,
            num_attention_heads=1,
        )
        self._p = torch.zeros(1, dtype=torch.float32, device=device)

    def parameters(self):
        return iter([self._p])

    def __call__(self, input_ids, past_key_values=None, attention_mask=None, position_ids=None, cache_position=None, use_cache=True):
        b, q = input_ids.shape
        pos0 = int(position_ids[0, 0].item()) if position_ids is not None else 0
        # Map sequence position to canary row: prompt has len 2 (pos 0,1 -> row 0), then pos 2 -> row 1, pos 3 -> row 2, pos 4 -> row 3
        logits = torch.zeros((b, q, len(self.rows[0])), dtype=torch.float32, device=self.device)
        for bi in range(b):
            for qi in range(q):
                p = (pos0 + qi) if position_ids is None else int(position_ids[bi, qi].item())
                row_idx = max(0, min(len(self.rows) - 1, p - 1))
                logits[bi, qi] = torch.tensor(self.rows[row_idx], dtype=torch.float32, device=self.device)
        k = torch.zeros((b, 1, q, 4), dtype=torch.float32, device=self.device)
        v = torch.zeros((b, 1, q, 4), dtype=torch.float32, device=self.device)
        if past_key_values is not None:
            past_key_values.update(k, v, 0)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def test_canary() -> None:
    canary = json.loads(Path("adapter-canary.json").read_text(encoding="utf-8"))
    synth = _SyntheticTarget(canary["next_token_logits"], device="cpu")
    ctx = Context(target=synth, device="cpu", eos_id=canary["eos_id"], max_active=8)

    for variant in ("ablation", "optimized"):
        eng = make_engine(ctx, variant)
        emitted: list[int] = []
        req = dict(canary["request"])
        steps = 0
        while len(emitted) < req["output_tokens"] and steps < 20:
            batch_step_counts: dict[str, int] = {}

            def emit(rid: str, tok: int) -> None:
                assert isinstance(tok, int), f"Token must be Python int, got {type(tok)}"
                batch_step_counts[rid] = batch_step_counts.get(rid, 0) + 1
                assert batch_step_counts[rid] <= 8, "Exceeded 8 commits per request per step"
                emitted.append(tok)

            eng.step([req] if steps == 0 else [], emit)
            steps += 1
        assert emitted == canary["expected_token_ids"], (
            f"Canary {variant} mismatch: expected {canary['expected_token_ids']}, got {emitted}"
        )
    print("[PASS] adapter-canary.json (tie-breaking + EOS non-termination + int type + <=8 commits/step)")


def _run_to_completion(engine, requests: list[dict]) -> dict[str, list[int]]:
    budgets = {r["request_id"]: r["output_tokens"] for r in requests}
    out: dict[str, list[int]] = {rid: [] for rid in budgets}

    def emit(rid: str, tok: int) -> None:
        assert isinstance(tok, int)
        out[rid].append(tok)

    first = True
    steps = 0
    while any(len(out[rid]) < budgets[rid] for rid in budgets):
        steps += 1
        assert steps < 500, "Engine stalled!"
        engine.step(requests if first else [], emit)
        first = False
    return out


def test_edge_cases() -> None:
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to("cuda").eval()
    ctx = Context(target=model, device="cuda", eos_id=int(tok.eos_token_id), max_active=8)

    shared_prefix = [100, 200, 300, 400] * 32  # 128 tokens
    # 14 requests (> max_active=8): 1-token prompt, output_tokens=1, output_tokens=64, non-aligned lengths, repeated & shared prefixes
    edge_reqs = [
        {"request_id": "e_1tok_1out", "arrival_ms": 0.0, "prompt_ids": [17], "output_tokens": 1},
        {"request_id": "e_1tok_16out", "arrival_ms": 0.0, "prompt_ids": [21], "output_tokens": 16},
        {"request_id": "e_7tok_64out", "arrival_ms": 0.0, "prompt_ids": [10, 20, 30, 40, 50, 60, 70], "output_tokens": 64},
        {"request_id": "e_129tok", "arrival_ms": 0.0, "prompt_ids": shared_prefix + [999], "output_tokens": 12},
        {"request_id": "e_shared_a", "arrival_ms": 0.0, "prompt_ids": shared_prefix + [111, 222, 333], "output_tokens": 10},
        {"request_id": "e_shared_b", "arrival_ms": 0.0, "prompt_ids": shared_prefix + [111, 222, 333], "output_tokens": 10},
        {"request_id": "e_768tok", "arrival_ms": 0.0, "prompt_ids": ([42, 43, 44, 45] * 192)[:768], "output_tokens": 8},
        {"request_id": "e_queue_8", "arrival_ms": 0.0, "prompt_ids": [55] * 65, "output_tokens": 5},
        {"request_id": "e_queue_9", "arrival_ms": 0.0, "prompt_ids": [66] * 130, "output_tokens": 5},
        {"request_id": "e_queue_10", "arrival_ms": 0.0, "prompt_ids": shared_prefix + [777], "output_tokens": 5},
    ]

    ref = _run_to_completion(BaselineEngine(ctx, chunk_size=128), edge_reqs)
    for variant in ("ablation", "optimized"):
        # Run twice consecutively to verify no state leakage across replays
        for trial in (1, 2):
            got = _run_to_completion(make_engine(ctx, variant), edge_reqs)
            for rid, exp in ref.items():
                assert got[rid] == exp, f"{variant} trial {trial} mismatch on {rid}: exp={exp}, got={got[rid]}"
    print(f"[PASS] Official envelope edge cases ({len(edge_reqs)} requests, 2 consecutive trials, ablation & optimized)")


if __name__ == "__main__":
    test_canary()
    test_edge_cases()
