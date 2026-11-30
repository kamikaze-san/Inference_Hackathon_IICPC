from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import torch
from transformers import DynamicCache


@dataclass
class _ReqState:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    prefill_pos: int = 0
    emitted: int = 0
    last_token: int | None = None
    past_key_values: DynamicCache | None = None
    in_decode: bool = False


@dataclass
class EngineStats:
    decode_calls: int = 0
    decode_ms: float = 0.0
    prefill_calls: int = 0
    prefill_tokens: int = 0
    prefill_ms: float = 0.0
    steps: int = 0
    step_total_ms: float = 0.0

    @property
    def overhead_ms(self) -> float:
        return max(0.0, self.step_total_ms - self.decode_ms - self.prefill_ms)


class BaselineEngine:
    """Reference target-only baseline matching the problem-statement specification:
    - Admit FIFO up to max_active (8).
    - Decode 1 token per already-decoding request in admission order (1 request/forward).
    - Run one 128-token prefill chunk for the oldest request still in prefill (1 request/forward).
    - Commit 1st token from final prefill chunk's logits.
    """

    def __init__(self, context, chunk_size: int = 128) -> None:
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = context.max_active
        self.chunk_size = chunk_size

        self.queue: deque[dict] = deque()
        self.active: list[_ReqState] = []
        self.stats = EngineStats()

    def has_work(self) -> bool:
        return bool(self.queue or self.active)

    def _admit_fifo(self) -> None:
        while len(self.active) < self.max_active and self.queue:
            req = self.queue.popleft()
            self.active.append(
                _ReqState(
                    request_id=req["request_id"],
                    prompt_ids=req["prompt_ids"],
                    output_tokens=req["output_tokens"],
                    past_key_values=DynamicCache(),
                )
            )

    @torch.inference_mode()
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        t_step0 = time.perf_counter()
        self.stats.steps += 1

        if arrivals:
            self.queue.extend(arrivals)
        self._admit_fifo()

        finished_ids: set[str] = set()

        # 1. Decode one token for each already-decoding request in admission order.
        for req in self.active:
            if not req.in_decode:
                continue
            t0 = time.perf_counter()
            input_ids = torch.tensor([[req.last_token]], dtype=torch.long, device=self.device)
            out = self.target(
                input_ids=input_ids,
                past_key_values=req.past_key_values,
                use_cache=True,
            )
            req.past_key_values = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
            self.stats.decode_calls += 1
            self.stats.decode_ms += (time.perf_counter() - t0) * 1000.0

            req.last_token = next_tok
            req.emitted += 1
            emit(req.request_id, next_tok)
            if req.emitted >= req.output_tokens:
                finished_ids.add(req.request_id)

        if finished_ids:
            self.active = [r for r in self.active if r.request_id not in finished_ids]

        # 2. Process one 128-token prefill chunk for the oldest request still in prefill.
        for req in self.active:
            if req.in_decode:
                continue
            t0 = time.perf_counter()
            end = min(req.prefill_pos + self.chunk_size, len(req.prompt_ids))
            chunk = req.prompt_ids[req.prefill_pos : end]
            input_ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
            out = self.target(
                input_ids=input_ids,
                past_key_values=req.past_key_values,
                use_cache=True,
            )
            req.past_key_values = out.past_key_values
            req.prefill_pos = end
            is_final = req.prefill_pos >= len(req.prompt_ids)
            next_tok = int(out.logits[0, -1].argmax(dim=-1).item()) if is_final else -1
            self.stats.prefill_calls += 1
            self.stats.prefill_tokens += len(chunk)
            self.stats.prefill_ms += (time.perf_counter() - t0) * 1000.0

            if is_final:
                req.in_decode = True
                req.last_token = next_tok
                req.emitted += 1
                emit(req.request_id, next_tok)
                if req.emitted >= req.output_tokens:
                    self.active = [r for r in self.active if r.request_id != req.request_id]
            break

        self.stats.step_total_ms += (time.perf_counter() - t_step0) * 1000.0

