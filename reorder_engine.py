"""Reference-shaped engine: the same model calls as the oracle, in a different order.

Every forward holds one request: either a prefill chunk of up to 128 tokens, aligned to the start of
the prompt, or a single decode token. Each request therefore gets the same sequence of forwards it
gets when it runs alone. The scheduler only chooses the order across requests.

One step is at most `decode_cap` decode forwards, longest-streaming requests first, followed by one
prefill chunk for the request with the fewest chunks left. Streams beyond the cap wait until an
older one finishes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from transformers import DynamicCache

from baseline import EngineStats

CHUNK = 128  # the reference's chunk size; changing it changes the arithmetic


@dataclass(eq=False)
class _Request:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    order: int
    cache: DynamicCache
    prefill_pos: int = 0
    emitted: int = 0
    last_token: int = 0


class ReorderEngine:
    def __init__(self, context, decode_cap: int = 4, prefix_cache: bool = True, max_prefixes: int = 16) -> None:
        self.target = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.decode_cap = decode_cap
        self.use_prefix_cache = prefix_cache
        self.max_prefixes = max_prefixes
        self.queue: list[dict] = []
        self.prefilling: list[_Request] = []
        self.streaming: list[_Request] = []  # in order of first token
        self.prefixes: dict[tuple[int, ...], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.admitted = 0
        self.stats = EngineStats()

    def has_work(self) -> bool:
        return bool(self.queue or self.prefilling or self.streaming)

    def _admit(self) -> None:
        while self.queue and len(self.prefilling) + len(self.streaming) < self.max_active:
            i = min(range(len(self.queue)), key=lambda i: len(self.queue[i]["prompt_ids"]))
            row = self.queue.pop(i)
            self.admitted += 1
            self.prefilling.append(_Request(row["request_id"], row["prompt_ids"], row["output_tokens"],
                                            self.admitted, DynamicCache()))

    def _forward(self, req: _Request, ids: list[int]) -> int:
        """Exactly the reference's call: one request, its own growing cache, greedy pick of the last position."""
        out = self.target(input_ids=torch.tensor([ids], dtype=torch.long, device=self.device),
                          past_key_values=req.cache, use_cache=True)
        req.cache = out.past_key_values
        return int(out.logits[0, -1].argmax(dim=-1).item())

    # Reused prefixes end on a chunk boundary, so the copied state is what this request would compute.
    def _load_prefix(self, req: _Request) -> None:
        for length in range((len(req.prompt_ids) - 1) // CHUNK * CHUNK, 0, -CHUNK):
            saved = self.prefixes.get(tuple(req.prompt_ids[:length]))
            if saved is not None:
                for layer, (keys, values) in enumerate(saved):
                    req.cache.update(keys.clone(), values.clone(), layer)
                req.prefill_pos = length
                return

    def _save_prefix(self, req: _Request) -> None:
        key = tuple(req.prompt_ids[: req.prefill_pos])
        if key not in self.prefixes and len(self.prefixes) < self.max_prefixes:
            self.prefixes[key] = [(layer.keys.clone(), layer.values.clone()) for layer in req.cache.layers]

    def _commit(self, req: _Request, token: int, emit: Callable[[str, int], None]) -> bool:
        req.last_token = token
        req.emitted += 1
        emit(req.request_id, token)
        return req.emitted >= req.output_tokens

    def _choose_decodes(self) -> list[_Request]:
        chosen = self.streaming[: self.decode_cap]
        if not chosen and not self.prefilling and self.streaming:  # cap 0: finish the shortest to free slots
            chosen = [min(self.streaming, key=lambda r: r.output_tokens - r.emitted)]
        return chosen

    @torch.inference_mode()
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        self.stats.steps += 1
        self.queue.extend(arrivals)
        self._admit()

        for req in self._choose_decodes():
            self.stats.decode_calls += 1
            if self._commit(req, self._forward(req, [req.last_token]), emit):
                self.streaming.remove(req)
        self._admit()

        if not self.prefilling:
            return
        req = min(self.prefilling, key=lambda r: (-(-(len(r.prompt_ids) - r.prefill_pos) // CHUNK), r.order))
        if req.prefill_pos == 0 and self.use_prefix_cache:
            self._load_prefix(req)
        start, end = req.prefill_pos, min(req.prefill_pos + CHUNK, len(req.prompt_ids))
        token = self._forward(req, req.prompt_ids[start:end])
        req.prefill_pos = end
        self.stats.prefill_calls += 1
        self.stats.prefill_tokens += end - start
        if end < len(req.prompt_ids):
            if self.use_prefix_cache:
                self._save_prefix(req)
        else:
            self.prefilling.remove(req)
            if not self._commit(req, token, emit):
                self.streaming.append(req)
