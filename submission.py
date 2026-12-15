from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

import torch

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


class _SinglePrefillCache:
    """Zero-copy view into one slot of the pre-allocated KV pool for single-request prefill."""

    is_compileable = False

    def __init__(self, k_pool: list[torch.Tensor], v_pool: list[torch.Tensor], slot: int, start_pos: int, end_pos: int):
        self.k_pool = k_pool
        self.v_pool = v_pool
        self.slot = slot
        self.start_pos = start_pos
        self.end_pos = end_pos

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self.start_pos

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.start_pos

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.end_pos, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s, e = self.start_pos, self.end_pos
        self.k_pool[layer_idx][self.slot, :, s:e, :] = key_states[0]
        self.v_pool[layer_idx][self.slot, :, s:e, :] = value_states[0]
        return (
            self.k_pool[layer_idx][self.slot : self.slot + 1, :, :e, :],
            self.v_pool[layer_idx][self.slot : self.slot + 1, :, :e, :],
        )


class _BatchedVerifyCache:
    """Vectorized gather/scatter view into active slots for batched decode or speculative verify."""

    is_compileable = False

    def __init__(
        self,
        k_pool: list[torch.Tensor],
        v_pool: list[torch.Tensor],
        slot_idx: torch.Tensor,
        start_lens: torch.Tensor,
        max_kv_len: int,
        q_len: int,
    ):
        self.k_pool = k_pool
        self.v_pool = v_pool
        self.slot_idx = slot_idx
        self.pos_idx = start_lens.unsqueeze(1) + torch.arange(q_len, device=slot_idx.device).unsqueeze(0)
        self.max_kv_len = max_kv_len
        self.min_seq_len = int(start_lens.min().item())

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self.min_seq_len

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.min_seq_len

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.max_kv_len, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.k_pool[layer_idx][self.slot_idx, :, self.pos_idx, :] = key_states.permute(0, 2, 1, 3)
        self.v_pool[layer_idx][self.slot_idx, :, self.pos_idx, :] = value_states.permute(0, 2, 1, 3)
        s = self.slot_idx.squeeze(1)
        return (
            self.k_pool[layer_idx][s, :, : self.max_kv_len, :],
            self.v_pool[layer_idx][s, :, : self.max_kv_len, :],
        )


class _PackedCache:
    """Block-diagonal packed KV cache for one combined forward across decoders + prefill chunk."""

    is_compileable = False

    def __init__(
        self,
        k_pool: list[torch.Tensor],
        v_pool: list[torch.Tensor],
        segments: list[tuple[int, int, int]],
        total_kv: int,
    ) -> None:
        self.k_pool = k_pool
        self.v_pool = v_pool
        self.segments = segments
        self.total_kv = total_kv
        self.max_past = max(p for _, p, _ in segments)

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self.max_past

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.max_past

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.total_kv, 0

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None, **kwargs):
        k_chunks = []
        v_chunks = []
        q_off = 0
        kp = self.k_pool[layer_idx]
        vp = self.v_pool[layer_idx]
        for slot, past_len, q_len in self.segments:
            end = past_len + q_len
            kp[slot, :, past_len:end, :] = key_states[0, :, q_off : q_off + q_len, :]
            vp[slot, :, past_len:end, :] = value_states[0, :, q_off : q_off + q_len, :]
            k_chunks.append(kp[slot : slot + 1, :, :end, :])
            v_chunks.append(vp[slot : slot + 1, :, :end, :])
            q_off += q_len
        return torch.cat(k_chunks, dim=2), torch.cat(v_chunks, dim=2)


@dataclass
class _ActiveReq:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    slot: int
    order: int
    prefill_pos: int = 0
    emitted: int = 0
    last_token: int | None = None
    in_decode: bool = False
    prefix_checked: bool = False
    ngram_misses: int = 0
    ngram_cooldown: int = 0


@dataclass
class EngineStats:
    decode_calls: int = 0
    decode_tokens: int = 0
    decode_ms: float = 0.0
    prefill_calls: int = 0
    prefill_tokens: int = 0
    prefill_ms: float = 0.0
    prefix_hits: int = 0
    prefix_saved_tokens: int = 0
    spec_proposed: int = 0
    spec_accepted: int = 0
    steps: int = 0
    step_total_ms: float = 0.0

    @property
    def overhead_ms(self) -> float:
        return max(0.0, self.step_total_ms - self.decode_ms - self.prefill_ms)


@dataclass
class EngineConfig:
    draft_k: int = 7
    cross_request_ngram: bool = True
    use_prefix_cache: bool = True
    use_srpt: bool = True
    use_packed: bool = True
    decode_chunk_size: int = 128
    idle_chunk_size: int = 128
    prefix_block: int = 64
    tie_margin: float = 0.05  # 0 switches the near-tie re-check off


class TwoClocksEngine:
    """Sarathi-packed + batched-decode + prefix-cache + O(1) cross-request n-gram engine.

    Variants:
    - "optimized": Enables Sarathi packed decode+prefill, O(1) cross-request n-gram (k=7),
                   adaptive chunking, SRPT, and prefix cache.
    - "ablation":  Disables Sarathi packed decode+prefill (runs separate decode & prefill
                   forwards), keeping all other mechanisms fixed for a controlled comparison.
    """

    def __init__(
        self,
        context: Context,
        variant: Literal["optimized", "ablation"],
        config: EngineConfig | None = None,
    ) -> None:
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = context.max_active
        self.variant = variant

        if config is None:
            config = EngineConfig(use_packed=(variant == "optimized"))
        self.config = config
        self.draft_k = config.draft_k
        self.cross_request_ngram = config.cross_request_ngram
        self.use_prefix_cache = config.use_prefix_cache
        self.use_srpt = config.use_srpt
        self.use_packed = config.use_packed
        self.decode_chunk_size = config.decode_chunk_size
        self.idle_chunk_size = config.idle_chunk_size
        self.prefix_block = config.prefix_block
        self.tie_margin = config.tie_margin

        cfg = self.target.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.hidden_size // cfg.num_attention_heads)
        self.max_seq_len = 896
        self.dtype = next(self.target.parameters()).dtype
        self.neg_inf = torch.finfo(self.dtype).min

        # Pre-allocate static KV pool (zero-initialized to prevent NaN in masked tail)
        self.k_pool = [
            torch.zeros((self.max_active, self.num_kv_heads, self.max_seq_len, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_pool = [
            torch.zeros((self.max_active, self.num_kv_heads, self.max_seq_len, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]

        q_max = 1 + self.draft_k
        self.mask_buf = torch.zeros((self.max_active, 1, q_max, self.max_seq_len), dtype=self.dtype, device=self.device)
        self._max_packed_q = 256
        self._max_packed_kv = 4096
        self.packed_mask_buf = torch.zeros((1, 1, self._max_packed_q, self._max_packed_kv), dtype=self.dtype, device=self.device)
        self.tril_buf = torch.tril(torch.ones((self._max_packed_q, self._max_packed_q), dtype=torch.bool, device=self.device))

        self.free_slots: list[int] = list(range(self.max_active - 1, -1, -1))
        self.queue: list[Request] = []
        self.active: list[_ActiveReq] = []
        self.histories: dict[str, list[int]] = {}
        self.ngram_pool: dict[tuple[int, ...], list[int]] = {}
        self._order_counter = 0

        self.prefix_cache: dict[tuple[int, ...], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        self.stats = EngineStats()

    def has_work(self) -> bool:
        return bool(self.queue or self.active)

    def _index_ngrams(self, seq: list[int], start_idx: int = 0) -> None:
        if self.draft_k <= 0:
            return
        L = len(seq)
        k = self.draft_k
        for n in (2, 3, 4):
            lo = max(0, start_idx - n - k + 1)
            for i in range(lo, L - n):
                self.ngram_pool[tuple(seq[i : i + n])] = seq[i + n : min(i + n + k, L)]

    def _lookup_ngram(self, hist: list[int]) -> list[int]:
        L = len(hist)
        for n in (4, 3, 2):
            if L >= n:
                cand = self.ngram_pool.get(tuple(hist[-n:]))
                if cand:
                    return cand
        return []

    def _admit(self) -> None:
        while self.free_slots and self.queue:
            if self.use_srpt:
                best_i = min(range(len(self.queue)), key=lambda i: len(self.queue[i]["prompt_ids"]))
                req = self.queue.pop(best_i)
            else:
                req = self.queue.pop(0)
            slot = self.free_slots.pop()
            self._order_counter += 1
            hist = list(req["prompt_ids"])
            self.histories[req["request_id"]] = hist
            if self.cross_request_ngram:
                self._index_ngrams(hist, 0)
            self.active.append(
                _ActiveReq(
                    request_id=req["request_id"],
                    prompt_ids=req["prompt_ids"],
                    output_tokens=req["output_tokens"],
                    slot=slot,
                    order=self._order_counter,
                )
            )

    def _try_load_prefix(self, req: _ActiveReq) -> None:
        req.prefix_checked = True
        if not self.use_prefix_cache:
            return
        max_match = len(req.prompt_ids) - 1
        if max_match < self.prefix_block:
            return
        aligned = (max_match // self.prefix_block) * self.prefix_block
        for length in range(aligned, self.prefix_block - 1, -self.prefix_block):
            hit = self.prefix_cache.get(tuple(req.prompt_ids[:length]))
            if hit is not None:
                k_list, v_list = hit
                for layer_idx in range(self.num_layers):
                    self.k_pool[layer_idx][req.slot, :, :length, :] = k_list[layer_idx]
                    self.v_pool[layer_idx][req.slot, :, :length, :] = v_list[layer_idx]
                req.prefill_pos = length
                self.stats.prefix_hits += 1
                self.stats.prefix_saved_tokens += length
                return

    def _maybe_store_prefix(self, req: _ActiveReq) -> None:
        if not self.use_prefix_cache or len(self.prefix_cache) >= 16:
            return
        aligned = ((len(req.prompt_ids) - 1) // self.prefix_block) * self.prefix_block
        if aligned < self.prefix_block:
            return
        key = tuple(req.prompt_ids[:aligned])
        if key not in self.prefix_cache:
            k_list = [self.k_pool[l][req.slot, :, :aligned, :].clone() for l in range(self.num_layers)]
            v_list = [self.v_pool[l][req.slot, :, :aligned, :].clone() for l in range(self.num_layers)]
            self.prefix_cache[key] = (k_list, v_list)

    def _prepare_ngram_batch(self, decoders: list[_ActiveReq]):
        if self.draft_k > 0:
            cands: list[list[int]] = []
            for r in decoders:
                if r.ngram_cooldown > 0:
                    r.ngram_cooldown -= 1
                    cands.append([])
                else:
                    cands.append(self._lookup_ngram(self.histories[r.request_id]))
            max_cand = max((len(c) for c in cands), default=0)
            max_rem = max(min(8, r.output_tokens - r.emitted) for r in decoders)
            step_k = min(self.draft_k, max_cand, max(0, max_rem - 1))
        else:
            cands = [[] for _ in decoders]
            step_k = 0
        drafts = [
            (c[:step_k] + [r.last_token] * max(0, step_k - len(c))) if step_k > 0 else []
            for r, c in zip(decoders, cands)
        ]
        return cands, drafts, step_k

    def _reverify_token_solo(self, slot: int, pos: int, tok_id: int) -> int:
        """Re-run a single token at batch=1 to resolve FP16 near-ties identically to the oracle."""
        input_ids = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
        position_ids = torch.tensor([[pos]], dtype=torch.long, device=self.device)
        cache_position = torch.tensor([pos], dtype=torch.long, device=self.device)
        cache = _SinglePrefillCache(self.k_pool, self.v_pool, slot, pos, pos + 1)
        out = self.target(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=cache,
            use_cache=True,
        )
        return int(out.logits[0, -1].argmax(dim=-1).item())

    def _picks(self, logits: torch.Tensor) -> tuple[list, list]:
        """(values, ids) per position, with ids[...][0] the greedy pick.

        With the re-check off this is plain argmax, which gives a tie to the lowest token ID (topk does
        not promise that), and the values are placeholders that are never read.
        """
        if self.tie_margin <= 0:
            ids = logits.argmax(dim=-1, keepdim=True).tolist()
            return ids, ids
        top = logits.topk(2, dim=-1)
        return top.values.tolist(), top.indices.tolist()

    def _commit_decoder(
        self,
        r: _ActiveReq,
        d: list[int],
        c: list[int],
        p_vals: list[list[float]],
        p_idx: list[list[int]],
        step_k: int,
        emit,
    ) -> bool:
        rem = min(8, r.output_tokens - r.emitted)
        base_pos = len(r.prompt_ids) + r.emitted - 1
        tok0 = p_idx[0][0]
        if self.tie_margin > 0 and (p_vals[0][0] - p_vals[0][1]) <= self.tie_margin:
            tok0 = self._reverify_token_solo(r.slot, base_pos, r.last_token)
            committed = [tok0]
            # Stop speculative chain after a solo re-verify so subsequent tokens use exact KV
        else:
            committed = [tok0]
            if step_k > 0 and c:
                usable = min(len(c), step_k, max(0, rem - 1))
                self.stats.spec_proposed += usable
                accepted_here = 0
                for j in range(usable):
                    if len(committed) >= rem:
                        break
                    pj_tok = p_idx[j][0] if j > 0 else tok0
                    if j > 0 and self.tie_margin > 0 and (p_vals[j][0] - p_vals[j][1]) <= self.tie_margin:
                        pj_tok = self._reverify_token_solo(r.slot, base_pos + j, d[j - 1])
                        if pj_tok != d[j - 1]:
                            # Draft mismatch at j-1; already committed up to j
                            break
                    if pj_tok == d[j]:
                        next_tok = p_idx[j + 1][0]
                        if self.tie_margin > 0 and (p_vals[j + 1][0] - p_vals[j + 1][1]) <= self.tie_margin:
                            next_tok = self._reverify_token_solo(r.slot, base_pos + j + 1, d[j])
                            self.stats.spec_accepted += 1
                            accepted_here += 1
                            committed.append(next_tok)
                            break
                        self.stats.spec_accepted += 1
                        accepted_here += 1
                        committed.append(next_tok)
                    else:
                        break
                if accepted_here > 0:
                    r.ngram_misses = 0
                else:
                    r.ngram_misses += 1
                    if r.ngram_misses >= 3:
                        r.ngram_cooldown = 3
                        r.ngram_misses = 0
        hist = self.histories[r.request_id]
        old_len = len(hist)
        for tok in committed:
            hist.append(tok)
            r.emitted += 1
            emit(r.request_id, tok)
        self._index_ngrams(hist, old_len)
        r.last_token = committed[-1]
        if r.emitted >= r.output_tokens:
            self.histories.pop(r.request_id, None)
            return True
        return False

    def _run_batched_decode(self, decoders: list[_ActiveReq], emit) -> None:
        t0 = time.perf_counter()
        b = len(decoders)
        cands, drafts, step_k = self._prepare_ngram_batch(decoders)
        q_len = 1 + step_k

        seq_lens_list = [len(r.prompt_ids) + r.emitted - 1 for r in decoders]
        max_kv_len = max(seq_lens_list) + q_len
        slot_col = torch.tensor([[r.slot] for r in decoders], dtype=torch.long, device=self.device)
        seq_len_t = torch.tensor(seq_lens_list, dtype=torch.long, device=self.device)

        in_rows = [[r.last_token] + d for r, d in zip(decoders, drafts)] if step_k > 0 else [[r.last_token] for r in decoders]
        input_ids = torch.tensor(in_rows, dtype=torch.long, device=self.device)
        q_offsets = torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(0)
        position_ids = seq_len_t.unsqueeze(1) + q_offsets
        cache_position = torch.arange(q_len, dtype=torch.long, device=self.device)

        if b == 1 and step_k == 0:
            req = decoders[0]
            pos = seq_lens_list[0]
            cache = _SinglePrefillCache(self.k_pool, self.v_pool, req.slot, pos, pos + 1)
            out = self.target(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_position=torch.tensor([pos], dtype=torch.long, device=self.device),
                past_key_values=cache,
                use_cache=True,
            )
        else:
            mask = self.mask_buf[:b, :, :q_len, :max_kv_len]
            kv_arange = torch.arange(max_kv_len, device=self.device).view(1, 1, max_kv_len)
            valid = kv_arange <= (seq_len_t.view(b, 1) + q_offsets).unsqueeze(2)
            mask.fill_(self.neg_inf)
            mask.masked_fill_(valid.unsqueeze(1), 0.0)

            cache = _BatchedVerifyCache(self.k_pool, self.v_pool, slot_col, seq_len_t, max_kv_len, q_len)
            out = self.target(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=position_ids,
                cache_position=cache_position,
                past_key_values=cache,
                use_cache=True,
            )

        p_vals_all, p_idx_all = self._picks(out.logits)
        self.stats.decode_calls += 1
        self.stats.decode_tokens += b
        self.stats.decode_ms += (time.perf_counter() - t0) * 1000.0

        finished_slots = [
            r.slot
            for r, d, c, pv, pi in zip(decoders, drafts, cands, p_vals_all, p_idx_all)
            if self._commit_decoder(r, d, c, pv, pi, step_k, emit)
        ]
        if finished_slots:
            done_set = set(finished_slots)
            self.active = [r for r in self.active if r.slot not in done_set]
            self.free_slots.extend(finished_slots)
            self._admit()

    def _run_single_prefill(self, req: _ActiveReq, chunk_sz: int, emit) -> None:
        if not req.prefix_checked:
            self._try_load_prefix(req)
        t0 = time.perf_counter()
        start = req.prefill_pos
        end = min(start + chunk_sz, len(req.prompt_ids))
        chunk = req.prompt_ids[start:end]

        input_ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
        position_ids = torch.arange(start, end, dtype=torch.long, device=self.device).unsqueeze(0)
        cache_position = torch.arange(start, end, dtype=torch.long, device=self.device)
        cache = _SinglePrefillCache(self.k_pool, self.v_pool, req.slot, start, end)

        out = self.target(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=cache,
            use_cache=True,
        )
        req.prefill_pos = end
        is_final = end >= len(req.prompt_ids)
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item()) if is_final else -1

        self.stats.prefill_calls += 1
        self.stats.prefill_tokens += len(chunk)
        self.stats.prefill_ms += (time.perf_counter() - t0) * 1000.0

        if is_final:
            self._maybe_store_prefix(req)
            req.in_decode = True
            req.last_token = next_tok
            req.emitted += 1
            hist = self.histories[req.request_id]
            old_len = len(hist)
            hist.append(next_tok)
            self._index_ngrams(hist, old_len)
            emit(req.request_id, next_tok)
            if req.emitted >= req.output_tokens:
                self.active = [r for r in self.active if r.slot != req.slot]
                self.free_slots.append(req.slot)
                self.histories.pop(req.request_id, None)

    @torch.inference_mode()
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        t_step0 = time.perf_counter()
        self.stats.steps += 1

        if arrivals:
            self.queue.extend(arrivals)
        self._admit()

        decoders = [r for r in self.active if r.in_decode]
        prefillers = [r for r in self.active if not r.in_decode]

        if self.use_packed and decoders and prefillers:
            # Sarathi-style packed step: combine decoders + 1 prefill chunk in ONE forward pass.
            preq = min(prefillers, key=lambda r: (len(r.prompt_ids) - r.prefill_pos, r.order))
            if not preq.prefix_checked:
                self._try_load_prefix(preq)
            p_start = preq.prefill_pos
            p_end = min(p_start + self.decode_chunk_size, len(preq.prompt_ids))
            p_chunk = preq.prompt_ids[p_start:p_end]
            p_len = len(p_chunk)

            t0 = time.perf_counter()
            cands, drafts, step_k = self._prepare_ngram_batch(decoders)
            q_dec = 1 + step_k

            packed_ids: list[int] = []
            packed_pos: list[int] = []
            segments: list[tuple[int, int, int]] = []
            for r, d in zip(decoders, drafts):
                past = len(r.prompt_ids) + r.emitted - 1
                packed_ids.extend([r.last_token] + d)
                packed_pos.extend(range(past, past + q_dec))
                segments.append((r.slot, past, q_dec))

            packed_ids.extend(p_chunk)
            packed_pos.extend(range(p_start, p_end))
            segments.append((preq.slot, p_start, p_len))

            total_q = len(packed_ids)
            total_kv = sum(past + ql for _, past, ql in segments)
            if total_q > self._max_packed_q or total_kv > self._max_packed_kv:
                self._max_packed_q = max(self._max_packed_q, total_q)
                self._max_packed_kv = max(self._max_packed_kv, total_kv)
                self.packed_mask_buf = torch.zeros((1, 1, self._max_packed_q, self._max_packed_kv), dtype=self.dtype, device=self.device)
                self.tril_buf = torch.tril(torch.ones((self._max_packed_q, self._max_packed_q), dtype=torch.bool, device=self.device))

            mask = self.packed_mask_buf[:, :, :total_q, :total_kv]
            mask.fill_(self.neg_inf)
            q_off = 0
            kv_off = 0
            for _, past, ql in segments:
                mask[0, 0, q_off : q_off + ql, kv_off : kv_off + past] = 0.0
                mask[0, 0, q_off : q_off + ql, kv_off + past : kv_off + past + ql].masked_fill_(
                    self.tril_buf[:ql, :ql], 0.0
                )
                q_off += ql
                kv_off += past + ql

            input_ids = torch.tensor([packed_ids], dtype=torch.long, device=self.device)
            position_ids = torch.tensor([packed_pos], dtype=torch.long, device=self.device)
            cache = _PackedCache(self.k_pool, self.v_pool, segments, total_kv)
            out = self.target(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            )
            all_vals, all_idx = self._picks(out.logits[0])
            self.stats.decode_calls += 1
            self.stats.decode_tokens += len(decoders)
            self.stats.prefill_calls += 1
            self.stats.prefill_tokens += p_len
            self.stats.decode_ms += (time.perf_counter() - t0) * 1000.0

            finished_slots: list[int] = []
            q_off = 0
            for r, d, c in zip(decoders, drafts, cands):
                pv = all_vals[q_off : q_off + q_dec]
                pi = all_idx[q_off : q_off + q_dec]
                q_off += q_dec
                if self._commit_decoder(r, d, c, pv, pi, step_k, emit):
                    finished_slots.append(r.slot)

            preq.prefill_pos = p_end
            if p_end >= len(preq.prompt_ids):
                self._maybe_store_prefix(preq)
                next_tok = all_idx[-1][0]
                if self.tie_margin > 0 and (all_vals[-1][0] - all_vals[-1][1]) <= self.tie_margin:
                    next_tok = self._reverify_token_solo(preq.slot, p_end - 1, preq.prompt_ids[-1])
                preq.in_decode = True
                preq.last_token = next_tok
                preq.emitted += 1
                hist = self.histories[preq.request_id]
                old_len = len(hist)
                hist.append(next_tok)
                self._index_ngrams(hist, old_len)
                emit(preq.request_id, next_tok)
                if preq.emitted >= preq.output_tokens:
                    finished_slots.append(preq.slot)
                    self.histories.pop(preq.request_id, None)

            if finished_slots:
                done = set(finished_slots)
                self.active = [r for r in self.active if r.slot not in done]
                self.free_slots.extend(finished_slots)
                self._admit()
        else:
            if decoders:
                self._run_batched_decode(decoders, emit)
                prefillers = [r for r in self.active if not r.in_decode]
            if prefillers:
                preq = (
                    min(prefillers, key=lambda r: (len(r.prompt_ids) - r.prefill_pos, r.order))
                    if self.use_srpt
                    else min(prefillers, key=lambda r: r.order)
                )
                chunk_sz = self.decode_chunk_size if any(r.in_decode for r in self.active) else self.idle_chunk_size
                self._run_single_prefill(preq, chunk_sz, emit)

        self.stats.step_total_ms += (time.perf_counter() - t_step0) * 1000.0


def make_engine(
    context: Context,
    variant: Literal["optimized", "ablation", "two_clocks", "fast_qwen2_compiled", "fast_qwen2_triton"],
) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    if variant == "optimized":
        from fast_qwen2 import FastSarathiEngine, get_or_create_runner

        return FastSarathiEngine(context, get_or_create_runner(context, use_cudagraphs=False, compile_layers=False))
    if variant == "fast_qwen2_compiled":
        from fast_qwen2 import FastSarathiEngine, get_or_create_runner

        return FastSarathiEngine(context, get_or_create_runner(context, use_cudagraphs=False, compile_layers=True))
    if variant == "fast_qwen2_triton":
        from fast_qwen2 import FastSarathiEngine, get_or_create_runner

        return FastSarathiEngine(
            context, get_or_create_runner(context, use_cudagraphs=False, compile_layers=False, use_triton_rope=True)
        )
    if variant == "two_clocks":
        return TwoClocksEngine(context, "optimized")
    return TwoClocksEngine(context, variant)
