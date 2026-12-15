"""Fast pure-PyTorch Qwen2 runner (fused QKV/MLP, F.rms_norm, contiguous KV slice, Sarathi split-attention)."""
from __future__ import annotations

import importlib.util
import time
from typing import Any

import torch
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


_HAS_TRITON = importlib.util.find_spec("triton") is not None
if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _rope_kv_scatter_kernel(
        qkv_ptr, cos_ptr, sin_ptr, pos_ptr, slot_ptr,
        q_out_ptr, k_pool_ptr, v_pool_ptr,
        stride_qkv_b, stride_qkv_q,
        stride_cos_s, stride_pos_b, stride_pos_q,
        stride_qo_b, stride_qo_h, stride_qo_q,
        stride_kp_s, stride_kp_h, stride_kp_p,
        B, Q,
        Hq: tl.constexpr, Hkv: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
    ):
        pid_bq = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bq // Q
        q_i = pid_bq % Q

        pos = tl.load(pos_ptr + b * stride_pos_b + q_i * stride_pos_q)
        offs = tl.arange(0, HALF_D)
        c1 = tl.load(cos_ptr + pos * stride_cos_s + offs).to(tl.float32)
        c2 = tl.load(cos_ptr + pos * stride_cos_s + HALF_D + offs).to(tl.float32)
        s1 = tl.load(sin_ptr + pos * stride_cos_s + offs).to(tl.float32)
        s2 = tl.load(sin_ptr + pos * stride_cos_s + HALF_D + offs).to(tl.float32)

        qkv_base = qkv_ptr + b * stride_qkv_b + q_i * stride_qkv_q

        if pid_h < Hq:
            h = pid_h
            x1 = tl.load(qkv_base + h * D + offs).to(tl.float32)
            x2 = tl.load(qkv_base + h * D + HALF_D + offs).to(tl.float32)
            o1 = x1 * c1 - x2 * s1
            o2 = x2 * c2 + x1 * s2
            qo_base = q_out_ptr + b * stride_qo_b + h * stride_qo_h + q_i * stride_qo_q
            tl.store(qo_base + offs, o1.to(tl.float16))
            tl.store(qo_base + HALF_D + offs, o2.to(tl.float16))
        else:
            hkv = pid_h - Hq
            slot = tl.load(slot_ptr + b)
            k_base = qkv_base + Hq * D + hkv * D
            k1 = tl.load(k_base + offs).to(tl.float32)
            k2 = tl.load(k_base + HALF_D + offs).to(tl.float32)
            ko1 = k1 * c1 - k2 * s1
            ko2 = k2 * c2 + k1 * s2
            kp_base = k_pool_ptr + slot * stride_kp_s + hkv * stride_kp_h + pos * stride_kp_p
            tl.store(kp_base + offs, ko1.to(tl.float16))
            tl.store(kp_base + HALF_D + offs, ko2.to(tl.float16))

            v_base = qkv_base + (Hq + Hkv) * D + hkv * D
            v1 = tl.load(v_base + offs)
            v2 = tl.load(v_base + HALF_D + offs)
            vp_base = v_pool_ptr + slot * stride_kp_s + hkv * stride_kp_h + pos * stride_kp_p
            tl.store(vp_base + offs, v1)
            tl.store(vp_base + HALF_D + offs, v2)


def triton_rope_kv_scatter(
    qkv: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos_ids: torch.Tensor,
    slots_flat: torch.Tensor,
    k_pool_l: torch.Tensor,
    v_pool_l: torch.Tensor,
    Hq: int = 12,
    Hkv: int = 2,
    D: int = 128,
) -> torch.Tensor:
    b, q, _ = qkv.shape
    q_out = torch.empty((b, Hq, q, D), dtype=qkv.dtype, device=qkv.device)
    grid = (b * q, Hq + Hkv)
    _rope_kv_scatter_kernel[grid](
        qkv, cos_table, sin_table, pos_ids, slots_flat,
        q_out, k_pool_l, v_pool_l,
        qkv.stride(0), qkv.stride(1),
        cos_table.stride(0), pos_ids.stride(0), pos_ids.stride(1),
        q_out.stride(0), q_out.stride(1), q_out.stride(2),
        k_pool_l.stride(0), k_pool_l.stride(1), k_pool_l.stride(2),
        b, q, Hq=Hq, Hkv=Hkv, D=D, HALF_D=D // 2,
        num_warps=2,
    )
    return q_out


class FastQwen2Runner:
    """Flat, zero-HF-overhead runner over Qwen2ForCausalLM's exact FP16 weights."""

    def __init__(
        self,
        target: Any,
        max_active: int = 8,
        max_seq_len: int = 896,
        use_cudagraphs: bool = False,
        compile_layers: bool = False,
        use_triton_rope: bool = False,
    ) -> None:
        cfg = target.config
        self.device = next(target.parameters()).device
        self.dtype = next(target.parameters()).dtype
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.gqa_group = self.num_heads // self.num_kv_heads
        self.force_repeat_kv = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] < 8
        self.head_dim = self.hidden_size // self.num_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.rms_eps = float(cfg.rms_norm_eps)
        self.max_active = max_active
        self.max_seq_len = max_seq_len
        self.neg_inf = torch.finfo(self.dtype).min
        self.use_cudagraphs = use_cudagraphs
        self.compile_layers = bool(compile_layers and _HAS_TRITON)
        self.use_triton_rope = bool(use_triton_rope and _HAS_TRITON)

        self.embed_w = target.model.embed_tokens.weight.detach()
        self.norm_w = target.model.norm.weight.detach()
        self.lm_head_w = target.lm_head.weight.detach()

        pos = torch.arange(max_seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
        dummy = torch.empty((1, max_seq_len, self.hidden_size), device=self.device, dtype=self.dtype)
        cos, sin = target.model.rotary_emb(dummy, pos)
        self.cos_table = cos[0].to(self.dtype).contiguous()
        self.sin_table = sin[0].to(self.dtype).contiguous()

        self.layers = []
        for layer in target.model.layers:
            attn = layer.self_attn
            mlp = layer.mlp
            qkv_w = torch.cat([attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()], dim=0).contiguous()
            qkv_b = torch.cat([attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()], dim=0).contiguous()
            gate_up_w = torch.cat([mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0).contiguous()
            self.layers.append(
                {
                    "in_norm": layer.input_layernorm.weight.detach(),
                    "post_norm": layer.post_attention_layernorm.weight.detach(),
                    "qkv_w": qkv_w,
                    "qkv_b": qkv_b,
                    "o_w": attn.o_proj.weight.detach(),
                    "gate_up_w": gate_up_w,
                    "down_w": mlp.down_proj.weight.detach(),
                }
            )

        self.k_pool = [
            torch.zeros((max_active, self.num_kv_heads, max_seq_len, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_pool = [
            torch.zeros((max_active, self.num_kv_heads, max_seq_len, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]

        self.kv_buckets = tuple(b for b in (256, 512, max_seq_len) if b <= max_seq_len)
        self.graphs: dict[tuple[int, int, int], dict] = {}
        self._decode_layer_fn = (
            torch.compile(self._decode_layer, mode="default", dynamic=True)
            if self.compile_layers
            else self._decode_layer
        )
        if use_cudagraphs:
            self._capture_decode_graphs()

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if self.force_repeat_kv and attn_mask is not None:
            k = k.repeat_interleave(self.gqa_group, dim=1)
            v = v.repeat_interleave(self.gqa_group, dim=1)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True)

    def _decode_layer(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        in_norm: torch.Tensor,
        qkv_w: torch.Tensor,
        qkv_b: torch.Tensor,
        o_w: torch.Tensor,
        post_norm: torch.Tensor,
        gate_up_w: torch.Tensor,
        down_w: torch.Tensor,
        k_pool_l: torch.Tensor,
        v_pool_l: torch.Tensor,
        slot_col: torch.Tensor,
        slots_flat: torch.Tensor,
        pos_idx: torch.Tensor,
        attn_mask: torch.Tensor | None,
        max_kv_len: int,
        is_contig: bool,
    ) -> torch.Tensor:
        b, q_len, _ = x.shape
        h = F.rms_norm(x, (self.hidden_size,), in_norm, self.rms_eps)
        qkv = F.linear(h, qkv_w, qkv_b)
        if self.use_triton_rope:
            q = triton_rope_kv_scatter(
                qkv, self.cos_table, self.sin_table, pos_idx, slots_flat,
                k_pool_l, v_pool_l, Hq=self.num_heads, Hkv=self.num_kv_heads, D=self.head_dim,
            )
        else:
            q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q.view(b, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = (q * cos) + (_rotate_half(q) * sin)
            k = (k * cos) + (_rotate_half(k) * sin)

            k_pool_l[slot_col, :, pos_idx, :] = k.permute(0, 2, 1, 3)
            v_pool_l[slot_col, :, pos_idx, :] = v.permute(0, 2, 1, 3)

        if is_contig:
            k_all = k_pool_l[:b, :, :max_kv_len, :]
            v_all = v_pool_l[:b, :, :max_kv_len, :]
        else:
            k_all = k_pool_l[slots_flat, :, :max_kv_len, :]
            v_all = v_pool_l[slots_flat, :, :max_kv_len, :]

        att = self._sdpa(q, k_all, v_all, attn_mask=attn_mask)
        att = att.transpose(1, 2).contiguous().view(b, q_len, self.hidden_size)
        x = x + F.linear(att, o_w)

        h2 = F.rms_norm(x, (self.hidden_size,), post_norm, self.rms_eps)
        g, u = F.linear(h2, gate_up_w).chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, down_w)

    def _forward_decode_core(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        slot_col: torch.Tensor,
        pos_idx: torch.Tensor,
        attn_mask: torch.Tensor | None,
        max_kv_len: int,
        is_contig: bool = False,
    ) -> torch.Tensor:
        x = F.embedding(input_ids, self.embed_w)
        cos = self.cos_table[pos_ids].unsqueeze(1)
        sin = self.sin_table[pos_ids].unsqueeze(1)
        slots_flat = slot_col.squeeze(1)

        for l_idx, l in enumerate(self.layers):
            x = self._decode_layer_fn(
                x,
                cos,
                sin,
                l["in_norm"],
                l["qkv_w"],
                l["qkv_b"],
                l["o_w"],
                l["post_norm"],
                l["gate_up_w"],
                l["down_w"],
                self.k_pool[l_idx],
                self.v_pool[l_idx],
                slot_col,
                slots_flat,
                pos_idx,
                attn_mask,
                max_kv_len,
                is_contig,
            )

        x = F.rms_norm(x, (self.hidden_size,), self.norm_w, self.rms_eps)
        return F.linear(x, self.lm_head_w)

    def _capture_decode_graphs(self) -> None:
        if self.graphs:
            return
        for b in (4, 8):
            for q_len in (1, 8):
                for kv_buck in self.kv_buckets:
                    s_ids = torch.zeros((b, q_len), dtype=torch.long, device=self.device)
                    s_pos = torch.zeros((b, q_len), dtype=torch.long, device=self.device)
                    s_slots = torch.arange(b, dtype=torch.long, device=self.device).unsqueeze(1)
                    s_pidx = torch.zeros((b, q_len), dtype=torch.long, device=self.device)
                    s_mask = torch.full((b, 1, q_len, kv_buck), self.neg_inf, dtype=self.dtype, device=self.device)
                    s_mask[:, :, :, 0] = 0.0

                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            _ = self._forward_decode_core(s_ids, s_pos, s_slots, s_pidx, s_mask, kv_buck)
                    torch.cuda.current_stream().wait_stream(s)

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        s_out = self._forward_decode_core(s_ids, s_pos, s_slots, s_pidx, s_mask, kv_buck)

                    self.graphs[(b, q_len, kv_buck)] = {
                        "graph": g,
                        "ids": s_ids,
                        "pos": s_pos,
                        "slots": s_slots,
                        "pidx": s_pidx,
                        "mask": s_mask,
                        "out": s_out,
                    }

    def forward_decode(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        slot_col: torch.Tensor,
        pos_idx: torch.Tensor,
        attn_mask: torch.Tensor | None,
        max_kv_len: int,
        is_contig: bool = False,
    ) -> torch.Tensor:
        b, q_len = input_ids.shape
        if self.use_cudagraphs and b >= 3 and q_len in (1, 8) and attn_mask is not None:
            b_buck = 4 if b <= 4 else 8
            kv_buck = next((k for k in self.kv_buckets if max_kv_len <= k), self.max_seq_len)
            if (b_buck, q_len, kv_buck) in self.graphs:
                entry = self.graphs[(b_buck, q_len, kv_buck)]
                entry["ids"].zero_()
                entry["ids"][:b].copy_(input_ids)
                entry["pos"].zero_()
                entry["pos"][:b].copy_(pos_ids)
                entry["slots"].fill_(self.max_active - 1)
                entry["slots"][:b].copy_(slot_col)
                entry["pidx"].fill_(self.max_seq_len - 1)
                entry["pidx"][:b].copy_(pos_idx)
                entry["mask"].fill_(self.neg_inf)
                entry["mask"][:b, :, :, :max_kv_len].copy_(attn_mask)
                entry["graph"].replay()
                return entry["out"][:b]
        return self._forward_decode_core(input_ids, pos_ids, slot_col, pos_idx, attn_mask, max_kv_len, is_contig=is_contig)

    def forward_single_prefill(self, slot: int, start: int, end: int, chunk: list[int]) -> torch.Tensor:
        q_len = end - start
        input_ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
        x = F.embedding(input_ids, self.embed_w)
        cos = self.cos_table[start:end].unsqueeze(0).unsqueeze(0)
        sin = self.sin_table[start:end].unsqueeze(0).unsqueeze(0)

        for l_idx, l in enumerate(self.layers):
            h = F.rms_norm(x, (self.hidden_size,), l["in_norm"], self.rms_eps)
            qkv = F.linear(h, l["qkv_w"], l["qkv_b"])
            q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q.view(1, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(1, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(1, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = (q * cos) + (_rotate_half(q) * sin)
            k = (k * cos) + (_rotate_half(k) * sin)

            self.k_pool[l_idx][slot, :, start:end, :] = k[0]
            self.v_pool[l_idx][slot, :, start:end, :] = v[0]

            k_all = self.k_pool[l_idx][slot : slot + 1, :, :end, :]
            v_all = self.v_pool[l_idx][slot : slot + 1, :, :end, :]

            if start == 0:
                att = self._sdpa(q, k_all, v_all, is_causal=True)
            else:
                cmask = torch.zeros((1, 1, q_len, end), dtype=self.dtype, device=self.device)
                tri = torch.triu(torch.ones((q_len, q_len), dtype=torch.bool, device=self.device), diagonal=1)
                cmask[:, :, :, start:].masked_fill_(tri, self.neg_inf)
                att = self._sdpa(q, k_all, v_all, attn_mask=cmask)

            att = att.transpose(1, 2).contiguous().view(1, q_len, self.hidden_size)
            x = x + F.linear(att, l["o_w"])

            h2 = F.rms_norm(x, (self.hidden_size,), l["post_norm"], self.rms_eps)
            g, u = F.linear(h2, l["gate_up_w"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(g) * u, l["down_w"])

        x = F.rms_norm(x[:, -1:, :], (self.hidden_size,), self.norm_w, self.rms_eps)
        return F.linear(x, self.lm_head_w)

    def forward_packed_split(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        dec_slot_col: torch.Tensor,
        dec_pos_idx: torch.Tensor,
        dec_mask: torch.Tensor | None,
        dec_max_kv: int,
        pre_slot: int,
        p_start: int,
        p_end: int,
        dec_contig: bool = False,
    ) -> torch.Tensor:
        total_q = input_ids.shape[1]
        b_dec, q_dec = dec_slot_col.shape[0], dec_pos_idx.shape[1]
        dec_q_total = b_dec * q_dec
        p_len = p_end - p_start
        dec_slots_flat = dec_slot_col.squeeze(1)

        pre_cmask = None
        if p_start > 0:
            pre_cmask = torch.zeros((1, 1, p_len, p_end), dtype=self.dtype, device=self.device)
            tri = torch.triu(torch.ones((p_len, p_len), dtype=torch.bool, device=self.device), diagonal=1)
            pre_cmask[:, :, :, p_start:].masked_fill_(tri, self.neg_inf)

        x = F.embedding(input_ids, self.embed_w)
        cos = self.cos_table[pos_ids].unsqueeze(1)
        sin = self.sin_table[pos_ids].unsqueeze(1)

        for l_idx, l in enumerate(self.layers):
            h = F.rms_norm(x, (self.hidden_size,), l["in_norm"], self.rms_eps)
            qkv = F.linear(h, l["qkv_w"], l["qkv_b"])
            q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = q.view(1, total_q, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(1, total_q, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(1, total_q, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = (q * cos) + (_rotate_half(q) * sin)
            k = (k * cos) + (_rotate_half(k) * sin)

            q_dec_t = q[0, :, :dec_q_total, :].view(self.num_heads, b_dec, q_dec, self.head_dim).transpose(0, 1)
            k_dec_t = k[0, :, :dec_q_total, :].view(self.num_kv_heads, b_dec, q_dec, self.head_dim).permute(1, 2, 0, 3)
            v_dec_t = v[0, :, :dec_q_total, :].view(self.num_kv_heads, b_dec, q_dec, self.head_dim).permute(1, 2, 0, 3)

            kp = self.k_pool[l_idx]
            vp = self.v_pool[l_idx]
            kp[dec_slot_col, :, dec_pos_idx, :] = k_dec_t
            vp[dec_slot_col, :, dec_pos_idx, :] = v_dec_t

            if dec_contig:
                k_all = kp[:b_dec, :, :dec_max_kv, :]
                v_all = vp[:b_dec, :, :dec_max_kv, :]
            else:
                k_all = kp[dec_slots_flat, :, :dec_max_kv, :]
                v_all = vp[dec_slots_flat, :, :dec_max_kv, :]
            att_dec = self._sdpa(q_dec_t, k_all, v_all, attn_mask=dec_mask)
            att_dec = att_dec.transpose(1, 2).contiguous().view(1, dec_q_total, self.hidden_size)

            q_pre = q[:, :, dec_q_total:, :]
            kp[pre_slot, :, p_start:p_end, :] = k[0, :, dec_q_total:, :]
            vp[pre_slot, :, p_start:p_end, :] = v[0, :, dec_q_total:, :]
            k_pre = kp[pre_slot : pre_slot + 1, :, :p_end, :]
            v_pre = vp[pre_slot : pre_slot + 1, :, :p_end, :]
            if pre_cmask is None:
                att_pre = self._sdpa(q_pre, k_pre, v_pre, is_causal=True)
            else:
                att_pre = self._sdpa(q_pre, k_pre, v_pre, attn_mask=pre_cmask)
            att_pre = att_pre.transpose(1, 2).contiguous().view(1, p_len, self.hidden_size)

            att = torch.cat([att_dec, att_pre], dim=1)
            x = x + F.linear(att, l["o_w"])

            h2 = F.rms_norm(x, (self.hidden_size,), l["post_norm"], self.rms_eps)
            g, u = F.linear(h2, l["gate_up_w"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(g) * u, l["down_w"])

        x_keep = torch.cat([x[:, :dec_q_total, :], x[:, -1:, :]], dim=1)
        x_keep = F.rms_norm(x_keep, (self.hidden_size,), self.norm_w, self.rms_eps)
        return F.linear(x_keep, self.lm_head_w)


def get_or_create_runner(
    context: Any,
    use_cudagraphs: bool = False,
    compile_layers: bool = False,
    use_triton_rope: bool = False,
) -> FastQwen2Runner:
    key = (bool(use_cudagraphs), bool(compile_layers), bool(use_triton_rope))
    cache = getattr(context, "_fast_qwen2_runners", None)
    if cache is None:
        cache = {}
        try:
            setattr(context, "_fast_qwen2_runners", cache)
        except Exception:
            pass
    runner = cache.get(key)
    if runner is None:
        runner = FastQwen2Runner(
            context.target,
            max_active=context.max_active,
            use_cudagraphs=use_cudagraphs,
            compile_layers=compile_layers,
            use_triton_rope=use_triton_rope,
        )
        cache[key] = runner
    return runner


class FastSarathiEngine:
    """Sarathi-style scheduler backed by FastQwen2Runner."""

    def __init__(self, context: Any, runner: FastQwen2Runner) -> None:
        from submission import EngineStats, _ActiveReq

        self._ActiveReq = _ActiveReq
        self.target = context.target
        self.tie_margin = 0.03
        self.runner = runner
        self.device = runner.device
        self.max_active = context.max_active
        self.draft_k = 7
        self.decode_chunk_size = 128
        self.prefix_block = 64
        self.dtype = runner.dtype
        self.neg_inf = runner.neg_inf

        self.mask_buf = torch.zeros((self.max_active, 1, 1 + self.draft_k, runner.max_seq_len), dtype=self.dtype, device=self.device)
        self.free_slots = list(range(self.max_active - 1, -1, -1))
        self.queue: list[dict] = []
        self.active: list[Any] = []
        self.histories: dict[str, list[int]] = {}
        self.ngram_pool: dict[tuple[int, ...], list[int]] = {}
        self.prefix_cache: dict[tuple[int, ...], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        self._order_counter = 0
        self.stats = EngineStats()

    def has_work(self) -> bool:
        return bool(self.queue or self.active)

    def _index_ngrams(self, seq: list[int], start_idx: int = 0) -> None:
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
            best_i = min(range(len(self.queue)), key=lambda i: len(self.queue[i]["prompt_ids"]))
            req = self.queue.pop(best_i)
            slot = self.free_slots.pop()
            self._order_counter += 1
            hist = list(req["prompt_ids"])
            self.histories[req["request_id"]] = hist
            self._index_ngrams(hist, 0)
            self.active.append(
                self._ActiveReq(
                    request_id=req["request_id"],
                    prompt_ids=req["prompt_ids"],
                    output_tokens=req["output_tokens"],
                    slot=slot,
                    order=self._order_counter,
                )
            )

    def _try_load_prefix(self, req: Any) -> None:
        req.prefix_checked = True
        max_match = len(req.prompt_ids) - 1
        if max_match < self.prefix_block:
            return
        aligned = (max_match // self.prefix_block) * self.prefix_block
        for length in range(aligned, self.prefix_block - 1, -self.prefix_block):
            hit = self.prefix_cache.get(tuple(req.prompt_ids[:length]))
            if hit is not None:
                k_list, v_list = hit
                for l_idx in range(self.runner.num_layers):
                    self.runner.k_pool[l_idx][req.slot, :, :length, :] = k_list[l_idx]
                    self.runner.v_pool[l_idx][req.slot, :, :length, :] = v_list[l_idx]
                req.prefill_pos = length
                self.stats.prefix_hits += 1
                self.stats.prefix_saved_tokens += length
                return

    def _maybe_store_prefix(self, req: Any) -> None:
        if len(self.prefix_cache) >= 16:
            return
        aligned = ((len(req.prompt_ids) - 1) // self.prefix_block) * self.prefix_block
        if aligned < self.prefix_block:
            return
        key = tuple(req.prompt_ids[:aligned])
        if key not in self.prefix_cache:
            k_list = [self.runner.k_pool[l][req.slot, :, :aligned, :].clone() for l in range(self.runner.num_layers)]
            v_list = [self.runner.v_pool[l][req.slot, :, :aligned, :].clone() for l in range(self.runner.num_layers)]
            self.prefix_cache[key] = (k_list, v_list)

    def _solo_oracle_token(self, seq_ids: list[int]) -> int:
        inp = torch.tensor([seq_ids], dtype=torch.long, device=self.device)
        out = self.target(input_ids=inp, use_cache=False, logits_to_keep=1)
        return int(out.logits[0, -1].argmax(dim=-1).item())

    def _resolve_ties(self, hist: list[int], committed: list[int], margins: list[float]) -> list[int]:
        for j, tok in enumerate(committed):
            if margins[j] < self.tie_margin:
                exact_tok = self._solo_oracle_token(hist + committed[:j])
                if exact_tok != tok:
                    return committed[:j] + [exact_tok]
        return committed

    @torch.inference_mode()
    def step(self, arrivals, emit) -> None:
        t_step0 = time.perf_counter()
        self.stats.steps += 1
        if arrivals:
            self.queue.extend(arrivals)
        self._admit()

        decoders = [r for r in self.active if r.in_decode]
        prefillers = [r for r in self.active if not r.in_decode]

        if decoders and prefillers:
            preq = min(prefillers, key=lambda r: (len(r.prompt_ids) - r.prefill_pos, r.order))
            if not preq.prefix_checked:
                self._try_load_prefix(preq)
            p_start = preq.prefill_pos
            p_end = min(p_start + self.decode_chunk_size, len(preq.prompt_ids))
            p_chunk = preq.prompt_ids[p_start:p_end]
            p_len = len(p_chunk)

            t0 = time.perf_counter()
            cands = [self._lookup_ngram(self.histories[r.request_id]) for r in decoders]
            max_cand = max((len(c) for c in cands), default=0)
            max_rem = max(min(8, r.output_tokens - r.emitted) for r in decoders)
            step_k = min(self.draft_k, max_cand, max(0, max_rem - 1))
            q_dec = 1 + step_k
            drafts = [(c[:step_k] + [r.last_token] * max(0, step_k - len(c))) if step_k > 0 else [] for r, c in zip(decoders, cands)]

            packed_ids: list[int] = []
            packed_pos: list[int] = []
            dec_slots: list[int] = []
            dec_past: list[int] = []
            for r, d in zip(decoders, drafts):
                past = len(r.prompt_ids) + r.emitted - 1
                packed_ids.extend([r.last_token] + d)
                packed_pos.extend(range(past, past + q_dec))
                dec_slots.append(r.slot)
                dec_past.append(past)

            packed_ids.extend(p_chunk)
            packed_pos.extend(range(p_start, p_end))

            b_dec = len(decoders)
            dec_max_kv = max(dec_past) + q_dec
            dec_slot_col = torch.tensor([[s] for s in dec_slots], dtype=torch.long, device=self.device)
            dec_past_t = torch.tensor(dec_past, dtype=torch.long, device=self.device)
            q_offsets = torch.arange(q_dec, dtype=torch.long, device=self.device).unsqueeze(0)
            dec_pos_idx = dec_past_t.unsqueeze(1) + q_offsets

            dec_contig = dec_slots == list(range(b_dec))
            if b_dec == 1 and q_dec == 1:
                dec_mask = None
            else:
                dec_mask = self.mask_buf[:b_dec, :, :q_dec, :dec_max_kv]
                kv_arange = torch.arange(dec_max_kv, device=self.device).view(1, 1, dec_max_kv)
                valid = kv_arange <= dec_pos_idx.unsqueeze(2)
                dec_mask.fill_(self.neg_inf)
                dec_mask.masked_fill_(valid.unsqueeze(1), 0.0)

            input_ids = torch.tensor([packed_ids], dtype=torch.long, device=self.device)
            pos_ids = torch.tensor([packed_pos], dtype=torch.long, device=self.device)
            logits = self.runner.forward_packed_split(
                input_ids, pos_ids, dec_slot_col, dec_pos_idx, dec_mask, dec_max_kv, preq.slot, p_start, p_end, dec_contig=dec_contig
            )
            top2_v, top2_i = logits[0].topk(2, dim=-1)
            all_preds = top2_i[:, 0].tolist()
            all_margins = (top2_v[:, 0] - top2_v[:, 1]).tolist()

            self.stats.decode_calls += 1
            self.stats.decode_tokens += len(decoders)
            self.stats.prefill_calls += 1
            self.stats.prefill_tokens += p_len
            self.stats.decode_ms += (time.perf_counter() - t0) * 1000.0

            finished_slots = []
            q_off = 0
            for r, d, c in zip(decoders, drafts, cands):
                p = all_preds[q_off : q_off + q_dec]
                m = all_margins[q_off : q_off + q_dec]
                q_off += q_dec
                rem = min(8, r.output_tokens - r.emitted)
                committed = [p[0]]
                if step_k > 0 and c:
                    usable = min(len(c), step_k, max(0, rem - 1))
                    for j in range(usable):
                        if len(committed) >= rem:
                            break
                        if p[j] == d[j]:
                            committed.append(p[j + 1])
                        else:
                            break
                hist = self.histories[r.request_id]
                committed = self._resolve_ties(hist, committed, m)
                old = len(hist)
                for tok in committed:
                    hist.append(tok)
                    r.emitted += 1
                    emit(r.request_id, tok)
                self._index_ngrams(hist, old)
                r.last_token = committed[-1]
                if r.emitted >= r.output_tokens:
                    finished_slots.append(r.slot)
                    self.histories.pop(r.request_id, None)

            preq.prefill_pos = p_end
            if p_end >= len(preq.prompt_ids):
                self._maybe_store_prefix(preq)
                next_tok = all_preds[-1]
                hist = self.histories[preq.request_id]
                if all_margins[-1] < self.tie_margin:
                    next_tok = self._solo_oracle_token(hist)
                preq.in_decode = True
                preq.last_token = next_tok
                preq.emitted += 1
                old = len(hist)
                hist.append(next_tok)
                self._index_ngrams(hist, old)
                emit(preq.request_id, next_tok)
                if preq.emitted >= preq.output_tokens:
                    finished_slots.append(preq.slot)
                    self.histories.pop(preq.request_id, None)

            if finished_slots:
                done = set(finished_slots)
                self.active = [r for r in self.active if r.slot not in done]
                self.free_slots.extend(finished_slots)
                self._admit()

        elif decoders:
            t0 = time.perf_counter()
            b = len(decoders)
            cands = [self._lookup_ngram(self.histories[r.request_id]) for r in decoders]
            max_cand = max((len(c) for c in cands), default=0)
            max_rem = max(min(8, r.output_tokens - r.emitted) for r in decoders)
            step_k = min(self.draft_k, max_cand, max(0, max_rem - 1))
            if self.runner.use_cudagraphs and step_k > 0:
                step_k = 7
            q_len = 1 + step_k
            drafts = [(c[:step_k] + [r.last_token] * max(0, step_k - len(c))) if step_k > 0 else [] for r, c in zip(decoders, cands)]

            seq_lens_list = [len(r.prompt_ids) + r.emitted - 1 for r in decoders]
            max_kv_len = max(seq_lens_list) + q_len
            slots_list = [r.slot for r in decoders]
            is_contig = slots_list == list(range(b))
            slot_col = torch.tensor([[s] for s in slots_list], dtype=torch.long, device=self.device)
            seq_len_t = torch.tensor(seq_lens_list, dtype=torch.long, device=self.device)
            in_rows = [[r.last_token] + d for r, d in zip(decoders, drafts)] if step_k > 0 else [[r.last_token] for r in decoders]
            input_ids = torch.tensor(in_rows, dtype=torch.long, device=self.device)
            q_offsets = torch.arange(q_len, dtype=torch.long, device=self.device).unsqueeze(0)
            pos_ids = seq_len_t.unsqueeze(1) + q_offsets
            pos_idx = pos_ids

            if b == 1 and q_len == 1:
                mask = None
            else:
                mask = self.mask_buf[:b, :, :q_len, :max_kv_len]
                kv_arange = torch.arange(max_kv_len, device=self.device).view(1, 1, max_kv_len)
                valid = kv_arange <= pos_ids.unsqueeze(2)
                mask.fill_(self.neg_inf)
                mask.masked_fill_(valid.unsqueeze(1), 0.0)

            logits = self.runner.forward_decode(input_ids, pos_ids, slot_col, pos_idx, mask, max_kv_len, is_contig=is_contig)
            top2_v, top2_i = logits.topk(2, dim=-1)
            preds = top2_i[:, :, 0].tolist()
            margins = (top2_v[:, :, 0] - top2_v[:, :, 1]).tolist()

            self.stats.decode_calls += 1
            self.stats.decode_tokens += b
            self.stats.decode_ms += (time.perf_counter() - t0) * 1000.0

            finished_slots = []
            for r, d, c, p, m in zip(decoders, drafts, cands, preds, margins):
                rem = min(8, r.output_tokens - r.emitted)
                committed = [p[0]]
                if step_k > 0 and c:
                    usable = min(len(c), step_k, max(0, rem - 1))
                    for j in range(usable):
                        if len(committed) >= rem:
                            break
                        if p[j] == d[j]:
                            committed.append(p[j + 1])
                        else:
                            break
                hist = self.histories[r.request_id]
                committed = self._resolve_ties(hist, committed, m)
                old = len(hist)
                for tok in committed:
                    hist.append(tok)
                    r.emitted += 1
                    emit(r.request_id, tok)
                self._index_ngrams(hist, old)
                r.last_token = committed[-1]
                if r.emitted >= r.output_tokens:
                    finished_slots.append(r.slot)
                    self.histories.pop(r.request_id, None)
            if finished_slots:
                done = set(finished_slots)
                self.active = [r for r in self.active if r.slot not in done]
                self.free_slots.extend(finished_slots)
                self._admit()

        elif prefillers:
            req = min(prefillers, key=lambda r: (len(r.prompt_ids) - r.prefill_pos, r.order))
            if not req.prefix_checked:
                self._try_load_prefix(req)
            t0 = time.perf_counter()
            start = req.prefill_pos
            end = min(start + self.decode_chunk_size, len(req.prompt_ids))
            logits = self.runner.forward_single_prefill(req.slot, start, end, req.prompt_ids[start:end])
            req.prefill_pos = end
            is_final = end >= len(req.prompt_ids)
            if is_final:
                top2_v, top2_i = logits[0, -1].topk(2, dim=-1)
                next_tok = int(top2_i[0].item())
                if float(top2_v[0] - top2_v[1]) < self.tie_margin:
                    next_tok = self._solo_oracle_token(self.histories[req.request_id])
            else:
                next_tok = -1
            self.stats.prefill_calls += 1
            self.stats.prefill_tokens += end - start
            self.stats.prefill_ms += (time.perf_counter() - t0) * 1000.0
            if is_final:
                self._maybe_store_prefix(req)
                req.in_decode = True
                req.last_token = next_tok
                req.emitted += 1
                hist = self.histories[req.request_id]
                old = len(hist)
                hist.append(next_tok)
                self._index_ngrams(hist, old)
                emit(req.request_id, next_tok)
                if req.emitted >= req.output_tokens:
                    self.active = [r for r in self.active if r.slot != req.slot]
                    self.free_slots.append(req.slot)
                    self.histories.pop(req.request_id, None)

        self.stats.step_total_ms += (time.perf_counter() - t_step0) * 1000.0
