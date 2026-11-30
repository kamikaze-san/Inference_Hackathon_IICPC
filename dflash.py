"""Lightweight DFlash (Block-Diffusion Speculative Drafter) for Qwen2ForCausalLM."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [B, 1, L, D]
    return (x * cos) + (_rotate_half(x) * sin)


class _DFlashLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, intermediate_size: int, rms_eps: float) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.num_kv_groups = num_heads // num_kv_heads

        self.input_layernorm = _RMSNorm(hidden_size, rms_eps)
        self.post_attention_layernorm = _RMSNorm(hidden_size, rms_eps)

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def project_ctx_kv(
        self, ctx_feat: torch.Tensor, cos_ctx: torch.Tensor, sin_ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project fused target hidden features into RoPE-applied K/V for persistent KV injection."""
        b, t, _ = ctx_feat.shape
        k = self.k_proj(ctx_feat).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(ctx_feat).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k = _apply_rope(k, cos_ctx, sin_ctx)
        return k, v

    def forward(
        self,
        block_x: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, q_len, _ = block_x.shape
        h = self.input_layernorm(block_x)

        q = self.q_proj(h).view(b, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_blk = self.k_proj(h).view(b, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_blk = self.v_proj(h).view(b, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos_q, sin_q)
        k_blk = _apply_rope(k_blk, cos_q, sin_q)

        # Concatenate persistent target context KV with block KV
        k = torch.cat([ctx_k, k_blk], dim=2)
        v = torch.cat([ctx_v, v_blk], dim=2)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, q_len, self.hidden_size)
        block_x = block_x + self.o_proj(attn_out)

        h2 = self.post_attention_layernorm(block_x)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return block_x + mlp_out


class DFlashDraftModel(nn.Module):
    """Lightweight block-diffusion speculative drafter conditioned on target hidden states."""

    def __init__(
        self,
        hidden_size: int = 1536,
        num_heads: int = 12,
        num_kv_heads: int = 2,
        intermediate_size: int = 8960,
        rms_eps: float = 1e-6,
        num_layers: int = 2,
        target_layer_ids: tuple[int, ...] = (6, 13, 20, 27),
        block_size: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.target_layer_ids = tuple(target_layer_ids)
        self.block_size = block_size

        self.mask_embedding = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
        self.fc = nn.Linear(len(self.target_layer_ids) * hidden_size, hidden_size, bias=False)
        self.hidden_norm = _RMSNorm(hidden_size, rms_eps)

        self.layers = nn.ModuleList(
            [
                _DFlashLayer(hidden_size, num_heads, num_kv_heads, intermediate_size, rms_eps)
                for _ in range(num_layers)
            ]
        )
        self.norm = _RMSNorm(hidden_size, rms_eps)

    def fuse_target_hidden(self, hidden_list: list[torch.Tensor]) -> torch.Tensor:
        """hidden_list: list of [B, T, H] tensors matching target_layer_ids."""
        cat = torch.cat(hidden_list, dim=-1)
        return self.hidden_norm(self.fc(cat))

    def build_block_inputs(self, anchor_embeds: torch.Tensor) -> torch.Tensor:
        """anchor_embeds: [B, 1, H] -> [B, block_size, H] with mask_embedding at positions 1..B-1."""
        b = anchor_embeds.shape[0]
        masks = self.mask_embedding.expand(b, self.block_size - 1, -1)
        return torch.cat([anchor_embeds, masks], dim=1)

    def forward_block(
        self,
        block_x: torch.Tensor,
        ctx_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = block_x
        for layer, (ck, cv) in zip(self.layers, ctx_kvs):
            x = layer(x, ck, cv, cos_q, sin_q, attn_mask=attn_mask)
        return self.norm(x)
