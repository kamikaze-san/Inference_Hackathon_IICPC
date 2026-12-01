"""DFlash 2 drafter for Qwen2: DFlash backbone + two-tap dynamic convolutions + path selector.

The convolution, selector and loss follow NVIDIA Model-Optimizer (Apache-2.0),
modelopt/torch/speculative/plugins/{modeling_dflash2,hf_dflash2,dflash_losses}.py,
re-written here in plain PyTorch. Context conditioning (K/V injection of fused target
hidden states) follows dflash.py in this repo.

Layout: a "block" is [anchor, mask, ..., mask] of length block_size. The anchor is the
last committed token, which the target has not processed yet, so a block may only see
target hidden states of positions strictly before the anchor. Slot k predicts the token
at anchor_pos + k.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DFlash2Config:
    hidden_size: int = 1536
    vocab_size: int = 151936
    num_layers: int = 5
    num_heads: int = 12
    num_kv_heads: int = 2
    head_dim: int = 128
    intermediate_size: int = 8960
    rms_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    target_layer_ids: tuple[int, ...] = (1, 9, 17, 25)
    block_size: int = 8
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    init_std: float = 0.02

    def to_dict(self) -> dict:
        return {**asdict(self), "target_layer_ids": list(self.target_layer_ids)}

    @classmethod
    def from_dict(cls, d: dict) -> "DFlash2Config":
        return cls(**{**d, "target_layer_ids": tuple(d["target_layer_ids"])})


def _rms_norm(dim: int, eps: float) -> nn.Module:
    return nn.RMSNorm(dim, eps=eps)


def _rope(positions: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """positions [B, L] -> cos, sin [B, 1, L, head_dim]."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    ang = positions.float().unsqueeze(-1) * inv
    ang = torch.cat((ang, ang), dim=-1).unsqueeze(1)
    return ang.cos(), ang.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat((-x2, x1), dim=-1) * sin.to(x.dtype)


class GroupedDynamicConv(nn.Module):
    """Two-tap depthwise convolution over the positions of one block, around a sublayer.

    kernel = learned base + per-group correction predicted from the sublayer input.
    Initialised as the identity (tap 0 = 1, tap 1 = 0, correction = 0).
    """

    def __init__(self, hidden_size: int, block_size: int, group_size: int, taps: int = 2) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError("hidden_size must be divisible by conv_group_size")
        self.block_size, self.group_size, self.taps = block_size, group_size, taps
        self.num_groups = hidden_size // group_size
        base = torch.zeros(2, taps, hidden_size)  # [input/output side, tap, channel]
        base[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(hidden_size, 2 * taps * self.num_groups, bias=False)
        nn.init.zeros_(self.kernel_projection.weight)

    def _convolve(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        b, length, h = x.shape
        n = length // self.block_size
        blocks = x.reshape(b, n, self.block_size, self.num_groups, self.group_size)
        dyn = delta.reshape(b, n, self.block_size, self.taps, self.num_groups)
        base = self.base_kernel[side].reshape(self.taps, self.num_groups, self.group_size).to(x.dtype)
        out = base[0] * blocks + dyn[:, :, :, 0].unsqueeze(-1) * blocks
        for tap in range(1, self.taps):
            # Shift inside the block only; the first `tap` slots read zeros.
            shifted = F.pad(blocks[:, :, : self.block_size - tap], (0, 0, 0, 0, tap, 0))
            out = out + base[tap] * shifted + dyn[:, :, :, tap].unsqueeze(-1) * shifted
        return out.reshape(b, length, h)

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeff = self.kernel_projection(x).reshape(*x.shape[:-1], 2, self.taps, self.num_groups)
        return self._convolve(x, coeff[..., 0, :, :], side=0), coeff[..., 1, :, :]

    def finish(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self._convolve(x, delta, side=1)


class DraftLayer(nn.Module):
    def __init__(self, c: DFlash2Config) -> None:
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = c.num_heads, c.num_kv_heads, c.head_dim
        h, inner, kv = c.hidden_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim
        self.input_layernorm = _rms_norm(h, c.rms_eps)
        self.post_attention_layernorm = _rms_norm(h, c.rms_eps)
        self.q_proj = nn.Linear(h, inner, bias=False)
        self.k_proj = nn.Linear(h, kv, bias=False)
        self.v_proj = nn.Linear(h, kv, bias=False)
        self.o_proj = nn.Linear(inner, h, bias=False)
        self.q_norm = _rms_norm(c.head_dim, c.rms_eps)
        self.k_norm = _rms_norm(c.head_dim, c.rms_eps)
        self.gate_proj = nn.Linear(h, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(h, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, h, bias=False)
        self.attention_conv = GroupedDynamicConv(h, c.block_size, c.conv_group_size)
        self.mlp_conv = GroupedDynamicConv(h, c.block_size, c.conv_group_size)

    def _split(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        return x.view(x.shape[0], x.shape[1], heads, self.head_dim).transpose(1, 2)

    def forward(self, x, ctx_feat, ctx_rope, blk_rope, mask):
        residual = x
        h, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        q = _apply_rope(self.q_norm(self._split(self.q_proj(h), self.num_heads)), *blk_rope)
        k_ctx = _apply_rope(self.k_norm(self._split(self.k_proj(ctx_feat), self.num_kv_heads)), *ctx_rope)
        k_blk = _apply_rope(self.k_norm(self._split(self.k_proj(h), self.num_kv_heads)), *blk_rope)
        k = torch.cat([k_ctx, k_blk], dim=2)
        v = torch.cat(
            [self._split(self.v_proj(ctx_feat), self.num_kv_heads), self._split(self.v_proj(h), self.num_kv_heads)],
            dim=2,
        )
        groups = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        att = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=mask)
        att = att.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        x = residual + self.attention_conv.finish(self.o_proj(att), kernel)

        residual = x
        h, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        mlp = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return residual + self.mlp_conv.finish(mlp, kernel)


class CandidateSelector(nn.Module):
    """score(prev -> cand) = unary(cand) + <A[prev] * H(hidden), B[cand]>.

    B starts at zero, so a fresh selector reproduces the backbone's argmax.
    """

    def __init__(self, c: DFlash2Config) -> None:
        super().__init__()
        self.top_k = c.selector_top_k
        self.predecessor_codebook = nn.Parameter(torch.empty(c.vocab_size, c.selector_rank))
        self.successor_codebook = nn.Parameter(torch.zeros(c.vocab_size, c.selector_rank))
        self.hidden_projection = nn.Linear(c.hidden_size, c.selector_rank, bias=False)
        nn.init.normal_(self.predecessor_codebook, std=c.init_std)
        nn.init.normal_(self.hidden_projection.weight, std=c.init_std)

    def score_candidates(self, candidate_ids, unary_logits, hidden, predecessor_ids):
        """candidate_ids/unary [..., K], hidden [..., H], predecessor_ids [...] -> [..., K]."""
        context = F.embedding(predecessor_ids, self.predecessor_codebook) * self.hidden_projection(hidden)
        successor = F.embedding(candidate_ids, self.successor_codebook)
        return unary_logits + torch.einsum("...r,...kr->...k", context.to(successor.dtype), successor)

    @torch.no_grad()
    def greedy_path(self, candidate_ids, unary_logits, hidden, anchor_ids):
        """Walk slots 1..L. candidate_ids/unary [B, L, K], hidden [B, L, H], anchor_ids [B] -> [B, L]."""
        prev, path = anchor_ids, []
        for i in range(candidate_ids.shape[1]):
            scores = self.score_candidates(candidate_ids[:, i], unary_logits[:, i], hidden[:, i], prev)
            prev = candidate_ids[:, i].gather(1, scores.argmax(dim=-1, keepdim=True))[:, 0]
            path.append(prev)
        return torch.stack(path, dim=1)


class DFlash2DraftModel(nn.Module):
    def __init__(self, config: DFlash2Config) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size
        self.mask_embedding = nn.Parameter(torch.randn(h) * config.init_std)
        self.fc = nn.Linear(len(config.target_layer_ids) * h, h, bias=False)
        self.hidden_norm = _rms_norm(h, config.rms_eps)
        self.layers = nn.ModuleList([DraftLayer(config) for _ in range(config.num_layers)])
        self.norm = _rms_norm(h, config.rms_eps)
        for module in self.modules():
            if isinstance(module, DraftLayer):
                for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                    nn.init.normal_(getattr(module, name).weight, std=config.init_std)
        nn.init.normal_(self.fc.weight, std=config.init_std)
        self.candidate_selector = CandidateSelector(config)

    def forward(
        self,
        target_hidden: list[torch.Tensor],
        anchor_embeds: torch.Tensor,
        anchor_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Draft every block in one pass.

        target_hidden: one [B, T, H] tensor per target_layer_ids.
        anchor_embeds: [B, N, H] target embeddings of the anchor tokens.
        anchor_pos:    [B, N] anchor positions; block n sees context positions < anchor_pos[:, n].
        Returns [B, N, block_size, H] (slot 0 is the anchor).
        """
        c = self.config
        dtype = self.fc.weight.dtype
        ctx = self.hidden_norm(self.fc(torch.cat([t.to(dtype) for t in target_hidden], dim=-1)))
        b, t, _ = ctx.shape
        n, bs = anchor_pos.shape[1], c.block_size
        device = ctx.device

        masks = self.mask_embedding.to(dtype).expand(b, n, bs - 1, -1)
        x = torch.cat([anchor_embeds.to(dtype).unsqueeze(2), masks], dim=2).reshape(b, n * bs, -1)

        ctx_pos = torch.arange(t, device=device).expand(b, -1)
        blk_pos = (anchor_pos.unsqueeze(-1) + torch.arange(bs, device=device)).reshape(b, n * bs)
        ctx_rope = _rope(ctx_pos, c.head_dim, c.rope_theta)
        blk_rope = _rope(blk_pos, c.head_dim, c.rope_theta)

        block_id = torch.arange(n * bs, device=device) // bs
        ctx_ok = ctx_pos.unsqueeze(1) < anchor_pos[:, block_id].unsqueeze(-1)  # [B, n*bs, T]
        own_ok = (block_id.unsqueeze(1) == block_id.unsqueeze(0)).expand(b, -1, -1)
        mask = torch.cat([ctx_ok, own_ok], dim=-1).unsqueeze(1)

        for layer in self.layers:
            x = layer(x, ctx, ctx_rope, blk_rope, mask)
        return self.norm(x).reshape(b, n, bs, -1)

    @torch.inference_mode()
    def draft(
        self,
        target_hidden: list[torch.Tensor],
        anchor_ids: torch.Tensor,
        embed_tokens: nn.Module,
        lm_head_weight: torch.Tensor,
        anchor_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Serving path: one block per sequence -> [B, block_size - 1] proposed token ids.

        target_hidden covers positions 0..T-1. anchor_pos [B] defaults to T (right-padded
        batches pass each sequence's committed context length).
        """
        b, t = target_hidden[0].shape[:2]
        if anchor_pos is None:
            anchor_pos = torch.full((b,), t, dtype=torch.long, device=anchor_ids.device)
        hidden = self(target_hidden, embed_tokens(anchor_ids).unsqueeze(1), anchor_pos.unsqueeze(1))[:, 0, 1:]
        logits = F.linear(hidden.to(lm_head_weight.dtype), lm_head_weight)
        unary, cand = logits.float().topk(self.candidate_selector.top_k, dim=-1)
        return self.candidate_selector.greedy_path(cand, unary, hidden, anchor_ids)


def dpace_weights(confidence: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """D-PACE (arXiv:2605.18810 Eq. 7-8): w_j = sum_{m>=j} prod_{i<=m} (alpha + (1-alpha) q_i)."""
    with torch.no_grad():
        cum = torch.cumprod(alpha + (1.0 - alpha) * confidence.float(), dim=-1)
        inclusive = torch.cumsum(cum, dim=-1)
        return inclusive[..., -1:] - inclusive + cum


def dflash2_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    hidden: torch.Tensor,
    predecessors: torch.Tensor,
    selector: CandidateSelector,
    loss_type: str = "lambda",
    dpace_alpha: float = 0.5,
    selector_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """logits [P, L, V], labels/predecessors [P, L], hidden [P, L, H] for slots 1..L of P blocks.

    backbone: "ce" or "lambda" = s*CE + (1-s)*(1-q) with s = exp(-mean q) (CE -> total variation).
    selector: cross-entropy over the backbone's top-k with the teacher-forced predecessor;
    positions whose label is outside the top-k carry no selector gradient.
    """
    logits = logits.float()
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view(labels.shape)
    q = torch.exp(-ce)
    weights = dpace_weights(q.detach(), dpace_alpha)
    weight_sum = weights.sum() + 1e-6

    ce_term = (ce * weights).sum() / weight_sum
    if loss_type == "lambda":
        blend = torch.exp(-q.detach().mean())
        backbone = blend * ce_term + (1.0 - blend) * ((1.0 - q) * weights).sum() / weight_sum
    elif loss_type == "ce":
        backbone = ce_term
    else:
        raise ValueError(f"unknown loss_type {loss_type!r}")

    unary, cand = logits.topk(selector.top_k, dim=-1)
    match = cand == labels.unsqueeze(-1)
    covered = match.any(dim=-1)
    gold_slot = match.long().argmax(dim=-1)
    scores = selector.score_candidates(cand, unary, hidden, predecessors)
    sel_ce = F.cross_entropy(scores.float().flatten(0, 1), gold_slot.flatten(), reduction="none").view(labels.shape)
    sel = (sel_ce * weights * covered).sum() / weight_sum

    with torch.no_grad():
        metrics = {
            "loss_backbone": backbone.detach(),
            "loss_selector": sel.detach(),
            "pos1_acc": (logits[:, 0].argmax(-1) == labels[:, 0]).float().mean(),
            "topk_coverage": covered.float().mean(),
        }
    return backbone + selector_weight * sel, metrics
