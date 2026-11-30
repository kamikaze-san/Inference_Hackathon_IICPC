"""Train DFlash (with D-PACE loss, fast public-text pretraining + on-policy FP16 fine-tuning)."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen2ForCausalLM

from dflash import DFlashDraftModel

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def stream_public_sequences(tokenizer, num_seqs: int, seq_len: int = 256, out_path: Path = Path("dflash_pretrain.pt")) -> torch.Tensor:
    if out_path.exists():
        t = torch.load(out_path, weights_only=True)
        if t.shape[0] >= num_seqs:
            print(f"Loaded {t[:num_seqs].shape} from {out_path}")
            return t[:num_seqs]

    from datasets import load_dataset

    print(f"Streaming {num_seqs} raw token sequences (len={seq_len}) from fineweb-edu + wikitext...")
    sources = [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
        ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
    ]
    seqs: list[list[int]] = []
    per_source = (num_seqs + len(sources) - 1) // len(sources)
    t0 = time.perf_counter()

    for ds_name, cfg_name, col in sources:
        if len(seqs) >= num_seqs:
            break
        target_count = min(num_seqs, len(seqs) + per_source)
        try:
            ds = load_dataset(ds_name, cfg_name, split="train", streaming=True)
            buf: list[int] = []
            for row in ds:
                txt = row[col].strip()
                if len(txt) < 80:
                    continue
                buf.extend(tokenizer.encode(txt, add_special_tokens=False))
                while len(buf) >= seq_len and len(seqs) < target_count:
                    seqs.append(buf[:seq_len])
                    buf = buf[seq_len:]
                if len(seqs) >= target_count:
                    break
            print(f"  Collected {len(seqs)}/{num_seqs} from {ds_name} ({time.perf_counter() - t0:.1f}s)")
        except Exception as e:
            print(f"  Skipping {ds_name}: {e}")

    tensor = torch.tensor(seqs, dtype=torch.long)
    torch.save(tensor, out_path)
    print(f"Saved {tensor.shape} to {out_path}")
    return tensor


def extract_target_hidden(
    target: Qwen2ForCausalLM, input_ids: torch.Tensor, layer_ids: tuple[int, ...]
) -> list[torch.Tensor]:
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for lid in layer_ids:
        def _hook(mod, inp, out, lid=lid):
            captured[lid] = out[0] if isinstance(out, tuple) else out
        hooks.append(target.model.layers[lid].register_forward_hook(_hook))
    try:
        with torch.no_grad():
            target(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return [captured[lid] for lid in layer_ids]


def dpace_weights(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Dynamic Position-Aware Cross-Entropy (D-PACE) weights from expected accepted prefix length."""
    with torch.no_grad():
        probs = F.softmax(logits.float(), dim=-1)
        p_tgt = probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # [B, M, B-1]
        # Prefix acceptance probability prod_{i<=k} p_i
        cum_p = torch.cumprod(p_tgt.clamp_min(1e-4), dim=-1)
        # Gradient wrt -log(p_j) is sum_{k>=j} prod_{i<=k} p_i
        rev_cumsum = torch.flip(torch.cumsum(torch.flip(cum_p, dims=[-1]), dim=-1), dims=[-1])
        w = rev_cumsum.clamp_min(0.05)
        w = w / w.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    return w


def train(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    target = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16
    ).to("cuda").eval()
    for p in target.parameters():
        p.requires_grad_(False)

    pretrain_seqs = stream_public_sequences(tokenizer, args.pretrain_seqs)
    onpolicy_path = Path(args.onpolicy_data)
    onpolicy_seqs = torch.load(onpolicy_path, weights_only=True) if onpolicy_path.exists() else pretrain_seqs[:1024]
    print(f"Pretrain seqs: {pretrain_seqs.shape}, On-policy seqs: {onpolicy_seqs.shape}")

    cfg = target.config
    target_layers = (6, 13, 20, 27)
    block_size = 8
    draft = DFlashDraftModel(
        hidden_size=int(cfg.hidden_size),
        num_heads=int(cfg.num_attention_heads),
        num_kv_heads=int(cfg.num_key_value_heads),
        intermediate_size=int(cfg.intermediate_size),
        rms_eps=float(cfg.rms_norm_eps),
        num_layers=args.layers,
        target_layer_ids=target_layers,
        block_size=block_size,
    ).to(device="cuda", dtype=torch.bfloat16)

    n_params = sum(p.numel() for p in draft.parameters())
    print(f"DFlash params: {n_params / 1e6:.1f}M ({args.layers} layers, block_size={block_size}, loss={args.loss})")

    rotary = target.model.rotary_emb
    total_steps = args.pretrain_steps + args.finetune_steps
    optim = torch.optim.AdamW(draft.parameters(), lr=args.lr, weight_decay=0.05)
    warmup_steps = min(80, max(1, total_steps // 15))

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        progress = float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    val_seqs = onpolicy_seqs[-128:]
    onpolicy_train = onpolicy_seqs[:-128] if onpolicy_seqs.shape[0] > 128 else onpolicy_seqs

    seq_len = pretrain_seqs.shape[1]
    anchors_base = list(range(32, seq_len - block_size, 24))[:8]
    decay_weights = torch.tensor([0.85**j for j in range(block_size - 1)], device="cuda", dtype=torch.float32)
    decay_weights = decay_weights / decay_weights.mean()

    def _run_batch(batch_ids: torch.Tensor, jitter: int):
        bsz = batch_ids.shape[0]
        h_list = [h.to(torch.bfloat16) for h in extract_target_hidden(target, batch_ids, target_layers)]
        ctx_feat = draft.fuse_target_hidden(h_list)

        anchors = [a + jitter for a in anchors_base if a + jitter + block_size <= seq_len]
        m = len(anchors)
        anchor_t = torch.tensor(anchors, device="cuda", dtype=torch.long)

        ctx_pos = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(bsz, -1)
        cos_ctx, sin_ctx = rotary(ctx_feat, ctx_pos)
        cos_ctx = cos_ctx.unsqueeze(1).to(torch.bfloat16)
        sin_ctx = sin_ctx.unsqueeze(1).to(torch.bfloat16)
        ctx_kvs = [layer.project_ctx_kv(ctx_feat, cos_ctx, sin_ctx) for layer in draft.layers]

        anchor_toks = batch_ids[:, anchor_t]
        with torch.no_grad():
            anchor_emb = target.model.embed_tokens(anchor_toks).to(torch.bfloat16)
        mask_emb = draft.mask_embedding.expand(bsz, m, block_size - 1, -1)
        block_x = torch.cat([anchor_emb.unsqueeze(2), mask_emb], dim=2).view(bsz, m * block_size, -1)

        q_pos = (anchor_t.unsqueeze(1) + torch.arange(block_size, device="cuda").unsqueeze(0)).view(1, -1).expand(bsz, -1)
        cos_q, sin_q = rotary(block_x, q_pos)
        cos_q = cos_q.unsqueeze(1).to(torch.bfloat16)
        sin_q = sin_q.unsqueeze(1).to(torch.bfloat16)

        q_len = m * block_size
        kv_len = seq_len + q_len
        q_blk_id = torch.arange(q_len, device="cuda") // block_size
        q_anchor_pos = anchor_t[q_blk_id]
        ctx_valid = torch.arange(seq_len, device="cuda").unsqueeze(0) < q_anchor_pos.unsqueeze(1)
        kv_blk_id = torch.arange(q_len, device="cuda") // block_size
        blk_valid = q_blk_id.unsqueeze(1) == kv_blk_id.unsqueeze(0)
        full_valid = torch.cat([ctx_valid, blk_valid], dim=1)
        attn_mask = torch.zeros((1, 1, q_len, kv_len), device="cuda", dtype=torch.bfloat16)
        attn_mask.masked_fill_(~full_valid.unsqueeze(0).unsqueeze(0), torch.finfo(torch.bfloat16).min)

        out_h = draft.forward_block(block_x, ctx_kvs, cos_q, sin_q, attn_mask=attn_mask)
        out_h = out_h.view(bsz, m, block_size, -1)[:, :, 1:, :]

        tgt_offsets = torch.arange(1, block_size, device="cuda").unsqueeze(0)
        tgt_idx = (anchor_t.unsqueeze(1) + tgt_offsets).view(-1)
        labels = batch_ids[:, tgt_idx].view(bsz, m, block_size - 1)

        logits = F.linear(out_h.to(torch.float16), target.lm_head.weight).float()
        loss_per_pos = F.cross_entropy(
            logits.view(-1, logits.shape[-1]), labels.reshape(-1), reduction="none"
        ).view(bsz, m, block_size - 1)

        w = dpace_weights(logits, labels) if args.loss == "dpace" else decay_weights.view(1, 1, -1)
        loss = (loss_per_pos * w).mean()
        return loss, logits, labels

    draft.train()
    t0 = time.perf_counter()
    for step in range(1, total_steps + 1):
        phase = "pretrain" if step <= args.pretrain_steps else "onpolicy"
        src = pretrain_seqs if phase == "pretrain" else onpolicy_train
        idx = torch.randint(0, src.shape[0], (args.batch_size,))
        batch_ids = src[idx].to("cuda")
        jitter = int(torch.randint(0, 8, (1,)).item())

        loss, logits, labels = _run_batch(batch_ids, jitter)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
        optim.step()
        scheduler.step()

        if step % 150 == 0 or step == 1 or step == total_steps:
            draft.eval()
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                acc_pos1 = (preds[:, :, 0] == labels[:, :, 0]).float().mean().item()
                acc_all = (preds == labels).float().mean().item()
                v_loss, v_logits, v_labels = _run_batch(val_seqs[:16].to("cuda"), 0)
                v_preds = v_logits.argmax(dim=-1)
                v_pos1 = (v_preds[:, :, 0] == v_labels[:, :, 0]).float().mean().item()
                v_all = (v_preds == v_labels).float().mean().item()
            draft.train()
            print(
                f"[{phase:8s}] step {step:4d}/{total_steps} | loss={loss.item():.4f} "
                f"(pos1={100*acc_pos1:.1f}%, blk={100*acc_all:.1f}%) | "
                f"val_loss={v_loss.item():.4f} (pos1={100*v_pos1:.1f}%, blk={100*v_all:.1f}%) | "
                f"elapsed={time.perf_counter() - t0:.1f}s"
            )

    save_path = Path(args.out)
    torch.save(
        {
            "state_dict": {k: v.half().cpu() for k, v in draft.state_dict().items()},
            "config": {
                "num_layers": args.layers,
                "target_layer_ids": target_layers,
                "block_size": block_size,
            },
        },
        save_path,
    )
    print(f"Saved DFlash checkpoint to {save_path} ({save_path.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain-seqs", type=int, default=12000)
    p.add_argument("--onpolicy-data", type=str, default="dflash_data.pt")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--pretrain-steps", type=int, default=1500)
    p.add_argument("--finetune-steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--loss", choices=("dpace", "decay"), default="dpace")
    p.add_argument("--out", type=str, default="dflash_qwen25_1.5b_v2.pt")
    train(p.parse_args())
