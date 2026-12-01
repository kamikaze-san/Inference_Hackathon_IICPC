"""Train the DFlash 2 drafter on on-policy shards from make_dflash2_data.py (MPS or CUDA).

Recipe (NVIDIA Model-Optimizer dflash2.yaml): AdamW 6e-4, weight decay 0, grad clip 1.0,
4% warmup then linear decay, D-PACE weights, CE -> total-variation blend + selector loss.
The draft is kept in fp32: AdamW state in bf16 can only shrink the effective step size.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dflash2 import DFlash2Config, DFlash2DraftModel, dflash2_loss
from make_dflash2_data import TARGET, TARGET_REVISION, pick_device, shard_paths


def load_data(path: Path) -> dict[str, torch.Tensor]:
    shards = [torch.load(s, weights_only=True) for s in shard_paths(path)]
    if not shards:
        raise FileNotFoundError(f"no shard_*.pt files in {path}; run make_dflash2_data.py first")
    longest = max(s["tokens"].shape[1] for s in shards)
    return {
        "tokens": torch.cat([F.pad(s["tokens"], (0, longest - s["tokens"].shape[1])) for s in shards]),
        "lengths": torch.cat([s["lengths"] for s in shards]),
        "gen_start": torch.cat([s["gen_start"] for s in shards]),
    }


def sample_anchors(lengths, gen_start, count: int, block_size: int, generator: torch.Generator) -> torch.Tensor:
    """[B, count] anchors in [gen_start, length - block_size]: the region a drafter serves."""
    out = []
    for length, start in zip(lengths.tolist(), gen_start.tolist()):
        span = length - block_size - start + 1
        if span <= 0:
            raise ValueError("continuation shorter than block_size")
        if span >= count:
            pick = torch.randperm(span, generator=generator)[:count]
        else:
            pick = torch.randint(0, span, (count,), generator=generator)
        out.append(start + pick)
    return torch.stack(out)


class Target:
    """Frozen target: hidden states of the tapped layers, embeddings and an fp32 LM head."""

    def __init__(self, model, layer_ids: tuple[int, ...]) -> None:
        self.model = model.eval().requires_grad_(False)
        self.layer_ids = layer_ids
        self.embed = model.model.embed_tokens
        # fp32 head for the loss; the fp16 head was only ~3% faster per step on MPS.
        self.head = model.lm_head.weight.detach().float()
        self._captured: dict[int, torch.Tensor] = {}
        for lid in layer_ids:
            model.model.layers[lid].register_forward_hook(
                lambda mod, inp, out, lid=lid: self._captured.__setitem__(
                    lid, out[0] if isinstance(out, tuple) else out
                )
            )

    @torch.no_grad()
    def hidden(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        self.model.model(input_ids=input_ids, use_cache=False)
        return [self._captured.pop(lid) for lid in self.layer_ids]


def forward_batch(draft, target: Target, data, idx, anchors_per_seq: int, generator, device):
    """Run target + draft on one batch -> (hidden, labels, predecessors) for slots 1..B-1."""
    bs = draft.config.block_size
    lengths = data["lengths"][idx]
    tokens = data["tokens"][idx][:, : int(lengths.max())].long()
    anchors = sample_anchors(lengths, data["gen_start"][idx], anchors_per_seq, bs, generator)
    # Labels and predecessors are gathered on the CPU, then moved once.
    positions = anchors.unsqueeze(-1) + torch.arange(bs)
    block_tokens = tokens.gather(1, positions.flatten(1)).view(len(idx), anchors_per_seq, bs).to(device)
    tokens, anchors = tokens.to(device), anchors.to(device)
    feats = target.hidden(tokens)  # right padding cannot affect earlier positions (causal)
    hidden = draft(feats, target.embed(block_tokens[:, :, 0]), anchors)[:, :, 1:]
    return hidden.flatten(0, 1), block_tokens[:, :, 1:].flatten(0, 1), block_tokens[:, :, :-1].flatten(0, 1)


def ngram_proposal(history: list[int], k: int) -> list[int]:
    """Prompt lookup as in submission.py (n = 4, 3, 2, latest occurrence), single request."""
    for n in (4, 3, 2):
        if len(history) <= n:
            continue
        key = history[-n:]
        for i in range(len(history) - n - 1, -1, -1):
            if history[i : i + n] == key:
                return history[i + n : i + n + k]
    return []


def accepted_length(proposal: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean tokens committed per verification: 1 + leading matches (max block_size)."""
    return 1.0 + (proposal == labels).long().cumprod(dim=-1).sum(dim=-1).float().mean().item()


def ngram_baseline(data, idx, anchors_per_seq: int, block_size: int, seed: int) -> float:
    gen = torch.Generator().manual_seed(seed)
    anchors = sample_anchors(data["lengths"][idx], data["gen_start"][idx], anchors_per_seq, block_size, gen)
    total, count = 0.0, 0
    for row, seq_anchors in zip(idx.tolist(), anchors.tolist()):
        seq = data["tokens"][row].tolist()
        for a in seq_anchors:
            prop = ngram_proposal(seq[: a + 1], block_size - 1)
            run = 0
            while run < len(prop) and prop[run] == seq[a + 1 + run]:
                run += 1
            total += 1 + run
            count += 1
    return total / count


@torch.no_grad()
def evaluate(draft, target, data, val_idx, args, device) -> dict[str, float]:
    draft.eval()
    gen = torch.Generator().manual_seed(args.seed + 1)  # same anchors as the n-gram baseline
    paths, argmaxes, labels, ces, covered = [], [], [], [], []
    for start in range(0, len(val_idx), args.batch_size):
        idx = val_idx[start : start + args.batch_size]
        hidden, lab, pred = forward_batch(draft, target, data, idx, args.anchors, gen, device)
        logits = F.linear(hidden, target.head)
        unary, cand = logits.topk(draft.candidate_selector.top_k, dim=-1)
        paths.append(draft.candidate_selector.greedy_path(cand, unary, hidden, pred[:, 0]).cpu())
        argmaxes.append(cand[..., 0].cpu())
        labels.append(lab.cpu())
        ces.append(F.cross_entropy(logits.flatten(0, 1), lab.flatten()).item())
        covered.append((cand == lab.unsqueeze(-1)).any(-1).float().mean().item())
    draft.train()
    path, argmax, lab = torch.cat(paths), torch.cat(argmaxes), torch.cat(labels)
    out = {
        "val_ce": sum(ces) / len(ces),
        "val_tau": accepted_length(path, lab),
        "val_tau_no_selector": accepted_length(argmax, lab),
        "val_topk_coverage": sum(covered) / len(covered),
    }
    for k in range(lab.shape[1]):
        out[f"val_acc_pos{k + 1}"] = (path[:, k] == lab[:, k]).float().mean().item()
    return out


def lr_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def save_checkpoint(out: Path, draft, optim, sched, step: int, args) -> None:
    cfg = draft.config.to_dict()
    tmp = out / "last.tmp"
    torch.save(
        {"state_dict": draft.state_dict(), "config": cfg, "optim": optim.state_dict(),
         "sched": sched.state_dict(), "step": step, "total_steps": args.total_steps},
        tmp,
    )
    tmp.rename(out / "last.pt")
    torch.save(
        {"state_dict": {k: v.half().cpu() for k, v in draft.state_dict().items()}, "config": cfg},
        out / "draft_fp16.pt",
    )


def train(args, target_model=None, config: DFlash2Config | None = None) -> dict[str, float]:
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    data = load_data(Path(args.data))
    n = len(data["lengths"])
    if n <= args.val_seqs + args.batch_size:
        raise ValueError(f"{n} sequences is too few for --val-seqs {args.val_seqs}")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed))
    val_idx, train_idx = order[: args.val_seqs], order[args.val_seqs :]

    if target_model is None:
        from transformers import Qwen2ForCausalLM

        target_model = Qwen2ForCausalLM.from_pretrained(
            TARGET, revision=TARGET_REVISION, dtype=torch.float16
        ).to(device)
    if config is None:
        tc = target_model.config
        config = DFlash2Config(
            hidden_size=tc.hidden_size, vocab_size=tc.vocab_size, num_layers=args.layers,
            num_heads=tc.num_attention_heads, num_kv_heads=tc.num_key_value_heads,
            head_dim=tc.hidden_size // tc.num_attention_heads, intermediate_size=tc.intermediate_size,
            target_layer_ids=tuple(args.target_layers), block_size=args.block_size,
            selector_top_k=args.top_k,
        )
    target = Target(target_model, config.target_layer_ids)
    draft = DFlash2DraftModel(config).to(device=device, dtype=torch.float32).train()

    steps_per_epoch = len(train_idx) // args.batch_size
    args.total_steps = args.max_steps or steps_per_epoch * args.epochs
    warmup = max(1, int(args.total_steps * args.warmup_ratio))
    optim = torch.optim.AdamW(draft.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: lr_factor(s, warmup, args.total_steps))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    step = 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if ck["total_steps"] != args.total_steps:
            raise ValueError(f"resume needs the same schedule: checkpoint has {ck['total_steps']} total steps")
        draft.load_state_dict(ck["state_dict"])
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        step = ck["step"]

    n_val = len(val_idx)
    baseline = ngram_baseline(data, val_idx, args.anchors, config.block_size, args.seed + 1)
    params = sum(p.numel() for p in draft.parameters())
    print(
        f"device={device} | draft {params / 1e6:.1f}M params, {config.num_layers} layers | "
        f"{len(train_idx)} train / {n_val} val sequences | {steps_per_epoch} steps/epoch, "
        f"{args.total_steps} total | n-gram accepted length on val: {baseline:.3f}",
        flush=True,
    )

    log = (out / "metrics.jsonl").open("a")
    metrics: dict[str, float] = {}
    t0, start_step = time.perf_counter(), step
    perm, perm_epoch = None, -1
    while step < args.total_steps:
        epoch, within = divmod(step, steps_per_epoch)
        if epoch != perm_epoch:
            g = torch.Generator().manual_seed(args.seed + 1000 + epoch)
            perm, perm_epoch = train_idx[torch.randperm(len(train_idx), generator=g)], epoch
        idx = perm[within * args.batch_size : (within + 1) * args.batch_size]
        gen = torch.Generator().manual_seed(args.seed * 1_000_003 + step)
        hidden, labels, preds = forward_batch(draft, target, data, idx, args.anchors, gen, device)
        logits = F.linear(hidden, target.head)
        loss, parts = dflash2_loss(logits, labels, hidden, preds, draft.candidate_selector, args.loss)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
        optim.step()
        sched.step()
        step += 1

        if step % args.log_every == 0 or step == 1:
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite loss at step {step}; last checkpoint is intact")
            per_step = (time.perf_counter() - t0) / (step - start_step)
            row = {"step": step, "loss": value, "grad_norm": float(grad_norm),
                   "lr": sched.get_last_lr()[0], **{k: v.item() for k, v in parts.items()}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(
                f"step {step}/{args.total_steps} | loss {value:.4f} | pos1 {100 * row['pos1_acc']:.1f}% | "
                f"top{config.selector_top_k} {100 * row['topk_coverage']:.1f}% | {per_step:.2f} s/step | "
                f"ETA {(args.total_steps - step) * per_step / 3600:.2f} h",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.total_steps:
            metrics = {**evaluate(draft, target, data, val_idx, args, device), "ngram_tau": baseline}
            log.write(json.dumps({"step": step, **metrics}) + "\n")
            log.flush()
            print(
                f"  [val] accepted length {metrics['val_tau']:.3f} (no selector "
                f"{metrics['val_tau_no_selector']:.3f}, n-gram {baseline:.3f}) | pos1 "
                f"{100 * metrics['val_acc_pos1']:.1f}% | ce {metrics['val_ce']:.4f}",
                flush=True,
            )
        if step % args.save_every == 0 or step == args.total_steps:
            save_checkpoint(out, draft, optim, sched, step, args)
    log.close()
    return metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data_dflash2")
    p.add_argument("--out", default="runs/dflash2_5l")
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--block-size", type=int, default=8)
    p.add_argument("--target-layers", type=int, nargs="+", default=[1, 9, 17, 25])
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--anchors", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=0, help="overrides --epochs when > 0")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.04)
    p.add_argument("--loss", choices=("lambda", "ce"), default="lambda")
    p.add_argument("--val-seqs", type=int, default=256)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
