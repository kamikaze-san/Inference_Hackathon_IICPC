"""Offline checks for the DFlash 2 code with a tiny random target (no downloads, CPU)."""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

import train_dflash2
from dflash2 import DFlash2Config, DFlash2DraftModel, GroupedDynamicConv, dflash2_loss, dpace_weights
from make_dflash2_data import count_done, generate, greedy_continue, is_degenerate, make_prompt, save_shard, shard_paths

VOCAB = 256


def tiny_target() -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        )
    ).eval()


def tiny_config() -> DFlash2Config:
    return DFlash2Config(
        hidden_size=64, vocab_size=VOCAB, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=16,
        intermediate_size=128, target_layer_ids=(1, 2), selector_rank=16, selector_top_k=8,
    )


def trained_like_draft() -> DFlash2DraftModel:
    """A draft with every zero-initialised part switched on, so tests exercise it."""
    torch.manual_seed(1)
    draft = DFlash2DraftModel(tiny_config()).eval()
    with torch.no_grad():
        for p in draft.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return draft


def feats(b: int, t: int) -> list[torch.Tensor]:
    return [torch.randn(b, t, 64) for _ in range(2)]


def test_conv() -> None:
    conv = GroupedDynamicConv(64, 8, 16)
    x = torch.randn(1, 16, 64)
    y, delta = conv.prepare(x)
    assert torch.allclose(y, x) and torch.allclose(conv.finish(x, delta), x), "fresh conv must be identity"
    with torch.no_grad():
        conv.base_kernel.add_(0.5)
        conv.kernel_projection.weight.normal_(std=0.1)
    changed = x.clone()
    changed[0, 7] += 1.0  # last slot of block 0
    a, b = conv.prepare(x)[0], conv.prepare(changed)[0]
    assert torch.allclose(a[0, :7], b[0, :7]) and torch.allclose(a[0, 8:], b[0, 8:]), "conv leaked across slots/blocks"
    print("[PASS] conv: identity at init, causal inside a block, no cross-block mixing")


def test_fresh_selector_matches_backbone() -> None:
    torch.manual_seed(2)
    draft = DFlash2DraftModel(tiny_config()).eval()
    head = torch.randn(VOCAB, 64)
    hidden = torch.randn(3, 7, 64)
    unary, cand = (hidden @ head.T).topk(8, dim=-1)
    path = draft.candidate_selector.greedy_path(cand, unary, hidden, torch.tensor([1, 2, 3]))
    assert torch.equal(path, cand[..., 0])
    print("[PASS] selector: a fresh selector reproduces the backbone argmax")


@torch.no_grad()
def test_no_future_leak_and_serving_parity() -> None:
    draft = trained_like_draft()
    f = feats(2, 40)
    emb = torch.randn(2, 3, 64)
    anchors = torch.tensor([[5, 17, 30], [9, 20, 33]])
    out = draft(f, emb, anchors)
    for n in range(3):
        for b in range(2):
            a = int(anchors[b, n])
            # Training block == a single block served with context cut at the anchor.
            single = draft([x[b : b + 1, :a] for x in f], emb[b : b + 1, n : n + 1], torch.tensor([[a]]))
            assert torch.allclose(out[b, n], single[0, 0], atol=1e-4), f"train/serve mismatch b={b} n={n}"
    changed = [x.clone() for x in f]
    for x in changed:
        x[:, 17:] += 3.0
    out2 = draft(changed, emb, anchors)
    assert torch.allclose(out[0, :2], out2[0, :2], atol=1e-5), "block saw hidden states at/after its anchor"
    assert not torch.allclose(out[0, 2], out2[0, 2], atol=1e-3), "context is being ignored"
    # Right-padded serving batch with different context lengths.
    embed = torch.nn.Embedding(VOCAB, 64)
    head = torch.randn(VOCAB, 64)
    ids = torch.tensor([4, 5])
    batched = draft.draft(f, ids, embed, head, anchor_pos=torch.tensor([12, 40]))
    alone = draft.draft([x[:1, :12] for x in f], ids[:1], embed, head)
    assert torch.equal(batched[0], alone[0]) and batched.shape == (2, 7)
    print("[PASS] context masking: nothing at/after the anchor is visible; training matches serving")


def test_loss() -> None:
    w = dpace_weights(torch.full((1, 7), 0.3), alpha=0.5)[0]
    expected = [sum(0.65**m for m in range(j, 8)) for j in range(1, 8)]
    assert torch.allclose(w, torch.tensor(expected), atol=1e-5)
    torch.manual_seed(3)
    draft = DFlash2DraftModel(tiny_config())
    logits = torch.randn(4, 7, VOCAB, requires_grad=True)
    labels = torch.randint(0, VOCAB, (4, 7))
    hidden = torch.randn(4, 7, 64)
    for kind in ("ce", "lambda"):
        loss, parts = dflash2_loss(logits, labels, hidden, labels, draft.candidate_selector, kind)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert draft.candidate_selector.successor_codebook.grad.abs().sum() > 0
    print(f"[PASS] loss: D-PACE weights match Eq. 8, selector receives gradient (coverage {parts['topk_coverage']:.2f})")


def test_data_helpers() -> None:
    model = tiny_target()
    prompts = torch.randint(0, VOCAB, (3, 11))
    got = greedy_continue(model, prompts, 5)
    seq = prompts.clone()
    with torch.no_grad():
        for _ in range(5):
            nxt = model(input_ids=seq, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
    assert torch.equal(got, seq[:, 11:]), "cached greedy decode differs from full recompute"
    assert is_degenerate([1, 2] * 64, 0.5) and not is_degenerate(list(range(128)), 0.5)
    print("[PASS] data: cached greedy decoding matches full recompute; loop filter works")


class _FakeSource:
    """Stands in for a streamed dataset: every document is 30 consecutive numbers."""

    def __init__(self, used: int = 0) -> None:
        self.used = used

    def next_doc(self) -> list[int]:
        self.used += 1
        return [(self.used * 31 + i) % VOCAB for i in range(30)]


def test_generator_shards_and_resume() -> None:
    assert len(make_prompt(_FakeSource(), 75)) == 75
    model = tiny_target()
    with tempfile.TemporaryDirectory() as tmp:
        def args(n: int) -> SimpleNamespace:
            return SimpleNamespace(out=Path(tmp), num_seqs=n, new_tokens=12, min_prompt=8, max_prompt=60,
                                   batch_size=4, shard_size=6, min_unique=0.0, seed=0)

        generate(args(10), model, [_FakeSource(), _FakeSource(1000)], "cpu")
        done, used = count_done(shard_paths(Path(tmp)))
        assert done == 10 and len(used) == 2
        generate(args(17), model, [_FakeSource(used[0]), _FakeSource(used[1])], "cpu")
        data = train_dflash2.load_data(Path(tmp))
    assert len(data["lengths"]) == 17
    assert torch.equal(data["lengths"] - data["gen_start"], torch.full((17,), 12))
    assert len({tuple(row[:8].tolist()) for row in data["tokens"]}) == 17, "resume reused a document"
    print("[PASS] generator: exact sequence counts, shards load for training, resume uses new documents")


def _rule_data(path: Path, count: int) -> None:
    """Held-out sequences follow the same rule (next = previous + 7), so the draft can generalise."""
    g = torch.Generator().manual_seed(4)
    rows = []
    for _ in range(count):
        start = int(torch.randint(0, VOCAB, (1,), generator=g))
        length = int(torch.randint(40, 56, (1,), generator=g))
        rows.append(([(start + 7 * i) % VOCAB for i in range(length)], 16))
    save_shard(path, 0, rows)


def _args(data: Path, out: Path, steps: int, *extra: str):
    return train_dflash2.build_parser().parse_args(
        ["--data", str(data), "--out", str(out), "--device", "cpu", "--max-steps", str(steps),
         "--anchors", "6", "--batch-size", "8", "--val-seqs", "32", "--lr", "3e-3",
         "--log-every", "100", "--eval-every", str(steps), *extra]
    )


def test_training_learns() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        data, out = Path(tmp) / "data", Path(tmp) / "run"
        data.mkdir()
        _rule_data(data, 288)
        m = train_dflash2.train(_args(data, out, 400), tiny_target(), tiny_config())
        assert m["val_tau"] > 6.0, f"draft failed to learn a simple rule: {m['val_tau']:.2f}"
        ck = torch.load(out / "draft_fp16.pt", weights_only=True)
        reloaded = DFlash2DraftModel(DFlash2Config.from_dict(ck["config"]))
        reloaded.load_state_dict(ck["state_dict"])
    print(f"[PASS] training: held-out accepted length reached {m['val_tau']:.2f} of 8; checkpoint reloads")


def test_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        data, full, part = Path(tmp) / "data", Path(tmp) / "full", Path(tmp) / "part"
        data.mkdir()
        _rule_data(data, 80)
        train_dflash2.train(_args(data, full, 20, "--save-every", "10"), tiny_target(), tiny_config())
        original = train_dflash2.save_checkpoint

        def stop_after_first(*a):
            original(*a)
            raise KeyboardInterrupt

        train_dflash2.save_checkpoint = stop_after_first
        try:
            train_dflash2.train(_args(data, part, 20, "--save-every", "10"), tiny_target(), tiny_config())
        except KeyboardInterrupt:
            pass
        finally:
            train_dflash2.save_checkpoint = original
        train_dflash2.train(
            _args(data, part, 20, "--save-every", "10", "--resume"), tiny_target(), tiny_config()
        )
        a = torch.load(full / "last.pt", weights_only=True)["state_dict"]
        b = torch.load(part / "last.pt", weights_only=True)["state_dict"]
        worst = max((a[k] - b[k]).abs().max().item() for k in a)
        assert worst < 1e-5, f"resumed run differs from uninterrupted run by {worst}"
    print("[PASS] resume: interrupted + resumed equals an uninterrupted run")


if __name__ == "__main__":
    test_conv()
    test_fresh_selector_matches_backbone()
    test_no_future_leak_and_serving_parity()
    test_loss()
    test_data_helpers()
    test_generator_shards_and_resume()
    test_training_learns()
    test_resume()
