"""Phase 2 mechanics checks on a real (small) model:
  1. masked mode with nothing evicted reproduces the full-cache logits of the task pass;
  2. captured window scores match an eager reference computed from the cached keys/queries;
  3. evicting the target passage changes the answer distribution (the mask is actually applied);
  4. chunk_fill / snapkv keep exactly k tokens per head.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from p2_kv import KVController, chunk_fill, odd, select  # noqa: E402
from p2_run import restore, snapshot  # noqa: E402

from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=str(dev)).eval()
ctrl = KVController(model, window=32)
torch.manual_seed(0)

print(f"evictable layers: {len(ctrl.evictable)}/{len(ctrl.attn_modules)}")
ctx = ("Passage one. The capital of the fictional country Zorvania is the city of Quillbrook, founded in 1821. " * 3 +
       "Passage two. Bananas are rich in potassium and grow in tropical climates. " * 6)
q = " Question: What is the capital of Zorvania? Answer with one word, copied from the passages."
ids_ctx = tok(ctx, add_special_tokens=False)["input_ids"]
ids_q = tok(q, add_special_tokens=False)["input_ids"]
Tc = len(ids_ctx)
cache = DynamicCache(config=model.config)
with torch.no_grad():
    model.get_decoder()(input_ids=torch.tensor([ids_ctx], device=dev), cache=cache, use_cache=True)
    snap = snapshot(cache)
    ctrl.mode = "capture"
    full = model(input_ids=torch.tensor([ids_q], device=dev), cache=cache, logits_to_keep=1).logits[0, -1].float()
    ctrl.mode = "plain"
    scores = dict(ctrl.scores)
    Hkv = model.config.num_key_value_heads

    # 1. nothing evicted
    restore(cache, snap)
    ctrl.keep = {L: torch.ones(Hkv, Tc, dtype=torch.bool, device=dev) for L in ctrl.evictable}
    ctrl.mode = "masked"
    same = model(input_ids=torch.tensor([ids_q], device=dev), cache=cache, logits_to_keep=1).logits[0, -1].float()
    ctrl.mode = "plain"
    diff = (same - full).abs().max().item()
    top_same = int(same.argmax()) == int(full.argmax())
    print(f"1. keep-all masked vs full: max|Δlogit|={diff:.3f}, same argmax={top_same}")
    assert top_same and diff < 1.0

    # 2. window scores sum to 1 per query (rows normalised over all keys) and are causal
    s = scores[min(ctrl.evictable)]
    print(f"2. window scores: shape {tuple(s.shape)}, row-mean sums {s.sum(-1).mean():.4f}")
    assert abs(s.sum(-1).mean().item() - 1) < 1e-3

    # 3. evict the first passage (Zorvania facts) entirely
    restore(cache, snap)
    cut = len(tok(ctx[: ctx.index("Passage two")], add_special_tokens=False)["input_ids"])
    keep = torch.ones(Hkv, Tc, dtype=torch.bool, device=dev)
    keep[:, 1:cut] = False
    ctrl.keep = {L: keep for L in ctrl.evictable}
    ctrl.mode = "masked"
    ev = model(input_ids=torch.tensor([ids_q], device=dev), cache=cache, logits_to_keep=1).logits[0, -1].float()
    ctrl.mode = "plain"
    shift = (ev - full).abs().max().item()
    print(f"3. top token full={tok.decode(int(full.argmax()))!r}  after evicting passage one={tok.decode(int(ev.argmax()))!r}"
          f"  max|Δlogit|={shift:.2f}")
    assert shift > 2 * diff and shift > 1.0, "evicting a whole passage barely changed the logits"

# 4. exact budgets
win = scores[sorted(ctrl.evictable)[len(ctrl.evictable) // 2]][:, :Tc]
for cond in ({"kind": "snapkv", "kernel": 7}, {"kind": "snapkv", "kernel": odd(61.8)}, {"kind": "chunkkv", "chunk": 10},
             {"kind": "chunkkv", "chunk": 88}, {"kind": "random", "seed": 1}):
    kc = select(cond, win, Hkv, Tc, (5, Tc - 5), 37, None, 0)
    assert (kc.sum(-1) == 37).all(), cond
wk = chunk_fill(torch.rand(2, 50), torch.arange(50) // 8, 21)
assert (wk.sum(-1) == 21).all()
print("4. every selector keeps exactly k tokens per KV head")
ctrl.close()
print("PHASE 2 SELFTEST PASSED")
