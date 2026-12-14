"""Phase 2 KV machinery: window-score capture during prefill and simulated eviction during decoding.

We swap transformers' global "sdpa" attention function for a wrapper with three modes:
  "plain":   original SDPA (chunked context prefill; no full attention matrix is built by us)
  "capture": original SDPA for the output, plus SnapKV window scores: softmax attention of the last W
             queries over all keys, computed in fp32 per layer -> [Hq, n_keys] (W x T per head only)
  "masked":  eager attention for the (short) query block with per-(layer, KV head) eviction masks:
             evicted context keys get -inf. RoPE was applied at original positions when the keys were
             cached, so this equals physical eviction with original position IDs preserved.
Layers with a sliding window (e.g. Gemma 3 local layers) are never evicted (their cache already holds only
the local window); they always run plain SDPA.
"""
import math

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


class KVController:
    def __init__(self, model, window=32):
        self.window = window
        self.mode = "plain"
        self.scores = {}      # layer -> [Hq, n_keys] fp32 (cpu)
        self.keep = {}        # layer -> bool [Hkv, n_ctx] (on device); True = kept
        self.attn_modules = [m for m in model.modules() if hasattr(m, "layer_idx") and hasattr(m, "num_key_value_groups")]
        self.evictable = {m.layer_idx for m in self.attn_modules if getattr(m, "sliding_window", None) is None}
        self.orig = ALL_ATTENTION_FUNCTIONS._global_mapping["sdpa"]
        ALL_ATTENTION_FUNCTIONS._global_mapping["sdpa"] = self._attn
        assert model.config._attn_implementation == "sdpa"

    def close(self):
        ALL_ATTENTION_FUNCTIONS._global_mapping["sdpa"] = self.orig

    # ------------------------------------------------------------------ attention
    def _attn(self, module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
        L = module.layer_idx
        if self.mode == "masked" and L in self.evictable and L in self.keep:
            return self._masked(module, query, key, value, scaling)
        out = self.orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
        if self.mode == "capture" and L in self.evictable:
            self._capture(module, query, key, scaling)
        return out

    @torch.no_grad()
    def _capture(self, module, query, key, scaling):
        G = module.num_key_value_groups
        W = min(self.window, query.shape[2])
        q = query[0, :, -W:].float()                       # [Hq, W, d]
        k = key[0].float().repeat_interleave(G, 0)         # [Hq, Tk, d]
        Tk = k.shape[1]
        logits = torch.matmul(q, k.transpose(1, 2)) * (scaling or module.scaling)
        qpos = torch.arange(Tk - W, Tk, device=q.device)[:, None]
        logits = logits.masked_fill(torch.arange(Tk, device=q.device)[None] > qpos, float("-inf"))
        self.scores[module.layer_idx] = torch.softmax(logits, -1).mean(1).cpu()   # [Hq, Tk]

    def _masked(self, module, query, key, value, scaling):
        """SDPA in the model dtype with a boolean per-head mask (no fp32 [H, q, T] temporaries)."""
        G = module.num_key_value_groups
        Hkv, Tk = key.shape[1], key.shape[2]
        ql = query.shape[2]
        keep = self.keep[module.layer_idx]                  # [Hkv, n_ctx]
        allow = torch.ones(Hkv, Tk, dtype=torch.bool, device=key.device)
        allow[:, : keep.shape[1]] = keep
        causal = torch.arange(Tk, device=key.device)[None] <= torch.arange(Tk - ql, Tk, device=key.device)[:, None]
        mask = allow.repeat_interleave(G, 0)[:, None, :] & causal[None]          # [Hq, ql, Tk] bool
        out = F.scaled_dot_product_attention(query, key.repeat_interleave(G, 1), value.repeat_interleave(G, 1),
                                             attn_mask=mask[None], scale=scaling or module.scaling)
        return out.transpose(1, 2).contiguous(), None        # [1, ql, Hq, d]


# ====================================================================== selection
def _group_mean(x, Hkv):
    return x.reshape(Hkv, -1, x.shape[-1]).mean(1)


def _topk(scores, k):
    keep = torch.zeros_like(scores, dtype=torch.bool)
    if k > 0:
        keep.scatter_(-1, scores.topk(k, -1).indices, True)
    return keep


def odd(x):
    return max(1, 2 * int(math.floor(x / 2)) + 1)


def snapkv(win, Hkv, ctx_end, cand, k, kernel):
    """win [Hq, n_keys]; cand = (a, b) candidate span inside [0, ctx_end). Max-pool per query head over the
    whole context, then GQA mean, then top-k among candidates."""
    s = win[:, :ctx_end]
    if kernel > 1:
        s = F.max_pool1d(s[:, None], kernel, stride=1, padding=kernel // 2)[:, 0]
    s = _group_mean(s, Hkv)[:, cand[0]:cand[1]]
    return _topk(s, k)


def chunk_fill(tok_scores, chunk_ids, k):
    """Per KV head: rank chunks by summed token score, take whole chunks in order until the budget is reached;
    the last chunk is cut to its first tokens so every head keeps exactly k tokens."""
    Hkv, n = tok_scores.shape
    nch = int(chunk_ids.max()) + 1
    csum = torch.zeros(Hkv, nch).index_add_(1, chunk_ids, tok_scores)
    keep = torch.zeros(Hkv, n, dtype=torch.bool)
    starts = torch.zeros(nch, dtype=torch.long).scatter_reduce_(0, chunk_ids, torch.arange(n), "amin", include_self=False)
    sizes = torch.bincount(chunk_ids, minlength=nch)
    for h in range(Hkv):
        left = k
        for c in csum[h].argsort(descending=True).tolist():
            if left <= 0:
                break
            take = min(left, int(sizes[c]))
            keep[h, starts[c]:starts[c] + take] = True
            left -= take
    return keep


def word_chunk_ids(word_of_token, W):
    w = torch.as_tensor(word_of_token).clone()
    nxt = int(w.max())
    for i in range(len(w) - 1, -1, -1):
        if w[i] >= 0:
            nxt = int(w[i])
        else:
            w[i] = nxt
    return w // W


def select(cond, win, Hkv, ctx_end, cand, k, word_of_token, seed_base):
    """Keep mask over candidate tokens [Hkv, n_cand] for one layer."""
    n = cand[1] - cand[0]
    kind = cond["kind"]
    if kind == "snapkv":
        return snapkv(win, Hkv, ctx_end, cand, k, cond["kernel"])
    if kind in ("chunkkv", "wordchunk"):
        tok = _group_mean(win[:, cand[0]:cand[1]], Hkv)
        ids = torch.arange(n) // cond["chunk"] if kind == "chunkkv" else word_chunk_ids(word_of_token, cond["words"])
        return chunk_fill(tok, ids, k)
    if kind == "random":
        g = torch.Generator().manual_seed(seed_base * 7919 + cond["seed"])
        return _topk(torch.rand(Hkv, n, generator=g), k)
    raise ValueError(kind)
