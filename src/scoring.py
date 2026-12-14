"""Capture per-layer eviction scores during one prefill, then select tokens per (layer, KV head).

We wrap the model module's `eager_attention_forward`. Inside the wrapper we receive, for every layer,
the post-RoPE queries and the post-RoPE keys *before* `repeat_kv` (i.e. exactly what the KV cache
stores, one key per KV head). We recompute the attention probabilities in float32 in chunks of
query rows, reduce them immediately, and keep only small per-layer vectors:

  win_mean [Hq, T]  mean attention from the last W query positions          (SnapKV)
  col_sum  [Hq, T]  sum of attention over all query positions (column sums)  (H2O)
  knorm    [Hkv, T] L2 norm of each cached key                               (KNorm)

Full attention matrices for all layers are never materialised.
"""
import sys

import torch
import torch.nn.functional as F


class ScoreCapture:
    def __init__(self, model, window=32, query_chunk=256):
        attn0 = self._first_attention(model)
        self.mod = sys.modules[type(attn0).__module__]
        assert hasattr(self.mod, "eager_attention_forward"), "model module has no eager_attention_forward"
        self.orig = self.mod.eager_attention_forward
        self.window = window
        self.query_chunk = query_chunk
        self.layers = {}

    @staticmethod
    def _first_attention(model):
        for m in model.modules():
            if hasattr(m, "layer_idx") and hasattr(m, "num_key_value_groups"):
                return m
        raise RuntimeError("no attention module with layer_idx found")

    def __enter__(self):
        self.layers = {}
        self.mod.eager_attention_forward = self._wrapped
        return self

    def __exit__(self, *exc):
        self.mod.eager_attention_forward = self.orig

    def _wrapped(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        out, _ = self.orig(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
        self._score(module, query, key, attention_mask, scaling, kw)
        return out, None

    @torch.no_grad()
    def _score(self, module, query, key, mask, scaling, kw):
        assert query.shape[0] == 1, "batch size 1 only"
        q = query[0].float()                     # [Hq, T, d]
        k = key[0].float()                       # [Hkv, T, d]  post-RoPE, as cached
        Hq, T, _ = q.shape
        Hkv = k.shape[0]
        G = Hq // Hkv
        k_rep = k.repeat_interleave(G, dim=0)    # same head mapping as transformers' repeat_kv
        softcap = kw.get("softcap", None) or getattr(module.config, "attn_logit_softcapping", None)

        if mask is not None:
            m = mask[0, 0, :, : T]
            if m.dtype == torch.bool:
                m = torch.zeros_like(m, dtype=torch.float32).masked_fill(~m, float("-inf"))
            m = m.float()
        else:
            m = torch.full((T, T), float("-inf"), device=q.device).triu(1)

        col_sum = torch.zeros(Hq, T, device=q.device)
        win_sum = torch.zeros(Hq, T, device=q.device)
        ws = T - self.window
        for a in range(0, T, self.query_chunk):
            b = min(T, a + self.query_chunk)
            logits = torch.matmul(q[:, a:b], k_rep.transpose(1, 2)) * scaling
            if softcap:
                logits = torch.tanh(logits / softcap) * softcap
            p = torch.softmax(logits + m[a:b], dim=-1)       # [Hq, b-a, T]
            col_sum += p.sum(1)
            if b > ws:
                win_sum += p[:, max(a, ws) - a:].sum(1)
        self.layers[module.layer_idx] = {
            "win_mean": (win_sum / self.window).cpu(),
            "col_sum": col_sum.cpu(),
            "knorm": k.norm(dim=-1).cpu(),
        }


# ============================================================================ selection
def _topk_mask(scores, k):
    """scores [..., n] -> bool mask with the k largest per row (k may be 0)."""
    mask = torch.zeros_like(scores, dtype=torch.bool)
    if k > 0:
        idx = scores.topk(k, dim=-1).indices
        mask.scatter_(-1, idx, True)
    return mask


def _group_mean(x, Hkv):
    """[Hq, n] -> [Hkv, n]: aggregate query heads that share a KV head."""
    return x.reshape(Hkv, -1, x.shape[-1]).mean(1)


def snapkv_scores(win_mean, Hkv, doc, ws, pool_kernel):
    """Per-KV-head SnapKV scores for doc tokens. Pooling runs per query head over all positions
    before the observation window (as in SnapKV), then heads in a GQA group are averaged."""
    s = win_mean[:, :ws]
    if pool_kernel and pool_kernel > 1:
        s = F.max_pool1d(s[:, None], kernel_size=pool_kernel, stride=1, padding=pool_kernel // 2)[:, 0]
    s = _group_mean(s, Hkv)
    ds, de = doc
    full = torch.full((Hkv, de - ds), float("inf"))  # tokens inside the window: forced keep
    m = min(de, ws) - ds
    full[:, :m] = s[:, ds:ds + m]
    return full


def chunk_ids_fixed(n, C):
    return torch.arange(n) // C


def chunk_ids_words(word_of_token, W):
    """Chunk = W consecutive whole words. Word-less tokens (pure whitespace) join the next word."""
    w = torch.as_tensor(word_of_token).clone()
    nxt = -1
    for i in range(len(w) - 1, -1, -1):   # fill -1 with the following word id (or previous at end)
        if w[i] >= 0:
            nxt = int(w[i])
        else:
            w[i] = nxt
    if (w < 0).any():
        w[w < 0] = int(w.max())
    return w // W


def chunk_select(tok_scores, chunk_ids, k, forced):
    """Greedy whole-chunk selection per KV head: rank chunks by summed token score, add a chunk if it
    still fits in the budget k. `forced` [n] bool tokens are always kept and count toward k."""
    Hkv, n = tok_scores.shape
    nch = int(chunk_ids.max()) + 1
    s = torch.where(forced[None], torch.zeros_like(tok_scores), tok_scores)
    csum = torch.zeros(Hkv, nch).index_add_(1, chunk_ids, s)
    csize = torch.zeros(nch, dtype=torch.long).index_add_(0, chunk_ids, (~forced).long())
    keep = torch.zeros(Hkv, n, dtype=torch.bool)
    for h in range(Hkv):
        left = k - int(forced.sum())
        chosen = torch.zeros(nch, dtype=torch.bool)
        for c in csum[h].argsort(descending=True).tolist():
            if left <= 0:
                break
            if 0 < csize[c] <= left:
                chosen[c] = True
                left -= int(csize[c])
        keep[h] = chosen[chunk_ids] & ~forced
    return keep | forced[None]


def select_all(scores_layer, doc, T, k, cfg, word_of_token, rng_seeds, doc_seed):
    """Return {policy_name: (keep [Hkv, n_doc] bool, seed)} for one layer."""
    ev = cfg["eviction"]
    ds, de = doc
    n = de - ds
    W = ev["snapkv"]["window"]
    ws = T - W
    Hkv = scores_layer["knorm"].shape[0]
    out = {}

    # forced keep: doc tokens inside the SnapKV observation window
    forced = torch.zeros(n, dtype=torch.bool)
    if ev["snapkv"]["keep_window"] and de > ws:
        forced[max(ws, ds) - ds:] = True
    nf = int(forced.sum())
    assert k >= nf, f"budget {k} smaller than window overlap {nf}"

    for name, pk in (("snapkv_pool", ev["snapkv"]["pool_kernel"]), ("snapkv_nopool", 0)):
        sc = snapkv_scores(scores_layer["win_mean"], Hkv, doc, ws, pk)
        out[name] = (_topk_mask(sc, k), -1)

    # ChunkKV on unpooled SnapKV token scores
    tok = snapkv_scores(scores_layer["win_mean"], Hkv, doc, ws, 0)
    tok = torch.where(torch.isinf(tok), torch.zeros_like(tok), tok)
    for C in ev.get("chunkkv", {}).get("chunk_sizes", []):
        out[f"chunkkv_c{C}"] = (chunk_select(tok, chunk_ids_fixed(n, C), k, forced), -1)
    for Wd in ev.get("chunkkv", {}).get("word_chunk_sizes", []):
        out[f"wordchunk_w{Wd}"] = (chunk_select(tok, chunk_ids_words(word_of_token, Wd), k, forced), -1)

    # H2O: recent window of doc tokens + heavy hitters by cumulative attention
    h = _group_mean(scores_layer["col_sum"], Hkv)[:, ds:de]
    r = int(round(k * ev["h2o"]["recent_ratio"]))
    recent = torch.zeros(n, dtype=torch.bool)
    if r > 0:
        recent[n - r:] = True
    hh = _topk_mask(torch.where(recent[None], torch.full_like(h, -float("inf")), h), k - r)
    out["h2o"] = (hh | recent[None], -1)

    # StreamingLLM: sinks are the first n_sink positions of the sequence (prompt template, always
    # kept, outside the doc) + the most recent k doc tokens -> exactly one boundary inside the doc.
    assert ds >= ev["streamingllm"]["n_sink"], "sinks would fall inside the document"
    st = torch.zeros(Hkv, n, dtype=torch.bool)
    st[:, n - k:] = True
    out["streamingllm"] = (st, -1)

    # KNorm: lowest key L2 norm per KV head
    out["knorm"] = (_topk_mask(-scores_layer["knorm"][:, ds:de], k), -1)

    # Random: uniform k-subset, independent per (layer, head, seed)
    for s in rng_seeds:
        g = torch.Generator().manual_seed(s * 1_000_003 + doc_seed)
        out[f"random_s{s}"] = (_topk_mask(torch.rand(Hkv, n, generator=g), k), s)
    return out
