import torch


def word_counts(keep, word_of_token):
    """keep [..., n] bool; word_of_token [n] (-1 = no word).
    Returns dict of tensors shaped keep.shape[:-1]:
      n_words, n_multi (words with >=2 tokens), n_frag (multi-token words partly kept),
      n_whole (words with every token kept)."""
    w = torch.as_tensor(word_of_token)
    valid = w >= 0
    wv = w[valid]
    nw = int(wv.max()) + 1
    ntok = torch.zeros(nw, dtype=torch.long).index_add_(0, wv, torch.ones_like(wv))
    kv = keep[..., valid].long()
    flat = kv.reshape(-1, kv.shape[-1])
    kept = torch.zeros(flat.shape[0], nw, dtype=torch.long).index_add_(1, wv, flat)
    kept = kept.reshape(*keep.shape[:-1], nw)
    multi = ntok >= 2
    frag = (kept > 0) & (kept < ntok) & multi
    whole = kept == ntok
    shp = keep.shape[:-1]
    return {
        "n_words": torch.full(shp, nw),
        "n_multi": torch.full(shp, int(multi.sum())),
        "n_frag": frag.sum(-1),
        "n_whole": whole.sum(-1),
    }


def words_per_chunk(word_of_token, C=10):
    """For fixed C-token chunks: mean number of distinct words touched, and words fully inside."""
    w = torch.as_tensor(word_of_token)
    n = len(w)
    touched, inside = [], []
    for a in range(0, n - C + 1, C):   # full chunks only
        seg = w[a:a + C]
        ids = seg[seg >= 0].unique()
        touched.append(len(ids))
        inside.append(sum(int(((w == i).nonzero().min() >= a) & ((w == i).nonzero().max() < a + C))
                          for i in ids.tolist()))
    return sum(touched) / len(touched), sum(inside) / len(inside)
