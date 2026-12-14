"""Self-test with a tiny random-weight Qwen2 (GQA) model + the real Qwen tokenizer. No gated data, no weights.

Checks: (1) captured SnapKV/H2O scores equal reductions of output_attentions=True; (2) KNorm keys equal
the KV cache keys; (3) token->word mapping on English/Telugu text; (4) policy budgets & StreamingLLM
fragments <=1 word per head; (5) random fragmentation matches the analytic expectation.
"""
import os
import sys
from math import comb

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import load_config, set_seed  # noqa: E402
from data import build_prompt, map_tokens_to_words  # noqa: E402
from metrics import word_counts  # noqa: E402
from scoring import ScoreCapture, select_all  # noqa: E402

cfg = load_config()
set_seed(0)
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

# ---- (3) mapping
en = "The quick brown fox, said Dr. Smith, jumped over 3 lazy dogs."
te = "తెలుగు భాష దక్షిణ భారతదేశంలో మాట్లాడే ద్రావిడ భాష. హైదరాబాద్ నగరం చాలా పెద్దది."
docs = {}
for lang, text in (("eng", en * 6), ("tel", te * 6)):
    q = "Summarize the text above."
    prompt, a, b = build_prompt(tok, text, q)
    m = map_tokens_to_words(tok, prompt, a, b)
    docs[lang] = (prompt, m)
    wot = m["word_of_token"]
    print(f"[{lang}] doc tokens={len(wot)} words={len(m['words'])} fertility={len(wot)/len(m['words']):.2f}")
    for w in range(5):
        idx = [m["doc_start_tok"] + i for i in (wot == w).nonzero()[0]]
        print("   ", repr(m["words"][w]), "->", [prompt[slice(*m["offsets"][t])] for t in idx])

# ---- (1)(2) capture vs brute force on a tiny model
mc = Qwen2Config(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                 num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=4096)
model = Qwen2ForCausalLM(mc).eval()
model.config._attn_implementation = "eager"
prompt, m = docs["tel"]
ids = torch.tensor([m["input_ids"]])
T = ids.shape[1]
cap = ScoreCapture(model, window=32, query_chunk=37)  # odd chunk to exercise chunk boundaries
with cap, torch.no_grad():
    model.model(input_ids=ids, use_cache=False)
with torch.no_grad():
    ref = model(input_ids=ids, output_attentions=True, use_cache=True)
for L in range(mc.num_hidden_layers):
    A = ref.attentions[L][0].float()      # [Hq, T, T]
    assert torch.allclose(cap.layers[L]["col_sum"], A.sum(1), atol=1e-4), "col_sum mismatch"
    assert torch.allclose(cap.layers[L]["win_mean"], A[:, -32:].mean(1), atol=1e-5), "win_mean mismatch"
    kc = ref.past_key_values.layers[L].keys[0]   # [Hkv, T, d] post-RoPE cached keys
    assert torch.allclose(cap.layers[L]["knorm"], kc.float().norm(dim=-1), atol=1e-4), "knorm mismatch"
print(f"capture == output_attentions reductions, knorm == cached keys  (T={T}, 3 layers, GQA 8->2)")

# ---- (4) policies
doc = (m["doc_start_tok"], m["doc_end_tok"])
n = doc[1] - doc[0]
for budget in (0.25, 0.5, 0.75):
    k = round(budget * n)
    pols = select_all(cap.layers[1], doc, T, k, cfg, m["word_of_token"], [0, 1], doc_seed=7)
    for name, (keep, _) in pols.items():
        nk = keep.sum(-1)
        if name.startswith(("chunkkv", "wordchunk")):
            assert (nk <= k).all() and (nk >= k - 40).all(), (name, nk, k)
        else:
            assert (nk == k).all(), (name, nk, k)
    c = word_counts(pols["streamingllm"][0], m["word_of_token"])
    assert (c["n_frag"] <= 1).all()
    c = word_counts(pols["chunkkv_c10"][0], m["word_of_token"])
    print(f"budget {budget}: k={k} all policies within budget; streamingllm frag words/head="
          f"{c['n_frag'].tolist() and word_counts(pols['streamingllm'][0], m['word_of_token'])['n_frag'].tolist()}")
    # word chunks of 1 word never fragment except possibly the forced window boundary
    c = word_counts(pols["wordchunk_w1"][0], m["word_of_token"])
    assert (c["n_frag"] <= 1).all(), c["n_frag"]

# ---- (5) random vs analytic
w = torch.as_tensor(m["word_of_token"])
ntok = torch.bincount(w[w >= 0])
for budget in (0.25, 0.5, 0.75):
    k = round(budget * n)
    fr = []
    for s in range(400):
        g = torch.Generator().manual_seed(s)
        keep = torch.zeros(n, dtype=torch.bool)
        keep[torch.randperm(n, generator=g)[:k]] = True
        c = word_counts(keep[None], m["word_of_token"])
        fr.append(c["n_frag"].item() / c["n_multi"].item())
    exp = sum(1 - comb(n - t, k - t) / comb(n, k) - comb(n - t, k) / comb(n, k) for t in ntok.tolist() if t >= 2)
    exp /= int((ntok >= 2).sum())
    emp = sum(fr) / len(fr)
    print(f"random frag @ {budget}: empirical {emp:.4f}  analytic {exp:.4f}")
    assert abs(emp - exp) < 0.01
print("ALL SELF-TESTS PASSED")
