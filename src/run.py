"""Phase 1: measure word fragmentation under KV-cache eviction.

  python src/run.py                       # tokenizer stats + full run with config model
  python src/run.py --tokenizer-only      # fertility, sanity splits, words/chunk; no model weights
  python src/run.py --set model.name=Qwen/Qwen2.5-7B-Instruct --set data.n_docs=2
"""
import argparse
import json
import os
import random
import sys
import time
import zlib

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import load_config, model_slug, model_source, pick_device, set_seed  # noqa: E402
from data import build_documents, build_prompt, load_flores, map_tokens_to_words, save_json  # noqa: E402
from metrics import word_counts, words_per_chunk  # noqa: E402
from scoring import ScoreCapture, select_all  # noqa: E402


def prepare(cfg, tokenizer, sentences, out_dir):
    dcfg = cfg["data"]
    docs, ranges = build_documents(sentences, tokenizer, dcfg["n_docs"], dcfg["target_tokens_max_lang"])
    items = {lang: [] for lang in docs}
    for lang, dl in docs.items():
        for i, doc in enumerate(dl):
            text, a, b = build_prompt(tokenizer, doc, dcfg["question"][lang], dcfg["use_chat_template"])
            m = map_tokens_to_words(tokenizer, text, a, b)
            m.update(text=text, doc_idx=i, sent_range=ranges[i])
            items[lang].append(m)

    # fertility + words per 10-token chunk
    rows = []
    for lang, its in items.items():
        n_tok = sum(m["doc_end_tok"] - m["doc_start_tok"] for m in its)
        n_w = sum(len(m["words"]) for m in its)
        tpw = np.concatenate([np.bincount(m["word_of_token"][m["word_of_token"] >= 0]) for m in its])
        wpc = [words_per_chunk(m["word_of_token"], 10) for m in its]
        rows.append({
            "model": cfg["model"]["name"] + (f" [{cfg['output']['tag']}]" if cfg["output"].get("tag") else ""), "lang": lang, "doc_tokens_mean": n_tok / len(its),
            "words_mean": n_w / len(its), "fertility": n_tok / n_w,
            "frac_multi_token_words": float((tpw >= 2).mean()), "max_tokens_per_word": int(tpw.max()),
            "words_touched_per_10tok_chunk": float(np.mean([x[0] for x in wpc])),
            "whole_words_per_10tok_chunk": float(np.mean([x[1] for x in wpc])),
            "prompt_tokens_mean": float(np.mean([len(m["input_ids"]) for m in its])),
        })
    fert = pd.DataFrame(rows)
    fert.to_csv(os.path.join(out_dir, "fertility.csv"), index=False)
    print(fert.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # sanity check: token splits of 10 random words per language
    rng = random.Random(cfg["seed"])
    lines = []
    for lang, its in items.items():
        lines.append(f"\n=== {lang} ===")
        for _ in range(10):
            m = rng.choice(its)
            w = rng.randrange(len(m["words"]))
            toks = [m["doc_start_tok"] + i for i in np.nonzero(m["word_of_token"] == w)[0]]
            pieces = []
            for t in toks:
                a, b = m["offsets"][t]
                pieces.append(m["text"][a:b].replace(" ", "␣"))
            lines.append(f"{m['words'][w]!r:28} {len(toks):2d} tok | " + " | ".join(pieces))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(out_dir, "token_splits.txt"), "w") as f:
        f.write("Token pieces shown as text[offset]. A piece repeated in adjacent tokens means one\n"
                "character was split across byte-level tokens. ␣ = leading space.\n" + txt + "\n")
    return items


def run_model(cfg, items, out_dir):
    from transformers import AutoModelForCausalLM

    dev = pick_device(cfg["model"]["device"])
    dtype = getattr(torch, cfg["model"]["dtype"])
    print(f"loading {cfg['model']['name']} on {dev} ({dtype})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_source(cfg), dtype=dtype, attn_implementation=cfg["model"]["attn_implementation"],
        device_map=str(dev))  # load straight onto the device: no second copy in unified memory
    model.eval()
    ev = cfg["eviction"]
    cap = ScoreCapture(model, window=ev["snapkv"]["window"], query_chunk=ev["query_chunk"])
    backbone = model.get_decoder()   # skip the LM head: we only need attention internals

    recs = []
    for lang, its in items.items():
        for m in its:
            t0 = time.time()
            ids = torch.tensor([m["input_ids"]], device=dev)
            with cap, torch.no_grad():
                backbone(input_ids=ids, use_cache=False)
            T = ids.shape[1]
            doc = (m["doc_start_tok"], m["doc_end_tok"])
            n = doc[1] - doc[0]
            for budget in ev["budgets"]:
                k = int(round(budget * n))
                for layer, sc in sorted(cap.layers.items()):
                    pols = select_all(sc, doc, T, k, cfg, m["word_of_token"], ev["random_seeds"],
                                      doc_seed=zlib.crc32(f"{lang}|{m['doc_idx']}|{layer}".encode()) % 1_000_003)
                    for pol, (keep, seed) in pols.items():
                        c = word_counts(keep, m["word_of_token"])
                        nk = keep.sum(-1)
                        for h in range(keep.shape[0]):
                            recs.append((lang, m["doc_idx"], pol.split("_s")[0] if pol.startswith("random") else pol,
                                         seed, budget, layer, h, n, k, int(nk[h]), int(c["n_words"][h]),
                                         int(c["n_multi"][h]), int(c["n_frag"][h]), int(c["n_whole"][h])))
            print(f"{lang} doc {m['doc_idx']:2d}  T={T}  n_doc={n}  {time.time() - t0:.1f}s", flush=True)
            if dev.type == "mps":
                torch.mps.empty_cache()
    cols = ["lang", "doc", "policy", "seed", "budget", "layer", "kv_head", "n_doc_tokens", "k",
            "n_kept", "n_words", "n_multi", "n_frag", "n_whole"]
    df = pd.DataFrame(recs, columns=cols)
    tag = cfg["output"].get("tag") or ""
    df.insert(0, "model", cfg["model"]["name"] + (f" [{tag}]" if tag else ""))
    path = os.path.join(out_dir, "per_doc.csv.gz")
    df.to_csv(path, index=False)
    print("wrote", path, len(df), "rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. model.name=...")
    ap.add_argument("--tokenizer-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, dict(s.split("=", 1) for s in args.set))
    set_seed(cfg["seed"])
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_source(cfg))
    assert tok.is_fast, "need a fast tokenizer for offsets"
    tag = cfg["output"].get("tag") or ""
    out_dir = os.path.join(cfg["output"]["dir"], "raw", model_slug(cfg["model"]["name"]) + (f"__{tag}" if tag else ""))
    os.makedirs(out_dir, exist_ok=True)

    cache = os.path.join(cfg["output"]["data_dir"], "flores_sentences.json")
    if os.path.exists(cache):
        sentences = json.load(open(cache))
        sentences = {l: sentences[l] for l in cfg["data"]["languages"]}
    else:
        sentences = load_flores(cfg)
        save_json(sentences, cache)
    items = prepare(cfg, tok, sentences, out_dir)
    save_json({l: [{"doc_idx": m["doc_idx"], "sent_range": m["sent_range"], "text": m["text"]} for m in its]
               for l, its in items.items()}, os.path.join(out_dir, "prompts.json"))
    with open(os.path.join(out_dir, "config_used.json"), "w") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
    if not args.tokenizer_only:
        run_model(cfg, items, out_dir)


if __name__ == "__main__":
    main()
