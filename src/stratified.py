"""Control: fragmentation stratified by word length in tokens, at one budget.

Asks whether Indic words fragment more only because they have more tokens, or whether a policy also
splits same-length words more often in Indic text. Writes results/stratified_<model>.csv.

  python src/stratified.py [--set model.name=...] [--budget 0.5]
"""
import argparse
import json
import os
import sys
import tempfile
import zlib

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import load_config, model_slug, model_source, pick_device, set_seed  # noqa: E402
from run import prepare  # noqa: E402
from scoring import ScoreCapture, select_all  # noqa: E402

BUCKETS = [(2, 2), (3, 4), (5, 8), (9, 16), (17, 999)]
POLICIES = ["snapkv_pool", "snapkv_nopool", "h2o", "knorm", "chunkkv_c10", "random_s0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--budget", type=float, default=0.5)
    args = ap.parse_args()
    cfg = load_config("config.yaml", dict(s.split("=", 1) for s in args.set))
    set_seed(cfg["seed"])
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_source(cfg))
    sentences = json.load(open(os.path.join(cfg["output"]["data_dir"], "flores_sentences.json")))
    sentences = {l: sentences[l] for l in cfg["data"]["languages"]}
    tmp = tempfile.mkdtemp(prefix="strat_")
    items = prepare(cfg, tok, sentences, tmp)

    dev = pick_device(cfg["model"]["device"])
    model = AutoModelForCausalLM.from_pretrained(model_source(cfg), dtype=getattr(torch, cfg["model"]["dtype"]),
                                                 attn_implementation="eager", device_map=str(dev)).eval()
    cap = ScoreCapture(model, window=cfg["eviction"]["snapkv"]["window"], query_chunk=cfg["eviction"]["query_chunk"])
    acc = {}
    for lang, its in items.items():
        for m in its:
            ids = torch.tensor([m["input_ids"]], device=dev)
            with cap, torch.no_grad():
                model.get_decoder()(input_ids=ids, use_cache=False)
            doc = (m["doc_start_tok"], m["doc_end_tok"])
            n = doc[1] - doc[0]
            k = int(round(args.budget * n))
            w = torch.as_tensor(m["word_of_token"])
            valid = w >= 0
            ntok = torch.bincount(w[valid])
            for layer, sc in cap.layers.items():
                pols = select_all(sc, doc, ids.shape[1], k, cfg, m["word_of_token"], [0],
                                  doc_seed=zlib.crc32(f"{lang}|{m['doc_idx']}|{layer}".encode()) % 1_000_003)
                for pol in POLICIES:
                    keep = pols[pol][0][:, valid].long()               # [Hkv, n_valid]
                    kept = torch.zeros(keep.shape[0], len(ntok), dtype=torch.long).index_add_(1, w[valid], keep)
                    frag = (kept > 0) & (kept < ntok)
                    for lo, hi in BUCKETS:
                        sel = (ntok >= lo) & (ntok <= hi)
                        key = (lang, pol, f"{lo}-{hi}" if hi < 999 else f"{lo}+")
                        a = acc.setdefault(key, [0, 0])
                        a[0] += int(frag[:, sel].sum())
                        a[1] += int(sel.sum()) * keep.shape[0]
            print(lang, m["doc_idx"], flush=True)
    rows = [{"model": cfg["model"]["name"], "budget": args.budget, "lang": l, "policy": p.replace("_s0", ""),
             "tokens_per_word": b, "n_word_instances": d, "frag_rate": f / d if d else float("nan")}
            for (l, p, b), (f, d) in acc.items()]
    df = pd.DataFrame(rows)
    out = f"results/stratified_{model_slug(cfg['model']['name'])}.csv"
    df.to_csv(out, index=False)
    print(df.pivot_table(index=["policy", "tokens_per_word"], columns="lang", values="frag_rate").round(3).to_string())


if __name__ == "__main__":
    main()
