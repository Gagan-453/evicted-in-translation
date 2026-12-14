"""Paired gap analysis for Belebele runs (items are the same IDs in every language, so resample items jointly).

  python src/p2_gaps.py results/fasttrack_confirm/Qwen2.5-7B-Instruct [--eng-from other_run_dir]
Prints / writes gaps.csv: per-language drop vs full cache, gap to English, pooled Indic gap, scaled - standard.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

CONDS = ["snapkv_k7", "snapkv_kscaled", "chunkkv_c10", "chunkkv_cscaled", "random"]
PAIRS = [("snapkv_kscaled", "snapkv_k7"), ("chunkkv_cscaled", "chunkkv_c10")]


def load(d):
    df = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "rows.jsonl"))])
    df = df[df.task == "belebele"].groupby(["lang", "item", "cond"], as_index=False).correct.mean()
    return df.pivot_table(index="item", columns=["lang", "cond"], values="correct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--eng-from", default=None, help="take English from another run (e.g. passage-matched budget)")
    ap.add_argument("--n-boot", type=int, default=4000)
    args = ap.parse_args()
    p = load(args.dir)
    if args.eng_from:
        e = load(args.eng_from)
        p = p.drop(columns="eng_Latn", level=0).join(e[["eng_Latn"]], how="inner")
    p = p.dropna()
    n = len(p)
    langs = list(dict.fromkeys(p.columns.get_level_values(0)))
    indic = [l for l in langs if l != "eng_Latn"]
    idx = np.random.default_rng(0).integers(0, n, (args.n_boot, n))
    rows = []

    def add(kind, lang, cond, x):
        b = x[idx].mean(1)
        rows.append({"kind": kind, "lang": lang, "cond": cond, "n": n, "est": x.mean(),
                     "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})

    drop = {(l, c): (p[(l, c)] - p[(l, "full")]).values for l in langs for c in CONDS if (l, c) in p}
    for l in langs:
        add("full_acc", l, "full", p[(l, "full")].values)
        for c in CONDS:
            if (l, c) in drop:
                add("drop", l, c, drop[(l, c)])
    for c in CONDS:
        for l in indic:
            add("gap_vs_eng", l, c, drop[(l, c)] - drop[("eng_Latn", c)])
        add("gap_vs_eng", "indic_pooled", c, np.mean([drop[(l, c)] for l in indic], 0) - drop[("eng_Latn", c)])
    for a, b in PAIRS:
        for l in langs:
            add("scaled_minus_standard", l, a, drop[(l, a)] - drop[(l, b)])
        add("scaled_minus_standard", "indic_pooled", a, np.mean([drop[(l, a)] - drop[(l, b)] for l in indic], 0))
        # gap closed: (gap_standard - gap_scaled) pooled over Indic
        gs = np.mean([drop[(l, b)] for l in indic], 0) - drop[("eng_Latn", b)]
        gc = np.mean([drop[(l, a)] for l in indic], 0) - drop[("eng_Latn", a)]
        add("gap_closed_by_scaling", "indic_pooled", a, gc - gs)
    out = pd.DataFrame(rows)
    out["fmt"] = out.apply(lambda r: f"{r.est * 100:+.1f} [{r.lo * 100:+.1f}, {r.hi * 100:+.1f}]", axis=1)
    out.to_csv(os.path.join(args.dir, "gaps.csv"), index=False)
    for k in out.kind.unique():
        d = out[out.kind == k]
        print(f"\n## {k} (percentage points, 95% paired bootstrap CI, n={n})")
        print(d.pivot(index="cond", columns="lang", values="fmt").to_string())


if __name__ == "__main__":
    main()
