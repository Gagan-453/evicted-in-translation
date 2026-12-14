"""Phase 3 analysis (paired bootstrap over items; items are shared across languages and conditions).

  python src/p3_analyze.py <run_dir> [--metric correct|em|char_f1] [--ref-lang eng_Latn]

Writes into <run_dir>:
  drops.csv        accuracy, drop vs full (pp) with 95% CI, per lang x cond x budget, + target recall / frag
  gaps.csv         extra loss vs English (drop_lang - drop_eng) per lang and pooled Indic, with CI
  closure.csv      gap(variant) - gap(baseline) for every cond pair sharing method & budget, + share closed
  recall_fit.txt   binned accuracy vs target recall; logistic models for "lost" (full-correct items)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

B = 10000
RNG = np.random.default_rng(0)


def complete_items(df):
    """Items with every (lang, cond, budget) present, so all comparisons are paired on the same items."""
    cells = df.groupby(["lang", "cond", "budget"]).size().shape[0]
    cnt = df.groupby("item").apply(lambda g: g.groupby(["lang", "cond", "budget"]).ngroups, include_groups=False)
    return sorted(cnt[cnt == cells].index)


def matrix(df, items):
    """{(lang, cond, budget): y-vector aligned to items}"""
    out = {}
    for key, g in df.groupby(["lang", "cond", "budget"]):
        s = g.groupby("item")["y"].mean()      # random seeds averaged
        out[key] = s.reindex(items).to_numpy()
    return out


def boot(fn, n):
    idx = RNG.integers(0, n, size=(B, n))
    vals = np.array([fn(i) for i in idx])
    return np.percentile(vals, [2.5, 97.5])


def ci_mean(v):
    n = len(v)
    idx = RNG.integers(0, n, size=(B, n))
    m = v[idx].mean(1)
    return float(v.mean()), *np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--metric", default="correct")
    ap.add_argument("--ref-lang", default="eng_Latn")
    args = ap.parse_args()
    rd = args.run_dir
    raw = pd.DataFrame([json.loads(l) for l in open(os.path.join(rd, "rows.jsonl"))])
    df = raw[raw["cond"] == "full"]
    if "decoded" in raw:
        df = pd.concat([df, raw[(raw["cond"] != "full") & (raw["decoded"] == True)]])  # noqa: E712
    df = df.copy()
    df["y"] = df[args.metric].astype(float)
    items = complete_items(df)
    n = len(items)
    M = matrix(df, items)
    langs = [l for l in ["eng_Latn", "hin_Deva", "ben_Beng", "tam_Taml", "tel_Telu", "mal_Mlym"] if (l, "full", 1.0) in M]
    indic = [l for l in langs if l != args.ref_lang]
    conds = sorted({(c, b) for (_, c, b) in M if c != "full"})
    rec = raw[raw["item"].isin(items)].groupby(["lang", "cond", "budget"])[["tgt_recall", "frag"]].mean()
    print(f"{rd}: {n} complete items; langs {langs}")

    # ---------------------------------------------------------------- drops
    out = []
    for l in langs:
        f = M[(l, "full", 1.0)]
        a, lo, hi = ci_mean(f)
        out.append({"lang": l, "cond": "full", "budget": 1.0, "n": n, "acc": a, "acc_lo": lo, "acc_hi": hi})
        for c, b in conds:
            if (l, c, b) not in M:
                continue
            d = M[(l, c, b)] - f
            m, lo, hi = ci_mean(d)
            r = rec.loc[(l, c, b)] if (l, c, b) in rec.index else {"tgt_recall": np.nan, "frag": np.nan}
            out.append({"lang": l, "cond": c, "budget": b, "n": n, "acc": M[(l, c, b)].mean(),
                        "drop": 100 * m, "lo": 100 * lo, "hi": 100 * hi,
                        "tgt_recall": r["tgt_recall"], "frag": r["frag"]})
    drops = pd.DataFrame(out)
    drops.to_csv(os.path.join(rd, "drops.csv"), index=False)

    # ---------------------------------------------------------------- gaps vs reference language
    def drop(l, c, b, i=slice(None)):
        return (M[(l, c, b)][i] - M[(l, "full", 1.0)][i]).mean()

    gaps = []
    for c, b in conds:
        for l in indic + ["indic_pooled"]:
            ls = indic if l == "indic_pooled" else [l]
            if any((x, c, b) not in M for x in ls + [args.ref_lang]):
                continue
            fn = lambda i: np.mean([drop(x, c, b, i) for x in ls]) - drop(args.ref_lang, c, b, i)  # noqa: E731
            g = fn(slice(None))
            lo, hi = boot(fn, n)
            gaps.append({"cond": c, "budget": b, "lang": l, "gap": 100 * g, "lo": 100 * lo, "hi": 100 * hi})
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(os.path.join(rd, "gaps.csv"), index=False)

    # ---------------------------------------------------------------- closure: variant vs baseline window
    clos = []
    for c, b in conds:
        if "@" not in c or c.endswith("@w32"):
            continue
        base = c.split("@")[0] + "@w32"
        if (args.ref_lang, base, b) not in M:
            continue
        for l in indic + ["indic_pooled"]:
            ls = indic if l == "indic_pooled" else [l]

            def g(cc, i, ls=ls):
                return np.mean([drop(x, cc, b, i) for x in ls]) - drop(args.ref_lang, cc, b, i)
            fn = lambda i: g(c, i) - g(base, i)  # noqa: E731
            d = fn(slice(None))
            lo, hi = boot(fn, n)
            g0 = g(base, slice(None))
            clos.append({"variant": c, "baseline": base, "budget": b, "lang": l, "gap_base": 100 * g0,
                         "gap_variant": 100 * g(c, slice(None)), "closed_pp": 100 * d, "lo": 100 * lo,
                         "hi": 100 * hi, "share_closed": d / -g0 if g0 < 0 else np.nan})
    clos = pd.DataFrame(clos)
    clos.to_csv(os.path.join(rd, "closure.csv"), index=False)

    # ---------------------------------------------------------------- recall vs correctness
    lines = []
    rr = raw[raw["item"].isin(items)]
    tab = rr[rr["cond"] != "full"].pivot_table(index=["cond", "budget"], columns="lang", values="tgt_recall")
    lines.append("Mean target-passage recall (fraction of target tokens kept, mean over layers x KV heads)\n")
    lines.append(tab[[l for l in langs if l in tab.columns]].round(3).to_string())
    fullc = df[df["cond"] == "full"].set_index(["lang", "item"])["y"]
    ev = df[(df["cond"] != "full")].merge(raw[["lang", "item", "cond", "budget", "tgt_recall"]],
                                          on=["lang", "item", "cond", "budget"], suffixes=("", "_r"))
    ev = ev[ev["item"].isin(items)].copy()
    ev["full_y"] = [fullc[(l, i)] for l, i in zip(ev["lang"], ev["item"])]
    ev = ev[(ev["full_y"] == 1) & (~ev["cond"].str.startswith("random"))]
    ev["lost"] = 1 - ev["y"]
    ev["rbin"] = pd.qcut(ev["tgt_recall"], 5, duplicates="drop")
    lines.append("\n\nAmong items correct with the full cache (non-random conditions pooled): share LOST by target-recall"
                 " quintile\n")
    lines.append(ev.pivot_table(index="rbin", columns="lang", values="lost", aggfunc="mean", observed=True)
                 .round(3).to_string())
    lines.append("\n\nLogistic regression, lost ~ lang dummies (+ target recall, per 0.1), items correct at full cache;\n"
                 "if the Telugu coefficient shrinks when recall is added, recall mediates the Telugu penalty.\n")
    for cond in sorted(ev["cond"].unique()):
        e = ev[ev["cond"] == cond]
        for b in sorted(e["budget"].unique()):
            eb = e[e["budget"] == b]
            X0 = np.column_stack([np.ones(len(eb))] + [(eb["lang"] == l).to_numpy(float) for l in indic])
            X1 = np.column_stack([X0, eb["tgt_recall"].to_numpy() * 10])
            names = ["const"] + indic + ["recall_x10"]
            for X, tag in ((X0, "lang only"), (X1, "lang + recall")):
                beta, se = logit(X, eb["lost"].to_numpy(float))
                lines.append(f"{cond} @{b} [{tag}] " + "  ".join(f"{nm}={bt:+.2f}±{1.96 * s:.2f}"
                                                                for nm, bt, s in zip(names, beta, se)))
    open(os.path.join(rd, "recall_fit.txt"), "w").write("\n".join(lines) + "\n")

    pd.set_option("display.width", 250)
    print("\nFULL-CACHE ACCURACY")
    print(drops[drops.cond == "full"][["lang", "acc", "acc_lo", "acc_hi"]].round(3).to_string(index=False))
    print("\nDROPS (pp)")
    piv = drops[drops.cond != "full"].assign(s=lambda d: d.apply(
        lambda r: f"{r['drop']:+.1f} [{r.lo:+.1f},{r.hi:+.1f}]", axis=1)).pivot_table(
        index=["cond", "budget"], columns="lang", values="s", aggfunc="first")
    print(piv[[l for l in langs if l in piv.columns]].to_string())
    print("\nGAP vs", args.ref_lang, "(pp)")
    print(gaps.assign(s=lambda d: d.apply(lambda r: f"{r.gap:+.1f} [{r.lo:+.1f},{r.hi:+.1f}]", axis=1))
          .pivot_table(index=["cond", "budget"], columns="lang", values="s", aggfunc="first").to_string())
    if len(clos):
        print("\nCLOSURE (gap variant - gap baseline, pp; share = fraction of baseline gap closed)")
        print(clos.round(2).to_string(index=False))
    print("\n" + "\n".join(lines))


def logit(X, y, iters=50):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
    return beta, np.sqrt(np.diag(np.linalg.inv(H)))


if __name__ == "__main__":
    main()
