"""Phase 2 analysis: drops vs full cache with paired bootstrap CIs, plots, runtime estimate.

  python src/p2_analyze.py results/phase2/Qwen2.5-7B-Instruct [--n-boot 2000]
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
CONDS = ["snapkv_k7", "snapkv_kscaled", "chunkkv_c10", "chunkkv_cscaled", "wordchunk_w8", "random"]
METRICS = [("belebele", "correct"), ("entity", "em"), ("entity", "char_f1")]
TEXT2 = "#666666"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT2, labelsize=8)


def load(d):
    df = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "rows.jsonl"))])
    # random: average over seeds per item first
    num = [c for c in ("correct", "em", "char_f1", "frag") if c in df]
    df = df.groupby(["lang", "item", "task", "cond", "budget"], as_index=False)[num].mean()
    meta = json.load(open(os.path.join(d, "items.json")))
    return df, meta


def paired(df, task, metric, n_boot, rng):
    d = df[df.task == task]
    piv = d.pivot_table(index=["lang", "item"], columns=["cond", "budget"], values=metric)
    rows = []
    for lang in d.lang.unique():
        p = piv.loc[lang]
        full = p[("full", 1.0)].values
        n = len(full)
        idx = rng.integers(0, n, size=(n_boot, n))
        rows.append({"lang": lang, "task": task, "metric": metric, "cond": "full", "budget": 1.0, "n": n,
                     "score": full.mean(), "drop": 0.0, "lo": 0.0, "hi": 0.0})
        for (cond, b) in p.columns:
            if cond == "full":
                continue
            x = p[(cond, b)].values
            diff = x - full
            boots = diff[idx].mean(1)
            rows.append({"lang": lang, "task": task, "metric": metric, "cond": cond, "budget": b, "n": n,
                         "score": x.mean(), "drop": diff.mean(), "lo": np.percentile(boots, 2.5),
                         "hi": np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    df, meta = load(args.dir)
    fert = meta["fertility"]
    rng = np.random.default_rng(0)
    res = pd.concat([paired(df, t, m, args.n_boot, rng) for t, m in METRICS if t in set(df.task)])
    frag = df[df.cond != "full"].groupby(["lang", "cond", "budget"], as_index=False).frag.mean()
    res = res.merge(frag, on=["lang", "cond", "budget"], how="left")
    res["fertility"] = res.lang.map(fert)
    res.to_csv(os.path.join(args.dir, "quality.csv"), index=False)
    langs = sorted(res.lang.unique(), key=lambda l: fert[l])
    name = os.path.basename(args.dir.rstrip("/"))
    out = os.path.join(args.dir, "plots")
    os.makedirs(out, exist_ok=True)

    # full-cache sanity table
    full = res[res.cond == "full"].pivot_table(index="lang", columns=["task", "metric"], values="score").loc[langs]
    print("full-cache scores (n items per lang shown below)\n", full.round(3).to_string())
    print(res[res.cond == "full"].groupby("task").n.max().to_string())

    budgets = sorted(b for b in res.budget.unique() if b < 1)
    # (a) drop vs fertility
    mets = [(t, m) for t, m in METRICS if t in set(res.task)]
    fig, axes = plt.subplots(len(mets), len(budgets), figsize=(max(8.5, 4.6 * len(budgets)), 3.6 * len(mets) + 0.6), squeeze=False)
    for i, (t, m) in enumerate(mets):
        for j, b in enumerate(budgets):
            ax = axes[i, j]
            for ci, c in enumerate(CONDS):
                d = res[(res.task == t) & (res.metric == m) & (res.cond == c) & (res.budget == b)].sort_values("fertility")
                if len(d):
                    ax.errorbar(d.fertility, d["drop"], yerr=[d["drop"] - d.lo, d.hi - d["drop"]], color=SLOTS[ci],
                                marker=MARK[ci], ms=5, lw=2, capsize=2, ls="--" if c == "random" else "-", label=c)
            ax.axhline(0, color="#191919", lw=0.8)
            ax.set_title(f"{t} {m} — keep {int(b * 100)}%", fontsize=10)
            ax.set_xlabel("fertility (tokens / word)", fontsize=9, color=TEXT2)
            ax.set_ylabel("Δ vs full cache", fontsize=9, color=TEXT2)
            style(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"(a) Quality drop vs fertility — {name} (95% paired bootstrap CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(out, "a_drop_vs_fertility.png"), dpi=150)
    plt.close(fig)

    # (b) drop vs fragmentation, all languages x conditions
    fig, axes = plt.subplots(1, len(mets), figsize=(max(8.5, 4.8 * len(mets)), 4.6), squeeze=False)
    for i, (t, m) in enumerate(mets):
        ax = axes[0, i]
        for ci, c in enumerate(CONDS):
            d = res[(res.task == t) & (res.metric == m) & (res.cond == c)]
            ax.scatter(d.frag, d["drop"], color=SLOTS[ci], marker=MARK[ci], s=30, label=c, edgecolor="white", lw=0.5)
        d = res[(res.task == t) & (res.metric == m) & (res.cond != "full")].dropna(subset=["frag"])
        if len(d) > 2:
            r = np.corrcoef(d.frag, d["drop"])[0, 1]
            dn = d[d.cond != "random"]
            rn = np.corrcoef(dn.frag, dn["drop"])[0, 1] if len(dn) > 2 else float("nan")
            ax.text(0.98, 0.05, f"r = {r:.2f} (all)   r = {rn:.2f} (excl. random)", transform=ax.transAxes,
                    ha="right", fontsize=9, color=TEXT2)
        ax.axhline(0, color="#191919", lw=0.8)
        ax.set_xlabel("fragmentation rate (multi-token words partly kept)", fontsize=9, color=TEXT2)
        ax.set_ylabel(f"Δ {m} vs full cache", fontsize=9, color=TEXT2)
        ax.set_title(t, fontsize=10)
        style(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"(b) Quality drop vs fragmentation — {name} (all languages and budgets)", fontsize=11)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(out, "b_drop_vs_frag.png"), dpi=150)
    plt.close(fig)

    # (c) gap to English: standard vs fertility-scaled
    pairs = [("snapkv_k7", "snapkv_kscaled"), ("chunkkv_c10", "chunkkv_cscaled")]
    fig, axes = plt.subplots(len(mets), len(budgets), figsize=(max(9, 5.2 * len(budgets)), 3.4 * len(mets) + 0.6), squeeze=False)
    gap_rows = []
    for i, (t, m) in enumerate(mets):
        for j, b in enumerate(budgets):
            ax = axes[i, j]
            d = res[(res.task == t) & (res.metric == m) & (res.budget == b)].set_index(["lang", "cond"])["drop"]
            ind = [l for l in langs if l != "eng_Latn"]
            w = 0.2
            for pi, (std, sc) in enumerate(pairs):
                g_std = [d.get((l, std), np.nan) - d.get(("eng_Latn", std), np.nan) for l in ind]
                g_sc = [d.get((l, sc), np.nan) - d.get(("eng_Latn", sc), np.nan) for l in ind]
                x = np.arange(len(ind))
                ax.bar(x + (2 * pi - 1.5) * w, g_std, w - 0.02, color=SLOTS[2 * pi], label=f"{std} (standard)")
                ax.bar(x + (2 * pi - 0.5) * w, g_sc, w - 0.02, color=SLOTS[2 * pi + 1], label=f"{sc} (fertility-scaled)")
                for l, a, s in zip(ind, g_std, g_sc):
                    gap_rows.append({"task": t, "metric": m, "budget": b, "lang": l, "pair": std, "gap_standard": a,
                                     "gap_scaled": s})
            ax.axhline(0, color="#191919", lw=0.8)
            ax.set_xticks(range(len(ind)), [l[:3] for l in ind])
            ax.set_title(f"{t} {m} — keep {int(b * 100)}%", fontsize=10)
            ax.set_ylabel("drop(lang) − drop(eng)", fontsize=9, color=TEXT2)
            style(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f"(c) Extra loss vs English, standard vs fertility-scaled — {name}\n(negative = worse than English)", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(out, "c_gap_closed.png"), dpi=150)
    plt.close(fig)
    pd.DataFrame(gap_rows).to_csv(os.path.join(args.dir, "gap_to_english.csv"), index=False)

    for t, m in mets:
        for b in budgets:
            print(f"\n## {t} {m} — Δ vs full @ {b}")
            d = res[(res.task == t) & (res.metric == m) & (res.budget == b)]
            print(d.pivot_table(index="cond", columns="lang", values="drop")[langs].round(3).to_string())
    print(f"\nwrote {args.dir}/quality.csv, gap_to_english.csv, plots/")

    # runtime estimate from timing.jsonl
    tp = os.path.join(args.dir, "timing.jsonl")
    if os.path.exists(tp):
        tm = pd.DataFrame([json.loads(l) for l in open(tp)]).drop_duplicates(["lang", "item"], keep="last")
        per = tm.groupby("lang").total_s.mean()
        n = len(meta["items"])
        print("\nmean seconds per item:", per.round(1).to_dict())
        print(f"estimated full run ({n} items x {len(per)} langs): {per.sum() * n / 3600:.1f} h")


if __name__ == "__main__":
    main()
