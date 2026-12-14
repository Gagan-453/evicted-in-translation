"""Aggregate per-doc counts -> results/fragmentation.csv, aggregate tables and plots.

  python src/analyze.py
"""
import glob
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import sys
RES = sys.argv[1] if len(sys.argv) > 1 else "results"
KEY = ["model", "lang", "policy", "budget", "layer", "kv_head"]
# fixed categorical order (reference palette, light mode) + markers as secondary encoding
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CORE = ["snapkv_pool", "snapkv_nopool", "h2o", "knorm", "streamingllm", "chunkkv_c10", "wordchunk_w1", "random"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT2 = "#666666"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT2, labelsize=8)


def load():
    frames = [pd.read_csv(p) for p in sorted(glob.glob(f"{RES}/raw/*/per_doc.csv.gz"))]
    fert = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{RES}/raw/*/fertility.csv"))])
    return pd.concat(frames), fert


def build(df):
    # pool counts over documents for each (model, lang, policy, seed, budget, layer, head)
    g = df.groupby(KEY + ["seed"], as_index=False)[["n_multi", "n_frag", "n_words", "n_whole", "n_kept", "k",
                                                    "n_doc_tokens"]].sum()
    g["frag_rate"] = g.n_frag / g.n_multi
    g["whole_survival"] = g.n_whole / g.n_words
    g["kept_frac"] = g.n_kept / g.n_doc_tokens
    rnd = g[g.policy == "random"].groupby(KEY[:2] + ["budget", "layer", "kv_head"]).frag_rate.mean()
    g = g.join(rnd.rename("random_frag_rate"), on=KEY[:2] + ["budget", "layer", "kv_head"])
    g["norm_frag"] = g.frag_rate / g.random_frag_rate
    return g


def aggregate(g, fert):
    # random: average over seeds first, so every policy has one value per (layer, head)
    per_head = g.groupby(KEY, as_index=False)[["frag_rate", "whole_survival", "random_frag_rate",
                                                "kept_frac"]].mean()
    agg = per_head.groupby(["model", "lang", "policy", "budget"], as_index=False).agg(
        frag_rate=("frag_rate", "mean"), frag_sd_heads=("frag_rate", "std"),
        whole_survival=("whole_survival", "mean"), random_frag_rate=("random_frag_rate", "mean"),
        kept_frac=("kept_frac", "mean"))
    agg["norm_frag"] = agg.frag_rate / agg.random_frag_rate
    agg = agg.merge(fert[["model", "lang", "fertility"]], on=["model", "lang"])
    layer = per_head.groupby(["model", "lang", "policy", "budget", "layer"], as_index=False)[
        ["frag_rate", "random_frag_rate"]].mean()
    return agg, layer


def plots(agg, layer, model, out):
    a = agg[agg.model == model]
    name = model.rstrip("/").split("/")[-1]
    langs = a.drop_duplicates("lang").sort_values("fertility").lang.tolist()
    budgets = sorted(a.budget.unique())

    # (a) fragmentation vs fertility
    fig, axes = plt.subplots(1, len(budgets), figsize=(4.2 * len(budgets), 3.8), sharey=True)
    for ax, b in zip(axes, budgets):
        for i, pol in enumerate(CORE):
            d = a[(a.budget == b) & (a.policy == pol)].sort_values("fertility")
            if len(d):
                ax.plot(d.fertility, d.frag_rate, color=SLOTS[i], marker=MARK[i], ms=6, lw=2,
                        ls="--" if pol == "random" else "-", label=pol)
        ax.set_title(f"keep {int(b * 100)}% of doc tokens", fontsize=10)
        ax.set_xlabel("fertility (tokens / word)", fontsize=9, color=TEXT2)
        style(ax)
    axes[0].set_ylabel("fragmentation rate\n(multi-token words partly kept)", fontsize=9, color=TEXT2)
    axes[0].set_ylim(0, 1.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=8, fontsize=8, frameon=False)
    fig.suptitle(f"(a) Fragmentation vs fertility — {name} (mean over layers × KV heads)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{out}/a_frag_vs_fertility.png", dpi=150)
    plt.close(fig)

    # (b) per-layer SnapKV @ 50%
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, pol in zip(axes, ["snapkv_pool", "snapkv_nopool"]):
        for i, lang in enumerate(langs):
            d = layer[(layer.model == model) & (layer.lang == lang) & (layer.policy == pol) & (layer.budget == 0.5)]
            ax.plot(d.layer, d.frag_rate, color=SLOTS[i], marker=MARK[i], ms=4, lw=2, label=lang)
            ax.plot(d.layer, d.random_frag_rate, color=SLOTS[i], lw=1, ls=":", alpha=0.8)
        ax.set_title(f"{pol} @ 50% (dotted = random, same language)", fontsize=10)
        ax.set_xlabel("layer", fontsize=9, color=TEXT2)
        style(ax)
    axes[0].set_ylabel("fragmentation rate", fontsize=9, color=TEXT2)
    axes[0].set_ylim(0, 1.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(langs), fontsize=8, frameon=False)
    fig.suptitle(f"(b) Per-layer SnapKV fragmentation — {name}", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{out}/b_snapkv_per_layer.png", dpi=150)
    plt.close(fig)

    # (c) normalized fragmentation @ 50%
    pols = [p for p in a.policy.unique() if p != "random"]
    order = ["snapkv_pool", "snapkv_nopool", "h2o", "knorm", "streamingllm"] + \
        sorted([p for p in pols if p.startswith("chunkkv")], key=lambda s: int(s[9:])) + \
        sorted([p for p in pols if p.startswith("wordchunk")], key=lambda s: int(s[11:]))
    order = [p for p in order if p in pols]
    fig, ax = plt.subplots(figsize=(12, 4))
    wbar = 0.8 / len(langs)
    for i, lang in enumerate(langs):
        d = a[(a.lang == lang) & (a.budget == 0.5)].set_index("policy").reindex(order)
        ax.bar([j + (i - (len(langs) - 1) / 2) * wbar for j in range(len(order))], d.norm_frag,
               width=wbar - 0.02, color=SLOTS[i], label=f"{lang} (fert {d.fertility.iloc[0]:.1f})")
    ax.axhline(1, color="#191919", lw=1, ls="--")
    ax.set_ylim(0, max(1.2, float(a.norm_frag.max()) * 1.1))
    ax.text(len(order) - 0.5, 1.02, "random = 1", fontsize=8, color=TEXT2, ha="right", va="bottom")
    ax.set_xticks(range(len(order)), order, rotation=25, ha="right")
    ax.set_ylabel("policy frag ÷ random frag", fontsize=9, color=TEXT2)
    style(ax)
    ax.legend(fontsize=8, frameon=False, ncol=len(langs), loc="upper left")
    ax.set_title(f"(c) Normalized fragmentation at 50% budget — {name}", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{out}/c_normalized_frag.png", dpi=150)
    plt.close(fig)

    # (d) ChunkKV: fragmentation vs chunk size, token chunks vs word chunks @ 50%
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for i, lang in enumerate(langs):
        d = a[(a.lang == lang) & (a.budget == 0.5)]
        c = d[d.policy.str.startswith("chunkkv")].assign(C=lambda x: x.policy.str[9:].astype(int)).sort_values("C")
        w = d[d.policy.str.startswith("wordchunk")].assign(W=lambda x: x.policy.str[11:].astype(int)).sort_values("W")
        axes[0].plot(c.C, c.frag_rate, color=SLOTS[i], marker=MARK[i], lw=2, label=lang)
        axes[1].plot(w.W, w.frag_rate, color=SLOTS[i], marker=MARK[i], lw=2, label=lang)
    axes[0].set_xlabel("ChunkKV chunk size C (tokens)", fontsize=9, color=TEXT2)
    axes[1].set_xlabel("word-chunk size W (whole words)", fontsize=9, color=TEXT2)
    axes[0].set_ylabel("fragmentation rate @ 50%", fontsize=9, color=TEXT2)
    for ax in axes:
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(langs), fontsize=8, frameon=False)
    fig.suptitle(f"(d) Chunk-based eviction — {name}", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{out}/d_chunkkv.png", dpi=150)
    plt.close(fig)


def main():
    df, fert = load()
    g = build(df)
    g.to_csv(f"{RES}/fragmentation.csv", index=False)
    agg, layer = aggregate(g, fert)
    agg.to_csv(f"{RES}/aggregate.csv", index=False)
    layer.to_csv(f"{RES}/per_layer.csv", index=False)
    fert.to_csv(f"{RES}/fertility.csv", index=False)
    for model in agg.model.unique():
        out = f"{RES}/plots/{model.split('/')[-1]}"
        os.makedirs(out, exist_ok=True)
        plots(agg, layer, model, out)
        a = agg[(agg.model == model) & (agg.budget == 0.5)]
        tab = a.pivot(index="policy", columns="lang", values="frag_rate")
        tab = tab[a.drop_duplicates("lang").sort_values("fertility").lang]
        print(f"\n## {model}: fragmentation rate @ 50% (mean over layers × KV heads)")
        print(tab.round(3).to_markdown() if hasattr(tab, "to_markdown") else tab.round(3).to_string())
        ntab = a.pivot(index="policy", columns="lang", values="norm_frag")[tab.columns]
        print(f"\n## {model}: normalized (÷ random) @ 50%")
        print(ntab.round(3).to_string())
    print(f"\nwrote {RES}/fragmentation.csv ({len(g)} rows), aggregate.csv, per_layer.csv, plots/")


if __name__ == "__main__":
    main()
