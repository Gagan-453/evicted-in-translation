"""Phase 3 runner: Phase 2 pipeline (prefill once, masked re-encode of the task part, 20%-of-passage budget)
plus
  * several SnapKV observation windows from ONE capture pass over the whole task part
      w32     = last 32 tail tokens (Phase 2 baseline)
      wq      = the entire task part (question + options + chat tail)
      wscaled = 32 * fert_lang / fert_eng, capped at the task part
  * target-passage recall: fraction of the target passage's tokens kept, mean over layers x KV heads
  * length-matched items (data.items=matched): every language gets ~target tokens of context by varying the
    number of distractors (same target passages and questions as the source items)
  * base models without a chat template (model.chat=false)

Condition grid: eviction.grid = list of "method@window@budget" (decoded) and eviction.recall_only (same
format, mask statistics only, no decoding). method in {snapkv_k7, snapkv_kscaled, chunkkv_c10,
chunkkv_cscaled, random}; random ignores the window.

Rows -> <out>/<model>/rows.jsonl (resumable on (lang, item, task)); exit code 3 after --max-new-items.
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import load_config, model_slug, model_source, pick_device, set_seed  # noqa: E402
from data import map_tokens_to_words  # noqa: E402
from metrics import word_counts  # noqa: E402
from p2_data import CTX_HEAD, LANGS, answer_letter, load_belebele, passages_of, render, save_items  # noqa: E402
from p2_kv import KVController, odd, select  # noqa: E402
from p2_run import Runner, char_f1, fertility, norm, restore, snapshot  # noqa: E402


# ====================================================================== multi-window capture
class MultiWindowController(KVController):
    """Capture softmax rows of the whole task part once; keep the mean over the last W rows for each W."""
    windows = (32,)

    @torch.no_grad()
    def _capture(self, module, query, key, scaling):
        G = module.num_key_value_groups
        Lq = query.shape[2]
        k = key[0].float().repeat_interleave(G, 0)          # [Hq, Tk, d]
        Hq, Tk = k.shape[0], k.shape[1]
        ws = sorted({min(w, Lq) for w in self.windows})
        acc = {w: torch.zeros(Hq, Tk, device=k.device) for w in ws}
        scale = scaling or module.scaling
        step = 64
        for e in range(0, max(ws), step):                    # rows counted from the end: [Lq-e-step, Lq-e)
            a, b = max(0, Lq - e - step), Lq - e
            q = query[0, :, a:b].float()
            logits = torch.matmul(q, k.transpose(1, 2)) * scale
            qpos = torch.arange(Tk - Lq + a, Tk - Lq + b, device=k.device)[:, None]
            p = torch.softmax(logits.masked_fill(torch.arange(Tk, device=k.device)[None] > qpos, float("-inf")), -1)
            for w in ws:                                     # rows with (Lq - row) <= w, i.e. row >= Lq - w
                lo = max(a, Lq - w)
                if lo < b:
                    acc[w] += p[:, lo - a:].sum(1)
            del logits, p
        self.scores[module.layer_idx] = {w: (acc[w] / w).cpu() for w in ws}


# ====================================================================== items
def tok_len(tok, s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def build_matched(src_items, bb, tok, langs, target, seed):
    """Same target passage + question as the source item; per language, distractors (source distractors first,
    then random extra ones) are added until the context is closest to `target` tokens. The target sits at the
    same relative position (i % 7) / 6 of the passage list in every language."""
    rng = random.Random(seed)
    passages = passages_of(bb)
    links = sorted(passages["eng_Latn"])
    plen = {l: {x: tok_len(tok, passages[l][x]) + 1 for x in links} for l in langs}   # +1 ~ "\n\n" separator
    head = tok_len(tok, CTX_HEAD)
    out = []
    for it in src_items:
        dis = [x for x in it["order"] if x != it["link"]]
        extra = [x for x in links if x != it["link"] and x not in dis]
        rng.shuffle(extra)
        dis = dis + extra
        frac = (it["id"] % 7) / 6
        order, K = {}, {}
        for l in langs:
            tot, n = head + plen[l][it["link"]], 0
            while tot < target and n < len(dis):
                tot += plen[l][dis[n]]
                n += 1
            if n > 0 and abs(tot - plen[l][dis[n - 1]] - target) < abs(tot - target):
                n -= 1
            pos = round(frac * n)
            order[l] = dis[:pos] + [it["link"]] + dis[pos:n]
            K[l] = n
        out.append({"id": it["id"], "link": it["link"], "qnum": it["qnum"], "order": order, "K": K,
                    "target_pos": {l: order[l].index(it["link"]) for l in langs}, "entity": it["entity"]})
    return out


def item_for(it, lang):
    if isinstance(it["order"], dict):
        return {**it, "order": it["order"][lang]}
    return it


def target_span(text, c0, lang, it, passages, offsets, cand):
    """Token span of the target passage, relative to the candidate (passages) span."""
    order = it["order"]
    a = c0 + len(CTX_HEAD) + sum(len(passages[lang][x]) + 2 for x in order[:order.index(it["link"])])
    b = a + len(passages[lang][it["link"]])
    assert text[a:b] == passages[lang][it["link"]]
    idx = [i for i, (s, e) in enumerate(offsets) if e > s and a <= s < b]
    assert idx == list(range(idx[0], idx[-1] + 1))
    return idx[0] - cand[0], idx[-1] + 1 - cand[0]


# ====================================================================== conditions
def parse_grid(specs):
    out = []
    for s in specs:
        m, w, b = s.split("@")
        out.append((m, w, float(b)))
    return out


def method_cond(name, r, ev):
    if name == "snapkv_k7":
        return {"kind": "snapkv", "kernel": ev["snapkv_kernel"]}
    if name == "snapkv_kscaled":
        return {"kind": "snapkv", "kernel": odd(round(ev["snapkv_kernel"] * r))}
    if name == "chunkkv_c10":
        return {"kind": "chunkkv", "chunk": ev["chunk_size"]}
    if name == "chunkkv_cscaled":
        return {"kind": "chunkkv", "chunk": max(1, round(ev["chunk_size"] * r))}
    if name.startswith("random"):
        return {"kind": "random", "seed": int(name[6:] or 0)}
    raise ValueError(name)


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase3.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--langs", default=None)
    ap.add_argument("--n-items", type=int, default=None)
    ap.add_argument("--max-new-items", type=int, default=None)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--slow-exit", type=float, default=None,
                    help="exit with code 3 (restart) when an item other than the first takes longer than this many "
                         "seconds: on a 24 GB machine a swapped-out model recovers fastest in a fresh process")
    args = ap.parse_args()
    cfg = load_config(args.config, dict(s.split("=", 1) for s in args.set))
    set_seed(cfg["seed"])
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    ev, dcfg = cfg["eviction"], cfg["data"]
    out_dir = os.path.join(cfg["output"]["dir"], model_slug(cfg["model"]["name"]))
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_source(cfg))
    flores = json.load(open("data/flores_sentences.json"))
    langs = args.langs.split(",") if args.langs else dcfg["languages"]
    fert = fertility(tok, flores, LANGS)
    bb = load_belebele()
    passages = passages_of(bb)

    item_path = os.path.join(out_dir, "items.json")
    if os.path.exists(item_path):
        items = json.load(open(item_path))["items"]
    else:
        src = json.load(open(dcfg["source_items"]))["items"][: dcfg["n_items"]]
        if dcfg["items"] == "matched":
            items = build_matched(src, bb, tok, LANGS, dcfg["target_ctx_tokens"], cfg["seed"])
        else:
            items = src
        save_items({"fertility": fert, "source": dcfg["source_items"], "mode": dcfg["items"], "items": items},
                   item_path)
    print("fertility:", {l: round(v, 2) for l, v in fert.items()}, flush=True)
    if args.build_only:
        return

    dev = pick_device(cfg["model"]["device"])
    model = AutoModelForCausalLM.from_pretrained(model_source(cfg), dtype=getattr(torch, cfg["model"]["dtype"]),
                                                 attn_implementation="sdpa", device_map=str(dev)).eval()
    R = Runner(cfg, model, tok, dev)
    R.ctrl.close()
    R.ctrl = MultiWindowController(model)
    chat = cfg["model"].get("chat", True)
    Hkv = model.config.num_key_value_heads
    grid = parse_grid(ev["grid"])
    recall_only = parse_grid(ev.get("recall_only", []))

    rows_path = os.path.join(out_dir, "rows.jsonl")
    done = set()
    if os.path.exists(rows_path):
        for line in open(rows_path):
            r = json.loads(line)
            done.add((r["lang"], r["item"], r["task"]))
    fout = open(rows_path, "a")
    timing = open(os.path.join(out_dir, "timing.jsonl"), "a")
    n_new = 0
    tasks = dcfg.get("tasks", ["belebele"])

    for lang in langs:
        r_f = fert[lang] / fert["eng_Latn"]
        for it0 in items[: args.n_items or len(items)]:
            it = item_for(it0, lang)
            todo = [t for t in tasks if (t == "belebele" or it["entity"]) and (lang, it["id"], t) not in done]
            if not todo:
                continue
            t0 = time.time()
            texts = {}
            for task in todo:
                user, ctx = render(it, lang, bb, flores, passages, task)
                if chat:
                    text = R.tokenize(user)
                else:
                    text = (tok.bos_token or "") + user + "\n\nAnswer:"
                c0 = text.find(ctx)
                p_a = c0 + len(CTX_HEAD)
                p_b = c0 + len(ctx) - 2
                m = map_tokens_to_words(tok, text, p_a, p_b)
                ends = [o[1] for o in m["offsets"]]
                Tc = sum(e <= c0 + len(ctx) for e in ends)
                assert m["offsets"][Tc][0] >= c0 + len(ctx), "context boundary splits a token"
                cand = (m["doc_start_tok"], m["doc_end_tok"])
                tgt = target_span(text, c0, lang, it, passages, m["offsets"], cand)
                texts[task] = (m, Tc, cand, tgt)
            m0, Tc, cand, tgt = texts[todo[0]]
            for task in todo[1:]:
                assert texts[task][0]["input_ids"][:Tc] == m0["input_ids"][:Tc]

            cache = DynamicCache(config=model.config)
            R.ctrl.mode = "plain"
            step = cfg["model"]["prefill_chunk"]
            ctx_ids = m0["input_ids"][:Tc]
            for a in range(0, Tc, step):
                R.forward(ctx_ids[a:a + step], cache, logits=False)
            snap = snapshot(cache)
            t_prefill = time.time() - t0
            if dev.type == "mps":
                torch.mps.empty_cache()

            for task in todo:
                m, _, cand, tgt = texts[task]
                ids = m["input_ids"]
                q_ids = ids[Tc:]
                Lq = len(q_ids)
                wsize = {"w32": min(32, Lq), "wq": Lq, "wscaled": min(Lq, round(32 * r_f))}
                R.ctrl.windows = tuple(sorted(set(wsize.values())))
                gold = answer_letter(it, lang, bb) if task == "belebele" else it["entity"]["gold"][lang]
                max_new = min(cfg["decode"]["entity_max_new_tokens"],
                              2 * len(tok(gold, add_special_tokens=False)["input_ids"]) + 8)

                def answer(logits):
                    return R.letter(logits) if task == "belebele" else R.greedy(logits, cache, max_new)

                def score(pred):
                    if task == "belebele":
                        return {"correct": float(pred == gold), "letter_logprobs": R.last_lp}
                    return {"em": float(norm(pred) == norm(gold)), "char_f1": char_f1(pred, gold)}

                restore(cache, snap)
                R.ctrl.mode, R.ctrl.scores = "capture", {}
                R.forward(q_ids, cache)
                R.ctrl.mode = "plain"
                restore(cache, snap)
                R.ctrl.keep = {L: torch.ones(Hkv, Tc, dtype=torch.bool, device=dev) for L in R.ctrl.evictable}
                R.ctrl.mode = "masked"
                pred = answer(R.forward(q_ids, cache))
                R.ctrl.mode = "plain"
                n_cand = cand[1] - cand[0]
                base = {"lang": lang, "item": it["id"], "task": task, "T": len(ids), "Tc": Tc, "n_cand": n_cand,
                        "n_tgt": tgt[1] - tgt[0], "Lq": Lq, "K": len(it["order"]) - 1,
                        "target_pos": it["order"].index(it["link"]), "gold": gold}
                fout.write(json.dumps({**base, "cond": "full", "method": "full", "window": None, "budget": 1.0,
                                       "pred": pred, "tgt_recall": 1.0, "frag": None, **score(pred)},
                                      ensure_ascii=False) + "\n")
                scores = {L: {w: s[:, :Tc] for w, s in d.items()} for L, d in R.ctrl.scores.items()}

                for (meth, wname, budget), decode in [(g, True) for g in grid] + [(g, False) for g in recall_only]:
                    if meth.startswith("random") and wname != "w32":
                        continue
                    cond = method_cond(meth, r_f, ev)
                    k = round(budget * n_cand)
                    keep, nf, nm, rec = {}, 0, 0, []
                    for L, d in scores.items():
                        w = d[wsize[wname]]
                        kc = select(cond, w, Hkv, Tc, cand, k, m["word_of_token"], seed_base=it["id"] * 1000 + L)
                        rec.append(kc[:, tgt[0]:tgt[1]].float().mean(1))
                        c = word_counts(kc, m["word_of_token"])
                        nf += c["n_frag"].sum().item()
                        nm += c["n_multi"].sum().item()
                        if decode:
                            full = torch.ones(Hkv, Tc, dtype=torch.bool)
                            full[:, cand[0]:cand[1]] = kc
                            keep[L] = full.to(dev)
                    rec = torch.stack(rec)                    # [layers, Hkv]
                    row = {**base, "cond": meth if meth.startswith("random") else f"{meth}@{wname}",
                           "method": meth, "window": wname, "W": wsize[wname], "budget": budget, "k_cand": k,
                           "param": cond.get("kernel") or cond.get("chunk"),
                           "tgt_recall": round(float(rec.mean()), 5), "tgt_recall_min_layer": round(float(rec.mean(1).min()), 5),
                           "frag": nf / max(1, nm), "decoded": decode}
                    if decode:
                        restore(cache, snap)
                        R.ctrl.keep, R.ctrl.mode = keep, "masked"
                        pred = answer(R.forward(q_ids, cache))
                        R.ctrl.mode = "plain"
                        if dev.type == "mps":
                            torch.mps.empty_cache()
                        row.update({"pred": pred, **score(pred)})
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                R.ctrl.keep = {}
            fout.flush()
            dt = time.time() - t0
            timing.write(json.dumps({"lang": lang, "item": it["id"], "Tc": Tc, "prefill_s": round(t_prefill, 2),
                                     "total_s": round(dt, 2)}) + "\n")
            timing.flush()
            print(f"{lang} item {it['id']:3d} Tc={Tc:5d} Lq={Lq} prefill {t_prefill:.1f}s total {dt:.1f}s", flush=True)
            del cache, snap
            if dev.type == "mps":
                torch.mps.empty_cache()
            n_new += 1
            slow = args.slow_exit and n_new > 1 and dt > args.slow_exit
            if slow:
                print(f"item took {dt:.0f}s > {args.slow_exit}s: restarting the process", flush=True)
            if slow or (args.max_new_items and n_new >= args.max_new_items):
                R.ctrl.close()
                fout.close()
                sys.exit(3)
    R.ctrl.close()


if __name__ == "__main__":
    main()
