"""Phase 2 runner.

  python src/p2_run.py --set model.name=Qwen/Qwen2.5-7B-Instruct --set model.path=~/fieldmind-build/hf/Qwen2.5-7B-Instruct \
      --n-items 10 --sanity
Results stream to results/phase2/<model>/rows.jsonl (resumable: finished (lang, item) pairs are skipped).
"""
import argparse
import collections
import copy
import json
import os
import sys
import time
import unicodedata

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import load_config, model_slug, model_source, pick_device, set_seed  # noqa: E402
from data import map_tokens_to_words  # noqa: E402
from metrics import word_counts  # noqa: E402
from p2_data import (LANGS, answer_letter, build_items, load_belebele, passage_token_stats, passages_of,  # noqa: E402
                     render, save_items)
from p2_kv import KVController, odd, select  # noqa: E402

ZW = "​‌‍﻿"
PUNCT = "\"'“”‘’.,;:!?()[]{}«»—–-।॥*`_ "


def norm(s):
    s = unicodedata.normalize("NFC", s)
    s = "".join(c for c in s if c not in ZW)
    return s.strip(PUNCT + "\n\t").casefold()


def char_f1(pred, gold):
    p, g = collections.Counter(norm(pred)), collections.Counter(norm(gold))
    tp = sum((p & g).values())
    if tp == 0:
        return 0.0
    pr, rc = tp / sum(p.values()), tp / sum(g.values())
    return 2 * pr * rc / (pr + rc)


def fertility(tok, flores, langs):
    out = {}
    for l in langs:
        sents = flores[l][:1012]   # devtest part of the cached FLORES sentences (devtest first, then dev)
        n_tok = sum(len(tok(" " + s, add_special_tokens=False)["input_ids"]) for s in sents)
        out[l] = n_tok / sum(len(s.split()) for s in sents)
    return out


def conditions(cfg, fert, lang):
    ev = cfg["eviction"]
    r = fert[lang] / fert["eng_Latn"]
    conds = [
        {"name": "snapkv_k7", "kind": "snapkv", "kernel": ev["snapkv_kernel"]},
        {"name": "snapkv_kscaled", "kind": "snapkv", "kernel": odd(round(ev["snapkv_kernel"] * r))},
        {"name": "chunkkv_c10", "kind": "chunkkv", "chunk": ev["chunk_size"]},
        {"name": "chunkkv_cscaled", "kind": "chunkkv", "chunk": max(1, round(ev["chunk_size"] * r))},
        {"name": f"wordchunk_w{ev['word_chunk_words']}", "kind": "wordchunk", "words": ev["word_chunk_words"]},
    ] + [{"name": "random", "kind": "random", "seed": s} for s in ev["random_seeds"]]
    keep = ev.get("conditions")
    return [c for c in conds if not keep or c["name"] in keep]


def crop_to(cache, n):
    """Truncate the cache to its first n positions (transformers 5: crop() takes -tokens_to_remove)."""
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)
    assert cache.get_seq_length() == n


def snapshot(cache):
    """Shallow copies of every cache layer. Cache updates build new tensors (torch.cat), so the snapshot is
    never mutated; restoring it is exact for full AND sliding-window layers (which crop() cannot rebuild)."""
    return [copy.copy(l) for l in cache.layers]


def restore(cache, snap):
    for i, l in enumerate(snap):
        cache.layers[i] = copy.copy(l)


class Runner:
    def __init__(self, cfg, model, tok, dev):
        self.cfg, self.model, self.tok, self.dev = cfg, model, tok, dev
        self.ctrl = KVController(model, window=cfg["eviction"]["window"])
        self.backbone = model.get_decoder()
        self.letter_ids = []
        for c in "ABCD":
            ids = {tok(c, add_special_tokens=False)["input_ids"][0], tok(" " + c, add_special_tokens=False)["input_ids"][0]}
            self.letter_ids.append(sorted(ids))
        eos = model.generation_config.eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}

    def tokenize(self, user):
        text = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return text

    @torch.no_grad()
    def forward(self, ids, cache, logits=True):
        x = torch.tensor([ids], device=self.dev)
        if logits:
            return self.model(input_ids=x, cache=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
        self.backbone(input_ids=x, cache=cache, use_cache=True)

    def letter(self, logits):
        """Option scored by log-probability of its letter after the prompt (max over 'A' / ' A' variants)."""
        lp = torch.log_softmax(logits, -1)
        sc = [max(float(lp[i]) for i in ids) for ids in self.letter_ids]
        self.last_lp = [round(x, 4) for x in sc]
        return "ABCD"[max(range(4), key=lambda i: sc[i])]

    def greedy(self, logits, cache, max_new):
        out = []
        for _ in range(max_new):
            t = int(logits.argmax())
            if t in self.stop:
                break
            out.append(t)
            if "\n" in self.tok.decode(out):
                break
            logits = self.forward([t], cache)
        return self.tok.decode(out).split("\n")[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase2.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--n-items", type=int, default=None, help="run only the first n items per language")
    ap.add_argument("--langs", default=None)
    ap.add_argument("--sanity", action="store_true", help="write decoded evicted-context examples")
    ap.add_argument("--max-new-items", type=int, default=None,
                    help="exit after this many newly processed items (a wrapper loop restarts the process; this "
                         "returns fragmented MPS memory to the OS on a 24 GB machine)")
    args = ap.parse_args()
    cfg = load_config(args.config, dict(s.split("=", 1) for s in args.set))
    set_seed(cfg["seed"])
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    slug = model_slug(cfg["model"]["name"])
    out_dir = os.path.join(cfg["output"]["dir"], slug)
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_source(cfg))
    flores = json.load(open("data/flores_sentences.json"))
    langs = args.langs.split(",") if args.langs else cfg["data"]["languages"]

    # ---------------------------------------------------------------- items (cached per model)
    fert = fertility(tok, flores, LANGS)
    bb = load_belebele()
    item_path = os.path.join(out_dir, "items.json")
    if os.path.exists(item_path):
        meta = json.load(open(item_path))
        items, K = meta["items"], meta["K"]
        passages = passages_of(bb)
    else:
        med = passage_token_stats(tok, passages_of(bb))
        K = max(1, round(cfg["data"]["target_ctx_tokens"] / med[cfg["data"]["k_ref_lang"]]) - 1)
        items, passages = build_items(bb, flores, cfg["data"]["n_items"], K, cfg["seed"])
        meta = {"K": K, "median_passage_tokens": med, "fertility": fert, "items": items}
        save_items(meta, item_path)
    print(f"K={K} distractors; fertility:", {l: round(v, 2) for l, v in fert.items()}, flush=True)
    print(f"{len(items)} items, {sum(1 for it in items if it['entity'])} with an aligned entity", flush=True)

    dev = pick_device(cfg["model"]["device"])
    model = AutoModelForCausalLM.from_pretrained(model_source(cfg), dtype=getattr(torch, cfg["model"]["dtype"]),
                                                 attn_implementation="sdpa", device_map=str(dev)).eval()
    R = Runner(cfg, model, tok, dev)
    rows_path = os.path.join(out_dir, "rows.jsonl")
    done = set()
    if os.path.exists(rows_path):
        for line in open(rows_path):
            r = json.loads(line)
            done.add((r["lang"], r["item"]))
    fout = open(rows_path, "a")
    timing = open(os.path.join(out_dir, "timing.jsonl"), "a")
    n_items = args.n_items or len(items)
    n_new = 0
    ev = cfg["eviction"]

    for lang in langs:
        conds = conditions(cfg, fert, lang)
        for it in items[:n_items]:
            if (lang, it["id"]) in done:
                continue
            t0 = time.time()
            tasks = [t for t in cfg["data"].get("tasks", ["belebele", "entity"]) if t == "belebele" or it["entity"]]
            texts = {}
            for task in tasks:
                user, ctx = render(it, lang, bb, flores, passages, task)
                text = R.tokenize(user)
                c0 = text.find(ctx)
                p_a = c0 + text[c0:].find("\n\n") + 2            # passages start (after CTX_HEAD)
                p_b = c0 + len(ctx) - 2                            # passages end (before trailing \n\n)
                m = map_tokens_to_words(tok, text, p_a, p_b)
                ends = [o[1] for o in m["offsets"]]
                Tc = sum(e <= c0 + len(ctx) for e in ends)
                assert m["offsets"][Tc][0] >= c0 + len(ctx) - 0, "context boundary splits a token"
                texts[task] = (m, Tc)
            m0, Tc = texts["belebele"]
            for task in tasks[1:]:
                assert texts[task][0]["input_ids"][:Tc] == m0["input_ids"][:Tc], "context ids differ across tasks"
            ctx_ids = m0["input_ids"][:Tc]
            cand = (m0["doc_start_tok"], m0["doc_end_tok"])

            # ---- prefill shared context once (plain SDPA, chunked)
            cache = DynamicCache(config=model.config)
            R.ctrl.mode = "plain"
            step = cfg["model"]["prefill_chunk"]
            for a in range(0, Tc, step):
                R.forward(ctx_ids[a:a + step], cache, logits=False)
            snap = snapshot(cache)
            t_prefill = time.time() - t0
            if dev.type == "mps":
                torch.mps.empty_cache()

            for task in tasks:
                m, _ = texts[task]
                ids = m["input_ids"]
                T = len(ids)
                q_ids = ids[Tc:]
                assert len(q_ids) >= ev["window"], "task part shorter than the observation window"
                gold = answer_letter(it, lang, bb) if task == "belebele" else it["entity"]["gold"][lang]
                max_new = min(cfg["decode"]["entity_max_new_tokens"],
                              2 * len(tok(gold, add_special_tokens=False)["input_ids"]) + 8)

                def answer(logits):
                    return R.letter(logits) if task == "belebele" else R.greedy(logits, cache, max_new)

                def score(pred):
                    if task == "belebele":
                        return {"correct": float(pred == gold), "letter_logprobs": R.last_lp}
                    return {"em": float(norm(pred) == norm(gold)), "char_f1": char_f1(pred, gold)}

                # window scores (SDPA pass), then the full-cache baseline through the SAME masked code path
                # with nothing evicted, so every condition shares identical numerics
                restore(cache, snap)
                R.ctrl.mode = "capture"
                R.ctrl.scores = {}
                R.forward(q_ids, cache)
                R.ctrl.mode = "plain"
                Hkv = model.config.num_key_value_heads
                restore(cache, snap)
                R.ctrl.keep = {L: torch.ones(Hkv, Tc, dtype=torch.bool, device=dev) for L in R.ctrl.evictable}
                R.ctrl.mode = "masked"
                pred = answer(R.forward(q_ids, cache))
                R.ctrl.mode = "plain"
                base = {"lang": lang, "item": it["id"], "task": task, "T": T, "Tc": Tc, "n_cand": cand[1] - cand[0],
                        "gold": gold}
                fout.write(json.dumps({**base, "cond": "full", "budget": 1.0, "seed": -1, "pred": pred,
                                       "frag": None, **score(pred)}, ensure_ascii=False) + "\n")
                win = {L: s[:, :Tc] for L, s in R.ctrl.scores.items() if L in R.ctrl.evictable}

                for budget in ev["budgets"]:
                    if ev.get("budget_on", "prompt") == "passages":   # fraction of passage tokens kept
                        k = round(budget * (cand[1] - cand[0]))
                    else:                                              # fraction of all prompt tokens (forced count)
                        k = round(budget * T) - (T - (cand[1] - cand[0]))
                    assert k > 0, f"budget {budget} smaller than forced tokens ({lang}, item {it['id']})"
                    for cond in conds:
                        keep, frags = {}, []
                        for L, w in win.items():
                            kc = select(cond, w, Hkv, Tc, cand, k, m["word_of_token"], seed_base=it["id"] * 1000 + L)
                            full = torch.ones(Hkv, Tc, dtype=torch.bool)
                            full[:, cand[0]:cand[1]] = kc
                            keep[L] = full.to(dev)
                            c = word_counts(kc, m["word_of_token"])
                            frags.append((c["n_frag"].sum().item(), c["n_multi"].sum().item()))
                        frag = sum(f for f, _ in frags) / max(1, sum(n for _, n in frags))
                        restore(cache, snap)
                        R.ctrl.keep = keep
                        R.ctrl.mode = "masked"
                        pred = answer(R.forward(q_ids, cache))
                        R.ctrl.mode = "plain"
                        if dev.type == "mps":
                            torch.mps.empty_cache()
                        fout.write(json.dumps({**base, "cond": cond["name"], "budget": budget,
                                               "seed": cond.get("seed", -1), "param": cond.get("kernel") or cond.get("chunk") or cond.get("words"),
                                               "k_cand": k, "pred": pred, "frag": frag, **score(pred)},
                                              ensure_ascii=False) + "\n")
                        if args.sanity and it is items[0] and task == "belebele" and cond["name"] == "snapkv_k7" and budget == 0.25:
                            write_sanity(out_dir, lang, tok, m, cand, keep, Hkv)
                R.ctrl.keep = {}
            fout.flush()
            dt = time.time() - t0
            timing.write(json.dumps({"lang": lang, "item": it["id"], "Tc": Tc, "tasks": len(tasks),
                                     "prefill_s": round(t_prefill, 2), "total_s": round(dt, 2)}) + "\n")
            timing.flush()
            print(f"{lang} item {it['id']:3d} Tc={Tc:5d} tasks={len(tasks)} prefill {t_prefill:.1f}s total {dt:.1f}s", flush=True)
            del cache, snap
            if dev.type == "mps":
                torch.mps.empty_cache()
            n_new += 1
            if args.max_new_items and n_new >= args.max_new_items:
                R.ctrl.close()
                fout.close()
                print("exiting after max-new-items; rerun to resume", flush=True)
                sys.exit(3)
    R.ctrl.close()


def write_sanity(out_dir, lang, tok, m, cand, keep, Hkv):
    """Decode the target-language context after SnapKV k7 @25% for a middle layer, KV head 0."""
    L = sorted(keep)[len(keep) // 2]
    km = keep[L][0, cand[0]:cand[1]].cpu().tolist()
    ids = m["input_ids"][cand[0]:cand[1]]
    parts, run, state = [], [], km[0]
    for t, kp in zip(ids, km):
        if kp != state:
            parts.append((state, run))
            run, state = [], kp
        run.append(t)
    parts.append((state, run))
    txt = "".join(tok.decode(r) if s else f"⟦−{len(r)}⟧" for s, r in parts)
    with open(os.path.join(out_dir, f"sanity_evicted_{lang}.txt"), "w") as f:
        f.write(f"SnapKV kernel 7 @25% budget, layer {L}, KV head 0. Kept text shown; ⟦−n⟧ = n evicted tokens.\n"
                f"(First 3000 characters of the passages region.)\n\n{txt[:3000]}\n")


if __name__ == "__main__":
    main()
