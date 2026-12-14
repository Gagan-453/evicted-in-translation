"""Phase 2 data: Belebele long-context items + entity-copy cloze items, identical across languages.

Every item = target passage + K distractor passages (same passage IDs, distractors and order in every
language). The shared context is followed by a task part:
  belebele: question + 4 options, answered with a letter
  entity:   the target sentence containing an aligned named entity, with that word blanked ("____")
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from p2_entities import align, english_candidates, strip_punct  # noqa: E402

LANGS = ["eng_Latn", "hin_Deva", "ben_Beng", "tam_Taml", "tel_Telu", "mal_Mlym"]
CTX_HEAD = "Read the passages below, then do the task that follows them.\n\n"
BELEBELE_TAIL = ("Question: {q}\nA. {a1}\nB. {a2}\nC. {a3}\nD. {a4}\n\n"
                 "Answer with only the letter of the correct option (A, B, C, or D).")
ENTITY_TAIL = ("One word is missing from the sentence below; it is a name that appears in the passages above. "
               "Copy that word exactly as it is written in the passages.\nSentence: {s}\n\n"
               "Answer with only the missing word.")
BLANK = "____"


def load_belebele(langs=LANGS):
    from datasets import load_dataset
    out = {}
    for l in langs:
        out[l] = {(r["link"], r["question_number"]): r for r in load_dataset("facebook/belebele", l)["test"]}
    assert all(set(out[l]) == set(out[langs[0]]) for l in langs)
    return out


def count_word(word, text):
    return sum(strip_punct(w) == word for w in text.split())


def find_entities(bb, flores):
    """{link: {"en": entity, "sent_idx": flores idx, lang: gold word}} for passages where one entity is
    confidently aligned in every Indic language and appears exactly once in the passage in every language."""
    first = {}
    for k in sorted(bb["eng_Latn"]):
        first.setdefault(k[0], k)
    ents = {}
    for link, k in first.items():
        pe = bb["eng_Latn"][k]["flores_passage"]
        idx = [i for i, s in enumerate(flores["eng_Latn"]) if s and s in pe]
        if not idx or not all(all(flores[l][i] in bb[l][k]["flores_passage"] for i in idx) for l in LANGS[1:]):
            continue
        for si, ent in english_candidates([flores["eng_Latn"][i] for i in idx], pe, ""):
            res = {l: align(ent, flores[l][idx[si]], l)[0] for l in LANGS[1:]}
            if not all(res.values()):
                continue
            res["eng_Latn"] = ent
            if all(count_word(res[l], bb[l][k]["flores_passage"]) == 1 for l in LANGS):
                ents[link] = {"sent_idx": idx[si], "gold": res}
                break
    return ents


def build_items(bb, flores, n_items, K, seed):
    rng = random.Random(seed)
    ents = find_entities(bb, flores)
    links = sorted({k[0] for k in bb["eng_Latn"]})
    qnums = {}
    for (link, q) in bb["eng_Latn"]:
        qnums.setdefault(link, []).append(q)
    ent_links = sorted(ents)
    rng.shuffle(ent_links)
    other = [l for l in links if l not in ents]
    rng.shuffle(other)
    targets = (ent_links + other)[:n_items]
    rng.shuffle(targets)
    passages = passages_of(bb)
    items = []
    for i, link in enumerate(targets):
        ent = ents.get(link)
        pool = [x for x in links if x != link]
        if ent:   # distractors must not contain the entity in any language
            pool = [x for x in pool if all(count_word(ent["gold"][l], passages[l][x]) == 0 for l in LANGS)]
        distractors = rng.sample(pool, K)
        pos = i % (K + 1)   # target position varied evenly across items
        order = distractors[:pos] + [link] + distractors[pos:]
        items.append({"id": i, "link": link, "qnum": rng.choice(sorted(qnums[link])), "order": order,
                      "target_pos": pos, "entity": ent})
    return items, passages


def passages_of(bb):
    """{lang: {link: passage}} (a passage is shared by all questions of the same link)."""
    return {l: {k[0]: r["flores_passage"] for k, r in sorted(bb[l].items())} for l in bb}


def render(item, lang, bb, flores, passages, task):
    """Return (user_message, context_prefix): the prefix is identical for both tasks of an item."""
    ctx = CTX_HEAD + "\n\n".join(passages[lang][x] for x in item["order"]) + "\n\n"
    if task == "belebele":
        r = bb[lang][(item["link"], item["qnum"])]
        tail = BELEBELE_TAIL.format(q=r["question"], a1=r["mc_answer1"], a2=r["mc_answer2"],
                                    a3=r["mc_answer3"], a4=r["mc_answer4"])
    else:
        e = item["entity"]
        sent = flores[lang][e["sent_idx"]]
        gold = e["gold"][lang]
        words = sent.split()
        hit = [j for j, w in enumerate(words) if strip_punct(w) == gold]
        assert len(hit) == 1, (lang, gold, sent)
        words[hit[0]] = words[hit[0]].replace(gold, BLANK, 1)
        tail = ENTITY_TAIL.format(s=" ".join(words))
    return ctx + tail, ctx


def answer_letter(item, lang, bb):
    return "ABCD"[int(bb[lang][(item["link"], item["qnum"])]["correct_answer_num"]) - 1]


def save_items(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)


def passage_token_stats(tokenizer, passages):
    return {l: float(np.median([len(tokenizer(p, add_special_tokens=False)["input_ids"])
                                for p in passages[l].values()])) for l in passages}
