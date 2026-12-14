"""FLORES+ loading, parallel document construction, prompt building and token->word mapping."""
import json
import os

import numpy as np


# ----------------------------------------------------------------------------- loading
def load_flores(cfg):
    """Return {lang: [sentence, ...]} with sentences aligned across languages (same ids, same order)."""
    from datasets import load_dataset

    dcfg = cfg["data"]
    out = {}
    ids_ref = None
    for lang in dcfg["languages"]:
        sents, ids = [], []
        for split in dcfg["splits"]:
            ds = load_dataset(dcfg["dataset"], lang, split=split)
            rows = sorted(ds, key=lambda r: int(r["id"]))
            sents += [r["text"].strip() for r in rows]
            ids += [f"{split}:{r['id']}" for r in rows]
        if ids_ref is None:
            ids_ref = ids
        assert ids == ids_ref, f"{lang}: sentence ids not aligned with {dcfg['languages'][0]}"
        out[lang] = sents
    return out


# ----------------------------------------------------------------------------- documents
def build_documents(sentences, tokenizer, n_docs, target_tokens):
    """Chunk consecutive aligned sentences. A chunk ends once the language with the most tokens for
    that chunk reaches `target_tokens`. Returns (docs {lang: [text]}, sentence index ranges)."""
    langs = list(sentences)
    n = len(sentences[langs[0]])
    ntok = {l: np.array([len(tokenizer(" " + s, add_special_tokens=False)["input_ids"])
                         for s in sentences[l]]) for l in langs}
    docs = {l: [] for l in langs}
    ranges = []
    i = 0
    while len(ranges) < n_docs:
        j, acc = i, {l: 0 for l in langs}
        while j < n and max(acc.values()) < target_tokens:
            for l in langs:
                acc[l] += ntok[l][j]
            j += 1
        if max(acc.values()) < target_tokens:
            raise RuntimeError(f"ran out of sentences after {len(ranges)} docs")
        # step back one sentence if that lands closer to the target
        if j - i > 1:
            prev = max(acc[l] - ntok[l][j - 1] for l in langs)
            if abs(prev - target_tokens) < abs(max(acc.values()) - target_tokens):
                j -= 1
        for l in langs:
            docs[l].append(" ".join(sentences[l][i:j]))
        ranges.append((i, j))
        i = j
    return docs, ranges


# ----------------------------------------------------------------------------- prompt + mapping
def build_prompt(tokenizer, doc, question, use_chat_template=True):
    """Return (prompt_text, doc_char_start, doc_char_end)."""
    user = doc + "\n\n" + question
    if use_chat_template and tokenizer.chat_template:
        text = tokenizer.apply_chat_template([{"role": "user", "content": user}],
                                             tokenize=False, add_generation_prompt=True)
    else:
        text = user + "\n"
    start = text.find(user)
    assert start >= 0 and text.find(user, start + 1) < 0, "document not uniquely located in prompt"
    return text, start, start + len(doc)


def map_tokens_to_words(tokenizer, text, doc_start, doc_end):
    """Tokenize the full prompt and assign each document token to a whitespace word of the document.

    Rule: a token belongs to the word containing its first non-whitespace character. Tokens that
    are pure whitespace inside the document (or special tokens, offset (0,0)) get word id -1.
    Returns dict with input_ids, doc token span [ds, de), word_of_token (len de-ds, -1 = none),
    and the list of document words.
    """
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]

    # char -> word id over the document region (-1 for whitespace / outside)
    char2word = np.full(len(text), -1, dtype=np.int64)
    words, w, in_word = [], -1, False
    for c in range(doc_start, doc_end):
        if text[c].isspace():
            in_word = False
            continue
        if not in_word:
            w += 1
            words.append([c, c])
            in_word = True
        words[-1][1] = c + 1
        char2word[c] = w
    word_strs = [text[a:b] for a, b in words]
    assert word_strs == text[doc_start:doc_end].split(), "word segmentation mismatch"

    tok_word, in_doc = [], []
    for (a, b) in offs:
        wid, inside = -1, False
        if b > a:
            inside = a >= doc_start and b <= doc_end
            for c in range(a, b):
                if not text[c].isspace():
                    wid = int(char2word[c])
                    inside = inside or (doc_start <= c < doc_end)
                    break
        tok_word.append(wid)
        in_doc.append(inside)
    pos = np.nonzero(in_doc)[0]
    ds, de = int(pos[0]), int(pos[-1]) + 1
    assert np.all(np.array(in_doc[ds:de])), "document tokens are not contiguous"
    wot = np.array(tok_word[ds:de], dtype=np.int64)
    # every word must own at least one token, and word ids must be non-decreasing
    assert set(wot[wot >= 0].tolist()) == set(range(len(word_strs))), "some word got no token"
    assert np.all(np.diff(wot[wot >= 0]) >= 0), "word ids not monotone over tokens"
    return {"input_ids": ids, "offsets": offs, "doc_start_tok": ds, "doc_end_tok": de,
            "word_of_token": wot, "words": word_strs}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
