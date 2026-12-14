# Phase 1 summary: word fragmentation under KV-cache eviction

**Setup.** Main model: Qwen2.5-7B-Instruct (28 layers, 28 query heads → 4 KV heads), with Qwen2.5-1.5B-Instruct as a replication.
- **Data:** FLORES+ devtest; 20 parallel documents per language; the question "Summarize the text above." appended in each language.
- **Hardware:** Apple M5 (MPS) with 24 GB; weights in bf16, scores computed in fp32.
- **Statistics:** means over layers × KV heads, with counts pooled over documents.
- **Data files:** raw counts in `fragmentation.csv`; tables in `aggregate.csv` and `per_layer.csv`; plots in `plots/<model>/`.
- **Results:** 1.5B and 7B agree to within about 0.03 everywhere, so the numbers below are 7B unless stated otherwise.

## Fertility (Qwen2.5 tokenizer; identical for 1.5B and 7B)

| lang | tokens / word | % words with ≥2 tokens | words touched per 10-token chunk | whole words inside a 10-token chunk |
|---|---|---|---|---|
| eng_Latn | 1.29 | 18.5% | 7.98 | 7.59 |
| hin_Deva | 4.76 | 99.6% | 2.89 | 1.32 |
| ben_Beng | 7.26 | 99.6% | 2.23 | 0.56 |
| tam_Taml | 9.94 | 99.3% | 1.89 | 0.25 |
| tel_Telu | 11.42 | 98.2% | 1.77 | 0.20 |
| mal_Mlym | 13.23 | 98.9% | 1.67 | 0.10 |

Documents are sized so that Malayalam, the highest-fertility language, reaches about 1,500 tokens. The same
content is about 210 tokens in English and about 1,440 in Telugu.

## 1. Fragmentation at 50% budget, Telugu vs English

Fragmentation rate = the share of multi-token words that are partly kept.

| policy | English | Telugu | Tamil | Random, same language (Te / En) |
|---|---|---|---|---|
| SnapKV, no pooling | 38.3% | **77.2%** | 74.4% | 96.8% / 58.8% |
| SnapKV, max-pool 7 | 10.1% | **44.7%** | 40.6% | |
| H2O | 35.1% | **69.8%** | 68.6% | |
| KNorm | 47.5% | **91.0%** | 89.8% | |
| StreamingLLM | 0.8% | 0.8% | 0.8% | (one boundary, as expected) |
| ChunkKV C=10 | 4.1% | 25.5% | 22.7% | |
| Word-chunk W=1 | 0.1% | 0.0% | 0.0% | |
| Random (5 seeds) | 58.8% | 96.8% | 97.6% | |

Whole-word survival at 50% (the share of *all* words kept intact):

| | Telugu | English |
|---|---|---|
| SnapKV, no pooling | 15.7% | 45.9% |
| SnapKV, pooled | 29.1% | 48.0% |
| KNorm | 6.7% | 44.7% |
| Random | 2.5% | 44.6% |
| Word-chunk / StreamingLLM | 42–49% | 41–49% |

Budgets of 25% and 75% show the same ordering (see `aggregate.csv` and plot `a_frag_vs_fertility.png`).

## 2. Close to random, or far below it?

**In between, and it depends on the policy.** Normalized fragmentation (policy ÷ random) at 50%:

| | English | Hindi | Bengali | Tamil | Telugu | Malayalam |
|---|---|---|---|---|---|---|
| KNorm | 0.81 | 0.83 | 0.88 | 0.92 | 0.94 | 0.95 |
| SnapKV, no pooling | 0.65 | 0.68 | 0.73 | 0.76 | 0.80 | 0.83 |
| H2O | 0.60 | 0.67 | 0.68 | 0.70 | 0.72 | 0.73 |
| SnapKV, pooled | 0.17 | 0.27 | 0.36 | 0.42 | 0.46 | 0.50 |

- **KNorm is close to random.** Key norms carry almost no word structure.
- **SnapKV without pooling and H2O sit 20–40% below random.** Attention keeps neighbouring tokens together
  somewhat, but nowhere near enough to protect 10-token words.
- **The language gap is a word-length effect, not a language effect.** Stratified control
  (`stratified_Qwen2.5-7B-Instruct.csv`, also run on 1.5B) compares words with the same number of tokens. At
  equal length, every language fragments at about the same rate. For example, SnapKV without pooling on 5–8-token
  words gives 70.0% English, 71.1% Telugu, 69.5% Tamil and 69.6% Malayalam. English 2-token words fragment
  slightly *more* than Telugu ones (33% vs 21%).
  - So the policies don't treat Indic tokens differently. Indic words simply have many more pieces, and any
    per-token policy that isn't perfectly contiguous splits long words more often.
  - This is exactly the mechanism the hypothesis proposed. It also predicts that any tokenizer with lower Indic
    fertility will shrink the effect.
- **Normalized ratios rise with fertility partly because random saturates.** Random already fragments 95–98% of
  multi-token Indic words at 50%, so the ratio is compressed near 1. The stratified table is the cleaner comparison.

## 3. Does SnapKV's pooling change the answer?

**It changes the size, not the conclusion.** Max-pooling with kernel 7 cuts Telugu fragmentation from 77%
to 45% (÷1.7) and English from 38% to 10% (÷3.8). It helps English much more because a 7-token kernel spans
about 5 English words but only about 0.6 of a Telugu word: pooling smooths scores within English words, while
Telugu words remain longer than the kernel. With pooling, Telugu, Tamil and Malayalam are still at 41–49%,
well above the 20% threshold, and 4–5× English.

## 4. ChunkKV (addendum)

**ChunkKV with C=10 differs strongly by language.** At 50%: English 4.1%, Hindi 12.0%, Bengali 19.0%,
Tamil 22.7%, Telugu 25.5%, Malayalam 28.9%.
- This follows the words-per-chunk numbers: a 10-token chunk holds about 8 English words, but only 1.8 Telugu
  words and 0.2 whole Telugu words. Nearly every Telugu word therefore crosses a chunk boundary.
- Fragmentation falls with C in every language (plot `d_chunkkv.png`). Even C=20 leaves Telugu at 16.4%,
  against 1.9% for English.

**Word-defined chunks.** They fragment about 0% in every language, which holds by construction: a word-chunk
only evicts whole words. The only exception is ≤0.4% in English, where the SnapKV observation window cuts one
word.
- **Compared with ChunkKV C=10, the reduction is much larger in Telugu and Tamil than in English:**
  −25.5 points for Telugu and −22.7 for Tamil, against −4.0 for English.
- Whole-word survival under word-chunks is about 42–48% in every language.
- **Caveat:** "zero fragmentation" is guaranteed, not discovered. Whether keeping whole words matters for
  output quality is the Phase 2 question.
- Word-chunks of one word are about 11 tokens in Telugu but about 1.3 in English. The two languages therefore
  get very different effective granularity, which Phase 2 should account for.

## Decision rule

- Attention-based policies fragment far more than 5% of multi-token words, and they are not "far below random"
  except pooled SnapKV in English. **The hypothesis is not weak on this metric.**
- In Telugu and Tamil at 50%, every attention-based policy fragments **≥20%** of multi-token words:
  SnapKV-pool 45% / 41%, SnapKV 77% / 74%, H2O 70% / 69%, ChunkKV C=10 25% / 23%.
- That is clearly more than English: 10%, 38%, 35% and 4% respectively. The pattern holds at 25% and 75%
  budgets and on both model sizes.

**Recommendation: Phase 2 (quality evaluation) is worth doing. I have not started it.** Suggested core
comparison: SnapKV (with pooling) vs ChunkKV C=10 vs word-chunk, at equal token budgets, in Telugu, Tamil and
English. Add a non-Qwen tokenizer (Gemma or Llama) to test the "fertility, not language" prediction.

## Caveats, bugs and surprises

- **The tokenizer drives everything.** Qwen's byte-level BPE gives 10–13 tokens per Indic word for two reasons:
  - Its pre-tokenizer regex treats Indic combining marks (`\p{M}`, vowel signs and viramas) as non-letters,
    so words split at every vowel sign.
  - Many single characters are split across 2 byte-level tokens: in `raw/*/token_splits.txt`, a character
    repeated in adjacent pieces marks this.

  A large share of "fragmentation" is therefore dropping *part of a character's bytes*. Gemma and Llama
  tokenizers have much lower Indic fertility, so expect smaller effects there.
- **Random saturation** makes normalized ratios for Indic languages compress toward 1 (see §2). Use the
  word-length-stratified control for cross-language claims.
- **Document length is not a confound.** English documents are about 210 tokens and Indic ones about 1,500. A
  control run with English documents of about 1,500 tokens (`Qwen2.5-1.5B-Instruct [eng-long1500]` in the CSVs)
  matches the short-document English numbers within 0.02 for every policy.
- **SnapKV observation window.** The last 32 prompt positions include the question, the chat-template tail and,
  for short English documents, about 20 document tokens. As in SnapKV, those document tokens are always kept and
  count toward the budget, so in English up to about 40% of a 25% budget is forced.
- **H2O is one-shot** (prefill column sums, half recent and half heavy hitters), not the greedy online version.
  Column sums favour early tokens because more queries see them.
- **StreamingLLM's** 4 sinks are template positions outside the document, so it has exactly one cut in the
  document. Its fragmentation of 0.3–0.8% confirms that the pipeline counts correctly.
- **Variation across heads and layers is real.** The SD of SnapKV fragmentation across heads is about 0.1 in
  Telugu. Per layer at 50% (7B), SnapKV ranges from 60% to 90% in Telugu (lowest at layer 0) and from 33% to 46%
  in English (plot `b_snapkv_per_layer.png`).
- **Data quirks.** Documents are consecutive FLORES sentences and can span article boundaries. Some
  FLORES+ Bengali sentences contain literal doubled quotes (`""`). The question translations are mine and have
  not been checked by a native speaker.
- **Fragmentation is not harm.** This phase measures only which tokens are kept. Nothing here shows that a
  fragmented word hurts generation.
- **Verification.** `src/selftest.py` checks the captured scores against `output_attentions=True`, KNorm
  against the cached keys, GQA head mapping, budgets, and Random against its closed form
  (`1 − C(n−m, k−m)/C(n,k) − C(n−m, k)/C(n,k)`). All checks pass.
