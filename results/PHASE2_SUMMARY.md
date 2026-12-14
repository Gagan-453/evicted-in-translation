# Phase 2 (fast track): does KV eviction hurt Indic languages more, and does fertility-scaled granularity fix it?

**Go/no-go: NO-GO for the fertility-scaled-granularity thesis; GO only for a narrower claim.**

| Claim | Finding (Qwen2.5-7B, 300 paired items, 20% of passage tokens kept) | Verdict |
|---|---|---|
| Standard eviction hurts Telugu more than English | SnapKV −9.3 vs −1.0 points; extra loss −8.3 [−14.0, −3.0]. ChunkKV C=10 extra loss −8.0 [−13.3, −3.0] | **Supported** |
| The extra loss is driven by word fragmentation | Fertility scaling cuts fragmentation 5× in every Indic language, and accuracy changes by 0.0 ± 2.6 points | **Not supported** |
| Fertility-scaled pool kernel / chunk size closes the gap | Gap closed: SnapKV −0.0 [−2.6, +2.6], ChunkKV −0.1 [−2.7, +2.6] | **Refuted** at this power (a closure ≥ 3 points is excluded) |

The Indic penalty is real, especially for Telugu, but measuring eviction hyperparameters in words instead of
tokens does nothing for it. Whatever causes the loss is not word splitting.

## What was run

- **Model: Qwen2.5-7B-Instruct, not Gemma.** `google/gemma-3-4b-it` is gated and this account still has no
  access (403, last checked during this run). Qwen2.5-7B came from the local copy in `~/fieldmind-build/hf`.
  The Gemma 3 code path is implemented and tested on a local Gemma-3-1B; Gemma-3-4B runs with one command once
  access is granted (see the end of this file).
- **Task: Belebele long-context multiple choice,** in eng_Latn, hin_Deva, tam_Taml and tel_Telu. Each item is the
  target passage plus K=6 distractor passages, with identical passage IDs, distractors and order in every
  language and the target position rotated. Contexts average about 0.8k tokens in English, 3.3k in Hindi, 4.6k in
  Tamil and 5.2k in Telugu. The answer is scored by the log-probability of each option letter after the prompt;
  there is no free generation.
- **One prefill per item.** The context is prefilled once, and SnapKV window scores are captured from the last 32
  prompt tokens (question, options and chat tail) using a hook that computes only the window rows. Each
  condition then restores the cache snapshot, applies a per-(layer, KV head) eviction mask, and re-encodes the
  question part against the evicted cache.

  Re-encoding matters. With plain one-shot eviction, the first answer token comes from the full-attention prefill
  and never sees the eviction. Masking evicted keys is exactly equivalent to physical eviction with original
  position IDs preserved. The full-cache baseline runs through the same code path with nothing evicted, and the
  self-test gives Δlogit = 0.000.
- **Conditions:**
  - full cache;
  - SnapKV with max-pool kernel 7;
  - SnapKV with fertility-scaled kernel (Hindi 27, Tamil 57, Telugu 65);
  - ChunkKV C=10;
  - ChunkKV with fertility-scaled C (Hindi 38, Tamil 80, Telugu 91);
  - Random (1 seed).

  Fertility is measured on FLORES devtest with Qwen's tokenizer: English 1.26, Hindi 4.78, Tamil 10.11, Telugu 11.43.
- **Two runs.**
  - *Exploratory* (`results/fasttrack/`): 100 items, budget = 25% of all prompt tokens.
  - *Confirmatory* (`results/fasttrack_confirm/`): 300 fresh items, budget = 20% of passage tokens in every
    language.

  The design changed because of a confound found in the exploratory run (see caveat 1). The headline numbers
  are all from the confirmatory run.

## Sanity checks

**Full-cache accuracy** (n=300, chance = 25%): English 90.3% [86.7, 93.7], Hindi 65.0%,
Tamil 52.0%, Telugu 48.3% [42.7, 54.0]. No language is near chance, so all four are informative.
Telugu and Tamil have much less headroom above chance than English, which tends to *compress* their drops
(Random loses 22 points in English but only 11 in Telugu). The Indic excess loss is therefore, if anything,
understated.

**Evicted context decoded back to text** (SnapKV k=7, layer 14, KV head 0; full dumps in
`results/fasttrack*/Qwen2.5-7B-Instruct/sanity_evicted_*.txt`; ⟦−n⟧ = n evicted tokens):
- English: `England had experienced a long⟦−9⟧ Danelaw. However in ⟦−12⟧ larger than any since Guthrum's a century earlier. This fleet was led by Olaf Trygvasson…`. Evictions fall between phrases.
- Telugu: `Danelawను తిరిగి చేజిక్కి�⟦−1⟧చుకున⟦−1⟧�న తర్వాత ఇంగ్లాండ్‌లో శాంతి⟦−7⟧��⟦−1⟧ది…`. Evictions fall inside words and even inside characters (� marks a character split across byte-level tokens).

**Other checks.** `src/p2_selftest.py` passes on Qwen 1.5B and Gemma-3-1B:
- nothing evicted reproduces the full cache exactly;
- window rows are normalised;
- evicting a passage moves the logits;
- every selector keeps exactly k tokens per KV head.

## Results (confirmatory: n=300 paired items, 20% of passage tokens)

Accuracy drop vs full cache, in percentage points with 95% paired bootstrap CIs:

| condition | English | Hindi | Tamil | Telugu |
|---|---|---|---|---|
| SnapKV k=7 | −1.0 [−4.0, +2.0] | −4.7 [−8.3, −0.7] | −4.7 [−9.0, −0.3] | **−9.3 [−14.3, −4.7]** |
| SnapKV scaled k | −1.0 (identical) | −5.0 [−9.3, −0.3] | −4.0 [−8.7, +1.0] | −9.7 [−14.0, −5.3] |
| ChunkKV C=10 | −1.0 [−4.0, +1.7] | −1.7 [−5.3, +2.0] | −3.3 [−8.3, +1.3] | **−9.0 [−13.7, −4.3]** |
| ChunkKV scaled C | −1.0 (identical) | −2.7 [−6.7, +1.3] | −5.0 [−9.3, −0.7] | −6.7 [−11.3, −1.7] |
| Random | −22.3 [−28.0, −17.0] | −17.3 [−23.0, −12.0] | −14.7 [−20.3, −9.0] | −10.7 [−16.0, −5.3] |

Fragmentation rate (share of multi-token words partly kept, mean over layers × KV heads):

| condition | English | Hindi | Tamil | Telugu |
|---|---|---|---|---|
| SnapKV k=7 | 5.2% | 13.0% | 27.8% | 30.5% |
| SnapKV scaled k | 5.2% | 4.6% | 5.8% | 5.8% |
| ChunkKV C=10 | 3.3% | 7.4% | 16.6% | 18.2% |
| ChunkKV scaled C | 3.3% | 2.2% | 2.6% | 2.8% |
| Random | 37.4% | 60.6% | 85.0% | 86.5% |

## Answers

**1. Does standard SnapKV/ChunkKV hurt Telugu/Tamil more than English?**
**Yes for Telugu, weakly for Tamil.** Compared with English on the same items, the extra loss is:
- **Telugu:** −8.3 [−14.0, −3.0] under SnapKV and −8.0 [−13.3, −3.0] under ChunkKV.
- **Tamil:** −3.7 and −2.3 (n.s.).
- **Hindi:** −3.7 and −0.7 (n.s.).
- **Pooled over the three Indic languages:** SnapKV −5.2 [−8.9, −1.2]; ChunkKV −3.7 [−7.4, +0.1], which is
  borderline.

The penalty grows in the same order as fertility (Hindi < Tamil < Telugu). English is almost unaffected: −1
point at 20% of passage tokens. Malayalam was not in the fast track.

**2. Does the extra loss track fragmentation?**
**Only through language, not causally.** Across conditions excluding Random, fragmentation and drop correlate
(r = −0.47), but that is because Telugu has both the highest fragmentation and the largest loss. The
within-language test is decisive. Fertility-scaled settings cut Telugu fragmentation from 30.5% to 5.8%
(SnapKV) and from 18.2% to 2.8% (ChunkKV), and accuracy does not move:
- scaled minus standard, pooled over Indic: SnapKV +0.0 [−2.6, +2.6], ChunkKV −0.1 [−2.7, +2.6];
- Telugu alone: −0.3 and +2.3, both n.s.

Random fragments 86% of Telugu words, against 30% for SnapKV, yet loses about the same in Telugu (−10.7 vs
−9.3), though that comparison is confounded by headroom.

**3. Do fertility-scaled versions close the gap, and do they change English?**
**No.** The gap they close is −0.0 [−2.6, +2.6] points for SnapKV and −0.1 [−2.7, +2.6] for ChunkKV.
English is unchanged by construction: its scaling ratio is 1, so its kernel and chunk size are identical to the
standard ones.

**4. Is entity copy more sensitive than Belebele?**
**Not run.** The fast track dropped the entity-copy task. It is built and tested (`src/p2_entities.py`,
`src/p2_data.py`: 88 passages whose named entity is aligned in all six languages, cloze format with
exact-match / character-F1 scoring), but it was not run at scale. Verbatim copying is the task where
fragmentation should matter most, so it is the one remaining test that could revive the fragmentation
mechanism.

**5. Caveats**
1. **Budget definition matters, and the design changed because of it.** In the exploratory run the budget was 25%
   of all prompt tokens, with the question and options forced. Short English prompts then kept only 13% of their
   passages, against about 20% for the Indic languages, and English looked as damaged as Indic: SnapKV −7, and no
   significant gap anywhere. Matching passage retention at 20% removed that artefact and revealed the Telugu
   penalty. Any future comparison should fix the retained fraction of the *context*, not of the whole prompt.
2. **The pre-specified confirmatory hypothesis is only partly met.** It was "ChunkKV C=10 loses more in Indic,
   and scaling closes it". The pooled ChunkKV gap is −3.7 [−7.4, +0.1], just short of significance; Telugu alone
   is significant. "Scaling closes it" is clearly refuted. The SnapKV gap was not pre-specified: treat it as
   strong but post hoc.
3. **One model, one task.** Gemma-3-4B is still blocked. Its tokenizer has 3–4× lower Indic fertility (Telugu
   2.85 vs 11.43), so it is the natural test of whether the Telugu penalty tracks fertility or something else.
   Gemma-3-1B (local) was run as a supplement, but it scores at chance in every language (26–29%), so it is
   uninformative about quality. It does show that Gemma's tokenizer would fragment far less: SnapKV k=7 Telugu
   11% vs Qwen 30%.
4. **Headroom.** Lower full-cache accuracy in Indic compresses drops (see Random), which biases *against*
   finding an Indic penalty. A relative measure (drop ÷ margin above chance) would make the Telugu penalty
   larger.
5. **Context length differs by language** (English about 0.8k tokens, Telugu about 5.2k) because the same
   passages are used everywhere. Phase 1 found document length did not change fragmentation, but here the
   Telugu loss could partly reflect longer-context retrieval under eviction rather than tokenization. An
   English control with more distractors (about 5k tokens) would separate the two. It is cheap (about 15 min);
   I did not run it.
6. **Implementation choices.**
   - Eviction is per (layer, KV head); ChunkKV chunks are chosen per KV head with exact budgets, whereas kvpress
     shares chunks across a layer's heads.
   - SnapKV uses max-pooling, as in Phase 1.
   - Sliding-window layers are never evicted. This doesn't apply to Qwen and matters only for Gemma, where only 1
     in 6 layers is global.
7. **kvpress.** NVIDIA's `kvpress` 0.5.5 implements SnapKV and ChunkKV and runs on MPS here. It was not used
   because:
   - it re-prefills per press, which violates "prefill once";
   - it requires transformers < 5.3, while the project is pinned to 5.27;
   - its SnapKV average-pools (default kernel 5), and its pipeline compresses the context before appending the
     question, so the window is the end of the passages rather than the question.

   Its scoring math is otherwise the same as ours.
8. **Statistics.** 1 random seed (as specified). Items are the same passages and questions in every language,
   so the bootstrap resamples items jointly across languages and conditions (paired).

## Tokenizer fertility (Phase 1 script, tokenizers only)

Tokens per whitespace word on FLORES-based documents:

| tokenizer | English | Hindi | Bengali | Tamil | Telugu | Malayalam |
|---|---|---|---|---|---|---|
| Qwen2.5 | 1.29 | 4.76 | 7.26 | 9.94 | 11.42 | 13.23 |
| Llama-3.1 | 1.26 | 2.71 | 8.15 | 12.16 | 13.23 | 15.97 |
| Gemma 3 | 1.25 | 1.38 | 1.68 | 2.37 | 2.85 | 3.34 |
| Sarvam-1 | 1.44 | 1.40 | 2.08 | 2.17 | 2.16 | 2.85 |

- The Gemma 3 tokenizer was read from the local Gemma-3-1B copy; Gemma 3 models share one tokenizer.
- Llama-3.1 was read from the local copy in `~/fieldmind-build/hf`.
- Sarvam-1's tokenizer was downloaded (not gated).
- Per-word token splits are in `results/raw/<tokenizer>/token_splits.txt`.

## Recommendation

- **Drop the fertility-scaled-granularity thesis.** Cutting fragmentation 5× bought nothing.
- **The finding worth pursuing is the Telugu penalty itself:** an extra ~8 points lost under eviction, with
  almost no loss in English.
- **Three cheap next steps, in order:**
  1. Gemma-3-4B once access is granted (lower fertility: does the penalty shrink?), about 1 h.
  2. An English control with about 5k-token contexts (length vs language), about 15 min.
  3. The entity-copy task on Qwen-7B (the most fragmentation-sensitive task), about 1–2 h.
- If the penalty survives (1) and (2) but not (3), it's a long-context/script effect, not a tokenization effect.

## Files

- **Confirmatory run:** `results/fasttrack_confirm/Qwen2.5-7B-Instruct/`
  - `rows.jsonl`: per item × condition, with letter log-probs and fragmentation
  - `quality.csv`, `gaps.csv`, `gap_to_english.csv`
  - `plots/`: (a) drop vs fertility, (b) drop vs fragmentation, (c) gap closed
- **Exploratory run:** `results/fasttrack/Qwen2.5-7B-Instruct/`; passage-matched English rerun:
  `results/fasttrack_eng_matched/`.
- **Gemma-3-1B supplement:** `results/fasttrack/gemma-3-1b-it-qat/`.
- **Code:**
  - `src/p2_run.py`: runner; resumable, with `--max-new-items` for restart-every-N runs on 24 GB
  - `src/p2_kv.py`: hooks and selectors
  - `src/p2_data.py`, `src/p2_entities.py`: items
  - `src/p2_analyze.py`, `src/p2_gaps.py`: analysis
  - `src/p2_selftest.py`: mechanics checks
  - `config_fasttrack.yaml`
- **Run Gemma-3-4B once access is granted:**
  `.venv/bin/python src/p2_run.py --config config_fasttrack.yaml --set eviction.budget_on=passages --set "eviction.budgets=[0.20]" --set data.n_items=300 --set output.dir=results/fasttrack_confirm --max-new-items 25`,
  rerun until it exits 0, then `src/p2_analyze.py` and `src/p2_gaps.py` on the output directory.
