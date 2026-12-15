# Phase 3: go/no-go checks for the Telugu KV-eviction penalty

**Status: STOPPED on 2026-12-15 at the user's decision; the project is not being pursued further.**
B is complete. C/D stopped partway (English, Hindi and Tamil done; Telugu at 22/300; raw rows in `phase3/CD_window/`,
not analyzed). E, F and G were never run.

## Setup

- **Pipeline:** the Phase 2 confirm pipeline. Each item's context is prefilled once; then, for each
  condition, the question part is re-encoded against the evicted cache.
- **Budget:** 20% of passage tokens kept, scored by option-letter log-probability.
- **Statistics:** paired bootstrap over items, 10,000 resamples. The same items are used in every language
  and condition.
- **Model:** Qwen2.5-7B-Instruct unless noted.
- **Reproducibility:** the new runner (`src/p3_run.py`) reproduces the Phase 2 confirm rows bit-for-bit (identical letter
  log-probs and fragmentation on all checked items).
- **Gemma-3-4B is still gated** (403 on 2026-12-14). Step E therefore uses Llama-3.1-8B-Instruct (local copy) and
  Sarvam-1.

Drops and gaps are in percentage points. **Gap** = drop(language) − drop(English), so negative means the language
loses more than English.

---

## B. Length-matched control (key test) — DONE

**Design.**
- **Items:** 300 items with the same target passages and questions as the confirm run.
- **Length matching:** the number of distractors varies per language so that every context is about 2.5k tokens:
  - English: median 24 distractors (19–28)
  - Hindi: 5 (2–7)
  - Tamil: 3 (1–5)
  - Telugu: 3 (1–5)
- **Target position:** the same relative position in every language.

The two observation windows compared below:
- **W=32:** the last 32 prompt tokens; this is the Phase 2 baseline.
- **wq:** the entire question part (question + options + chat tail). That is about 80 tokens in English and
  about 120–340 in Telugu.

The wq window is part of step C, but it is cheap, so it was added here too.

**Full-cache accuracy** (n=300; chance = 25%): English 89.7%, Hindi 67.3%, Tamil 52.3%, Telugu 48.7%. These are
the same as the confirm run (90.3 / 65.0 / 52.0 / 48.3), so length matching did not change the baseline.

**Drop vs full cache:**

| condition | English | Hindi | Tamil | Telugu |
|---|---|---|---|---|
| SnapKV k7, W=32 | −4.7 [−7.7, −2.0] | −5.7 [−9.7, −2.0] | −4.0 [−8.3, +0.3] | −5.0 [−9.7, −0.3] |
| ChunkKV C10, W=32 | −2.7 [−5.3, −0.3] | −4.7 [−9.0, −0.3] | −5.3 [−10.0, −0.7] | −8.7 [−13.7, −3.7] |
| SnapKV k7, wq | +0.3 [−0.7, +1.7] | −2.0 [−4.7, +0.7] | −2.7 [−5.3, −0.3] | −0.3 [−3.3, +3.0] |
| ChunkKV C10, wq | +0.0 [−1.3, +1.3] | −0.7 [−3.3, +2.0] | −1.3 [−4.0, +1.3] | +0.7 [−2.3, +3.7] |
| Random | −24.0 | −14.7 | −12.0 | −11.7 |

**Telugu − English extra loss.** Confirm-run values (unmatched length: English ~0.8k tokens, Telugu ~5k) are in
parentheses:

| condition | Telugu gap at matched length | pooled Indic gap at matched length |
|---|---|---|
| SnapKV k7, W=32 | **−0.3 [−5.7, +5.0]** (was −8.3 [−14.0, −3.0]) | −0.2 [−3.9, +3.6] (was −5.2) |
| ChunkKV C10, W=32 | **−6.0 [−11.3, −0.3]** (was −8.0 [−13.3, −3.0]) | −3.6 [−7.2, +0.0] (was −3.7) |
| SnapKV k7, wq | −0.7 [−4.3, +3.0] | −2.0 [−4.0, −0.0] |
| ChunkKV C10, wq | +0.7 [−3.0, +4.0] | −0.4 [−2.6, +1.7] |

### Verdict on B: SPLIT

**SnapKV: the Telugu penalty vanishes at matched length** (−0.3 [−5.7, +5.0]). English's drop grew from −1.0 at
0.8k tokens to −4.7 at 2.5k, and Telugu's shrank from −9.3 at 5k to −5.0 at 2.5k. The confirm-run "Telugu
penalty" under SnapKV was therefore mostly a **context-length effect**. Longer contexts mean more competition
for a fixed fraction of the budget, and English happened to have short contexts.

**ChunkKV C10: the penalty survives, but only just.** It is −6.0 [−11.3, −0.3]: at least 5 points with a CI
excluding 0, which meets the GO rule's B criterion. However:
- the upper CI bound is −0.3, so this is not a robust result;
- the pooled Indic gap (−3.6 [−7.2, 0.0]) is borderline;
- this is one of two primary methods, and the other shows nothing.

**The whole-question window removes nearly all the loss in every language,** under both methods. Drops are
within ±3 points of the full cache. It also closes the ChunkKV Telugu gap: by +6.7 [+1.0, +12.3] points, about
100% of the gap. The 32-token window is the weak part of the pipeline in every language; it is not specific to
Telugu.

### Preliminary A from the B data: target-passage recall

Recall here is the fraction of the target passage's tokens kept, averaged over layers × KV heads. Random keeps
0.20 by construction.

| condition | English | Hindi | Tamil | Telugu |
|---|---|---|---|---|
| SnapKV k7, W=32 | 0.59 | 0.35 | 0.31 | 0.29 |
| ChunkKV C10, W=32 | 0.61 | 0.37 | 0.32 | 0.30 |
| SnapKV k7, wq | 0.64 | 0.45 | 0.40 | 0.37 |
| ChunkKV C10, wq | 0.66 | 0.47 | 0.42 | 0.39 |

- **Telugu keeps about half as much of the target passage as English** at the same length and budget (0.29 vs
  0.59). This difference is large and consistent across conditions.
- **Recall predicts losses within each language.** The data are items answered correctly with the full cache,
  with non-random conditions pooled. In the lowest recall quintile Telugu loses 23% of those items; in the
  4th quintile it loses 7%.
- **Recall explains only part of the language effect.** In a logistic model of "lost" (ChunkKV W=32), the Telugu
  coefficient falls from +2.35 ± 0.70 to +1.66 ± 0.86 when recall is added, and recall's own coefficient is
  −0.25 ± 0.20 per 0.1 of recall.

Telugu nonetheless loses *no more accuracy* than English under SnapKV, despite keeping half as much of the target.
So low recall does not translate one-to-one into lost answers: English questions may need fewer target tokens,
or a larger share of English's lower recall may be wasted.

The full step A analysis on the original confirm items follows below once C/D finishes.

---

## A. Target-passage recall on the confirm items — pending (computed in the C/D pass)

## C. Observation-window variants (W=32 / whole question / fertility-scaled) — running

## D. 10% passage budget — running (same pass as C)

## E. Second model (Llama-3.1-8B-Instruct; Sarvam-1) on length-matched items — queued

## F. Entity-copy task — queued

## G. Malayalam on the confirm items — queued

---

## Decision (provisional, after B only)

| criterion | status |
|---|---|
| Telugu penalty ≥5 points, CI excludes 0, at matched length | **ChunkKV only** (−6.0 [−11.3, −0.3]); **SnapKV fails** (−0.3) |
| Replicated on a second model | pending (E) |
| A window variant closes ≥50% of the gap | the whole-question window closes ~100% of the ChunkKV gap (+6.7 [+1.0, +12.3]), but it also removes most loss in English, so it fixes the method in general rather than the Telugu gap |
| Target recall explains the loss | partly: Telugu keeps half the target English does, and recall predicts losses, but it only partly mediates the language effect |

**Leaning NO-GO for the paper as framed** ("Indic languages are penalized by KV eviction"). The SnapKV penalty
was a length confound. The remaining ChunkKV penalty is marginal, and the simplest fix (a longer observation
window) helps all languages.

There is a possible MIDDLE story: "fixed-size observation windows under-select the target passage in
high-fertility languages". It needs:
- C on the confirm items;
- the target-recall gap to hold on E.

E decides between NO-GO and MIDDLE.
