# Do KV-cache eviction policies fragment words in high-fertility languages? (Phase 1)

Eviction policies (SnapKV, H2O, StreamingLLM, KNorm, ChunkKV) keep or drop **tokens**. A Telugu word can be
5–15 tokens under a byte-level BPE tokenizer, versus 1–2 tokens for an English word. Phase 1 only measures how
often eviction keeps *some but not all* tokens of a word. There is no quality evaluation here.

## Layout
```
config.yaml          all knobs (model, languages, budgets, policy params, seeds)
requirements.txt     pinned versions (Python 3.12)
src/common.py        config/seed/device helpers
src/data.py          FLORES+ loading, parallel docs, prompt building, token->word mapping
src/scoring.py       score capture (hooks) + all eviction policies
src/metrics.py       fragmentation / whole-word survival counts, words per 10-token chunk
src/run.py           runs one model: fertility + sanity splits + per-doc counts
src/analyze.py       aggregates all models -> results/*.csv + plots
src/selftest.py      tiny random-weight GQA model checks (no gated data, no weights)
src/stratified.py    control: fragmentation by word length in tokens (is it language or just word length?)
results/             fragmentation.csv, aggregate.csv, per_layer.csv, fertility.csv, plots/, SUMMARY.md
results/raw/<model>/ per_doc.csv.gz, fertility.csv, token_splits.txt, prompts.json, config_used.json
```

## Run
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/selftest.py                                    # sanity checks, ~10 s
.venv/bin/python src/run.py --tokenizer-only                        # fertility + token splits, no weights
.venv/bin/python src/run.py                                         # debug model (config: 1.5B)
.venv/bin/python src/run.py --set model.name=Qwen/Qwen2.5-7B-Instruct \
    --set model.path=~/fieldmind-build/hf/Qwen2.5-7B-Instruct      # local weights, no re-download
.venv/bin/python src/stratified.py --set model.name=... --set model.path=...   # word-length control
.venv/bin/python src/run.py --set "data.languages=[eng_Latn]" --set output.tag=eng-long1500  # length control*
.venv/bin/python src/analyze.py
```
FLORES+ (`openlanguagedata/flores_plus`) is **gated**: accept its terms on Hugging Face and log in first.
Sentences are cached to `data/flores_sentences.json` after the first download.
*With only English, the documents are sized to ~1,500 English tokens (the doc-length control).
`model.path` loads weights/tokenizer from a local directory; results are still labelled with `model.name`.
To add a model (Gemma, Llama), change `model.name`. Any transformers-5.x model whose attention module calls a
module-level `eager_attention_forward` works. Gemma's logit soft-capping and sliding-window masks are handled.

## Method
**Documents.** We take consecutive FLORES+ devtest sentences (then dev), in id order, identical across
languages. We add sentences until the highest-fertility language, under the current tokenizer, reaches about
1,500 tokens, and build 20 documents per language. The prompt uses the model's chat template:
`<doc>\n\n<question>`, where the question is "Summarize the text above." translated into each language
(translations in `config.yaml`, written by us, not professionally checked).

**Token → word.** Words are the whitespace-separated units of the document; the question is excluded. Each
token goes to the word that contains its first non-whitespace character, using the fast tokenizer's
`offset_mapping`. Leading-space tokens (`␣word`) therefore go to the word they introduce. Pure-whitespace
tokens get no word: they still count as document tokens, but are excluded from word metrics. Special tokens
fall outside the document. Assertions check that every word gets at least one token, that word ids increase
monotonically, and that the document span is contiguous.

**Scores.** These are captured in one prefill. A wrapper around the model module's `eager_attention_forward`
receives post-RoPE queries and post-RoPE keys *before* `repeat_kv`, which is exactly what the cache stores. It
recomputes softmax attention in fp32 in chunks of query rows and keeps only:
mean attention from the last W=32 query positions (SnapKV), column sums over all query positions (H2O), and the
L2 norm of each cached key (KNorm). No full attention tensor is kept across layers. `selftest.py` checks these
values against `output_attentions=True` and the actual cache. For GQA, scores are averaged over the query heads
that share a KV head, and selection runs per (layer, KV head).

**Policies.** The budget k = round(b · n_doc) document tokens, for b ∈ {0.25, 0.5, 0.75}. Prompt-template
tokens and question tokens are always kept and are outside the budget.

| policy | selection over document tokens |
|---|---|
| `snapkv_pool` / `snapkv_nopool` | top-k by window attention; pooled = 1D max-pool (k=7) per query head over all pre-window positions, then GQA mean. Document tokens inside the observation window are always kept (as in SnapKV) |
| `h2o` | k/2 most recent document tokens + k/2 heavy hitters by cumulative attention (prefill, one shot) |
| `streamingllm` | sinks = the first 4 sequence positions (template, always kept) + the last k document tokens → one boundary |
| `knorm` | k tokens with the lowest key L2 norm (post-RoPE) |
| `chunkkv_cC` | fixed C-token chunks, C ∈ {3,5,10,20}, scored by the sum of unpooled SnapKV token scores; whole chunks are added greedily while they fit in k |
| `wordchunk_wW` | same as ChunkKV, but each chunk is W ∈ {1,2,5} whole words |
| `random` | uniform k-subset, independent per (layer, head), 5 seeds |

**Metrics.** These are computed per (language, policy, budget, layer, KV head), with counts pooled over
documents. *Fragmentation rate* = the share of words with ≥2 tokens that are partly kept. *Whole-word
survival* = the share of all words with every token kept. *Normalized fragmentation* = policy ÷ random,
compared at the same language, budget, layer and head. Headline numbers are means over layers and heads.
Random fragmentation is also checked against its closed form in the self-test.
