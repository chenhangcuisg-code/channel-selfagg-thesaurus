# Channel Self-Aggregation — Dictionaries, Results & Scripts

Training-free analysis of **channel self-aggregation** in LLMs: do the top-activating tokens of an
individual channel (attention K/Q/V/O projection unit or MLP layer-output unit) cluster into
near-synonyms / same-category words, and does a channel monopolize specific dataset tokens?

Models analyzed: **Llama-3.2-1B, Llama-3.1-8B, Gemma-3-1B, Gemma-3-4B, Qwen3-1.7B, Qwen3-8B**
(self-generated answers on `tatsu-lab/alpaca`, English).

---

## 1. Dictionaries (`dictionaries/`) — the main reusable assets

Both built from WordNet 3.0 (NLTK), covering the **same 77,477 lowercase word forms**.

### `expanded_thesaurus.json`  (6.5 MB, 77,477 entries)
`{word: [synset_id, ...]}` — every WordNet synset a word belongs to, **expanded** with
`similar_to` + `hypernym` neighbors. Two words are judged **near-synonyms** if their expanded
synset sets intersect.
```json
"aa": ["aa.n.01", "alcoholics_anonymous.n.01", "associate_degree.n.01", "lava.n.01", ...]
```

### `super_thesaurus.json`  (2.1 MB, 77,477 entries)
`{word: dominant_lexname}` — the word's **dominant lexical category** = the lexname of its FIRST
(most frequent) synset. 45 WordNet lexnames (noun.person, noun.animal, noun.food, noun.location,
verb.motion, …). Two words are **same-category** if their dominant lexname matches.
```json
"aachen": "noun.location",  "aa": "noun.substance",  "aaa": "noun.state"
```
> Why *dominant* (first synset) not *all* lexnames: polysemous words (e.g. "run" has 16 lexnames)
> otherwise merge with everything → frac→1 degenerate. Dominant keeps the largest bucket at ~13%.

### `build_super_thesaurus.py`
Regenerates `super_thesaurus.json` from WordNet (`dominant_lexname(word)` = first synset's lexname).

---

## 2. Three grouping methods (indicator ①)

For a channel's top-K activating tokens (BPE fragments cleaned, then filtered to real WordNet words),
union-find them into groups by:
- **WordNet-synonym** (`expanded_thesaurus`): shared expanded synset.
- **WordNet-category** (`super_thesaurus`): shared dominant lexname (broader).
- **MiniLM** (`all-MiniLM-L6-v2`): sentence-embedding cosine ≥ {0.4, 0.45, 0.5}.

5 metrics, all on size≥2 groups: `frac_merged` (= Σ words-in-multi-group / n_real_words),
avg group size, max group size, avg #groups, max #groups. Two scopes: **all channels** vs
**only channels that formed ≥1 group**. Context-fragment recovery (ctx) ≈ no-recovery.

**Random baseline = `random·vocab`**: draw K tokens uniformly from the full tokenizer vocabulary
(mostly fragments/non-words → ≈0). Real channels exceed this at every K.
(`random_v2_*` also contain alpaca-pool and other variants; `random_perm_*` are an older
permutation null — see MASTER_TABLE.md for definitions.)

## 3. Dataset selectivity (indicator ③)

**selectivity@K(channel)** = mean of `min(num/den, 1)` over the channel's top-K *activation* tokens,
averaged across channels & modules.
- `num` = how often the channel high-activates that token (na-count, from neuron_analysis).
- `den` = that token's total occurrences in all N self-gen answers (tokenizer, strip-aligned).
- **Random baseline = redistribution null**: per module, keep each token's total high-activation
  count + corpus denominator fixed, redistribute the events **uniformly at random across the
  module's channels**, score by the same rule. Collapses to ≈0 at scale.

**Key finding (data-scaling de-bias)** — see `SELECTIVITY_SCALE_COMPARE.md` and qwen3_1b 400→5000→20000:
small-sample selectivity is **inflated** (rare tokens with tiny `den` give num≈den→sel≈1); scaling
data shrinks both real and random, but **real stays ≫ random** (≈10× at 20k) → channel specialization
is real, not a small-sample artifact.

---

## 4. Results (`results/`)

- **`MASTER_TABLE.md`** — the full self-contained table: 6 models × K∈{3,5,10,20,30,50} × 5 grouping
  metrics × 3 methods × 2 scopes, with real-vs-random and metric definitions. Includes indicator ③.
- `SELECTIVITY_SWEEP_TABLE.md` — selectivity@K real vs random, 6 models.
- `SELECTIVITY_SCALE_COMPARE.md` — 400 → 5000(+) de-bias comparison.
- `SELECTIVITY_ACT_TABLE.md` — top-1-by-activation selectivity (noise-diagnosed).
- `sel_sweep_<model>[_n5000|_n20000|_na400].json` — selectivity@K per sample size (na400=400, n5000≈2200–5000 partial, n20000=full 20k where present, currently qwen3_1b).
- `random_v2_*.json`, `random_perm_*.json`, `results_*.json`, `sel_act_*.json` — supporting baselines & per-model grouping.

## 5. Scripts (`scripts/`)

`thesaurus_grouping.py` (grouping core + metrics), `group_metric_sweep.py` (K-sweep driver),
`selectivity_sweep.py` (selectivity@K + redistribution null), `selectivity.py` / `selectivity_act.py`
(top-1 coverage variants), `random_baseline_v2.py` (vocab/alpaca null),
`split_sentences.py` + `merge_chunks.py` (20k chunk→merge pipeline to bypass the host-RAM wall).

---

## Notes / caveats
- `den` uses tokenizer counts with `.strip()` alignment (so `and` / `␣and` map to one form).
- selectivity is clamped ≤ 1.
- Upstream activation extraction (neuron_analysis JSONs, ~80 GB) runs on HPC and is not included;
  scripts here consume those + the dictionaries.
- 20k results are being filled in model-by-model (qwen3_1b complete first); 400 & partial-scale
  results are complete for all 6.
