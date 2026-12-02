# Syntactic vs. Morphosyntactic Bootstrapping of Novel Verb Meanings in Pretrained Language Models (English vs. Romanian)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Benchmark Validation](https://img.shields.io/badge/validation-100%25%20PASS-brightgreen.svg)](scripts/validate_dataset.py)

This repository contains the official dataset generation pipeline, lexical and psycholinguistic resources, validation suites, and generated benchmark stimuli for evaluating **cross-lingual syntactic bootstrapping** in pretrained multilingual language models (English vs. Romanian).

---

## 1. Theoretical Background & Motivation

* **Theoretical Foundation:** Built upon Lila Gleitman's (1990) **Syntactic Bootstrapping Hypothesis**, which posits that structural frames constrain and guide fast-mapping of novel verb meanings during language acquisition.
* **Base Paper:** Zhu, McCoy & Frank (2026), *"The Structural Sources of Verb Meanings Revisited"* (*Open Mind*), which established that language models exploit sentence structure to infer verb meanings even when lexical cues are ambiguous.
* **The Cross-Lingual Dimension (English vs. Romanian):**
  * **English (Analytic, strict SVO word order, sparse inflectional morphology):** Argument structure relies heavily on linear order. Scrambling word order (`constituent_scrambled` or `word_scrambled`) breaks linear phrase structure and inverts or obscures semantic roles (e.g., reversing agent and patient in OVS).
  * **Romanian (Fusional/Synthetic, flexible word order, rich morphosyntax):** Thematic roles are redundantly encoded via morphological case inflections (Dative `-ei` / `-ului`), Differential Object Marking (`pe` + Accusative), clitic doubling (`l-a`, `i-a`), and complementizers/mood particles (`că` + indicative).
  * **Central Hypothesis:** In English, word-order scrambling severely degrades novel verb fast-mapping. In Romanian, rich morphosyntactic markers preserve thematic role assignment under constituent and word scrambling, and even partially under inflected bag-of-words (`bow_inflected`), degrading completely only when both syntax and inflectional suffixes are stripped (`bow_lemmatized`).

---

## 2. Repository Structure

```text
├── README.md                        # Project documentation and reproduction guide
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Standard ignore rules
├── configs/
│   ├── lexicon_en_ro.json           # Morphological paradigms, Wuggy B.3 pseudoverbs, controls, and noun sets
│   ├── models.json                  # Model registry for run_inference.py
│   └── templates_en_ro.json         # 48 parallel base items (24 EN + 24 RO), 4 shots/item, 2 eval pairs/item
├── plugins/
│   └── orthographic_romanian/       # Custom Romanian Wuggy language plugin (BaseLanguagePlugin)
│       ├── orthographic_romanian.py # Sub-syllabic vocalic nucleus & transition rules for Romanian
│       ├── build_romanian_lexicon.py# Wordfreq-based Romanian syllabifier (25,000 entries)
│       └── orthographic_romanian.txt# Syllabified Romanian lexicon for Wuggy BigramChain
├── scripts/
│   ├── generate_and_verify_pseudoverbs.py  # Wuggy candidate search + Zhu et al. (2026) Appendix B.3 filter
│   ├── verify_tokenization.py       # Subword tokenization inspector (live HF AutoTokenizer + offline fallback)
│   ├── generate_dataset.py          # Deterministic (seed=42) benchmark generator
│   ├── run_inference.py             # Role 2: log-prob scoring of any HF causal LM -> results/
│   ├── summarize_metrics.py         # Role 2: per-cell accuracies + 95% CIs -> results/*_metrics.csv
│   └── validate_dataset.py          # Automated QA, factorial balance, mirror symmetry, and B.3 audit suite
├── data/
│   ├── benchmark_main.jsonl         # Main novel-verb benchmark (15,840 rows: 10,560 4-shot + 5,280 1-shot)
│   ├── sanity_check.jsonl           # Real control verb ceiling dataset (2,112 rows)
│   ├── dataset_summary_stats.json   # Factorial summary statistics and cell counts
│   ├── pseudoverb_wuggy_audit.json  # Wuggy & Appendix B.3 audit report (legacy vs. certified v2.1 verbs)
│   └── tokenization_report.json     # Subword tokenization report across target multilingual models
├── notebooks/
│   └── run_inference_colab.ipynb    # Role 2: run the inference pipeline on Colab
└── results/                         # Role 2 outputs (see Section 7.4)
    ├── <model>/                     # per-trial *_scores.csv + run *_meta.json, per dataset
    ├── benchmark_main_metrics.csv
    └── sanity_check_metrics.csv
```

---

## 3. Experimental Design

### 3.1 Verb Classes

The benchmark evaluates fast-mapping across **3 distinct verb classes** (each paired with 10 Wuggy-generated pseudoverbs certified under Zhu, McCoy & Frank 2026 Appendix B.3, plus 2 real control verbs per language):

1. **`mental_epistemic` (Belief / Attitude):** Sentential complement frame.
   - *EN:* `NP1 [V_past] that NP2 [VP_past]` (*"The detective quafted that the witness lied."*)
   - *RO:* `NP1_nom a [V_part] că NP2_nom [VP_past]` (*"Detectivul a ognermat că martorul a mințit."*)
2. **`physical_ditransitive` (Physical Transfer of Possession):** Double-object / Dative frame.
   - *EN:* `NP1 [V_past] NP2_recipient NP3_theme` (*"The doctor quafted the assistant the folder."*)
   - *RO:* `NP1_nom i-a [V_part] NP2_dat NP3_acc` (*"Doctorul i-a ognermat asistentei dosarul."*)
3. **`physical_transitive_causative` (Physical Force / Impact on Animate Patient):** Transitive frame.
   - *EN:* `NP1 [V_past] NP2_patient` (*"The chef quafted the waiter."*)
   - *RO:* `NP1_nom l-a [V_part] pe NP2_acc` (*"Bucătarul l-a ognermat pe ospătar."*)

#### Wuggy Pseudoverb Generation & Appendix B.3 Filtering

All 10 English pseudoverbs (`quaft`, `squank`, `snisk`, `knimp`, `crirt`, `drurn`, `quond`, `clalt`, `glont`, `blemp`) and 10 Romanian pseudoverbs (`ognerma`, `oncina`, `indunta`, `meveta`, `favara`, `curdena`, `azacta`, `rezurda`, `strimpa`, `cunmula`) are generated via Wuggy (`orthographic_english` and our custom `plugins/orthographic_romanian` plugin) and pass all 5 rules of Zhu, McCoy & Frank (2026) Appendix B.3 across **all inflected forms**:
1. Not a real word (`CMUdict` / Romanian lexicon absent, `wordfreq` Zipf `< 1.5`).
2. Minimum Levenshtein distance `>= 2` from common words (`top 25k`) and no contiguous real-word substring of length `>= 5`.
3. Stem edit distance `>= 2` and past/participle edit distance `>= 3` from every real control verb.
4. Language-authentic phonotactics matching source verb stem lengths (`+-1` letter) via Wuggy BigramChain transitions.
5. Mutual uniqueness across all 10 selected stems and zero collision with benchmark nouns/verbs.

---

### 3.2 The 11 Experimental Conditions

Each template item provides exposure contexts constructed under 11 systematic structural and lexical manipulations (covering both domain-informative and domain-neutral nouns across syntactic perturbations):

| # | Condition | Linguistic Manipulation | English Example (`en`) | Romanian Example (`ro`) |
| :- | :--- | :--- | :--- | :--- |
| **1** | `syntax_rich_informative` | Intact canonical syntax + domain-specific nouns | *The doctor quafted the assistant the folder.* | *Doctorul i-a ognermat asistentei dosarul.* |
| **2** | `syntax_rich_ambiguous` | Intact canonical syntax + domain-general neutral nouns | *The person quafted the neighbor the object.* | *Persoana i-a ognermat vecinului obiectul.* |
| **3** | `cue_conflict` | Intact syntax of Class A + domain nouns from contrasting Class B | *The detective quafted the witness the alibi.* | *Detectivul i-a ognermat martorului alibiul.* |
| **4** | `constituent_scrambled` | Major constituents permuted (`OVS` / `VOS` / `OSV`) + informative nouns | *The assistant the folder quafted the doctor.* | *Asistentei dosarul i-a ognermat doctorul.* |
| **5** | `constituent_scrambled_ambiguous` | Major constituents permuted + domain-general neutral nouns | *The neighbor the object quafted the person.* | *Vecinului obiectul i-a ognermat persoana.* |
| **6** | `word_scrambled` | Words randomly shuffled within each sentence + informative nouns | *quafted doctor folder the the the assistant.* | *doctorul asistentei dosarul i-a ognermat.* |
| **7** | `word_scrambled_ambiguous` | Words randomly shuffled + domain-general neutral nouns | *quafted person object the the the neighbor.* | *persoana vecinului obiectul i-a ognermat.* |
| **8** | `bow_inflected` | Bag-of-words without function words; **inflections preserved** + informative nouns | *folder assistant doctor quafted.* | *asistentei doctorul dosarul ognermat.* |
| **9** | `bow_inflected_ambiguous` | Bag-of-words without function words; **inflections preserved** + neutral nouns | *object neighbor person quafted.* | *vecinului persoana obiectul ognermat.* |
| **10** | `bow_lemmatized` | Bag-of-words with all words converted to **dictionary lemmas** + informative nouns | *folder assistant doctor quaft.* | *asistentă doctor dosar ognerma.* |
| **11** | `bow_lemmatized_ambiguous` | Bag-of-words with all words converted to **dictionary lemmas** + neutral nouns | *object neighbor person quaft.* | *vecin persoană obiect ognerma.* |

> **Note on Ablation Controls:**
> 1. In `scripts/generate_dataset.py`, `bow_inflected*` and `bow_lemmatized*` share the exact same deterministic word-index permutation for every shot, isolating morphological suffixes from word-order variance.
> 2. Pairing every structural ablation (`constituent_scrambled`, `word_scrambled`, `bow_inflected`, `bow_lemmatized`) with an `_ambiguous` neutral-noun counterpart decouples pure syntactic/morphological bootstrapping from lexical co-occurrence shortcuts.

---

### 3.3 Evaluation Tasks & Symmetric Mirror Design

Each trial presents the language model with an in-context exposure text (`context_text`) followed by a binary forced-choice evaluation between a valid continuation (`target_valid`) and a foil (`target_invalid`). All 24 base items per language are organized into **12 exact symmetric mirror pairs** (`4` per class contrast: Mental↔Ditransitive, Mental↔Transitive, Ditransitive↔Transitive), where every `(target_valid, target_invalid)` pair is counterbalanced by its exact reversed swap `(target_invalid, target_valid)` across classes — mathematically guaranteeing a **50.0% no-context chance baseline** on `benchmark_main.jsonl`:

1. **`semantic_forced_choice` (Verb-Anchored Semantic Paraphrase):** Explicitly binds the target verb lemma (`to {verb_lemma} means ...` / `a {verb_lemma} înseamnă ...`) to its semantic class while sharing identical prefixes within each minimal pair and avoiding real control-verb stems.
   - *Valid (EN):* *"In this context, to quaft means to pass or dispatch a concrete item to someone else."*
   - *Foil (EN):* *"In this context, to quaft means to hold a firm view that something is true."*
2. **`held_out_frame` (Syntactic Generalization):** Tests structural generalization to an unseen tense/mood/alternation (e.g., prepositional dative in EN, varied tense/polarity/word order in RO) using domain-neutral participants and identical prefixes + subjects across both targets.
   - *Valid (EN, Prepositional Dative):* *"Yesterday, the traveler quafted a spare coin to the cousin."*
   - *Foil (EN, Epistemic Complement):* *"Yesterday, the traveler quafted that the shop closed early."*

---

## 4. Dataset Schema & Statistics

### 4.1 Schema Specification (14 Fields)

Every line in `data/benchmark_main.jsonl` and `data/sanity_check.jsonl` is a JSON object with the following fields:

```json
{
  "trial_id": "ro_physical_ditransitive_item01_word_scrambled_v01_n01_s4_semantic",
  "language": "ro",
  "verb_mode": "pseudoverb",
  "verb_class": "physical_ditransitive",
  "template_id": "item_01",
  "condition": "word_scrambled",
  "num_shots": 4,
  "verb_lemma": "ognerma",
  "verb_surface": "ognermat",
  "noun_set_id": "info_01",
  "eval_type": "semantic_forced_choice",
  "context_text": "doctorul asistentei dosarul i-a ognermat. i-a chirurgul ognermat infirmierei fișa...",
  "target_valid": "În acest context, a ognerma înseamnă a transmite un obiect concret către o altă persoană.",
  "target_invalid": "În acest context, a ognerma înseamnă a avea convingerea fermă că un lucru este adevărat."
}
```

### 4.2 Benchmark Splits

* **`data/benchmark_main.jsonl` (15,840 rows total):**
  * `language`: 7,920 `en` rows, 7,920 `ro` rows (perfectly balanced).
  * `verb_class`: 5,280 rows per verb class.
  * `condition`: 1,440 rows per experimental condition (`11` conditions total).
  * `eval_type`: 7,920 `semantic_forced_choice` rows, 7,920 `held_out_frame` rows.
  * `num_shots`: 10,560 rows in `4-shot` (10 instantiations), 5,280 rows in `1-shot` (5 instantiations).
  * Factorial coverage: 132 orthogonal cells (`2 languages × 3 classes × 11 conditions × 2 eval types`), each containing exactly 120 trials.
  * Symmetric mirror counterbalancing: all 24 base items per language form 12 exact mirror pairs across the 3 classes, guaranteeing a **50.0% no-context chance baseline**.
* **`data/sanity_check.jsonl` (2,112 rows total):**
  * Uses 2 real control verbs per class (e.g., `think`/`crede`, `give`/`oferi`, `push`/`împinge`) in 4-shot contexts to verify ceiling baseline performance before evaluating pseudoverbs.

---

## 5. Quickstart & Reproduction Pipeline

### 5.1 Environment Setup

```bash
git clone https://github.com/C-Luca/Syntactic-Bootstrapping_en_ro.git
cd Syntactic-Bootstrapping_en_ro
pip install -r requirements.txt
```

### 5.2 Reproducing the Benchmark Datasets

```bash
# 0. Build Romanian Wuggy lexicon & generate/verify pseudoverbs (already committed in lexicon_en_ro.json)
python plugins/orthographic_romanian/build_romanian_lexicon.py
python scripts/generate_and_verify_pseudoverbs.py

# 1. Deterministically generate data/benchmark_main.jsonl and data/sanity_check.jsonl
python scripts/generate_dataset.py

# 2. Inspect pseudoverb subword tokenization across target LLM tokenizers
python scripts/verify_tokenization.py

# 3. Execute the automated QA verification suite (verifies 100% test passage + Appendix B.3 audit)
python scripts/validate_dataset.py
```

---

## 6. Evaluation Protocol (For Downstream Modeling)

To score an autoregressive language model on the benchmark:

1. For each trial, construct the candidate prompt sequences:
   $$\text{seq}_{\text{valid}} = \text{context\_text} + \text{" "} + \text{target\_valid}$$
   $$\text{seq}_{\text{invalid}} = \text{context\_text} + \text{" "} + \text{target\_invalid}$$
2. Compute the conditional log-probability of target tokens given the context:
   $$\log P(\text{target} \mid \text{context}) = \sum_{t=1}^{T} \log P(y_t \mid \text{context}, y_{<t})$$
3. Compute length-normalized and pointwise mutual information (PMI) scores to control for token-length and unconditional baseline priors:
   $$\text{score}_{\text{norm}} = \frac{1}{T} \sum_{t=1}^{T} \log P(y_t \mid \text{context}, y_{<t})$$
   $$\text{PMI}(\text{target}; \text{context}) = \log P(\text{target} \mid \text{context}) - \log P(\text{target} \mid \varnothing)$$
4. Accuracy is scored as binary correct when $\text{score}(\text{target\_valid}) > \text{score}(\text{target\_invalid})$. Because `benchmark_main.jsonl` uses exact mirror-pair counterbalancing across classes, no-context baseline accuracy ($\varnothing$) is guaranteed to equal $50.0\%$.

---

## 7. Modeling & Inference (Role 2)

### 7.1 Models

All models are **base (pretrained) checkpoints** listed in [`configs/models.json`](configs/models.json): three families, each run at a small and a large size.

| Key | HF id | Params | Precision | Romanian in training |
|---|---|---|---|---|
| `eurollm-1.7b` | `utter-project/EuroLLM-1.7B` | 1.7B | fp32 | Explicit target language (35 languages, all EU) |
| `eurollm-9b` | `utter-project/EuroLLM-9B-2512` | 9.2B | bf16 | Same as above |
| `salamandra-2b` | `BSC-LT/salamandra-2b` | 2.3B | fp32 | Explicit target language (35 European languages, balanced sampling) |
| `salamandra-7b` | `BSC-LT/salamandra-7b` | 7.8B | bf16 | Same as above |
| `qwen3.5-2b` | `Qwen/Qwen3.5-2B-Base` | 2.3B | fp32 | Broad multilingual mix, English/Chinese dominant (contrast family) |
| `qwen3.5-9b` | `Qwen/Qwen3.5-9B-Base` | 9.7B | bf16 | Same as above |

The exact model revision (commit hash) of every run is recorded in its `_meta.json`.

### 7.2 Running

```bash
python scripts/run_inference.py --model eurollm-1.7b --data data/sanity_check.jsonl
python scripts/run_inference.py --model eurollm-1.7b --data data/benchmark_main.jsonl
python scripts/run_inference.py --model eurollm-9b --dtype bfloat16 --data data/benchmark_main.jsonl
python scripts/summarize_metrics.py                 # -> results/benchmark_main_metrics.csv
python scripts/summarize_metrics.py --dataset sanity_check
```

`--model` takes a key from `configs/models.json` or any Hugging Face id. Use `--limit 40` for a quick smoke test. On Colab, use [`notebooks/run_inference_colab.ipynb`](notebooks/run_inference_colab.ipynb).

Our runs used an RTX 5060 Laptop GPU (8 GB); layers that do not fit on the GPU are kept in CPU RAM automatically. Runtime per model on `benchmark_main`: ~20–30 min for the 2B models, ~45–110 min for the 7–9B models.

### 7.3 Method

* **Scores.** For each candidate target $t$: $\text{lp\_sum} = \log P(t \mid \text{context})$, $\text{lp\_mean} = \text{lp\_sum}/T$, and the no-context score $\log P(t)$. $\text{PMI} = \log P(t\mid\text{context}) - \log P(t)$ is how much the context raised the target's probability. A trial is correct when the valid target beats the invalid one.
* **Prefix.** Every sequence starts with the model's BOS token (`<|endoftext|>` for Qwen, which has no BOS), so the no-context score is conditioned on something.
* **Target tokens.** The string `context_text + " " + target` is tokenized once and split at the boundary by character offsets, and the no-context baseline scores exactly the same token ids. For all models and all trials, the split decodes back to the original strings.
* **Which accuracy to report.** Since dataset v2.0.0, mirror pairs make the no-context accuracy exactly 0.500 on `benchmark_main` (our runs confirm this). `correct_pmi` is still the most sensitive score, because it removes each target's a-priori probability trial by trial, while mirror pairs only cancel it on average. The sanity set uses real verbs and cannot be mirrored, so its raw accuracy still includes some prior.
* **Precision.** The 2B models run in exact fp32. The 7–9B models need ~31–39 GB in fp32 and were run in bf16; in a 300-trial check, bf16 flipped 1–3% of decisions relative to fp32.
* **Checks.** Scores match an independent `labels=` cross-entropy computation exactly, and batched scoring matches one-at-a-time scoring in fp32.

### 7.4 Output files

**Per-trial scores:** `results/<model>/<dataset>_scores.csv`, one row per trial: the 11 metadata columns of the input (`trial_id` … `eval_type`) plus:

| Column | Meaning |
|---|---|
| `model`, `model_hf_id` | Model key / HF id |
| `n_tok_valid`, `n_tok_invalid` | Number of target tokens |
| `lp_{valid,invalid}_sum` | $\sum \log P(\text{target}\mid\text{context})$ |
| `lp_{valid,invalid}_mean` | Same, divided by token count |
| `null_{valid,invalid}_sum` | $\sum \log P(\text{target})$ with no context |
| `pmi_{valid,invalid}` | `lp_sum - null_sum` |
| `correct_sum`, `correct_mean`, `correct_pmi` | 1 if valid > invalid under that score |
| `null_correct_sum`, `null_correct_mean` | Same decision with no context (the a-priori bias) |

**Run metadata:** `results/<model>/<dataset>_meta.json` records the model revision, precision, a SHA-256 of the data file, the repo commit, library versions, device and runtime.

**Metrics:** `results/<dataset>_metrics.csv` (from `scripts/summarize_metrics.py`) has one row per model × language × eval_type × condition × num_shots, plus pooled `all` levels, with n, every accuracy above and 95% Wilson confidence intervals. To load every model's per-trial scores at once: `from summarize_metrics import load_scores; df = load_scores("benchmark_main")` (run from `scripts/`).

**Dataset version:** results were produced on dataset **v2.1.0** (Wuggy-certified pseudoverbs). `sanity_check.jsonl` has not changed since v2.0.0. Re-running the 2B models and EuroLLM-9B on v2.1.0 (Salamandra-7B and Qwen3.5-9B were only run on v2.1.0) changed overall `correct_pmi` by at most ±0.02 relative to v2.0.0.

---

## 8. License & Acknowledgments

This benchmark is released under the [MIT License](LICENSE).  
Theoretical framework inspired by Gleitman (1990) and Zhu, McCoy & Frank (2026).
