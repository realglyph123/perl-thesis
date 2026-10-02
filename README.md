# PERL: Prompt Evolution as a Prior for Reinforcement Learning

Thesis experiment code: GEPA prompt evolution (Stage 1) as the starting prompt for GRPO training (Stage 2) on Qwen3-4B, for tool-augmented multi-hop question answering on HotpotQA and MuSiQue.

Four conditions share one checkpoint and one retrieval environment:

| | Condition | Prompt | Weights |
|---|---|---|---|
| A | PERL (proposed) | GEPA-evolved | GRPO-trained |
| B | GEPA only | GEPA-evolved | unchanged |
| C | GRPO only | seed | GRPO-trained |
| D | Zero-shot baseline | seed | unchanged |

Evaluation: Joint EM / Joint F1 on a fixed test set, Wilcoxon signed-rank tests (PERL vs. each), plus sample and rollout counts.

## Setup

Requires Python 3.11 (`brew install python@3.11` on macOS).

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Data

Data is not committed. Everyone downloads the raw benchmarks from Hugging Face and regenerates the processed splits locally.

**1. Download the datasets** (~610 MB into `data/raw/`, run from the repo root after Setup):

```bash
./scripts/download_data.sh
```

This runs the two commands below. You can also run them yourself:

```bash
.venv/bin/hf download hotpotqa/hotpot_qa --repo-type dataset --include "distractor/*" --local-dir data/raw/hotpotqa
.venv/bin/hf download bdsaglam/musique --repo-type dataset --include "musique_ans_v1.0_*" --local-dir data/raw/musique
```

You should end up with:

```
data/raw/hotpotqa/distractor/train-00000-of-00002.parquet
data/raw/hotpotqa/distractor/train-00001-of-00002.parquet
data/raw/hotpotqa/distractor/validation-00000-of-00001.parquet
data/raw/musique/musique_ans_v1.0_train.jsonl
data/raw/musique/musique_ans_v1.0_dev.jsonl
```

No Hugging Face account or login is needed; both datasets are public.

**2. Build the processed splits** (~7 s):

```bash
.venv/bin/python -m perl.data.preprocess --seeds 0 1 2
```

Preprocessing is deterministic. Check that your files match everyone else's:

```bash
cd data/processed && shasum -a 256 -c ../SHA256SUMS
```

Output in `data/processed/`:

| File | Contents |
|---|---|
| `corpus.jsonl` | 255,600 unique paragraphs `{doc_id, title, text}` for the retrieval tool |
| `test.jsonl` | 3,898 held-out questions (fixed across seeds) |
| `seed{k}/train.jsonl` | 29,577 questions |
| `seed{k}/val.jsonl` | 8,450 questions |
| `stats.json` | counts and settings |

Question records: `{id, source, stratum, question, answer, supporting_facts: [doc_id, ...]}`

### Design decisions (differ from the manuscript draft)

- **Working dataset:** 20% of HotpotQA (distractor, stratified by type and level) + all of MuSiQue-Ans = 41,925 questions.
- **Test set = official dev splits** (20% of HotpotQA dev + MuSiQue-Ans dev). MuSiQue's dev set was built to avoid sub-question overlap with train, so a random re-split would leak. Only train/val (70:20) are re-shuffled per cross-validation seed.
- **Supporting facts are paragraph-level** and identified by `doc_id` (hash of title + text). MuSiQue has no sentence-level labels, and its titles repeat within a question.

### Removed fields (as in the manuscript, B.1.a)

HotpotQA's original type and difficulty fields and MuSiQue's answer aliases and answerability annotation are removed. Type/level and MuSiQue hop count are retained as `stratum` for stratification and dataset descriptives. Per Mark's instruction on October 2, 2026, answer scoring uses the canonical answer only; this overrides the sprint plan's alias requirement.

If your processed data predates the evaluation module, regenerate it to retain `stratum`, then verify the updated `data/SHA256SUMS`. Question membership, answers, split assignments, and the paragraph corpus are unchanged.

## Evaluation (Mark)

The harness imports the sprint interface:

```python
from perl.eval import score

metrics = score({"answer": "London", "cited": ["doc1", "doc2"]}, gold_record)
# ans_em, ans_f1, sp_em, sp_f1, joint_em, joint_f1 (all on the 0-1 scale)
```

Predictions are JSONL records with `id`, `answer`, and `cited` (paragraph `doc_id` values). Score a run against the corresponding validation or test split:

```bash
.venv/bin/python -m perl.eval.joint_metrics \
  --gold data/processed/test.jsonl \
  --predictions results/PERL_predictions.jsonl \
  --output results/PERL_scores.jsonl
```

Missing predictions score as empty and remain in the denominator; duplicate or unknown question IDs fail validation. Citation duplicates are ignored, and unknown cited paragraphs count as false positives.

After scoring all four conditions against the same examples, generate paired tests and performance tables:

```bash
.venv/bin/python -m perl.eval.stats \
  --condition PERL=results/PERL_scores.jsonl \
  --condition GEPA=results/GEPA_scores.jsonl \
  --condition GRPO=results/GRPO_scores.jsonl \
  --condition zero-shot=results/zero-shot_scores.jsonl \
  --output results/comparison.json
```

This produces JSON, a Markdown report, and CSV tables for per-example scores, mean/sample-SD aggregates, and statistical tests. IDs are aligned explicitly. The default is two-sided Wilcoxon with zero differences discarded, continuity correction for the normal approximation, and Holm correction over all six tests (three baselines times two metrics), at alpha=0.05. SD is across examples, not across training seeds; run each seed separately. Use `--metrics joint_f1` for a deliberately restricted single-metric family. The family must be selected before inspecting results.

Generate Chapter IV dataset descriptives:

```bash
.venv/bin/python -m perl.eval.descriptives --output-dir docs/evaluation
```

See [dataset tables](docs/evaluation/dataset_descriptives.md), [module handoff and conventions](docs/evaluation/README.md), and [Chapter IV draft](docs/evaluation/chapter_iv_draft.md). Model performance tables require actual harness predictions; generated dataset counts are not experimental performance results.

## Tests

```bash
.venv/bin/python -m pytest -q tests
```

## Layout

```
perl/data/preprocess.py   preprocessing module (Ch. IV B.1)
perl/eval/               scorer, paired statistics, dataset descriptives (Mark)
docs/evaluation/         dataset tables and Chapter IV draft
scripts/                  data download
tests/                    unit + output-consistency tests
```

Planned: `perl/retrieval/`, `perl/harness/`, `perl/conditions/`.

## Data sources

- HotpotQA — Yang et al. (2018), CC BY-SA 4.0, via [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa)
- MuSiQue — Trivedi et al. (2022), CC BY 4.0, via [bdsaglam/musique](https://huggingface.co/datasets/bdsaglam/musique)
