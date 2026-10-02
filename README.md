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

Question records: `{id, source, question, answer, supporting_facts: [doc_id, ...]}`

### Design decisions (differ from the manuscript draft)

- **Working dataset:** 20% of HotpotQA (distractor, stratified by type and level) + all of MuSiQue-Ans = 41,925 questions.
- **Test set = official dev splits** (20% of HotpotQA dev + MuSiQue-Ans dev). MuSiQue's dev set was built to avoid sub-question overlap with train, so a random re-split would leak. Only train/val (70:20) are re-shuffled per cross-validation seed.
- **Supporting facts are paragraph-level** and identified by `doc_id` (hash of title + text). MuSiQue has no sentence-level labels, and its titles repeat within a question.

### Removed fields (as in the manuscript, B.1.a)

HotpotQA's question type and difficulty labels and MuSiQue's answer aliases and answerability annotation are removed. Type/level and MuSiQue hop count are used internally to stratify sampling and splitting, but are not written to the output. MuSiQue hop count can still be read from the `id` (e.g. `musique_2hop__...`) for per-hop analysis.

## Retrieval

Build the BM25 index once after preprocessing (~30 s, ~230 MB in `data/index/bm25/`):

```bash
.venv/bin/python -m perl.retrieval
```

```python
from perl.retrieval import Retriever

retriever = Retriever.load()                  # data/index/bm25
hits = retriever.search("Who directed Ghosts of Mississippi?", k=8)
# [{"doc_id": ..., "title": ..., "text": ..., "score": ...}, ...] best first
```

Paragraphs are indexed as title + text, lowercased, with English stopwords removed and Snowball stemming. A search returns only paragraphs that share a term with the query, so it can return fewer than `k` hits, or none.

## Tests

```bash
.venv/bin/python -m pytest -q tests
```

## Layout

```
perl/data/preprocess.py   preprocessing module (Ch. IV B.1)
perl/retrieval/           BM25 retrieval tool
scripts/                  data download
tests/                    unit + output-consistency tests
```

Planned: `perl/harness/`, `perl/eval/`, `perl/conditions/`.

## Data sources

- HotpotQA — Yang et al. (2018), CC BY-SA 4.0, via [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa)
- MuSiQue — Trivedi et al. (2022), CC BY 4.0, via [bdsaglam/musique](https://huggingface.co/datasets/bdsaglam/musique)
