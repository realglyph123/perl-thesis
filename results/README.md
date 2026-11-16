# PERL final results (seed 0)

Final test results for the four thesis conditions on Qwen3.5-4B, with the training logs behind them. Everything here was copied from `runs/` on Kernel's machine on Nov 17, 2026; `SOURCES.txt` maps each folder to its original run.

The full write-up (results, significance, error analysis, Chapter IV tables and figures) is the team doc: https://claude.ai/artifact/S6VAXktUDjcg2nv9TQWJNH

## Test results

All 3,898 held-out test questions (1,481 HotpotQA, 2,417 MuSiQue), greedy decoding, scores on a 0 to 100 scale.

| Condition | What it is | Model tested | Joint F1 | Joint EM |
| --- | --- | --- | ---: | ---: |
| D, zero-shot | seed prompt, no training | base model | 5.8 | 2.8 |
| B, GEPA only | GEPA-evolved prompt, no training | base model | 31.9 | 11.0 |
| A, PERL | GEPA prompt, then GRPO | step 10 (best validation) | 43.9 | 25.9 |
| C, GRPO only | seed prompt, then GRPO with the same recipe as A | step 20 (best validation) | 50.1 | 31.6 |

All six pairwise differences on Joint F1 and Joint EM are significant (two-sided Wilcoxon signed-rank, Holm-corrected within the families B − D, C − D, C − B and A − D, A − B, A − C). A − C is −6.1 Joint F1 (95% CI −7.1 to −5.2, Holm p 1.4 × 10⁻³²).

## What is in this folder

| Path | Contents |
| --- | --- |
| `test/A`, `test/B`, `test/C`, `test/D` | `predictions.jsonl` (one answer and its cited paragraph IDs per test question) and `summary.json` (mean scores, finish reasons, searches, settings) |
| `stats.json` | Means for all six metrics overall and per dataset, and every pairwise difference with its 95% bootstrap CI and Holm p |
| `errors.json` | Error analysis: outcome counts, behaviour, scores by question type, A vs C outcome changes, examples |
| `training/A`, `training/C` | GRPO runs: `validation.json` (every 3-step check on 200 validation questions), `log.jsonl` (per-step training metrics), `summary.json`, `run_config.json` |
| `gepa` | The GEPA run behind B and A: `summary.json`, every candidate prompt and its Pareto scores (`candidates.json`), reflection usage, and the final prompt (`best_prompt.txt`) |

## Training at a glance

| | A, PERL | C, GRPO only |
| --- | ---: | ---: |
| Starting prompt | `gepa/best_prompt.txt` | the seed prompt (`perl/harness/prompts/seed.txt`) |
| GEPA rollouts before GRPO | 5,832 | 0 |
| Best checkpoint (validation Joint F1) | step 10 (56.1) | step 20 (59.0) |
| GRPO rollouts to best checkpoint | 3,032 | 7,024 |
| How training ended | plateau rule at step 18 | 20-step cap, still improving |

Both runs used the same recipe: LoRA rank 32, learning rate 4e-5, 32 questions × 8 rollouts per step, reward v2 (Joint F1 + 0.05 × answer F1 + 0.1 × evidence recall, evidence credit only when the episode answers, −0.1 for running out of turns), no KL penalty, replies ending at `</cite>`, and a check every 3 steps with a stop after 3 checks without a 0.005 gain.

The trained checkpoints live on Tinker (Kernel's account):

- A: `tinker://06101fd3-ff3b-5187-8d35-61edb9bbd452:train:0/sampler_weights/val-step-10`
- C: `tinker://b8b009e4-4441-5bf3-b0df-12125d133b77:train:0/sampler_weights/val-step-20`

## Reproducing the statistics

The gold answers come from `data/processed/test.jsonl` (regenerate with `scripts/download_data.sh` and `python -m perl.data.preprocess`). From the repository root, with a Python that has numpy and scipy:

```bash
python experiments/final_stats/final_stats.py --out /tmp/stats.json D=results/test/D B=results/test/B C=results/test/C A=results/test/A
```

The error analysis (`experiments/final_stats/error_analysis.py`) also needs the full traces, which are too large to commit (55 to 79 MB per condition); ask Kernel for them.
