# Open decisions

Updated 2026-10-05. Decisions waiting on Kernel and Alfred. Kernel's call is final; tick a box when you've agreed, and move the item to `docs/design-decisions.md` once it is settled. Settled decisions 1–6 (format, seed prompt, reward and GRPO configuration, search limit, model, Modal checkpointing) are already in `design-decisions.md`.

The training plan these refer to is `docs/training-plan.md` in [PR #5](https://github.com/realglyph123/perl-thesis/pull/5).

## Needed before the first full GRPO run

| # | Decision | Options | Recommendation | Kernel | Alfred |
|---|---|---|---|---|---|
| 1 | Training stack | TRL `GRPOTrainer` / verl (Search-R1), as in the sprint plan | **TRL.** All Oct 4–5 training runs used it with our tool, reward and Modal setup; verl would start from scratch | [ ] | [ ] |
| 2 | Approve the training plan values (PR #5) | As proposed / with changes | LoRA r16, manuscript GRPO (ε 0.2, β 0.04), 8 questions × G per step, ≤500 steps, plateau rule, no completion-length cap | [ ] | [ ] |
| 3 | Learning rate | 1e-5 (tested) / 2e-5 | **1e-5** for the first run; the policy moved little in 60 steps (KL ≈ 0.002), so revisit if the first run is slow to improve | [ ] | [ ] |
| 4 | Group size G | 5 (tested) / 8 | **5.** About half of groups carry signal; 8 costs 60% more rollouts per question | [ ] | [ ] |
| 5 | Training-loop logging | Alfred's `perl/tracking` `RunLog` (branch `tracking`) / the per-step logging in the training code (`exp/dapo-ablation`) | Keep one. The per-step log already records every TRL metric and survives preemption; `RunLog` could become the rollout counter for the efficiency table | [ ] | [ ] |
| 6 | Modal workspace and budget | Kernel's personal workspace (current: volumes `perl-data`, `perl-hf-cache`, `perl-runs`) / a shared team workspace | Decide who pays and whether the $300 cap still holds; spend so far is $8.37 (measured) | [ ] | [ ] |

## Needed before GEPA

| # | Decision | Options | Recommendation | Kernel | Alfred |
|---|---|---|---|---|---|
| 7 | GEPA reflection model | GPT-6 Luna (sprint plan) / another model | Pick one and state in the manuscript that reflections come from a different model than Qwen3-4B | [ ] | [ ] |
| 8 | Reflection-model API budget | Amount, separate from the Modal cap | Size from the GEPA rollout budget (6,000 rollouts per run, 3 runs) once the model is chosen | [ ] | [ ] |

## Evaluation and reporting

| # | Decision | Options | Recommendation | Kernel | Alfred |
|---|---|---|---|---|---|
| 9 | Official Condition D run | Now / after PR #4 merges (deep-research seed prompt on `main`) | **After PR #4 merges**, so the test set is run once with the final seed prompt (~$1.20) | [ ] | [ ] |
| 10 | Oracle-retrieval reference | Add / skip | **Add.** Same model given the gold paragraphs, on the test set (~$1); a ceiling that separates retrieval from reasoning errors when presenting low absolute scores | [ ] | [ ] |
| 11 | Ch. IV score breakdown | Joint EM/F1 only / plus components | **Plus components:** answer containment, answer F1, citation F1, evidence recall, searches, by dataset and hop count. Shows whether gains come from research or only from shorter answers | [ ] | [ ] |

## Decided later, from data

| # | Decision | When |
|---|---|---|
| 12 | Number of seeds (3 or 2) and the step cap | Budget gate after the first full run (Condition C, seed 0), from its measured cost and plateau step |

## Direction given; needs doing, not deciding

- **Mark's `stratum` change:** the manuscript (B.1.a) removes type/difficulty labels, so `preprocess.py` keeps them out of the output. His descriptives read them from the raw files or the question IDs; then he opens a PR.
- **Harness per-turn token cap** (`MAX_TURN_TOKENS = 1024`): remove, per the no-cap rule.

## Schedule

- **Final results due Oct 20–24** (set by Kernel, 2026-10-05). The phase-by-phase schedule is in the [PERL Sprint 1 Plan](https://claude.ai/code/artifact/d154ce37-0b7b-4874-975e-2ddb621f8f25): close Sprint 1 Oct 5–6, training infrastructure Oct 6–9, GEPA pipeline Oct 6–10, first full GRPO run and budget gate Oct 10–11, GEPA runs Oct 11–13, remaining GRPO runs Oct 12–17, final evaluation Oct 17–19, results Oct 20–24.
- Decisions 1–8 are needed by Oct 6–9 to keep that schedule.
