# Training plan: hyperparameters and budget

Proposed 2026-10-05 for Kernel and Alfred's sign-off (the Ch. III hyperparameters, overdue since Oct 2). Values marked *measured* come from the Modal runs of Oct 4–5 (`experiments/dapo_ablation/RESULTS.md` on branch `exp/dapo-ablation`); *projected* values are estimates to be checked by the first full run.

## 1. Training stack

**TRL `GRPOTrainer`** (environment-based tool calling) with LoRA and vLLM colocated on one **A100 80 GB** on Modal, replacing the sprint plan's verl/Search-R1. TRL already runs our `search` tool through the model's chat template, the decision-3 reward and manuscript GRPO; all Oct 4–5 training runs used it. verl would have to be set up from scratch. Gaps TRL leaves to us: dynamic sampling, checkpoint/resume, periodic validation (section 5).

## 2. GRPO hyperparameters (Conditions C and A, Stage 2)

| Setting | Proposed | Basis |
|---|---|---|
| Model | Qwen3-4B-Instruct-2507, bf16 | Decision 5 |
| LoRA | rank 16, alpha 32, all linear layers, dropout 0 | Used in every test run; trained stably |
| Learning rate | 1e-5, linear decay to 0, no warmup | Tested; KL stayed ≈0.002 after 60 steps, so the policy moves slowly |
| Objective | GRPO as in the manuscript: ε = 0.2, per-sequence loss, KL β = 0.04 | Decision 3; β from Shao et al. (2024) |
| Group size G | 5 | Tested; ~50% of groups carry signal (*measured*) |
| Questions per optimizer step | **8** (40 kept rollouts) | Tests used 2: noisy updates and an underused GPU |
| Generation round | 16 questions × 5 = 80 rollouts, 2 optimizer steps per round | Same 2 updates per round as tested |
| Dynamic sampling | Drop groups with uniform reward; refill to 8 informative groups per step, at most 3 extra generation rounds per step | Decision 3 |
| Max steps | **500** (≈4,000 questions kept, 14% of the training split) | Training Joint F1 still rising at step 60 (0.09 → 0.16, *measured*); the plateau rule stops earlier |
| Sampling (training) | temperature 0.7, top-p 0.8, top-k 20 | Model card; temperature 1.0 gave no extra search depth (*measured*) |
| Completion length | **No cap.** TRL needs a number, so it is set to the model's own context limit (262,144 tokens) and never binds. Rollouts are bounded only by decisions 1 and 4 (6 searches, 8 paragraphs each, 200 words per paragraph), ≈15k tokens at most | The test runs' 2,048-token cap cut off 1.7% of deep-seed rollouts before they answered (*measured*) |
| vLLM | colocated, no sleep mode, max model length 262,144 (the model's limit) | A full-length sequence needs ≈38 GB of KV cache, so vLLM gets ~0.6 of the 80 GB; to verify in the first run. If it does not fit, use the largest length that does (≥32k, still far above the ≈15k rollout maximum). Test runs peaked at 48.6 GB (*measured*) |
| Checkpoints | every 10 steps to the `perl-runs` volume, resume on restart | Decision 6 (preemption) |
| Seeds | 3 cross-validation seeds (0, 1, 2) | Manuscript; see budget gate below |

## 3. Validation, plateau and rollout counting (efficiency table, due Oct 6)

- **Validation set:** 200 fixed questions from each seed's validation split, disjoint from GEPA's Pareto set; greedy decoding.
- **Check:** every 50 steps, plus step 0.
- **Plateau:** validation Joint F1 does not improve by ≥ 0.005 over the best so far for 3 consecutive checks (150 steps). The run stops; the reported model is the best checkpoint.
- **Rollout counting:** every generated rollout counts, including groups dropped by dynamic sampling and validation rollouts reported separately. For the efficiency table: rollouts and training questions consumed **up to the best checkpoint**. PERL reports Stage 1 (GEPA) and Stage 2 (GRPO) separately and summed.

## 4. GEPA (Condition B, and PERL Stage 1)

| Setting | Proposed | Basis |
|---|---|---|
| Starting prompt | Deep-research seed prompt | Decision 2 |
| Pareto set | 300 questions from the seed's validation split | Sprint plan |
| Feedback set | Training split (minibatches of 3 questions per reflection) | Manuscript C.4 |
| Rollout budget | **6,000 policy-model rollouts per run**, including Pareto-set scoring | ≈15–20 candidates scored on 300 questions; ~7× fewer than one GRPO run, in line with GEPA's sample-efficiency claim |
| Reflection model | GPT-6 Luna (sprint plan) | API cost billed separately from Modal |
| Runs | 1 per seed; PERL Stage 1 reuses Condition B's prompt for that seed | Decided earlier |
| Inference | `VLLMBackend` on an L4 | Working (*measured* $0.16 per 500 questions) |

## 5. Engineering needed before the first full run

1. Dynamic sampling in the TRL loop (filter and refill), counting every generated rollout.
2. Checkpoint every 10 steps and resume (decision 6).
3. Validation callback: every 50 steps, best-checkpoint tracking, plateau stop.
4. Move the training code from `exp/dapo-ablation` into a reviewed PR; use Mark's `perl.eval` once merged instead of the vendored copy.

## 6. Budget (Modal; $300 cap)

*Measured* rates: $0.0012–0.0013 per training rollout on an A100 at 10 rollouts per step (startup included); $0.0003 per evaluation question on an L4.

| Item | Count | Projected cost |
|---|---|---|
| Spent so far (Oct 4–5, all tests) | — | $8.37 (*measured*) |
| GRPO full run | 6 (C and A × 3 seeds); ≤500 steps; ~40k generated rollouts each with dynamic sampling | $30–50 each → **$180–300** at the 500-step cap |
| GEPA inference | 3 runs × 6,000 rollouts | ~$6 |
| Final test evaluation | 10 configurations (D once; B, C, A × 3 seeds) × 3,898 questions | ~$12 |
| Validation checks during GRPO | included above | — |
| Debugging and smoke tests | — | ~$20 |
| **Total** | | **~$225–345** |

The upper end exceeds $300 only if every run uses all 500 steps. **Gate after the first full run** (Condition C, seed 0): re-project from its measured cost and plateau step, then choose one of: keep 3 seeds; lower max steps to the observed plateau + 150; or 2 seeds for GRPO conditions. Larger batches should also cost less per rollout than the tests did, which the first run will measure.

## 7. Open questions for sign-off

- TRL instead of verl (section 1).
- Learning rate: keep 1e-5, or test 2e-5 in the first run, since the policy moved little in 60 steps.
- G = 5 vs 8: 8 gives more groups with signal but 60% more rollouts per question.
- GEPA reflection model and its API budget (not covered by the $300 Modal cap).

Manuscript follow-up (Ch. III C.4, C.5): replace "finalized during implementation" with the values in sections 2–4.
