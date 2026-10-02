# Mark's Sprint 1 handoff

Implemented on October 2, 2026, against the Mark assignments and shared interface in `PERL_Sprint_1_Plan.pdf`, Chapter III G of `DS23_Thesis_Manuscript-2.pdf`, and Chapter IV B.3 of `DS23_Chap4.pdf`.

| Deliverable | Files | Validation |
|---|---|---|
| Joint evaluator (due Oct 2) | `perl/eval/joint_metrics.py`, `tests/test_joint_metrics.py` | Perfect, empty, partial, duplicate citations, categorical answers, canonical-only MuSiQue scoring, JSONL CLI |
| Paired statistics (due Oct 7) | `perl/eval/stats.py`, `tests/test_eval_stats.py` | Hand-calculated exact Wilcoxon and Holm cases, ties/zeros, ID alignment, six-test family, report exports |
| Dataset descriptives (due Oct 9) | `perl/eval/descriptives.py`, `tests/test_descriptives.py`, `dataset_descriptives.csv`, `dataset_descriptives.md` | Generated from local processed data for seeds 0/1/2 |
| Chapter IV module draft | `chapter_iv_draft.md` | Draft for Alfred to integrate into B.3; dataset paragraph for B.1 |

## Scoring conventions

`score(pred, gold)` returns exactly `ans_em`, `ans_f1`, `sp_em`, `sp_f1`, `joint_em`, and `joint_f1`. It requires a canonical gold answer and nonempty supporting `doc_id` list. Prediction keys may be omitted to represent a failed/empty prediction; malformed supplied types are rejected. Format reward remains the harness owner's responsibility.

Answer normalization follows [the official HotpotQA evaluator](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py): lowercase, remove ASCII punctuation, remove articles, collapse whitespace. F1 uses token multiset overlap. The categorical answers `yes`, `no`, and `noanswer` receive zero F1 when the normalized strings differ.

Evidence scoring uses sets of paragraph IDs. Joint precision is answer precision times evidence precision; joint recall is answer recall times evidence recall. Joint F1 is their harmonic mean; it is not the product of answer F1 and evidence F1. Joint EM is answer EM times evidence EM.

**Canonical answers only:** Mark explicitly instructed on October 2, 2026 that MuSiQue aliases must not be retained. Preprocessing excludes aliases and the scorer ignores an alias field even if supplied. This overrides the sprint plan's alias requirement.

**Empty normalization:** two actual held-out HotpotQA answers, `!!!` and `The The`, normalize to empty strings. Matching nonempty original strings receive answer EM=1, but answer/joint F1=0, matching the official scorer's zero-token-overlap rule. Empty/absent predictions always receive answer EM=0, including on these two records, to satisfy the sprint's empty-prediction requirement. No examples were removed.

## Statistical conventions

Conditions are keyed by example ID and must contain the same nonempty ID set. Score-file duplicate IDs fail loading. Each training seed is analyzed separately; do not stack repeated evaluations of the same test questions as independent observations. The supplied score files should already include missing predictions as zero scores through the scoring CLI.

Means and sample standard deviations (`ddof=1`) are across examples. SD is exported as null/undefined for a single example. All scores must be finite and in [0,1].

Wilcoxon is two-sided, discards zero differences, and uses SciPy 1.17.1's automatic p-value method. Continuity correction is enabled for the normal approximation, consistent with the Chapter III formula. Differences are rounded to 12 decimal places to prevent numerical artifacts from breaking ties. If every difference is zero, the module records W=0 and p=1 as an explicit convention rather than returning NaN. The output includes the total number of pairs and number of nonzero differences.

Holm-adjusted p-values use one family across all requested comparisons. With four conditions and both joint metrics, the family has six tests. This is a conservative implementation choice where the plan does not specify the family; Kernel and Alfred should review it before experimental analysis. `--metrics joint_f1` restricts the family to the three Joint F1 comparisons when deliberately chosen in advance. Alpha defaults to 0.05 and can be set with `--alpha`.

The signed-rank test assumes independent paired differences with a distribution symmetric about its location under the null. Binary scores or skewness alone do not establish these assumptions. The statistics code implements the requested analysis; the manuscript should accurately state its assumptions. [SciPy Wilcoxon documentation](https://docs.scipy.org/doc/scipy-1.17.1/reference/generated/scipy.stats.wilcoxon.html) describes ties, zeros, and p-value method selection.

## Data and integration

Processed records retain `stratum` to support the required source/stratum/split table. The new checksum manifest reflects this field addition. Removing only `stratum` from every regenerated question record reproduces the old question-file checksums exactly; the corpus checksum is unchanged. This confirms no question membership, answer, evidence, or split changes.

The descriptive tables repeat the fixed test counts within each seed's partition table. These repetitions are not additional questions. Counts match the processing metadata: 41,925 working questions, 255,600 paragraphs, and 3,898 held-out questions. HotpotQA official-dev records are all in hard strata, so easy/medium test counts are zero.

No actual model predictions are available in this workspace. The report CLI is ready to produce performance, per-example, and corrected-test tables once Kernel's harness provides them. No statistical significance or model-performance result is claimed. Sample/rollout logging and plateau detection are Alfred's assignments and remain outside this module.

The PDFs remain unchanged. The pre-existing empty root `eval/` files were left untouched. Changes are local and uncommitted on the existing `testing-and-eval` branch; submission should follow the sprint's one-branch/one-PR-per-task agreement, with Kernel reviewing and merging. A group-chat status draft, for Mark to send, is below; no message has been sent.

## Status draft

Done: canonical-answer Joint EM/F1 evaluator, paired Wilcoxon/Holm statistics and report exports, dataset descriptives, and Chapter IV module draft. Tests cover core cases and integration. Next: Kernel connects the evaluator to the harness; Alfred reviews and integrates the Chapter IV text. For review: six-test Holm family; MuSiQue aliases excluded per Mark's instruction. Actual performance analysis awaits harness predictions.

## Verification completed

- `python -m pytest -q tests`: 42 passed.
- `pip check`: no broken requirements.
- All eight processed-file hashes match `data/SHA256SUMS`.
- All 3,898 test references receive perfect answer/evidence/joint EM for gold predictions. Gold Joint F1 is 1 except for the two documented official normalization edge cases; empty predictions score zero on every record.
- Every processed question excludes `answer_aliases`.
- A CLI smoke check with 50 validation references and four synthetic prediction sets generated 50 paired rows, eight aggregate rows, six corrected tests, and all five report files. These were temporary integration inputs, not model outputs or thesis performance results.
