# Chapter IV draft: Mark's evaluator and statistics module

Draft for Alfred to integrate. Based on the implemented module and the supplied DS23 documents; this describes implementation and dataset counts, not completed training outcomes.

## B.1: Dataset descriptives paragraph and table

The working dataset contains 41,925 questions: 19,570 from the stratified 20% sample of HotpotQA and 22,355 from MuSiQue-Ans. Each cross-validation seed assigns 29,577 questions to training and 8,450 to validation. A fixed test set of 3,898 questions comprises 1,481 sampled HotpotQA official-development questions and 2,417 MuSiQue-Ans official-development questions. Train and validation memberships vary across seeds 0, 1, and 2, while their stratified counts and the test set remain fixed. Supporting evidence is represented by paragraph IDs in a shared corpus of 255,600 unique paragraphs. The processed format retains a stratum field identifying HotpotQA question type and difficulty or the MuSiQue decomposition category, enabling descriptive reporting without changing the splits. MuSiQue answer aliases are excluded, and evaluation uses the canonical answer only.

| Source | Training | Validation | Test | Working total |
|---|---:|---:|---:|---:|
| HotpotQA | 14,069 | 4,020 | 1,481 | 19,570 |
| MuSiQue-Ans | 15,508 | 4,430 | 2,417 | 22,355 |
| Total | 29,577 | 8,450 | 3,898 | 41,925 |

Counts apply separately to every cross-validation seed; the fixed test set is counted once. Full stratum tables are in `dataset_descriptives.md` and `dataset_descriptives.csv`.

## B.3.a: Evaluation and Analysis Input

The evaluator accepts a processed gold record and a prediction containing a final answer and cited paragraph IDs. Batch evaluation additionally requires the example ID for each prediction so that predictions can be matched to the appropriate gold question. Predictions from all experimental conditions are scored against the same question set within each training seed. Missing predictions remain in the evaluation denominator and receive zero scores; duplicate or unknown question IDs are rejected to prevent silent loss or incorrect pairing.

## B.3.b: Evaluation and Analysis Process

Answer Exact Match and token F1 follow the normalization procedure of the official HotpotQA evaluator (Yang et al., 2018): convert text to lowercase, remove ASCII punctuation and the articles “a,” “an,” and “the,” and collapse whitespace. Exact Match compares the normalized canonical answer and prediction. Token F1 is calculated from multiset token overlap. Mismatched categorical answers, including “yes,” “no,” and “noanswer,” receive zero token F1. MuSiQue is evaluated against its canonical answer, without alias matching, following the project's selected preprocessing policy.

Supporting-fact Exact Match compares the predicted and gold sets of paragraph IDs. Supporting-fact precision and recall are determined by the overlap of these sets; duplicate citations have no additional effect, while incorrect citations reduce precision. Joint Exact Match is the product of answer Exact Match and supporting-fact Exact Match. Joint precision is answer precision multiplied by supporting-fact precision, and joint recall is answer recall multiplied by supporting-fact recall. Joint F1 is the harmonic mean of joint precision and joint recall. These metrics are computed for each example before aggregation.

For each seed, PERL is compared with GEPA-only, GRPO-only, and the zero-shot condition using two-sided Wilcoxon signed-rank tests on paired per-example scores. Zero differences are discarded, tied absolute differences receive average ranks through SciPy, and the normal approximation uses continuity correction. The implementation treats an all-zero difference vector as W=0 and p=1. Holm correction is applied to a family of six comparisons covering the three baselines and the two joint metrics, with a significance threshold of 0.05. The family definition is an implementation convention for review before analysis. Question IDs are aligned explicitly, and repeated seed evaluations are analyzed separately. The signed-rank procedure assumes independent paired differences with a distribution symmetric about its location under the null; the binary or skewed nature of scores alone does not guarantee these assumptions.

## B.3.c: Evaluation and Analysis Output

The module exports per-example scores for each condition, aggregate means and sample standard deviations across questions, and pairwise test statistics with both raw and Holm-adjusted p-values. Scores are reported on a zero-to-one scale. The standard deviation describes variation across evaluated questions and is distinct from variation across training seeds. Outputs are available in machine-readable JSON and CSV and in Markdown tables for inspection and manuscript integration. Dataset descriptives are generated separately from the processed question files by source, stratum, and split.

## Integration notes for Alfred (not manuscript prose)

- No actual condition predictions have been generated by Mark's module; performance and significance results await the agent harness. The 50-question baseline belongs to Kernel's assignment.
- The statistics default treats all six comparisons as one Holm family. Review the chosen family with Kernel before evaluating experimental outcomes.
- The latest instruction from Mark excludes MuSiQue aliases, overriding pages 4 and 5 of the sprint plan. Update any manuscript claim that promises alias matching.
- Two held-out HotpotQA canonical answers (`!!!` and `The The`) normalize to empty text. Matching them yields EM=1 but F1=0 under the official overlap rule. Document this metric edge case if describing an evaluator sanity check; empty predictions always receive answer EM=0.
- Retaining `stratum` requires regenerating local processed files and using the updated checksum manifest. All other question content, split membership, and corpus content were verified unchanged.
- Sample counts, rollout counts, and plateau detection remain in the tracking module owned by Alfred; this draft does not claim those components have been implemented.
