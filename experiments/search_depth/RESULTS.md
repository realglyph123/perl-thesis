# Search-depth A/B: results (depth1, 2026-10-04)

3 arms × 60 GRPO steps (120 questions, 600 rollouts each), 1 seed, A100 80 GB, manuscript GRPO
(ε = 0.2, per-sequence loss, β = 0.04), same questions in the same order. Code: `perl/train`,
launched with `modal run --detach experiments/dapo_ablation/app.py::depth`. Cost (Modal billing): $2.14.

| Arm | Reward | Temperature |
|---|---|---|
| current | decision 3 (joint_f1 + 0.05 ans_f1 + 0.1 evidence_recall) | 0.7 |
| productive | + 0.2 × productive searches per gold paragraph | 0.7 |
| productive_t1 | + 0.2 × productive searches per gold paragraph | 1.0 |

| By quarter of training | current | productive | productive_t1 |
|---|---|---|---|
| Searches per rollout | 0.87 → 0.91 → 0.94 → 0.99 | 0.87 → 0.92 → 0.96 → 1.10 | 0.87 → 0.89 → 0.87 → 0.96 |
| Productive searches per rollout | 0.67 → 0.81 → 0.84 → 0.87 | 0.69 → 0.83 → 0.83 → 0.93 | 0.69 → 0.81 → 0.84 → 0.86 |

| First third → last third | current | productive | productive_t1 |
|---|---|---|---|
| Joint F1 (training rollouts) | 0.048 → 0.092 | 0.046 → 0.092 | 0.043 → 0.096 |
| Answer F1 | 0.086 → 0.170 | 0.087 → 0.169 | 0.085 → 0.171 |
| Evidence recall | 0.36 → 0.46 | 0.37 → 0.47 | 0.36 → 0.46 |
| Policy entropy | 0.112 → 0.121 | 0.110 → 0.106 | 0.161 → 0.166 |
| Groups with no learning signal | 0.53 → 0.55 | 0.50 → 0.55 | 0.53 → 0.48 |

Findings:
1. No arm learned deep search in 60 steps. Searches per rollout stayed near 1 everywhere; the
   productive-search term reached 1.10 in the last quarter against 0.99 for the current reward, a
   difference within what one seed and ~160 rollouts per quarter can resolve.
2. Temperature 1.0 raised entropy (0.16 vs 0.11) but not searching: more varied text, not more searches.
3. Answer quality improved equally in all arms (Joint F1 ≈ 0.05 → 0.09), so the extra term did not hurt.
4. The bottleneck is exploration: the policy rarely tries a second search, so reward shaping has little
   to reinforce within this horizon. This matches the offline pool (8% of rollouts searched twice).

Limits: one seed, 60 steps, training-rollout metrics only.
