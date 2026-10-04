# DAPO-component ablation: results (run2, 2026-10-04)

4 arms × 60 GRPO steps (120 training questions, 600 rollouts each), 1 seed, A100 80 GB with colocated vLLM.
Shared: Qwen3-4B-Instruct-2507, LoRA r=16, G=5, β=0.04, lr 1e-5, seed prompt, decision-3 reward,
2 optimizer steps per generation round, same questions in the same order. The `both` arm was preempted at
step 24 and rerun from step 1; only its complete second attempt is analyzed.

Cost (Modal billing): $3.53 for this run; $4.55 for the whole experiment including smoke tests and a lost
first run.

| Metric, first third → last third of training | baseline (manuscript GRPO) | clip-higher | token-level loss | both |
|---|---|---|---|---|
| Tokens clipped, any bound (mean over all steps) | 0.14% | 0.11% | 0.19% | 0.14% |
| Tokens clipped at the upper bound (mean) | 0.06% | 0.06% | 0.09% | 0.06% |
| Policy entropy | 0.107 → 0.098 | 0.109 → 0.116 | 0.115 → 0.123 | 0.110 → 0.115 |
| KL to the base model | 0.003 → 0.004 | 0.001 → 0.003 | 0.001 → 0.003 | 0.002 → 0.001 |
| Groups with no learning signal | 0.53 → 0.63 | 0.50 → 0.58 | 0.53 → 0.43 | 0.53 → 0.43 |
| Joint F1 (training rollouts) | 0.045 → 0.118 | 0.051 → 0.092 | 0.054 → 0.104 | 0.050 → 0.088 |
| Answer F1 | 0.090 → 0.193 | 0.094 → 0.171 | 0.098 → 0.191 | 0.091 → 0.158 |
| Evidence recall | 0.36 → 0.50 | 0.36 → 0.47 | 0.37 → 0.45 | 0.36 → 0.45 |
| Searches per rollout | 0.93 → 0.99 | 0.93 → 1.01 | 0.99 → 0.92 | 0.93 → 0.92 |

Findings:
1. Clipping almost never triggers: 0.1–0.2% of tokens in every arm, and the upper bound that clip-higher
   relaxes is hit by under 0.1%. At this learning rate and 2 updates per batch, clip-higher has almost
   nothing to act on.
2. No entropy collapse in any arm over 60 steps, so the problem clip-higher addresses does not appear here.
3. All arms learn: Joint F1 on training rollouts roughly doubles (≈0.05 → 0.09–0.12), with answer F1 and
   evidence recall rising. The arms do not separate beyond what one seed and 60 steps can resolve.
4. About half of all groups have no learning signal, matching the offline estimate (53% learnable), which
   supports dynamic sampling.

Limits: one seed, 60 steps, metrics on training rollouts (not held-out validation).

Run: `modal run --detach experiments/dapo_ablation/app.py::ablation --gpu a100 --max-steps 60 --minutes 20 --tag run2`;
analysis: `python experiments/dapo_ablation/analyze.py runs/dapo-ablation/run2`.

# Search-depth A/B: results (depth1, 2026-10-04)

3 arms × 60 steps, 1 seed, A100, manuscript GRPO, same questions in the same order. Cost (Modal billing): $2.14.

| First third → last third | current reward | + 0.2 × productive searches | same, temperature 1.0 |
|---|---|---|---|
| Searches per rollout | 0.94 → 0.95 | 0.95 → 1.03 | 0.92 → 0.92 |
| Productive searches per rollout | 0.76 → 0.85 | 0.79 → 0.88 | 0.77 → 0.84 |
| Joint F1 (training rollouts) | 0.048 → 0.092 | 0.046 → 0.092 | 0.043 → 0.096 |
| Evidence recall | 0.36 → 0.46 | 0.37 → 0.47 | 0.36 → 0.46 |
| Policy entropy | 0.112 → 0.121 | 0.110 → 0.106 | 0.161 → 0.166 |
| KL to the base model | 0.003 → 0.001 | 0.001 → 0.004 | 0.001 → 0.002 |

Findings:
1. Neither the productive-search term nor temperature 1.0 made the model search more within 60 steps; all arms stay near one search per rollout. Per-round search counts move together across arms (same questions), so they track the questions, not the reward.
2. Temperature 1.0 raised entropy (0.16 vs 0.11) without producing more searches.
3. Joint F1 roughly doubled in every arm, as in the first ablation.
4. The policy barely moves in 60 steps (KL ≈ 0.001–0.004). Rollouts with 2+ searches are rare (≈8% offline), so there is little deep-search behavior for any reward to reinforce at this scale.

# GRPO from the deep-research seed prompt: search-depth A/B (depth2-deepseed, 2026-10-05)

2 arms × 60 steps, 1 seed, A100, manuscript GRPO, deep-research seed prompt (decision 2). Cost (Modal billing): $1.47.

| First third → last third | current reward | + 0.2 × productive searches |
|---|---|---|
| Joint F1 (training rollouts) | 0.091 → 0.159 | 0.092 → 0.113 |
| Answer F1 | 0.168 → 0.258 | 0.173 → 0.175 |
| Evidence recall | 0.48 → 0.55 | 0.47 → 0.54 |
| Searches per rollout | 1.20 → 1.14 | 1.17 → 1.13 |
| Productive searches per rollout | 0.92 → 1.00 | 0.91 → 0.98 |
| Model tokens per rollout | 121 → 100 | 123 → 107 |
| Groups with no learning signal | 0.55 → 0.48 | 0.58 → 0.55 |

Findings:
1. The deep-research seed starts training higher than the first seed (Joint F1 ≈0.09 vs ≈0.05 on training rollouts) and with more searches (≈1.2 vs ≈0.9).
2. With the current reward, Joint F1 on training rollouts rose 0.09 → 0.16 in 60 steps, mostly through answer F1 (0.17 → 0.26) as answers got shorter (121 → 100 model tokens), plus evidence recall.
3. The productive-search term again did not raise searches; that arm also improved less (Joint F1 0.09 → 0.11), within what one seed cannot separate.
4. Search depth is set by the prompt, not moved by GRPO within 60 steps. The productive-search term stays off (decision 3 unchanged).
