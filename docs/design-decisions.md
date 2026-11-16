# Design decisions

Agreed 2026-10-04. These fix the agent loop shared by all four conditions (zero-shot, GEPA, GRPO, PERL). Kernel approves changes (relaying Alfred's input); no separate formal sign-off.

## 1. Output format and tool call

Search uses the model's native tool calling (its chat template's `<tool_call>` / `<tool_response>` format). The final answer uses plain tags.

| Element | Written by | Purpose |
|---|---|---|
| System prompt | harness | The seed prompt (or GEPA's evolved prompt) |
| `search` tool definition | harness | Declared in the system prompt by the chat template; fixed across conditions |
| `<tool_call>{"name": "search", "arguments": {"query": "…"}}</tool_call>` | model | Calls the retriever, then ends the assistant turn |
| `<tool_response> … </tool_response>` | harness | Top-8 BM25 paragraphs for that query, sent as a tool message |
| `<answer> … </answer>` | model | Short final answer |
| `<cite> id, id </cite>` | model | Supporting paragraphs, as raw `doc_id`s |

The tool definition is in [`perl/harness/prompts/search_tool.json`](../perl/harness/prompts/search_tool.json). The question is the user message. A rollout looks like this (chat-template tokens shortened):

```
system:    {seed prompt} + search tool definition
user:      Who led the military expedition in the province that borders Zhejiang to the south?
assistant: I need the province south of Zhejiang first.
           <tool_call>
           {"name": "search", "arguments": {"query": "province bordering Zhejiang to the south"}}
           </tool_call>
tool:      [3f9a1c0be2d47a81] Fujian
           Fujian is a province on the southeastern coast of China...
           [a07c55e19d3b2f60] Chen Zheng
           ...
assistant: ...
           <answer> Chen Zheng </answer>
           <cite> 3f9a1c0be2d47a81, a07c55e19d3b2f60 </cite>
```

Tool responses:
- Each paragraph is `[doc_id] Title` on one line, then its text.
- Paragraph text over 200 words is truncated with "…" (p99 is 240 words; the longest is 1,381).
- A paragraph already shown earlier in the same rollout is shown as `[doc_id] Title (shown above)` to save context.
- A search with no hits returns `No results.`

Episode flow and parsing:
- An assistant turn containing tool calls is answered with one tool response per call, and generation continues.
- An assistant turn without a tool call ends the episode. The last `<answer>` and the last `<cite>` in that turn count. IDs in `<cite>` are split on commas or whitespace.
- A tool call that is not valid JSON, names another tool, or lacks a string `query` gets the response `Error: invalid search call.` and counts toward the search limit.
- Cited IDs are scored as written, including IDs that were never retrieved; these lower supporting-fact precision. The harness logs the share of such invalid citations, so copy errors from raw IDs are visible in the zero-shot run.
- No `<answer>` in the final turn means answer `""` and no citations, which scores 0.
- Reasoning is free text in the assistant turns, as in ReAct.

For GRPO, the retrieved-token mask covers the tool-response tokens.

## 2. Seed prompt

[`perl/harness/prompts/seed.txt`](../perl/harness/prompts/seed.txt) is the system prompt. Revised 2026-10-04 to a generic **deep-research agent** prompt: research the question iteratively (search, read, search again for what is still missing) until there is evidence for every part of the answer, then give a short answer and the supporting paragraph IDs. It stays generic, as the manuscript says: no dataset-specific hints. It is the fixed prompt for zero-shot (D) and GRPO-only (C), and the starting prompt GEPA evolves in B and in PERL's Stage 1. GEPA evolves only this text; the tool definition stays fixed. The `search` tool description is aligned with it ("Each call runs one query; call it again with new queries to gather more evidence") and is identical in the harness (`search_tool.json`) and in training (the `SearchEnv.search` docstring), enforced by a test.

Why: with the first, minimal seed prompt the model rarely searched more than once, and GRPO with a search-depth reward term did not change that in 60 steps (`experiments/dapo_ablation/RESULTS.md`). The deep-research framing changed it directly. Same 50 validation questions, greedy, 4-bit model on a Mac:

| | First seed prompt | Deep-research seed prompt |
|---|---|---|
| Searches per question | 0.74 | 1.44 |
| Questions with 2+ searches | 2 | 23 |
| Answered without searching | 15 | 3 |
| Citations of never-retrieved IDs | 19 of 99 | 5 of 110 |
| Answer F1 / citation F1 | 0.122 / 0.259 | 0.173 / 0.309 |
| Joint F1 | 0.047 | 0.059 |

Trade-off: a stronger seed raises the zero-shot and GRPO-only baselines and narrows the gap GEPA can close; it applies equally to all conditions. The reward-sparsity and reward-search numbers in decision 3 were measured with the first seed prompt.

## 3. GRPO reward and dynamic sampling

Revised 2026-10-04 after the reward-sparsity check and an offline reward search (below).

```
reward = joint_f1 + 0.05 * answer_f1 + 0.1 * evidence_recall
```

- `joint_f1`, `answer_f1`: from `perl.eval.score()`, the evaluation metrics, against the gold answer and supporting facts.
- `evidence_recall`: share of the gold supporting paragraphs that appeared in any of the rollout's search results, cited or not.
- No format reward. Malformed output (no `<answer>`) scores 0 on `joint_f1` and `answer_f1`; it keeps any `evidence_recall` it earned by searching.
- Implemented in `perl/reward.py`; the same function is used by Condition C (GRPO only) and PERL's Stage 2.

The two small terms act as tie-breakers. GRPO compares rollouts only within a group and normalizes by the group's spread, so a 0.05–0.1 bonus separates rollouts that all score `joint_f1` = 0, while staying too small to override a real `joint_f1` difference.

**Dynamic sampling (DAPO, Yu et al., 2025).** A group whose G rollouts all get the same reward gives GRPO no gradient. Such groups are dropped from the training batch and replaced with groups for new questions until the batch is full (in verl: `algorithm.filter_groups`, on the reward). Applies identically to Conditions C and A. **Every generated rollout counts toward the rollout totals in the efficiency table, including the dropped ones.**

**Policy optimization: GRPO as in the manuscript, plus dynamic sampling only.** Decided 2026-10-04.
- GRPO objective as written in the manuscript (Shao et al., 2024): one clip range ε = 0.2, per-sequence loss normalization (TRL `loss_type="grpo"`), KL penalty kept (β > 0; value set with the hyperparameters).
- From DAPO, only dynamic sampling is adopted. **Not adopted:** clip-higher (decoupled ε_low/ε_high), token-level loss aggregation, overlong reward shaping, and removing the KL penalty. Ch. III should say "GRPO with DAPO's dynamic sampling", not "DAPO".
- Evidence: a 4-arm ablation (manuscript GRPO / + clip-higher / + token-level loss / + both; 60 steps each, 1 seed; branch `exp/dapo-ablation`, `experiments/dapo_ablation/RESULTS.md`). Clipping triggered on only 0.1–0.2% of tokens in every arm, and the upper bound that clip-higher relaxes on under 0.1%; entropy did not collapse in any arm; all arms roughly doubled Joint F1 on training rollouts (≈0.05 → 0.09–0.12) and did not separate. With LoRA at lr 1e-5 and 2 updates per batch, the policy moves too little per step for these components to act.
- Revisit if the final configuration takes many more updates per generation batch or a much higher learning rate, where clipping starts to bind.

### Evidence: why this reward

Seed prompt, 4-bit model on a Mac, temperature 0.7, G = 5. A group is *learnable* if its 5 rewards are not all equal.

| Check | Questions | Learnable groups |
|---|---|---|
| Joint F1 only, first check | 50 | 30% |
| Joint F1 only, reward-search pool | 150 | 31% |
| + 0.05 answer F1 | 150 | 47% |
| **+ 0.05 answer F1 + 0.1 evidence recall (chosen)** | 150 | **53%** |

Search: 375 weightings of `joint_f1 + a·answer_f1 + b·citation_f1 + c·evidence_recall + d·format`, tuned on 75 questions and confirmed on the other 75 (`scripts/reward_search.py`). The chosen reward never ranked a rollout above one with higher `joint_f1` (0 inversions on both halves). Synthetic exploits (cite every retrieved paragraph, cite nothing, stuff retrieved titles into the answer) raised the reward without raising `joint_f1` for 0.1% of rollouts.

Rejected: citation-F1 and format bonuses. Both let "cite every retrieved paragraph" raise the reward without improving `joint_f1` (up to 3.5% of rollouts), an exploit GRPO would learn. Weights of 0.2 or more on answer F1 added no learnable groups and started preferring lower `joint_f1` (2–3% inversions).

Limits: an offline proxy on 150 questions; it shows the reward gives a correctly directed signal, not that training improves. `evidence_recall` rewards searching, which may raise searches and GPU cost per rollout; the 6-search cap bounds it. **First check in Sprint 2:** a short GRPO run comparing this reward with Joint F1 alone.

Manuscript follow-up:
- Ch. IV B.2.c (rule-based reward compared against the gold answer and supporting facts) holds as written.
- Ch. III C.5 says rewards are "computed from the task's evaluation metrics". Add that the reward is Joint F1 plus two small terms, answer F1 and the recall of gold supporting paragraphs among retrieved results, and that groups with uniform rewards are resampled (DAPO dynamic sampling, already in the references).

## 4. Search limit

At most 6 searches per rollout, top-k = 8 per search. Six searches of about 900 tokens each give roughly 6–7k tokens per rollout at most. After the 6th search, any further tool call gets the response `Search limit reached. Give your final answer now.`

The limit is above MuSiQue's maximum of 4 hops, leaving room for retries. GPU cost scales with the searches actually used, so GRPO steps must be sized to the $300 Modal budget with this in mind.

## 5. Model checkpoint

[`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), the non-thinking variant, for all four conditions. It produces no `<think>` blocks; any reasoning appears as free text in its turns, as in ReAct. Its native tool calling is used for search (decision 1). Recommended sampling: temperature 0.7, top-p 0.8, top-k 20; requires vLLM ≥ 0.8.5 and transformers ≥ 4.51. For local tests on a Mac, `mlx-community/Qwen3-4B-Instruct-2507-4bit` is the same model quantized to 4 bits.

The manuscript names the model as both "Qwen3-4B" and "Qwen3-4B-Instruct" (Ch. III C.3, C.5; Appendix A). This checkpoint matches the specific mentions. Avoid `Qwen/Qwen3-4B`, a hybrid model with thinking mode on by default, which adds long reasoning traces and GPU cost per rollout.

Manuscript follow-up: use the full name "Qwen3-4B-Instruct-2507" once in Ch. III and state that thinking mode is not used.

## 6. Training runs on Modal: preemption and checkpointing

Noted 2026-10-04. Not yet implemented; **required before the Sprint 2 GRPO runs.**

- **GPU containers can be preempted at any time.** Modal then reruns the function from the start with the same input. GPU functions cannot be made non-preemptible: Modal's `nonpreemptible` option covers only CPU and memory.
- **Observed:** in the DAPO-component ablation (4 arms × 60 steps on A100s), one arm was preempted at step 24 and restarted from step 1, losing about 9 minutes of GPU time (~$0.30). A multi-hour GRPO run without checkpoints would lose everything.
- **Requirement:** GRPO runs save a checkpoint to a Modal volume every ~10 steps (LoRA adapter, optimizer, learning-rate schedule, RNG state, step counter; ~330 MB, keep only the latest) and resume from the latest checkpoint on start, skipping questions already seen so the data order is unchanged. A preemption then costs at most ~10 steps plus ~2 minutes of startup.
- **Launch detached** (`modal run --detach`), so a run survives the launching client disconnecting. An earlier attempt without `--detach` was stopped when the client exited.
- **Write metrics every step** to the volume, so partial runs keep their data. Analysis must allow repeated step numbers from restarts.
