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

## 7. GEPA reflection model

Decided 2026-10-19 by Kernel. **GPT-6 Luna** through the OpenAI API (as in the sprint plan) writes GEPA's reflective mutations. The policy being optimized stays Qwen3-4B-Instruct-2507; only the reflection step uses the larger model, as in Agrawal et al. (2025). The API model name is a setting (`--reflection-model`, default `gpt-6-luna`) and is checked against the API before each run loads the policy model. The key comes from `OPENAI_API_KEY` (a Modal secret on Modal) and is never stored in the repository.

Manuscript follow-up: Ch. III C.4 should name the reflection model and say that reflections come from a different model than the policy.

## 8. Reflection API budget

Decided 2026-10-19 (Kernel asked Claude to set it). **$30 in total**, separate from the Modal budget: 3 GEPA runs (one per seed) × an **$8 hard cap per run**, plus $6 for smoke tests and debugging.

- **Rates budgeted:** $0.20 per 1M input tokens and $1.00 per 1M output tokens, the higher of the published figures. Third-party price lists give $0.10 / $0.50; OpenAI's own page was not checked.
- **Enforced in code** (`perl/gepa/reflection.py`): the cost of every call is computed from the token usage in its response, and the running total is saved after each call, so a resumed run keeps counting. Once a run reaches $8, GEPA proposes no new candidates. The run ends with the best candidate so far and logs `stop_reason: reflection_cost_cap`. A call made at or over the cap raises instead of reaching the API.
- **Expected spend:** 6,000 rollouts with minibatches of 3 and a 300-question Pareto set give about 250–900 reflection calls. The smoke test measured about 2k input and 800 output tokens per call, or $0.0012 a call, so a full run should cost about $0.30–1.10. The cap guards against runaway output. With parallel proposals, the cap is checked before each batch of 4 calls, so a run can end at most 3 calls (under $0.01) past $8.
- Set a matching hard limit in the OpenAI dashboard as a second guard.

## 9. Cross-validation seeds

Decided 2026-10-19 by Kernel. **One cross-validation seed (seed 0) for Conditions A, B and C**; seeds 1–2 run only if time and budget allow. This differs from the manuscript's 3 seeds, so Ch. III needs updating. The code keeps the seed as a parameter. With one GEPA run, decision 8's $30 leaves room: the run is still capped at $8.

## GEPA settings as implemented (Condition B and PERL Stage 1)

The values come from `docs/training-plan.md` section 4. The code is in `perl/gepa/`; it runs on Modal with `experiments/gepa/app.py`.

- **Candidate:** the system prompt only, starting from `perl/harness/prompts/seed.txt`. The `search` tool definition stays fixed (decision 2).
- **Retrieval tool:** the same as every other condition (manuscript assumption 2), chosen by `PERL_RETRIEVER` via `perl.retrieval.load_retriever()`. The Modal app defaults to `hybrid-jev`, Kernel's choice for all four conditions (2026-10-20). Jev spend is capped at $5 per attempt (`PERL_JEV_MAX_COST`); a 6,000-rollout run makes about 7,000 searches, about $1.40 projected. If any Jev search is capped or fails, it silently keeps the plain hybrid order, so the run stops with an error instead of mixing two retrievers. Resuming with a different retriever is refused. `summary.json` records the retriever settings and the attempt's Jev stats.
- **Score:** the GRPO reward (decision 3), per question, on greedy rollouts of the shared agent loop. GEPA and GRPO therefore optimize the same quantity. Joint F1 is logged for every candidate as well.
- **Feedback set:** the seed's whole training split, minibatches of 3, epoch-shuffled with the cross-validation seed.
- **Pareto set and GRPO validation set** (`perl/data/splits.py`, agreed with the GRPO work): read `data/processed/seed{S}/val.jsonl` in file order and take `random.Random(S).sample(records, 500)`. The first 300 are the Pareto set and the next 200 GRPO's validation set. The two never overlap; a test checks this. For seed 0 this is the same 500 questions as the deep-research seed's evaluation (Joint F1 0.172).
- **Rollout budget:** 6,000 policy rollouts per run. Every rollout counts: scoring the seed on the Pareto set, both minibatch evaluations of each iteration (parent and child), and Pareto scoring of accepted candidates. An iteration starts only if its worst case still fits (2 × 3 rollouts per proposal × 4 proposals + 300), so a run never exceeds the budget. `summary.json` reports `rollouts` for the efficiency table, and `rollouts_generated`, which adds any rollouts lost to a preemption.
- **Reflection feedback per rollout:** the question; the agent's turns verbatim, with search results shortened to `[doc_id] Title` lines and gold paragraphs marked; the final answer and citations; the gold answer and the gold paragraphs (retrieved or not); and the reward split into joint F1, answer F1 and evidence recall, plus exact match, citation F1, searches used and invented citations. The reflection prompt (`REFLECTION_TEMPLATE` in `perl/gepa/optimize.py`) adapts GEPA's default prompt to this task. It asks for strategies that generalize and no facts about particular questions.
- **Parallel proposals** (Kernel, 2026-10-19): each iteration makes 4 proposals (GEPA's `IndependentSampling(4)`). Each has its own Pareto-selected parent and its own minibatch. Minibatches advance 4 per iteration, so none is reused within an epoch of the training split (GEPA's own sampler advanced one per iteration, so consecutive iterations shared 3 of their 4). All their rollouts run in one vLLM batch, and their reflection calls run in parallel. The best improving proposal, if any, is scored on the Pareto set (`BestImprovement`). Each proposal still costs the same 6 rollouts as in classic GEPA. The GPU no longer idles on 3-question batches and on the reflection API, so a run takes about a third of the time and a third of the Modal cost. Trade-off: proposals in one iteration don't see each other's results, and a second improving proposal in the same iteration is dropped. `--proposals 1` gives classic one-at-a-time GEPA.
- **Selection and output:** Pareto-based parent selection (GEPA default) and merge turned on. A mutation is accepted only if its minibatch reward sum beats its parent's by **at least 0.01**. GEPA's default is any strict gain, but greedy vLLM rollouts are not batch-invariant: the seed scored 0.184 and 0.195 on the same 30 questions in two runs. Without the margin, noise-level gains such as 0.158 → 0.159 would each spend 300 rollouts on Pareto scoring. The output is the candidate with the highest mean Pareto score at termination (C.4), written as `best_prompt.txt`, together with every candidate's scores and the rollouts used.
- **Preemption:** GEPA saves its state every iteration, and a restarted run resumes from it. The volume is committed after every state save and every reflection batch, so the spend ledger survives. The seed's Pareto scoring is reused, not repeated. A rerun into the same output folder with a different seed, Pareto set, minibatch size or proposal count is refused.
- **Reflection failures:** GEPA logs a failed reflection call and keeps going, still spending rollouts. The run stops after 3 iterations in a row whose reflection calls all failed. Empty or incomplete replies count as failures. A batch in which one call fails keeps the replies already paid for.

Manuscript follow-ups:
- **Merge:** C.4 says GEPA uses reflective mutation "and system-aware merging". Merge combines modules from different lineages, so with a single module (the system prompt) it never produces a candidate. It is turned on, but in practice the search is reflective mutation only.
- **Admission rule:** B.2.b says a candidate is admitted to the pool "if it improves on its parent" on the Pareto set and is otherwise discarded. GEPA (library and paper) does it differently: a mutation must first beat its parent on the feedback minibatch; it is then scored on the Pareto set and always kept in the pool, where Pareto selection decides whether it is used again. The code follows GEPA.
- **Pareto set:** Ch. I (Fig. 1.3 text) splits the training data 50/50 into Pareto and feedback sets. C.4 and B.2.b use the validation split as the Pareto set; the code follows C.4.
