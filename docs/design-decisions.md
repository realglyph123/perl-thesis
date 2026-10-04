# Design decisions

Agreed 2026-10-04. These fix the agent loop shared by all four conditions (zero-shot, GEPA, GRPO, PERL). Changing any of them needs Kernel and Alfred's sign-off.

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

[`perl/harness/prompts/seed.txt`](../perl/harness/prompts/seed.txt) is the system prompt. Minimal and generic, as the manuscript says: it describes the task and the output format, with no strategy hints. It is the fixed prompt for zero-shot (D) and GRPO-only (C), and the starting prompt GEPA evolves in B and in PERL's Stage 1. GEPA evolves only this text; the tool definition stays fixed.

## 3. GRPO reward

Reward = Joint F1 from `perl.eval.score()`, the same metric used for evaluation. There is no separate format reward; malformed output already scores 0. This matches the manuscript: a rule-based reward comparing the response to the gold answer and supporting facts (Ch. IV B.2.c), computed from the task's evaluation metrics (Ch. III C.5).

Risk to check: Joint F1 is 0 unless both the answer and the citations overlap with gold, so early rewards may be sparse. If most groups of G rollouts all score 0 in the zero-shot or smoke-test runs, GRPO gets no learning signal and this decision is revisited.

## 4. Search limit

At most 6 searches per rollout, top-k = 8 per search. Six searches of about 900 tokens each give roughly 6–7k tokens per rollout at most. After the 6th search, any further tool call gets the response `Search limit reached. Give your final answer now.`

The limit is above MuSiQue's maximum of 4 hops, leaving room for retries. GPU cost scales with the searches actually used, so GRPO steps must be sized to the $300 Modal budget with this in mind.

## 5. Model checkpoint

[`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), the non-thinking variant, for all four conditions. It produces no `<think>` blocks; any reasoning appears as free text in its turns, as in ReAct. Its native tool calling is used for search (decision 1). Recommended sampling: temperature 0.7, top-p 0.8, top-k 20; requires vLLM ≥ 0.8.5 and transformers ≥ 4.51. For local tests on a Mac, `mlx-community/Qwen3-4B-Instruct-2507-4bit` is the same model quantized to 4 bits.

The manuscript names the model as both "Qwen3-4B" and "Qwen3-4B-Instruct" (Ch. III C.3, C.5; Appendix A). This checkpoint matches the specific mentions. Avoid `Qwen/Qwen3-4B`, a hybrid model with thinking mode on by default, which adds long reasoning traces and GPU cost per rollout.

Manuscript follow-up: use the full name "Qwen3-4B-Instruct-2507" once in Ch. III and state that thinking mode is not used.
