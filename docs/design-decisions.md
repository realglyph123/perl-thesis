# Design decisions

Agreed 2026-10-04. These fix the agent loop shared by all four conditions (zero-shot, GEPA, GRPO, PERL). Changing any of them needs Kernel and Alfred's sign-off.

## 1. Output format and tags

| Tag | Written by | Purpose |
|---|---|---|
| `<search> query </search>` | model | Calls the retriever |
| `<information> … </information>` | harness | Top-8 BM25 paragraphs for that query |
| `<answer> … </answer>` | model | Short final answer |
| `<cite> id, id </cite>` | model | Supporting paragraphs, as raw `doc_id`s |

Paragraphs are shown with their raw `doc_id`:

```
<information>
[3f9a1c0be2d47a81] Fujian
Fujian is a province on the southeastern coast of China...
[a07c55e19d3b2f60] Chen Zheng
...
</information>
```

- Paragraph text over 200 words is truncated with "…" (p99 is 240 words; the longest is 1,381).
- A paragraph already shown earlier in the same rollout is shown as `[doc_id] Title (shown above)` to save context.
- Reasoning between tags is free-form.

Parsing:
- The last `<answer>` and the last `<cite>` count. IDs in `<cite>` are split on commas or whitespace.
- Cited IDs are scored as written, including IDs that were never retrieved; these lower supporting-fact precision. The harness logs the share of such invalid citations, so copy errors from raw IDs are visible in the zero-shot run.
- No `<answer>` means answer `""` and no citations, which scores 0.

## 2. Seed prompt

[`perl/harness/prompts/seed.txt`](../perl/harness/prompts/seed.txt). Minimal and generic, as the manuscript says: it describes the tools and the output format, with no strategy hints. It is the fixed prompt for zero-shot (D) and GRPO-only (C), and the starting prompt GEPA evolves in B and in PERL's Stage 1.

## 3. GRPO reward

Reward = Joint F1 from `perl.eval.score()`, the same metric used for evaluation. There is no separate format reward; malformed output already scores 0. This matches the manuscript: a rule-based reward comparing the response to the gold answer and supporting facts (Ch. IV B.2.c), computed from the task's evaluation metrics (Ch. III C.5).

Risk to check: Joint F1 is 0 unless both the answer and the citations overlap with gold, so early rewards may be sparse. If most groups of G rollouts all score 0 in the zero-shot or smoke-test runs, GRPO gets no learning signal and this decision is revisited.

## 4. Search limit

At most 6 searches per rollout, top-k = 8 per search. Six searches of about 900 tokens each give roughly 6–7k tokens per rollout at most. After the 6th search, a further `<search>` returns `<information>Search limit reached. Give your final answer now.</information>`.

The limit is above MuSiQue's maximum of 4 hops, leaving room for retries. GPU cost scales with the searches actually used, so GRPO steps must be sized to the $300 Modal budget with this in mind.

## 5. Model checkpoint

[`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), the non-thinking variant, for all four conditions. It produces no `<think>` blocks; any reasoning appears as free text between the tags, as in ReAct.

The manuscript names the model as both "Qwen3-4B" and "Qwen3-4B-Instruct" (Ch. III C.3, C.5; Appendix A). This checkpoint matches the specific mentions. Avoid `Qwen/Qwen3-4B`, a hybrid model with thinking mode on by default, which adds long reasoning traces and GPU cost per rollout.

Manuscript follow-up: use the full name "Qwen3-4B-Instruct-2507" once in Ch. III and state that thinking mode is not used.
