"""Search environment and reward for TRL's GRPOTrainer (environment_factory).

Reuses the harness's tool-response rendering and search limit (docs/design-decisions.md,
decisions 1 and 4) and perl.reward (decision 3), so training sees the same tool and reward
as evaluation.
"""

import os
from statistics import mean

from perl.harness.format import (
    INVALID_CALL, LIMIT_REACHED, MAX_SEARCHES, TOP_K, parse_final, render_results,
)
from perl.reward import evidence_recall, productive_share, reward

_retriever = None


def get_retriever():
    """BM25 index, loaded once per process and shared by every environment instance."""
    global _retriever
    if _retriever is None:
        from perl.retrieval import Retriever
        from perl.retrieval.bm25 import INDEX_DIR
        _retriever = Retriever.load(os.environ.get("PERL_INDEX_DIR", INDEX_DIR))
    return _retriever


class SearchEnv:
    """One rollout's state. TRL exposes `search` to the model as a tool."""

    def reset(self, **row):
        self.gold = {k: row[k] for k in ("id", "source", "question", "answer", "supporting_facts")}
        self.seen = set()
        self.searches = 0
        self.productive = 0  # searches that surfaced a gold paragraph not seen earlier
        return None

    def search(self, query: str) -> str:
        """Search a collection of Wikipedia paragraphs for evidence. Each call runs one query; call it again with new queries to gather more evidence. Returns up to 8 paragraphs, each starting with its ID in square brackets, followed by its title.

        Args:
            query: One focused search query.
        """
        if self.searches >= MAX_SEARCHES:
            return LIMIT_REACHED
        self.searches += 1
        if not isinstance(query, str) or not query.strip():
            return INVALID_CALL
        hits = get_retriever().search(query.strip(), k=TOP_K)
        gold = set(self.gold["supporting_facts"])
        self.productive += any(h["doc_id"] in gold and h["doc_id"] not in self.seen for h in hits)
        return render_results(hits, self.seen)


def final_text(completion):
    """Text of the last assistant message of a conversational completion."""
    if isinstance(completion, str):
        return completion
    for message in reversed(completion):
        if message.get("role") == "assistant" and not message.get("tool_calls"):
            return message.get("content") or ""
    return ""


def make_reward(productive_weight=0.0):
    """Decision-3 reward per rollout (plus the optional search-depth term); also logs its components."""

    def perl_reward(completions, environments, log_metric=None, **kwargs):
        from perl.eval import score

        rewards = []
        parts = {"joint_f1": [], "ans_f1": [], "evidence_recall": [], "searches": [], "productive_searches": []}
        for completion, env in zip(completions, environments):
            answer, cited = parse_final(final_text(completion))
            pred = {"answer": answer, "cited": cited}
            s = score(pred, env.gold)
            rewards.append(reward(pred, env.seen, env.gold, score=score,
                                  productive_searches=env.productive, productive_weight=productive_weight))
            parts["joint_f1"].append(s["joint_f1"])
            parts["ans_f1"].append(s["ans_f1"])
            parts["evidence_recall"].append(evidence_recall(env.seen, env.gold))
            parts["searches"].append(env.searches)
            parts["productive_searches"].append(env.productive)
        if log_metric is not None:
            for name, values in parts.items():
                log_metric(f"perl/{name}", mean(values))
        return rewards

    return perl_reward


perl_reward = make_reward()
