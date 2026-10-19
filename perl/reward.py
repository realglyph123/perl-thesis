"""GRPO reward and dynamic-sampling filter (docs/design-decisions.md, decision 3).

reward = joint_f1 + 0.05 * answer_f1 + 0.1 * evidence_recall

Used identically by Condition C (GRPO only) and PERL's Stage 2.
"""

ANSWER_F1_WEIGHT = 0.05
EVIDENCE_WEIGHT = 0.1


def evidence_recall(retrieved, gold):
    """Share of gold supporting paragraphs that appeared in the rollout's search results."""
    facts = set(gold["supporting_facts"])
    return len(facts & set(retrieved)) / len(facts)


def productive_share(productive_searches, gold):
    """Searches that surfaced a gold paragraph not seen earlier, per gold paragraph (hop)."""
    return productive_searches / len(gold["supporting_facts"])


def reward(pred, retrieved, gold, score=None, productive_searches=0, productive_weight=0.0):
    """pred: {"answer", "cited"}; retrieved: doc_ids shown to the model; gold: a processed record.

    `score` defaults to perl.eval.score, so the reward uses exactly the evaluation metrics.
    `productive_weight` is the candidate search-depth term under test (0 = decision 3 as recorded).
    """
    if score is None:
        from perl.eval import score
    s = score(pred, gold)
    return (s["joint_f1"] + ANSWER_F1_WEIGHT * s["ans_f1"]
            + EVIDENCE_WEIGHT * evidence_recall(retrieved, gold)
            + productive_weight * productive_share(productive_searches, gold))


def episode_reward(episode, gold, score=None):
    """Reward for a finished perl.harness Episode."""
    return reward(episode.prediction(), episode.seen, gold, score)


def informative(rewards, tol=1e-9):
    """DAPO dynamic sampling: keep a group only if its rewards are not all equal.

    Dropped groups still count toward the rollout totals in the efficiency table.
    """
    return max(rewards) - min(rewards) > tol
