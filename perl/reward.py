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


def reward(pred, retrieved, gold, score=None):
    """pred: {"answer", "cited"}; retrieved: doc_ids shown to the model; gold: a processed record.

    `score` defaults to perl.eval.score, so the reward uses exactly the evaluation metrics.
    """
    if score is None:
        from perl.eval import score
    s = score(pred, gold)
    return (s["joint_f1"] + ANSWER_F1_WEIGHT * s["ans_f1"]
            + EVIDENCE_WEIGHT * evidence_recall(retrieved, gold))


def episode_reward(episode, gold, score=None):
    """Reward for a finished perl.harness Episode."""
    return reward(episode.prediction(), episode.seen, gold, score)


def informative(rewards, tol=1e-9):
    """DAPO dynamic sampling: keep a group only if its rewards are not all equal.

    Dropped groups still count toward the rollout totals in the efficiency table.
    """
    return max(rewards) - min(rewards) > tol
