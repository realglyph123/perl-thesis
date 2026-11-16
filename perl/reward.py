"""GRPO reward and dynamic-sampling filter (docs/design-decisions.md, decision 3).

reward = joint_f1 + 0.05 * answer_f1 + 0.1 * evidence_recall

Used identically by Condition C (GRPO only) and PERL's Stage 2.
"""

ANSWER_F1_WEIGHT = 0.05
EVIDENCE_WEIGHT = 0.1
# Reward v2 (Condition A on Tinker, 2026-10-26): an episode that never answers gets no evidence credit and loses
# TURN_LIMIT_PENALTY if it ran out of turns. Under v1, 0.1 x evidence recall still paid an unanswered episode, and
# A's rollouts drifted toward six searches and ignoring "Search limit reached".
TURN_LIMIT_PENALTY = 0.1
# Reward v3 adds JOINT_EM_WEIGHT x Joint EM: exact answer and exactly the gold citations (A over-cited on 81 of 200
# validation questions). Replayed on A's training rollouts it widened the reward spread within groups by 14% and never
# ranked a lower-Joint-F1 rollout above a higher one.
JOINT_EM_WEIGHT = 0.2
# Reward v4 is v2 with answer F1 weighted ANSWER_F1_WEIGHT_V4 instead of 0.05. On A's validation checks GRPO raised
# citation F1 far more than answer F1 (HotpotQA 0.72 -> 0.87 against 0.78 -> 0.81 by step 10; MuSiQue 0.37 -> 0.65
# against 0.49 -> 0.54), so answers are where A has the most left to learn.
ANSWER_F1_WEIGHT_V4 = 0.3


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


def episode_reward(episode, gold, score=None, version=1):
    """Reward for a finished perl.harness Episode; version 2 adds the answer requirement and turn-limit penalty,
    version 3 also the Joint EM bonus, version 4 (instead) the larger answer F1 weight."""
    if version == 1:
        return reward(episode.prediction(), episode.seen, gold, score)
    if score is None:
        from perl.eval import score
    s = score(episode.prediction(), gold)
    evidence = evidence_recall(episode.seen, gold) if episode.answer else 0.0
    answer_weight = ANSWER_F1_WEIGHT_V4 if version == 4 else ANSWER_F1_WEIGHT
    return (s["joint_f1"] + answer_weight * s["ans_f1"] + EVIDENCE_WEIGHT * evidence
            - (TURN_LIMIT_PENALTY if episode.finish == "turn_limit" else 0.0)
            + (JOINT_EM_WEIGHT * s["joint_em"] if version == 3 else 0.0))


def informative(rewards, tol=1e-9):
    """DAPO dynamic sampling: keep a group only if its rewards are not all equal.

    Dropped groups still count toward the rollout totals in the efficiency table.
    """
    return max(rewards) - min(rewards) > tol
