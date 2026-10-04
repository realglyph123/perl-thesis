import pytest

from perl.harness.loop import Episode
from perl.reward import episode_reward, evidence_recall, informative, reward

GOLD = {"id": "q", "source": "musique", "question": "Q?", "answer": "Chen Zheng",
        "supporting_facts": ["a", "b"]}


def fake_score(joint_f1, ans_f1):
    return lambda pred, gold: {"joint_f1": joint_f1, "ans_f1": ans_f1}


def test_evidence_recall_counts_gold_paragraphs_seen():
    assert evidence_recall(["a", "x", "y"], GOLD) == 0.5
    assert evidence_recall({"a", "b"}, GOLD) == 1.0
    assert evidence_recall([], GOLD) == 0.0


def test_reward_combines_terms_with_decided_weights():
    r = reward({"answer": "", "cited": []}, ["a"], GOLD, score=fake_score(0.4, 0.6))
    assert r == pytest.approx(0.4 + 0.05 * 0.6 + 0.1 * 0.5)


def test_bonuses_never_outweigh_a_full_joint_f1_point():
    best_without_joint = reward({}, ["a", "b"], GOLD, score=fake_score(0.0, 1.0))
    assert best_without_joint == pytest.approx(0.15) and best_without_joint < 1.0


def test_episode_reward_uses_retrieved_paragraphs():
    e = Episode("q", [], seen={"a", "z"}, answer="Chen Zheng", cited=["a"])
    assert episode_reward(e, GOLD, score=fake_score(0.0, 0.0)) == pytest.approx(0.05)


def test_informative_groups():
    assert not informative([0.0] * 5)
    assert not informative([0.3] * 5)
    assert informative([0.0, 0.0, 0.05, 0.0, 0.0])


def test_reward_with_real_scorer():
    pytest.importorskip("perl.eval")
    gold_pred = {"answer": "Chen Zheng", "cited": ["a", "b"]}
    assert reward(gold_pred, ["a", "b"], GOLD) == pytest.approx(1.0 + 0.05 + 0.1)
    assert reward({"answer": "", "cited": []}, [], GOLD) == 0.0
