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


def test_reward_v2_pays_evidence_only_for_answers_and_penalizes_turn_limit():
    from types import SimpleNamespace

    from perl.reward import EVIDENCE_WEIGHT, TURN_LIMIT_PENALTY, episode_reward

    gold = {"id": "q", "source": "hotpotqa", "question": "?", "answer": "Paris", "supporting_facts": ["d1", "d2"]}

    def episode(answer, cited, finish):
        return SimpleNamespace(answer=answer, cited=cited, seen={"d1", "d2"}, finish=finish,
                               prediction=lambda: {"answer": answer, "cited": cited})

    stuck = episode("", [], "turn_limit")
    assert episode_reward(stuck, gold) == pytest.approx(EVIDENCE_WEIGHT)  # v1: evidence credit without answering
    assert episode_reward(stuck, gold, version=2) == pytest.approx(-TURN_LIMIT_PENALTY)
    right = episode("Paris", ["d1", "d2"], "answered")
    assert episode_reward(right, gold, version=2) == pytest.approx(episode_reward(right, gold))
    wrong = episode("Lyon", ["d1"], "answered")  # answered but wrong still earns the evidence credit
    assert episode_reward(wrong, gold, version=2) == pytest.approx(episode_reward(wrong, gold))



def test_reward_v3_adds_the_joint_em_bonus():
    from types import SimpleNamespace

    from perl.reward import JOINT_EM_WEIGHT, episode_reward

    gold = {"id": "q", "source": "hotpotqa", "question": "?", "answer": "Paris", "supporting_facts": ["d1", "d2"]}
    ep = lambda answer, cited: SimpleNamespace(answer=answer, cited=cited, seen={"d1", "d2", "d3"}, finish="answered",
                                               prediction=lambda: {"answer": answer, "cited": cited})
    exact, over_cited = ep("Paris", ["d1", "d2"]), ep("Paris", ["d1", "d2", "d3"])
    assert episode_reward(exact, gold, version=3) == pytest.approx(episode_reward(exact, gold, version=2) + JOINT_EM_WEIGHT)
    assert episode_reward(over_cited, gold, version=3) == pytest.approx(episode_reward(over_cited, gold, version=2))


def test_reward_v4_weights_the_answer_more():
    from types import SimpleNamespace

    from perl.reward import ANSWER_F1_WEIGHT, ANSWER_F1_WEIGHT_V4, episode_reward

    gold = {"id": "q", "source": "hotpotqa", "question": "?", "answer": "Paris", "supporting_facts": ["d1", "d2"]}
    ep = lambda answer, cited, finish="answered": SimpleNamespace(answer=answer, cited=cited, seen={"d1", "d2"},
                                                                 finish=finish,
                                                                 prediction=lambda: {"answer": answer, "cited": cited})
    exact = ep("Paris", ["d1", "d2"])
    assert episode_reward(exact, gold, version=4) == pytest.approx(
        episode_reward(exact, gold, version=2) + ANSWER_F1_WEIGHT_V4 - ANSWER_F1_WEIGHT)
    right_answer_wrong_cites = ep("Paris", ["d9"])  # joint F1 0: v2 pays 0.05 + 0.1 evidence, v4 0.3 + 0.1
    assert episode_reward(right_answer_wrong_cites, gold, version=2) == pytest.approx(0.15)
    assert episode_reward(right_answer_wrong_cites, gold, version=4) == pytest.approx(0.4)
    stuck = ep("", [], "turn_limit")
    assert episode_reward(stuck, gold, version=4) == pytest.approx(episode_reward(stuck, gold, version=2))
