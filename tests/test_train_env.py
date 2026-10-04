import json

import pytest

import perl.train.env as env_module
from perl.harness.format import INVALID_CALL, LIMIT_REACHED
from perl.train.env import SearchEnv, final_text, perl_reward

ROW = {"id": "q", "source": "musique", "question": "Q?", "answer": "Chen Zheng",
       "supporting_facts": ["a", "b"], "prompt": []}


class FakeRetriever:
    def search(self, query, k=8):
        return [{"doc_id": "a", "title": "A", "text": "about a", "score": 1.0}]


@pytest.fixture(autouse=True)
def fake_retriever(monkeypatch):
    monkeypatch.setattr(env_module, "_retriever", FakeRetriever())


def test_search_renders_like_the_harness_and_enforces_the_limit():
    env = SearchEnv()
    env.reset(**ROW)
    assert env.search("q") == "[a] A\nabout a"
    assert env.search("q") == "[a] A (shown above)"
    assert env.search("  ") == INVALID_CALL
    for _ in range(3):
        env.search("q")
    assert env.searches == 6 and env.search("q") == LIMIT_REACHED
    assert env.seen == {"a"}


def test_final_text_skips_tool_call_turns():
    completion = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search"}}]},
                  {"role": "tool", "content": "[a] A"},
                  {"role": "assistant", "content": "<answer> X </answer>"}]
    assert final_text(completion) == "<answer> X </answer>"
    assert final_text(completion[:2]) == ""
    assert final_text("plain") == "plain"


def test_reward_matches_decision_3_and_logs_components():
    pytest.importorskip("perl.eval")
    env = SearchEnv()
    env.reset(**ROW)
    env.search("q")  # sees gold paragraph "a" only
    logged = {}
    good = [{"role": "assistant", "content": "<answer> Chen Zheng </answer>\n<cite> a, b </cite>"}]
    [r] = perl_reward([good], [env], log_metric=lambda k, v: logged.__setitem__(k, v))
    assert r == pytest.approx(1.0 + 0.05 * 1.0 + 0.1 * 0.5)
    assert logged == {"perl/joint_f1": 1.0, "perl/ans_f1": 1.0, "perl/evidence_recall": 0.5, "perl/searches": 1,
                      "perl/productive_searches": 1}


def test_tool_schema_matches_the_harness_tool():
    from transformers.utils import get_json_schema
    from perl.harness.format import load_search_tool

    generated = get_json_schema(SearchEnv().search)["function"]
    harness = load_search_tool()["function"]
    assert generated["name"] == harness["name"]
    assert generated["description"] == harness["description"]
    assert generated["parameters"]["required"] == ["query"]


def test_productive_searches_count_new_gold_only():
    env = SearchEnv()
    env.reset(**ROW)
    env.search("q")   # shows gold "a" for the first time
    env.search("q")   # "a" again: not productive
    env.search(" ")   # invalid: not productive
    assert (env.searches, env.productive) == (3, 1)


def test_productive_weight_adds_per_hop_credit():
    pytest.importorskip("perl.eval")
    from perl.train.env import make_reward
    env = SearchEnv()
    env.reset(**ROW)
    env.search("q")
    none = [{"role": "assistant", "content": "no answer"}]
    [base] = make_reward(0.0)([none], [env])
    [deep] = make_reward(0.2)([none], [env])
    assert deep - base == pytest.approx(0.2 * 1 / 2)  # 1 productive search, 2 gold paragraphs
