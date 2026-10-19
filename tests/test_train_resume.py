"""Checkpoint and resume (decision 6): a run stopped after a checkpoint and restarted must continue
from that step on the same questions as a run that was never stopped.

Trains a tiny random model on the CPU for a few steps; skipped when TRL or the model is unavailable.
"""

import json

import pytest

pytest.importorskip("trl")

import perl.train.env as env_module
from perl.train import grpo

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"  # the tiny model's own chat template has no tool-call parsing
# 2 rollouts per micro-batch, G=2, 4 micro-batches per generation round -> 4 questions per round,
# 2 optimizer steps per round; checkpoint every round.
SMALL = {"per_device_train_batch_size": 2, "num_generations": 2, "steps_per_generation": 4,
         "gradient_accumulation_steps": 2, "save_steps": 2, "max_completion_length": 16,
         "max_tool_calling_iterations": 1, "bf16": False, "gradient_checkpointing": False,
         "model_init_kwargs": {"dtype": "float32"}, "use_cpu": True}


class FakeRetriever:
    def search(self, query, k=8):
        return [{"doc_id": "a", "title": "A", "text": "about a", "score": 1.0}]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """The tiny model's weights with the real model's tokenizer and chat template."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = tmp_path_factory.mktemp("tiny")
    try:
        AutoModelForCausalLM.from_pretrained(TINY).save_pretrained(path)
        AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(path)
    except OSError as e:  # offline
        pytest.skip(str(e))
    return str(path)


@pytest.fixture
def recorded(monkeypatch, tmp_path):
    """Question ids scored at each reward call, in order."""
    monkeypatch.setattr(env_module, "_retriever", FakeRetriever())
    calls = []
    make_reward = env_module.make_reward

    def recording_make_reward(productive_weight=0.0):
        inner = make_reward(productive_weight)

        def perl_reward(completions, environments, **kwargs):
            calls.append(sorted(env.gold["id"] for env in environments))
            return inner(completions, environments, **kwargs)

        return perl_reward

    monkeypatch.setattr(env_module, "make_reward", recording_make_reward)
    data = tmp_path / "train.jsonl"
    with open(data, "w") as f:
        for i in range(40):
            f.write(json.dumps({"id": f"q{i}", "source": "musique", "question": f"Question {i}?",
                                "answer": "x", "supporting_facts": ["a"]}) + "\n")
    return calls, data


def run(model, data, out, **kwargs):
    return grpo.train("baseline", data, out, max_steps=6, minutes=10, model=model, **SMALL, **kwargs)


def test_resume_continues_on_the_same_questions(tiny_model, recorded, tmp_path):
    calls, data = recorded
    full = run(tiny_model, data, tmp_path / "full")
    straight = list(calls)
    calls.clear()

    stopped = run(tiny_model, data, tmp_path / "cut", stop_at=2)
    assert stopped["steps_done"] == 2 and stopped["resumed_from"] is None
    first = list(calls)
    calls.clear()
    resumed = run(tiny_model, data, tmp_path / "cut")
    assert resumed["resumed_from"].endswith("checkpoint-2")
    assert resumed["steps_done"] == full["steps_done"] == 6
    # One reward call per generation round (2 steps); the resumed run picks up at round 2.
    assert first == straight[:1]
    assert calls == straight[1:]
    assert len({q for c in straight for q in c}) == 12  # 3 rounds x 4 questions, none repeated
    assert sorted(p.name for p in (tmp_path / "cut").glob("checkpoint-*")) == ["checkpoint-6"]


def test_partial_checkpoints_are_ignored_and_removed(tmp_path):
    for step, complete in [(10, True), (20, False)]:
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        if complete:
            (d / "trainer_state.json").write_text("{}")
    assert grpo.last_complete_checkpoint(tmp_path).endswith("checkpoint-10")
    assert not (tmp_path / "checkpoint-20").exists()
    assert grpo.last_complete_checkpoint(tmp_path / "checkpoint-10") is None
