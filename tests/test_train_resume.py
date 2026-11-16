"""The GRPO training loop: checkpoint/resume (decision 6), dynamic sampling (decision 3) and
validation with a plateau stop (training plan section 3).

Trains a tiny random model on the CPU for a few steps; skipped when TRL or the model is unavailable.
"""

import json

import pytest

pytest.importorskip("trl")

import torch

import perl.train.env as env_module
from perl.reward import informative
from perl.train import grpo
from perl.train.sampling import DynamicSamplingGRPOTrainer, concat
from perl.train.validation import best_record, plateaued

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"  # the tiny model's own chat template has no tool-call parsing
G = 2
# 2 rollouts per micro-batch, G=2, 4 micro-batches per generation round -> 4 questions per round,
# 2 optimizer steps per round; checkpoint every round.
SMALL = {"per_device_train_batch_size": 2, "num_generations": G, "steps_per_generation": 4,
         "gradient_accumulation_steps": 2, "save_steps": 2, "max_completion_length": 16,
         "max_tool_calling_iterations": 1, "bf16": False, "gradient_checkpointing": False,
         "model_init_kwargs": {"dtype": "float32"}, "use_cpu": True}


class FakeRetriever:
    def search(self, query, k=8):
        return [{"doc_id": "a", "title": "A", "text": "about a", "score": 1.0}]

    def search_batch(self, queries, k=8):
        return [self.search(q, k) for q in queries]


class AnswerBackend:
    """Answers every question with "x" and no citations: a constant validation score."""

    settings = {}

    def chat(self, conversations, tools):
        return ["<answer> x </answer>"] * len(conversations)


def rows(prefix, n):
    return [{"id": f"{prefix}{i}", "source": "musique", "question": f"Question {i}?", "answer": "x",
             "supporting_facts": ["a"]} for i in range(n)]


def write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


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
    """Question ids scored at each reward call, in order. Questions with an even number get rewards
    that differ within the group (informative), odd ones a uniform 0 (dropped)."""
    monkeypatch.setattr(env_module, "_retriever", FakeRetriever())
    calls = []

    def recording_make_reward(productive_weight=0.0):
        def perl_reward(completions, environments, **kwargs):
            ids = [env.gold["id"] for env in environments]
            calls.append(ids)
            return [0.1 * (i % G) if int(q[1:]) % 2 == 0 else 0.0 for i, q in enumerate(ids)]

        return perl_reward

    monkeypatch.setattr(env_module, "make_reward", recording_make_reward)
    return calls, write_jsonl(tmp_path / "train.jsonl", rows("q", 200))


@pytest.fixture
def kept_batches(monkeypatch):
    """Advantages of each round's training batch, grouped by question, plus the filler count."""
    batches = []
    original = DynamicSamplingGRPOTrainer._dynamic_round

    def spy(self, generation_rows):
        before = self.counters["filler_groups"] if self.counters else 0
        batch = original(self, generation_rows)
        adv = batch["advantages"].tolist()
        batches.append(([adv[i:i + G] for i in range(0, len(adv), G)], self.counters["filler_groups"] - before))
        return batch

    monkeypatch.setattr(DynamicSamplingGRPOTrainer, "_dynamic_round", spy)
    return batches


def run(model, data, out, **kwargs):
    return grpo.train("baseline", data, out, max_steps=6, minutes=10, model=model, **{**SMALL, **kwargs})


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
    # Same generation calls, refills included, in the same order: the refill position was restored.
    assert first + calls == straight
    assert resumed["sampling"] == full["sampling"]
    assert sorted(p.name for p in (tmp_path / "cut").glob("checkpoint-*")) == ["checkpoint-6"]


def test_dynamic_sampling_trains_on_informative_groups_and_counts_all_rollouts(
        tiny_model, recorded, kept_batches, tmp_path):
    calls, data = recorded
    summary = run(tiny_model, data, tmp_path / "out")
    assert len(kept_batches) == 3  # 3 rounds of 2 steps
    for groups, filler in kept_batches:
        assert len(groups) == 4  # 4 questions per round
        assert sum(not informative(g) for g in groups) == filler
    generated = sum(len(c) for c in calls)
    assert len(calls) > 3  # some rounds needed refills
    assert summary["sampling"]["rollouts_generated"] == generated
    assert summary["sampling"]["questions_used"] == generated // G
    assert len({q for c in calls for q in c}) == generated // G  # no question drawn twice


def test_validation_records_checks_and_stops_on_plateau(tiny_model, recorded, tmp_path):
    _, data = recorded
    val = write_jsonl(tmp_path / "val.jsonl", rows("v", 600))
    out = tmp_path / "out"
    summary = run(tiny_model, data, out, val_path=val, val_every=1,
                  validation_backend=lambda trainer: AnswerBackend())
    # A constant score never beats the step-0 check, so 3 stale checks stop training at step 3.
    assert summary["steps_done"] == 3
    record = json.loads((out / "validation.json").read_text())
    assert [r["step"] for r in record["history"]] == [0, 1, 2, 3]
    assert record["plateaued"] and record["best"]["step"] == 0
    assert all(r["rollouts"] == 200 for r in record["history"])
    assert sorted(p.name for p in (out / "val").iterdir()) == ["step-0", "step-1", "step-2", "step-3"]
    assert (out / "val" / "step-0" / "adapter_config.json").exists()


def test_plateau_rule():
    def history(*scores):
        return [{"step": 50 * i, "joint_f1": s} for i, s in enumerate(scores)]

    assert not plateaued(history(0.10, 0.10, 0.10))
    assert plateaued(history(0.10, 0.10, 0.10, 0.10))
    # Gains under 0.005 over the best so far count as stale but still move the best checkpoint.
    creep = history(0.100, 0.104, 0.108, 0.112)
    assert plateaued(creep)
    assert best_record(creep)["step"] == 150
    assert not plateaued(history(0.10, 0.10, 0.10, 0.20))
    assert best_record(history(0.2, 0.1, 0.2))["step"] == 0


def test_concat_repads_prompts_left_and_completions_right():
    a = {"prompt_ids": torch.tensor([[5, 6]]), "prompt_mask": torch.tensor([[1, 1]]),
         "completion_ids": torch.tensor([[7]]), "completion_mask": torch.tensor([[1]]),
         "old_per_token_logps": torch.tensor([[-1.0]]), "advantages": torch.tensor([0.5]),
         "num_items_in_batch": torch.tensor(1)}
    b = {"prompt_ids": torch.tensor([[8]]), "prompt_mask": torch.tensor([[1]]),
         "completion_ids": torch.tensor([[9, 10, 11]]), "completion_mask": torch.tensor([[1, 1, 1]]),
         "old_per_token_logps": torch.tensor([[-2.0, -3.0, -4.0]]), "advantages": torch.tensor([-0.5]),
         "num_items_in_batch": torch.tensor(3)}
    out = concat([a, b], pad_token_id=0)
    assert out["prompt_ids"].tolist() == [[5, 6], [0, 8]]
    assert out["prompt_mask"].tolist() == [[1, 1], [0, 1]]
    assert out["completion_ids"].tolist() == [[7, 0, 0], [9, 10, 11]]
    assert out["old_per_token_logps"].tolist() == [[-1.0, 0.0, 0.0], [-2.0, -3.0, -4.0]]
    assert out["advantages"].tolist() == [0.5, -0.5]
    assert out["num_items_in_batch"].item() == 4


def test_partial_checkpoints_are_ignored_and_removed(tmp_path):
    for step, complete in [(10, True), (20, False)]:
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        if complete:
            (d / "trainer_state.json").write_text("{}")
    assert grpo.last_complete_checkpoint(tmp_path).endswith("checkpoint-10")
    assert not (tmp_path / "checkpoint-20").exists()
    assert grpo.last_complete_checkpoint(tmp_path / "checkpoint-10") is None


def test_a_run_resumes_only_with_the_settings_it_started_with(tmp_path):
    config = {"retriever": "hybrid-jev", "max_steps": 200, "system_prompt_sha1": "abc"}
    grpo.check_run_config(tmp_path, config)
    grpo.check_run_config(tmp_path, dict(config))  # same run: resumes
    with pytest.raises(ValueError, match="retriever"):
        grpo.check_run_config(tmp_path, {**config, "retriever": "bm25"})
    with pytest.raises(ValueError, match="max_steps"):
        grpo.check_run_config(tmp_path, {**config, "max_steps": 300})


def test_a_finished_or_plateaued_run_is_not_continued(tiny_model, recorded, tmp_path):
    _, data = recorded
    val = write_jsonl(tmp_path / "val.jsonl", rows("v", 600))
    out = tmp_path / "out"
    # Checks every 2 steps land on checkpoints (as every 50 does on every 10 in real runs): the plateau
    # stop at step 6 of 8 is saved, so a relaunch would resume past it.
    kwargs = dict(val_path=val, val_every=2, validation_backend=lambda trainer: AnswerBackend())
    train = lambda: grpo.train("baseline", data, out, max_steps=8, minutes=10, model=tiny_model, **SMALL, **kwargs)
    assert train()["steps_done"] == 6
    with pytest.raises(RuntimeError, match="plateau"):
        train()
    done = tmp_path / "done"
    run(tiny_model, data, done)
    with pytest.raises(RuntimeError, match="finished"):
        run(tiny_model, data, done)
