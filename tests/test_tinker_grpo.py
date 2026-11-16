"""Tinker Condition C: Qwen3.5 tool calls in the harness, renderer/template agreement, and the training
loop end to end against a fake Tinker service (no network calls besides the tokenizer download)."""

import json
import random
import re

import pytest

from perl.harness.format import INVALID_CALL, load_search_tool, load_seed_prompt


def xml_call(query, name="search"):
    return (f"<tool_call>\n<function={name}>\n<parameter=query>\n{query}\n</parameter>\n"
            f"</function>\n</tool_call>")


tinker = pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")

from tinker_cookbook.renderers import get_renderer  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from perl.train import tinker_grpo  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(tinker_grpo.MODEL)


@pytest.fixture(scope="module")
def renderer(tokenizer):
    return get_renderer(tinker_grpo.RENDERER, tokenizer)


def harness_messages():
    """A conversation as perl.harness.loop builds it: raw assistant text, one tool message per call."""
    return [{"role": "system", "content": load_seed_prompt()}, {"role": "user", "content": "Who built it?"},
            {"role": "assistant", "content": "I will search.\n\n" + xml_call("who built the tower")},
            {"role": "tool", "content": "[abc123] Tower\nIt was built by X."},
            {"role": "assistant", "content": xml_call("X biography") + "\n" + xml_call("X company")},
            {"role": "tool", "content": "No results."}, {"role": "tool", "content": INVALID_CALL},
            {"role": "assistant", "content": "<answer> X </answer>\n<cite> abc123 </cite>"}]


def test_renderer_matches_the_chat_template(renderer, tokenizer):
    """Training prompts (renderer) and evaluation prompts (Qwen3.5's template, enable_thinking=False) agree."""
    backend = tinker_grpo.TinkerBackend(None, renderer)
    tools = [load_search_tool()]
    messages = harness_messages()
    for n in range(2, len(messages) + 1):
        if messages[n - 1]["role"] == "assistant":
            continue  # a generation prompt follows a user or tool turn
        template = tokenizer.apply_chat_template(messages[:n], tools=tools, enable_thinking=False,
                                                 add_generation_prompt=True, tokenize=False)
        assert backend.prompt(messages[:n], tools).to_ints() == tokenizer.encode(template, add_special_tokens=False)


class Future:
    def __init__(self, value):
        self.value = value

    def result(self, timeout=None):
        return self.value


class Seq:
    def __init__(self, tokens, logprobs, stop_reason="stop"):
        self.tokens, self.logprobs, self.stop_reason = tokens, logprobs, stop_reason


class Response:
    def __init__(self, seq):
        self.sequences = [seq]


class FakeSampler:
    """Searches once, then answers the question's own number half of the time (so groups vary)."""

    def __init__(self, tokenizer, version, log):
        self.tokenizer, self.version, self.log, self.rng = tokenizer, version, log, random.Random(version)

    def sample(self, prompt, num_samples, params):
        text = self.tokenizer.decode(prompt.to_ints())
        self.log.append((self.version, params.temperature, params.max_tokens))
        number = re.findall(r"What is item (\d+)\?", text)[-1]
        if "<tool_response>" not in text:
            reply = xml_call(f"item {number}")
        else:
            right = params.temperature == 0 or self.rng.random() < 0.5
            reply = f"<answer> a{number if right else 'x'} </answer>\n<cite> d{number} </cite>"
        tokens = self.tokenizer.encode(reply, add_special_tokens=False) + [248046]  # <|im_end|>
        return Future(Response(Seq(tokens, [-0.5] * len(tokens))))

    async def compute_logprobs_async(self, model_input):
        return [None] + [-0.4] * (model_input.length - 1)


class Path_:
    def __init__(self, path):
        self.path = path


class FakeTraining:
    def __init__(self, service, start=None):
        self.service, self.version, self.start = service, 0, start
        self.batches = []

    def forward_backward(self, data, loss_fn, loss_fn_config):
        assert loss_fn == "ppo" and loss_fn_config == {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}
        self.batches.append(data)
        return Future(type("R", (), {"metrics": {"loss:sum": 0.0}})())

    def optim_step(self, params):
        assert params.learning_rate == 4e-5
        self.version += 1
        return Future(None)

    def save_weights_and_get_sampling_client(self):
        return FakeSampler(self.service.tokenizer, self.version, self.service.samples)

    def save_weights_for_sampler(self, name):
        return Future(Path_(f"tinker://fake/sampler/{name}"))

    def save_state(self, name):
        self.service.saved.append(name)
        return Future(Path_(f"tinker://fake/state/{name}"))


class FakeService:
    def __init__(self, tokenizer):
        self.tokenizer, self.samples, self.saved, self.trainings = tokenizer, [], [], []

    def create_lora_training_client(self, model, rank, seed):
        assert (model, rank) == ("Qwen/Qwen3.5-4B", 32)
        self.trainings.append(FakeTraining(self))
        return self.trainings[-1]

    def create_training_client_from_state_with_optimizer(self, path):
        self.trainings.append(FakeTraining(self, start=path))
        return self.trainings[-1]

    def create_sampling_client(self, base_model=None, model_path=None):
        return FakeSampler(self.tokenizer, model_path or "base", self.samples)


class FakeRetriever:
    def search_batch(self, queries, k=8):
        return [[{"doc_id": f"d{q.split()[-1]}", "title": "T", "text": "text", "score": 1.0}] for q in queries]


def rows(n, prefix):
    return [{"id": f"{prefix}{i}", "source": "hotpotqa", "question": f"What is item {i}?", "answer": f"a{i}",
             "supporting_facts": [f"d{i}"]} for i in range(n)]


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_training_loop_end_to_end(tokenizer, renderer, tmp_path):
    train_path = write_jsonl(tmp_path / "train.jsonl", rows(400, "t"))
    val_path = write_jsonl(tmp_path / "val.jsonl", rows(600, "v"))
    out = tmp_path / "out"
    service = FakeService(tokenizer)
    run = lambda steps: tinker_grpo.train(out, train_path, val_path, max_steps=steps, val_every=2, save_every=2,
                                          max_cost=100, recipe={"groups_per_step": 4}, val_limit=3,
                                          service=service, retriever=FakeRetriever(), renderer=renderer)
    summary = run(3)
    assert summary["stopped"] == "finished" and summary["steps_done"] == 3
    training = service.trainings[0]
    assert len(training.batches) == 3
    for data in training.batches:
        assert len(data) == 4 * 8  # informative groups only; each rollout extends its prompt, so one datum each
        for d in data:
            assert "mask" not in d.loss_fn_inputs  # Tinker's ppo loss takes targets, logprobs, advantages
    # validation at 0, 2 and the last step, greedy; rollouts at temperature 1.0 with the reply cap
    history = json.loads((out / "validation.json").read_text())["history"]
    assert [r["step"] for r in history] == [0, 2, 3]
    assert history[0]["joint_f1"] == 1.0 and history[0]["rollouts"] == 3
    assert {t for _, t, _ in service.samples} == {0.0, 1.0}
    assert max(m for _, _, m in service.samples) == 8192
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3]
    assert all(r["kept_groups"] == 4 and r["generated_groups"] >= 4 for r in log)
    assert log[-1]["rollouts_generated"] == sum(r["generated_groups"] for r in log) * 8
    assert log[-1]["cost_estimate"] > 0 and log[-1]["tokens"]["train"] > 0
    assert service.saved == ["step-2", "step-3"]
    with pytest.raises(RuntimeError, match="finished"):
        run(3)


def test_datums_mask_tool_responses_and_normalize_per_sequence(tokenizer, renderer):
    """Advantages: GRPO standardization, then 1/(sampled tokens x rollouts); prompts and tool responses get 0."""
    backend = tinker_grpo.TinkerBackend(FakeSampler(tokenizer, 0, []), renderer, temperature=1.0, record=True)
    from perl.harness.loop import run_episodes
    q = rows(1, "t")[0]
    groups = tinker_grpo.generate([q], backend, FakeRetriever(), load_seed_prompt(), [load_search_tool()], 8)
    rewards = groups[0]["rewards"]
    assert len(set(rewards)) == 2
    data, metrics = tinker_grpo.build_data(groups)
    assert len(data) == 8
    advs = tinker_grpo.advantages(rewards)
    for d, adv in zip(data, advs):
        mask = d.loss_fn_inputs["mask"].to_torch()
        a = d.loss_fn_inputs["advantages"].to_torch()
        assert (a[mask == 0] == 0).all()
        assert a[mask == 1].sum().item() == pytest.approx(adv / 8)
    assert run_episodes  # the same loop evaluation uses


def test_resume_rolls_back_to_the_checkpoint(tokenizer, renderer, tmp_path):
    train_path = write_jsonl(tmp_path / "train.jsonl", rows(400, "t"))
    val_path = write_jsonl(tmp_path / "val.jsonl", rows(600, "v"))
    out = tmp_path / "out"
    service = FakeService(tokenizer)
    kwargs = dict(val_every=2, save_every=2, recipe={"groups_per_step": 2}, val_limit=2, service=service,
                  retriever=FakeRetriever(), renderer=renderer)
    tinker_grpo.train(out, train_path, val_path, max_steps=2, max_cost=100, **kwargs)
    state = json.loads((out / "state.json").read_text())
    # simulate a crash after an unsaved step 3
    state.update(step=3, cursor=state["cursor"] + 5, stopped=None)
    (out / "state.json").write_text(json.dumps(state))
    with (out / "log.jsonl").open("a") as f:
        f.write(json.dumps({"step": 3}) + "\n")
    spent = state["tokens"]["sample"]
    summary = tinker_grpo.train(out, train_path, val_path, max_steps=4, max_cost=100, **kwargs)
    assert service.trainings[-1].start == "tinker://fake/state/step-2"
    assert [json.loads(line)["step"] for line in (out / "log.jsonl").read_text().splitlines()] == [1, 2, 3, 4]
    assert summary["steps_done"] == 4 and summary["tokens"]["sample"] > spent


def test_cost_cap_stops_before_the_next_step(tokenizer, renderer, tmp_path):
    train_path = write_jsonl(tmp_path / "train.jsonl", rows(400, "t"))
    val_path = write_jsonl(tmp_path / "val.jsonl", rows(600, "v"))
    summary = tinker_grpo.train(tmp_path / "out", train_path, val_path, max_steps=5, val_every=5, save_every=5,
                                max_cost=1e-9, recipe={"groups_per_step": 2}, val_limit=2,
                                service=FakeService(tokenizer), retriever=FakeRetriever(), renderer=renderer)
    assert summary["stopped"] == "cost_cap" and summary["steps_done"] == 0


def test_gate_needs_a_gain_over_step_0():
    history = [{"step": 0, "joint_f1": 0.30}, {"step": 10, "joint_f1": 0.35}, {"step": 20, "joint_f1": 0.305}]
    assert tinker_grpo.gate_failed(history, (20, 0.01))      # +0.005 < +0.01
    assert not tinker_grpo.gate_failed(history, (20, 0.005))
    assert not tinker_grpo.gate_failed(history[:2], (20, 0.01))  # the gate check has not happened yet
    assert not tinker_grpo.gate_failed(history, None)


def test_a_failed_gate_stops_the_run(tokenizer, renderer, tmp_path):
    train_path = write_jsonl(tmp_path / "train.jsonl", rows(400, "t"))
    val_path = write_jsonl(tmp_path / "val.jsonl", rows(600, "v"))
    run = lambda: tinker_grpo.train(tmp_path / "out", train_path, val_path, max_steps=6, val_every=2, save_every=2,
                                    gate=(2, 0.01), max_cost=100, recipe={"groups_per_step": 2}, val_limit=2,
                                    service=FakeService(tokenizer), retriever=FakeRetriever(), renderer=renderer)
    summary = run()  # greedy validation is perfect from step 0, so step 2 cannot gain 0.01
    assert summary["stopped"] == "gate" and summary["steps_done"] == 2
    with pytest.raises(RuntimeError, match="gate"):
        run()


class FakeRest:
    """Tinker billing records: this run's session plus another run's, which must not be counted."""

    def get_billing_usage(self, start, end):
        from tinker import types

        def event(session, info, cost):
            return types.BillingUsageEvent(bucket_start="2026-10-25T23:00:00Z", bucket_end="2026-10-26T00:00:00Z",
                                           base_model="Qwen/Qwen3.5-4B", session_id=session, event_info=info,
                                           estimated_cost_usd=cost)
        data = [event("s1", types.SamplingPrefillBillingEvent(cached=True, token_count=900), 0.10),
                event("s1", types.SamplingPrefillBillingEvent(cached=False, token_count=100), 0.20),
                event("s1", types.TrainingBillingEvent(token_count=50), 0.05),
                event("s2", types.TrainingBillingEvent(token_count=50), 9.0)]
        sessions = {"s1": types.BillingUsageSession(user_metadata={"perl_run": "tinker/out"}),
                    "s2": types.BillingUsageSession(user_metadata={"perl_run": "other"})}
        return Future(types.BillingUsageResponse(data=data, sessions=sessions))


def test_dashboard_and_billing(tokenizer, renderer, tmp_path):
    from perl.train import tinker_dashboard

    train_path = write_jsonl(tmp_path / "train.jsonl", rows(400, "t"))
    val_path = write_jsonl(tmp_path / "val.jsonl", rows(600, "v"))
    out = tmp_path / "tinker" / "out"
    service = FakeService(tokenizer)
    service.create_rest_client = FakeRest
    tinker_grpo.train(out, train_path, val_path, max_steps=2, val_every=2, save_every=2, max_cost=50,
                      recipe={"groups_per_step": 2}, val_limit=2, service=service, retriever=FakeRetriever(),
                      renderer=renderer)
    billing = json.loads((out / "billing.json").read_text())
    assert billing["billed_usd"] == pytest.approx(0.35)  # only this run's session
    assert billing["tokens"] == {"training": 50, "prefill_full": 100, "prefill_cached": 900, "sample": 0}
    html = (out / "dashboard.html").read_text()
    data = json.loads(html.split("const D = ", 1)[1].split(";\n", 1)[0])
    assert [s["step"] for s in data["steps"]] == [1, 2] and [v["step"] for v in data["validation"]] == [0, 2]
    assert data["stopped"] == "finished" and data["max_cost"] == 50 and data["billing"]["billed_usd"] == 0.35
    assert tinker_dashboard.write_dashboard(out) == out / "dashboard.html"


def test_tinker_eval_scores_resumes_and_caps(tokenizer, renderer, tmp_path):
    from perl.train import tinker_eval

    questions = rows(7, "q")
    service = FakeService(tokenizer)
    run = lambda **kw: tinker_eval.evaluate("tinker://fake/sampler/val-step-10", questions, tmp_path / "out", batch=3,
                                            service=service, retriever=FakeRetriever(), renderer=renderer, **kw)
    first = run(max_cost=1e-9)  # stops before the second batch
    assert first["stopped"] == "cost_cap" and first["questions"] == 3 and not first["complete"]
    summary = run(max_cost=100)  # resumes with the 4 questions left
    assert summary["complete"] and summary["questions"] == 7 and summary["stopped"] is None
    assert summary["scores"]["joint_f1"] == 1.0  # greedy fake answers right and cites the retrieved paragraph
    assert summary["finish"] == {"answered": 7} and summary["mean_searches"] == 1
    ids = [json.loads(line)["id"] for line in (tmp_path / "out" / "predictions.jsonl").read_text().splitlines()]
    assert sorted(ids) == sorted(q["id"] for q in questions)
    assert {t for _, t, _ in service.samples} == {0.0}
    with pytest.raises(RuntimeError, match="new tag"):
        tinker_eval.evaluate("tinker://other", questions, tmp_path / "out", service=service,
                             retriever=FakeRetriever(), renderer=renderer)



class StopSampler(FakeSampler):
    """Like Tinker with stop strings: the reply ends right after </cite> (kept); end-of-turn still stops."""

    def sample(self, prompt, num_samples, params):
        response = super().sample(prompt, num_samples, params)
        seq = response.value.sequences[0]
        text = self.tokenizer.decode(seq.tokens[:-1]) + "\nWait, let me check again. <answer> loop </answer>"
        if params.stop == ["</cite>"] and "</cite>" in text:
            text = text[:text.index("</cite>") + len("</cite>")]
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
        else:
            tokens = self.tokenizer.encode(text, add_special_tokens=False) + [248046]
        return Future(Response(Seq(tokens, [-0.5] * len(tokens))))


def test_stop_at_cite_ends_the_answer_and_keeps_turns_clean(tokenizer, renderer):
    from perl.harness.loop import run_episodes

    q = rows(1, "t")[0]
    for stop_at_cite, expected in ((True, "at"), (False, "loop")):
        sampler = StopSampler(tokenizer, 0, [])
        backend = tinker_grpo.TinkerBackend(sampler, renderer, temperature=0.0, stop_at_cite=stop_at_cite)
        episode = run_episodes([q], backend, FakeRetriever(), load_seed_prompt(), [load_search_tool()])[0]
        replies = [m["content"] for m in episode.messages if m["role"] == "assistant"]
        assert all("<|im_end|>" not in r for r in replies)  # end-of-turn token never leaks into the history
        assert episode.answer == ("a0" if stop_at_cite else "loop") and episode.finish == "answered"
        assert replies[-1].endswith("</cite>") == stop_at_cite
        assert backend.settings["stop_at_cite"] == stop_at_cite



def test_a_finished_run_continues_with_more_steps(tokenizer, renderer, tmp_path):
    train_path = write_jsonl(tmp_path / "train.jsonl", rows(400, "t"))
    val_path = write_jsonl(tmp_path / "val.jsonl", rows(600, "v"))
    out = tmp_path / "out"
    service = FakeService(tokenizer)
    kwargs = dict(val_every=2, save_every=1, recipe={"groups_per_step": 2}, val_limit=2, service=service,
                  retriever=FakeRetriever(), renderer=renderer, max_cost=100)
    assert tinker_grpo.train(out, train_path, val_path, max_steps=2, **kwargs)["stopped"] == "finished"
    with pytest.raises(RuntimeError, match="finished"):
        tinker_grpo.train(out, train_path, val_path, max_steps=2, **kwargs)
    summary = tinker_grpo.train(out, train_path, val_path, max_steps=4, **kwargs)
    assert summary["steps_done"] == 4 and service.trainings[-1].start == "tinker://fake/state/step-2"
    history = json.loads((out / "validation.json").read_text())["history"]
    assert [r["step"] for r in history] == [0, 2, 4]



def test_a_new_run_starts_from_another_runs_checkpoint(tokenizer, renderer, tmp_path):
    train_path = write_jsonl(tmp_path / "train.jsonl", rows(400, "t"))
    val_path = write_jsonl(tmp_path / "val.jsonl", rows(600, "v"))
    service = FakeService(tokenizer)
    init = {"checkpoint": "tinker://other/weights/step-10", "step": 10, "cursor": 40, "rollouts_generated": 320}
    summary = tinker_grpo.train(tmp_path / "out", train_path, val_path, max_steps=12, val_every=3, save_every=1,
                                max_cost=100, recipe={"groups_per_step": 2, "reward_version": 3}, val_limit=2,
                                service=service, retriever=FakeRetriever(), renderer=renderer, init=init)
    assert service.trainings[0].start == "tinker://other/weights/step-10"  # weights and optimizer state
    assert summary["steps_done"] == 12 and summary["rollouts_generated"] > 320
    assert [r["step"] for r in json.loads((tmp_path / "out" / "validation.json").read_text())["history"]] == [12]
    log = [json.loads(line) for line in (tmp_path / "out" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [11, 12] and log[0]["questions_used"] > 40


def test_mixed_order_oversamples_types_and_skips_used_questions():
    import collections

    rows = ([{"id": f"hotpotqa_{i}", "source": "hotpotqa"} for i in range(600)]
            + [{"id": f"musique_{h}hop__{i}", "source": "musique"} for h in (2, 3, 4) for i in range(200)])
    weights = {"hotpot": 0.15, "2hop": 0.35, "3hop": 0.3, "4hop": 0.2}
    order = tinker_grpo.mixed_order(rows[50:], weights, seed=0)
    first = collections.Counter(tinker_grpo.question_type(r) for r in order[:400])
    assert abs(first["hotpot"] / 400 - 0.15) < 0.06 and abs(first["4hop"] / 400 - 0.2) < 0.06
    assert len(order) == len(rows) - 50 and not {r["id"] for r in rows[:50]} & {r["id"] for r in order}
    assert order == tinker_grpo.mixed_order(rows[50:], weights, seed=0)  # deterministic
