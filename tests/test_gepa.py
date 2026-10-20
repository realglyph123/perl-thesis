"""Offline tests of the GEPA pipeline with a fake policy backend and a fake reflection model."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("gepa")

from perl.data.splits import DATA, GRPO_VAL_SIZE, PARETO_SIZE, val_pools  # noqa: E402
from perl.gepa.adapter import COMPONENT, PerlAdapter  # noqa: E402
import perl.retrieval  # noqa: E402
from perl.gepa import optimize  # noqa: E402
from perl.gepa.optimize import MIN_GAIN, MarginAcceptance, RetrieverDegraded, run_gepa  # noqa: E402
from perl.gepa.reflection import CostCapReached, ReflectionModel  # noqa: E402
from perl.harness.format import load_search_tool, load_seed_prompt  # noqa: E402


def record(i):
    return {"id": f"q{i}", "source": "hotpotqa", "question": f"Question {i}?", "answer": f"answer {i}",
            "supporting_facts": [f"{i:016x}", f"{i + 10_000:016x}"]}


TRAIN = [record(i) for i in range(30)]
PARETO = [record(i) for i in range(100, 110)]
GOLD = {r["question"]: r for r in TRAIN + PARETO}


class FakeBackend:
    """Searches once, then answers. Prompts containing IMPROVED answer correctly; others do not."""

    settings = {"backend": "fake"}

    def __init__(self):
        self.rollouts = 0
        self.calls = 0

    def chat(self, conversations, tools):
        self.calls += 1
        replies = []
        for messages in conversations:
            if len(messages) == 2:
                self.rollouts += 1
                replies.append('<tool_call>{"name": "search", "arguments": {"query": "x"}}</tool_call>')
            elif "IMPROVED" in messages[0]["content"]:
                gold = GOLD[messages[1]["content"]]
                replies.append(f"<answer>{gold['answer']}</answer><cite>{', '.join(gold['supporting_facts'])}</cite>")
            else:
                replies.append("<answer>unknown</answer><cite>0000000000000000</cite>")
        return replies


class FakeRetriever:
    docs = [{"doc_id": d, "title": f"Title {d}", "text": "..."} for r in TRAIN + PARETO for d in r["supporting_facts"]]

    def search_batch(self, queries, k=8):
        return [[] for _ in queries]


class FakeJevRetriever(FakeRetriever):
    """Reports settings like perl.retrieval's JevRetriever; a search after `fail_after` searches fails."""

    def __init__(self, fail_after=None, stat="failed_searches"):
        self.searches = 0
        self.fail_after = fail_after
        self.stat = stat
        self.stats = {"requests": 0, "failed_searches": 0, "capped_searches": 0, "cost": 0.0}

    def search_batch(self, queries, k=8):
        for _ in queries:
            self.searches += 1
            if self.fail_after is not None and self.searches > self.fail_after:
                self.stats[self.stat] += 1
            else:
                self.stats["requests"] += 1
                self.stats["cost"] += 0.0002
        return super().search_batch(queries, k)

    def settings(self):
        return {"retriever": "hybrid-jev", "rerank_depth": 20, "jev_stats": dict(self.stats)}


@pytest.fixture(autouse=True)
def retriever_interface(monkeypatch):
    """perl.retrieval.retriever_settings as perl/retrieval/__init__.py defines it, until that file is
    merged into this branch (afterwards the real function is used)."""
    if not hasattr(perl.retrieval, "retriever_settings"):
        monkeypatch.setattr(perl.retrieval, "retriever_settings",
                            lambda r: r.settings() if hasattr(r, "settings") else {"retriever": "bm25"},
                            raising=False)


class FakeOpenAI:
    """Each reply proposes a new prompt; each call reports 1M input and 2M output tokens ($2.20)."""

    def __init__(self, tokens_in=1_000_000, tokens_out=2_000_000):
        self.calls = 0
        self.usage = SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out)
        self.responses = SimpleNamespace(create=self.create)
        self.models = SimpleNamespace(retrieve=lambda model: None)

    def create(self, model, input):
        self.calls += 1
        return SimpleNamespace(output_text=f"```\n{load_seed_prompt()}\nIMPROVED v{self.calls}\n```", usage=self.usage)


def run(tmp_path, budget=10_000, cap=100.0, client=None, backend=None, proposals=4, retriever=None):
    backend = backend or FakeBackend()
    client = client or FakeOpenAI()
    lm = ReflectionModel("fake-model", cap_usd=cap, ledger=tmp_path / "reflection.json", client=client)
    summary = run_gepa(backend, retriever or FakeRetriever(), lm, tmp_path, TRAIN, PARETO, budget=budget,
                       proposals=proposals,
                       log=lambda s: None)
    return summary, backend, client


def test_cost_cap_stops_the_run(tmp_path):
    summary, _, client = run(tmp_path, budget=10_000, cap=5.0, proposals=1)
    # $2.20 per call: after the 3rd call ($6.60) no new candidate is proposed.
    assert client.calls == 3
    assert summary["stop_reason"] == "reflection_cost_cap"
    assert summary["reflection"]["cap_reached"] and summary["reflection"]["calls"] == 3
    assert summary["reflection"]["cost_usd"] == pytest.approx(3 * 2.20)
    assert summary["rollouts"] < 10_000
    ledger = json.loads((tmp_path / "reflection.json").read_text())
    assert ledger["cost_usd"] == pytest.approx(6.60)


def test_cost_cap_with_parallel_proposals_overshoots_by_less_than_one_batch(tmp_path):
    summary, _, client = run(tmp_path, budget=10_000, cap=5.0, proposals=4)
    # one iteration's 4 parallel calls ($8.80) cross the $5 cap; no further iteration starts
    assert client.calls == 4
    assert summary["stop_reason"] == "reflection_cost_cap"


def test_reflection_model_refuses_calls_over_the_cap(tmp_path):
    lm = ReflectionModel("fake-model", cap_usd=2.0, ledger=tmp_path / "r.json", client=FakeOpenAI())
    lm("prompt")
    with pytest.raises(CostCapReached):
        lm("prompt")
    # a resumed run keeps the spend from its ledger
    assert ReflectionModel("fake-model", cap_usd=2.0, ledger=tmp_path / "r.json", client=FakeOpenAI()).cap_reached


def test_failing_reflection_model_stops_the_run(tmp_path):
    client = FakeOpenAI()

    def fail(model, input):
        raise ConnectionError("model not found")

    client.responses = SimpleNamespace(create=fail)
    summary, backend, _ = run(tmp_path, budget=10_000, client=client)
    assert summary["stop_reason"].startswith("reflection_failures")
    # seed scoring, then three iterations' parent minibatches (each: 4 failed calls, 4 failed retries)
    assert backend.rollouts == len(PARETO) + 3 * 4 * 3


@pytest.mark.parametrize("proposals", [1, 4])
def test_rollout_count_is_every_rollout_and_within_budget(tmp_path, proposals):
    budget = 100
    summary, backend, _ = run(tmp_path, budget=budget, proposals=proposals)
    assert summary["stop_reason"] == "rollout_budget"
    # seed scoring (10) + every proposal's two minibatches (3 + 3) + Pareto scoring of accepted candidates (10)
    assert summary["rollouts"] == summary["rollouts_generated"] == backend.rollouts
    evaluations = [json.loads(line) for line in open(tmp_path / "evaluations.jsonl")]
    assert sum(e["questions"] for e in evaluations) == backend.rollouts
    assert budget - (len(PARETO) + 6 * proposals) < summary["rollouts"] <= budget
    # the improved prompt was found, accepted and kept as best
    assert summary["best_pareto_reward"] > summary["seed_pareto_reward"]
    assert "IMPROVED" in (tmp_path / "best_prompt.txt").read_text()
    candidates = json.loads((tmp_path / "candidates.json").read_text())
    assert candidates[0]["prompt"] == load_seed_prompt() and candidates[0]["rollouts_at_discovery"] == 0
    assert candidates[1]["pareto_joint_f1"] == 1.0
    history = [json.loads(line) for line in open(tmp_path / "pareto_history.jsonl")]
    assert history[-1]["rollouts"] == summary["rollouts"]


def test_one_lockstep_run_serves_several_prompts():
    backend = FakeBackend()
    adapter = PerlAdapter(backend, FakeRetriever(), [load_search_tool()])
    seed, improved = load_seed_prompt(), load_seed_prompt() + "\nIMPROVED"
    plain, better = adapter.batch_evaluate([({COMPONENT: seed}, TRAIN[:3]), ({COMPONENT: improved}, TRAIN[3:6])])
    assert backend.calls == 2  # search round + answer round, all 6 questions together
    assert plain.scores == [0.0] * 3 and all(s > 1 for s in better.scores)
    assert [t["trace"]["messages"][0]["content"] for t in better.trajectories] == [improved] * 3
    assert adapter.rollouts_generated == 6


def test_resume_continues_without_rescoring_the_seed(tmp_path):
    first, _, _ = run(tmp_path, budget=40)
    backend = FakeBackend()
    second, _, _ = run(tmp_path, budget=60, backend=backend)
    assert backend.rollouts == second["rollouts"] - first["rollouts"]  # seed scoring reused, nothing redone
    assert second["rollouts_generated"] == second["rollouts"]


def test_reflective_feedback_has_gold_and_reward_components():
    adapter = PerlAdapter(FakeBackend(), FakeRetriever(), [load_search_tool()])
    batch = adapter.evaluate(TRAIN[:3], {COMPONENT: load_seed_prompt()}, capture_traces=True)
    records = adapter.make_reflective_dataset({COMPONENT: "p"}, batch, [COMPONENT])[COMPONENT]
    assert len(records) == 3
    r = records[0]
    assert r["Inputs"]["Question"] == TRAIN[0]["question"]
    assert r["Generated Outputs"]["Final answer"] == "unknown"
    assert r["Generated Outputs"]["Cited paragraph IDs"] == "0000000000000000"
    for text in ("Gold answer: answer 0", TRAIN[0]["supporting_facts"][0], "never retrieved", "joint F1",
                 "answer F1", "evidence recall", "Searches used: 1 of 6"):
        assert text in r["Feedback"]


def test_pareto_and_grpo_validation_sets_do_not_overlap():
    records = [record(i) for i in range(5000)]
    for seed in (0, 1, 2):
        pareto, validation = val_pools(seed, records)
        assert len(pareto) == PARETO_SIZE and len(validation) == GRPO_VAL_SIZE
        assert not {r["id"] for r in pareto} & {r["id"] for r in validation}
        assert val_pools(seed, list(records)) == (pareto, validation)  # deterministic
    assert val_pools(0, records)[0] != val_pools(1, records)[0]


@pytest.mark.skipif(not (DATA / "seed0/val.jsonl").exists(), reason="processed data not present")
def test_real_seed0_pools_do_not_overlap():
    pareto, validation = val_pools(0)
    ids = [r["id"] for r in pareto + validation]
    assert len(ids) == len(set(ids)) == PARETO_SIZE + GRPO_VAL_SIZE


def test_parallel_iterations_use_fresh_minibatches(tmp_path):
    import pickle

    run(tmp_path, budget=200, proposals=4)
    state = pickle.load(open(tmp_path / "gepa" / "gepa_state.bin", "rb"))
    trace = state["full_program_trace"] if isinstance(state, dict) else state.full_program_trace
    minibatches = [tuple(t["subsample_ids"]) for it in trace for t in it.get("tasks", [])]
    assert len(minibatches) >= 8
    assert len(set(minibatches)) == len(minibatches)  # no minibatch reused while the epoch lasts


def test_partly_failed_batch_keeps_paid_replies(tmp_path):
    client = FakeOpenAI()
    original = client.create
    failed = []

    def flaky(model, input):
        text = input if isinstance(input, str) else input[0]["content"]
        if text == "b" and not failed:
            failed.append(text)
            raise ConnectionError("timeout")
        return original(model, input)

    client.responses = SimpleNamespace(create=flaky)
    lm = ReflectionModel("fake-model", ledger=tmp_path / "r.json", client=client)
    with pytest.raises(ConnectionError):
        lm.batch_complete([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]])
    paid = lm.calls
    lm("a")  # GEPA's per-task retry of the prompt that succeeded: not paid again
    assert lm.calls == paid
    lm("b")
    assert lm.calls == paid + 1


def test_empty_reflection_reply_is_charged_and_rejected(tmp_path):
    client = FakeOpenAI()
    client.responses = SimpleNamespace(create=lambda model, input: SimpleNamespace(
        output_text="", status="incomplete", usage=client.usage))
    lm = ReflectionModel("fake-model", ledger=tmp_path / "r.json", client=client)
    with pytest.raises(RuntimeError):
        lm("prompt")
    assert lm.calls == 1 and lm.cost > 0 and lm.consecutive_failures == 1


def test_pareto_cache_serves_only_the_first_scoring_after_resume(tmp_path):
    (tmp_path / "gepa").mkdir()
    (tmp_path / "gepa" / "gepa_state.bin").write_bytes(b"")  # a resumed run
    seed = {COMPONENT: load_seed_prompt()}
    first = PerlAdapter(FakeBackend(), FakeRetriever(), [load_search_tool()], pareto_ids=[q["id"] for q in PARETO],
                        out_dir=tmp_path)
    first._first_pareto = False
    first.evaluate(PARETO, seed)  # writes the cache
    backend = FakeBackend()
    adapter = PerlAdapter(backend, FakeRetriever(), [load_search_tool()], pareto_ids=[q["id"] for q in PARETO],
                          out_dir=tmp_path)
    adapter.evaluate(PARETO, seed)
    assert backend.rollouts == 0  # the resumed run's seed scoring is reused
    adapter.evaluate(PARETO, seed)
    assert backend.rollouts == len(PARETO)  # any later Pareto scoring is generated (GEPA counts it)


def test_resume_refuses_a_different_run(tmp_path):
    run(tmp_path, budget=40)
    with pytest.raises(ValueError):
        run(tmp_path, budget=60, proposals=1)


def test_acceptance_needs_a_minimum_gain():
    accept = MarginAcceptance().should_accept
    proposal = lambda before, after: SimpleNamespace(subsample_scores_before=before, subsample_scores_after=after)
    assert not accept(proposal([0.158], [0.159]), None)
    assert accept(proposal([0.158], [0.158 + MIN_GAIN]), None)


def test_retriever_kind_comes_from_the_environment_and_is_recorded(tmp_path, monkeypatch):
    from perl.harness import backends

    loaded = []

    def load_retriever(kind=None):  # stands in for perl.retrieval.load_retriever (reads PERL_RETRIEVER)
        import os
        loaded.append(os.environ["PERL_RETRIEVER"])
        return FakeJevRetriever() if os.environ["PERL_RETRIEVER"] == "hybrid-jev" else FakeRetriever()

    monkeypatch.setenv("PERL_RETRIEVER", "hybrid-jev")
    monkeypatch.delenv("PERL_JEV_MAX_COST", raising=False)
    monkeypatch.setattr(perl.retrieval, "load_retriever", load_retriever, raising=False)
    monkeypatch.setattr(backends, "MLXBackend", lambda **kw: FakeBackend())
    monkeypatch.setattr(optimize, "val_pools", lambda seed: (PARETO, []))
    monkeypatch.setattr(optimize, "load_questions", lambda split, seed, n: TRAIN)
    monkeypatch.setattr(optimize, "ReflectionModel",
                        lambda model, cap_usd, ledger: ReflectionModel(model, cap_usd, ledger, client=FakeOpenAI()))
    optimize.main(["--out", str(tmp_path), "--backend", "mlx", "--budget", "40"])

    assert loaded == ["hybrid-jev"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["retriever"]["retriever"] == "hybrid-jev"
    assert summary["retriever"]["jev_stats"]["requests"] > 0
    assert json.loads((tmp_path / "run_identity.json").read_text())["retriever"] == "hybrid-jev"
    config = json.loads((tmp_path / "config.jsonl").read_text().splitlines()[-1])
    assert config["retriever"] == "hybrid-jev" and float(config["jev_max_cost"]) == optimize.JEV_MAX_COST


@pytest.mark.parametrize("stat", ["failed_searches", "capped_searches"])
def test_a_failed_or_capped_jev_search_stops_the_run(tmp_path, stat):
    retriever = FakeJevRetriever(fail_after=len(PARETO) + 5, stat=stat)  # fails during the first iteration
    with pytest.raises(RetrieverDegraded, match=stat):
        run(tmp_path, retriever=retriever)
    # the rollouts generated before the stop are still counted
    assert json.loads((tmp_path / "rollouts.json").read_text())["rollouts_generated"] > len(PARETO)
    assert not (tmp_path / "summary.json").exists()


def test_resume_refuses_a_different_retriever(tmp_path):
    run(tmp_path, budget=40)
    with pytest.raises(ValueError):
        run(tmp_path, budget=60, retriever=FakeJevRetriever())
