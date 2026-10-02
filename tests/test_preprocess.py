import json
from collections import Counter
from pathlib import Path

import pytest

from perl.data.preprocess import (
    OUT, convert_hotpot, convert_musique, doc_id, stratified_sample, stratified_split,
)
from perl.tracking.runLogger import RunLog, answer_with_model


def hotpot_row():
    return {
        "id": "h1", "question": "Q?", "answer": "A", "type": "bridge", "level": "hard",
        "context": {"title": ["X", "Y", "Z"],
                    "sentences": [["X one.", " X two."], ["Y one."], ["Z one."]]},
        "supporting_facts": {"title": ["X", "X", "Y"]},
    }


def musique_row(duplicate_title=False):
    t = "Same" if duplicate_title else "Other"
    return {
        "id": "2hop__1_2", "question": "Q?", "answer": "A",
        "paragraphs": [
            {"idx": 0, "title": "Same", "paragraph_text": "first", "is_supporting": True},
            {"idx": 1, "title": "Noise", "paragraph_text": "noise", "is_supporting": False},
            {"idx": 2, "title": t, "paragraph_text": "second", "is_supporting": True},
        ],
        "question_decomposition": [{"paragraph_support_idx": 2}, {"paragraph_support_idx": 0}],
        "answer_aliases": ["Alias"],
    }


def test_hotpot_sentence_labels_collapse_to_paragraphs():
    record, paragraphs = convert_hotpot(hotpot_row(), Counter())
    assert paragraphs[0]["text"] == "X one. X two."
    assert record["supporting_facts"] == [doc_id("X", "X one. X two."), doc_id("Y", "Y one.")]
    assert record["stratum"] == "bridge-hard"


def test_hotpot_missing_title_is_counted():
    row = hotpot_row()
    row["supporting_facts"]["title"].append("Absent")
    missing = Counter()
    record, _ = convert_hotpot(row, missing)
    assert missing["hotpotqa"] == 1 and len(record["supporting_facts"]) == 2


def test_musique_duplicate_titles_get_distinct_ids():
    record, _ = convert_musique(musique_row(duplicate_title=True), Counter())
    assert len(set(record["supporting_facts"])) == 2


def test_musique_support_follows_hop_order():
    record, _ = convert_musique(musique_row(), Counter())
    assert record["supporting_facts"] == [doc_id("Other", "second"), doc_id("Same", "first")]
    assert record["stratum"] == "2hop"


def test_answer_aliases_are_removed():
    musique, _ = convert_musique(musique_row(), Counter())
    assert "answer_aliases" not in musique


def fake_records(n):
    return [{"id": f"r{i}", "source": "s" if i % 2 else "t", "stratum": f"k{i % 3}"} for i in range(n)]


def test_split_is_disjoint_deterministic_and_seed_dependent():
    records = fake_records(540)  # 6 groups of 90, divisible by 9
    train, val = stratified_split(records, 7 / 9, seed=0)
    assert len(train) == 420 and len(val) == 120
    assert not {r["id"] for r in train} & {r["id"] for r in val}
    assert stratified_split(records, 7 / 9, seed=0) == (train, val)
    assert stratified_split(records, 7 / 9, seed=1)[0] != train


def test_sample_keeps_stratum_proportions():
    sample = stratified_sample(fake_records(540), 0.2, seed=0)
    assert Counter(r["stratum"] for r in sample) == {"k0": 36, "k1": 36, "k2": 36}


def test_answer_with_model_accepts_custom_pretrained_llm(monkeypatch):
    seen = {}

    class FakeLLM:
        def __init__(self, model, trust_remote_code):
            seen["model"] = model
            seen["trust_remote_code"] = trust_remote_code

        def generate(self, prompts, params):
            seen["prompts"] = prompts
            seen["params"] = params
            return [type("Result", (), {"outputs": [type("Output", (), {"text": "custom answer"})()]})()]

    def fake_loader(model_name, *, trust_remote_code):
        return FakeLLM(model_name, trust_remote_code)

    monkeypatch.setattr("perl.tracking.runLogger._load_vllm_llm", fake_loader)
    assert answer_with_model("hello", model_name="meta-llama/Llama-3.1-8B-Instruct") == "custom answer"
    assert seen["model"] == "meta-llama/Llama-3.1-8B-Instruct"


def test_runlog_tracks_samples_rollouts_and_plateau(tmp_path):
    log = RunLog("PERL", "train", 0, str(tmp_path))
    log.add(samples=5, rollouts=2)
    assert log.samples == 5
    assert log.rollouts == 2

    assert log.validation(step=1, joint_f1=0.80) is False
    assert log.validation(step=2, joint_f1=0.80) is False
    assert log.validation(step=3, joint_f1=0.80) is False
    assert log.validation(step=4, joint_f1=0.80) is True

    records = [json.loads(line) for line in (tmp_path / "PERL-train-seed0.jsonl").read_text().splitlines()]
    assert any(r["event"] == "samples_seen" for r in records)
    assert any(r["event"] == "rollouts_consumed" for r in records)
    assert any(r["event"] == "validation_score" for r in records)


@pytest.mark.skipif(not (OUT / "test.jsonl").exists(), reason="run preprocessing first")
def test_processed_outputs_are_consistent():
    load = lambda p: [json.loads(line) for line in open(p)]
    corpus = {d["doc_id"] for d in load(OUT / "corpus.jsonl")}
    test = load(OUT / "test.jsonl")
    for seed_dir in sorted(Path(OUT).glob("seed*")):
        train, val = load(seed_dir / "train.jsonl"), load(seed_dir / "val.jsonl")
        ids = [{r["id"] for r in rows} for rows in (train, val, test)]
        assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        for r in train + val + test:
            assert set(r) == {"id", "source", "question", "answer", "supporting_facts"}  # manuscript B.1.a
            assert r["supporting_facts"] and set(r["supporting_facts"]) <= corpus
