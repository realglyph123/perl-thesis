from perl.harness.format import LIMIT_REACHED
from perl.harness.oracle import load_oracle_prompt, oracle_question, run_oracle

DOCS = {
    "a1": {"doc_id": "a1", "title": "Alpha", "text": "Alpha text."},
    "b2": {"doc_id": "b2", "title": "Beta", "text": " ".join(["word"] * 250)},
    "c3": {"doc_id": "c3", "title": "Gamma", "text": "Gamma text."},
}
RECORD = {"id": "musique_2hop__1", "question": "Who?", "answer": "Alpha",
          "supporting_facts": ["a1", "b2"]}


class NoToolBackend:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, conversations, tools):
        assert tools == []
        self.seen += conversations
        return [self.replies.pop(0) for _ in conversations]


def test_question_holds_every_gold_paragraph_and_nothing_else():
    text = oracle_question(RECORD, DOCS)
    assert text.startswith("Who?\n\nParagraphs:\n\n")
    assert "[a1] Alpha\nAlpha text." in text and "[b2] Beta\n" in text and "c3" not in text
    assert " ".join(["word"] * 200) + " …" in text  # same 200-word truncation as search results


def test_order_is_shuffled_but_fixed_per_question():
    a = oracle_question(RECORD, DOCS)
    assert a == oracle_question(RECORD, DOCS)
    texts = [oracle_question({**RECORD, "id": f"q{i}"}, DOCS) for i in range(20)]
    orders = {t.index("[a1]") < t.index("[b2]") for t in texts}
    assert orders == {True, False}


def test_run_oracle_has_no_tool_and_records_gold_as_seen():
    backend = NoToolBackend(["<answer> Alpha </answer>\n<cite> a1, zz </cite>"])
    [episode] = run_oracle([RECORD], backend, DOCS)
    assert episode.messages[0]["content"] == load_oracle_prompt()
    assert episode.finish == "answered" and episode.searches == 0
    assert episode.answer == "Alpha" and episode.cited == ["a1", "zz"]
    assert episode.trace()["unretrieved_cited"] == ["zz"]


def test_a_tool_call_anyway_is_refused_then_answered():
    call = '<tool_call>\n{"name": "search", "arguments": {"query": "x"}}\n</tool_call>'
    backend = NoToolBackend([call, "<answer> Alpha </answer>\n<cite> a1 </cite>"])
    [episode] = run_oracle([RECORD], backend, DOCS)
    assert episode.messages[3] == {"role": "tool", "content": LIMIT_REACHED}
    assert episode.answer == "Alpha" and episode.searches == 0
