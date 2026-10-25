import json

from perl.harness.format import (
    INVALID_CALL, LIMIT_REACHED, NO_RESULTS, load_search_tool, load_seed_prompt,
    parse_final, parse_tool_calls, render_results, truncate,
)
from perl.harness.loop import run_episodes


def call(query):
    return f'<tool_call>\n{json.dumps({"name": "search", "arguments": {"query": query}})}\n</tool_call>'


def final(answer, *ids):
    return f"<answer> {answer} </answer>\n<cite> {', '.join(ids)} </cite>"


def hit(doc_id, title="T", text="some text"):
    return {"doc_id": doc_id, "title": title, "text": text, "score": 1.0}


class ScriptedBackend:
    """Replays a fixed list of assistant turns per question, keyed by the user message."""

    def __init__(self, scripts):
        self.scripts = {q: list(turns) for q, turns in scripts.items()}
        self.calls = 0

    def chat(self, conversations, tools):
        self.calls += 1
        assert tools == [load_search_tool()]
        return [self.scripts[messages[1]["content"]].pop(0) for messages in conversations]


class FakeRetriever:
    def __init__(self, results=None):
        self.results = results or {}
        self.batches = []

    def search_batch(self, queries, k=8):
        self.batches.append(list(queries))
        return [self.results.get(q, [])[:k] for q in queries]


def run(scripts, retriever=None, **kwargs):
    questions = [{"id": f"q{i}", "question": q} for i, q in enumerate(scripts)]
    return run_episodes(questions, ScriptedBackend(scripts), retriever or FakeRetriever(),
                        load_seed_prompt(), [load_search_tool()], **kwargs)


def tool_messages(episode):
    return [m["content"] for m in episode.messages if m["role"] == "tool"]


# --- parsing and rendering ---

def test_parse_tool_calls_valid_and_invalid():
    text = (call("Zhejiang south") + "\n<tool_call>\nnot json\n</tool_call>"
            + '\n<tool_call>{"name": "lookup", "arguments": {"query": "x"}}</tool_call>'
            + '\n<tool_call>{"name": "search", "arguments": "{\\"query\\": \\"as string\\"}"}</tool_call>'
            + '\n<tool_call>{"name": "search", "arguments": {"query": "  "}}</tool_call>')
    assert parse_tool_calls(text) == ["Zhejiang south", None, None, "as string", None]


def test_unterminated_tool_call_is_invalid():
    assert parse_tool_calls('<tool_call>\n{"name": "search", "argu') == [None]


def test_parse_final_takes_last_tags_and_cleans_ids():
    text = final("wrong", "a") + "\nActually:\n" + final("Chen Zheng", "[abc]", "def", "abc")
    assert parse_final(text) == ("Chen Zheng", ["abc", "def"])
    assert parse_final("no tags here") == ("", [])
    assert parse_final("<cite> abc </cite>") == ("", [])  # no answer -> no citations
    assert parse_final("<answer> A </answer>") == ("A", [])


def test_render_truncates_marks_repeats_and_handles_no_hits():
    seen = set()
    long_text = " ".join(f"w{i}" for i in range(250))
    first = render_results([hit("a", "Fujian", long_text), hit("b", "Chen")], seen)
    assert first.startswith("[a] Fujian\nw0 w1")
    assert first.split("\n\n")[0].endswith("w199 …")
    assert seen == {"a", "b"}
    assert render_results([hit("a", "Fujian")], seen) == "[a] Fujian (shown above)"
    assert render_results([], seen) == NO_RESULTS
    assert truncate("short text") == "short text"


# --- the loop ---

def test_answer_without_searching():
    [e] = run({"Q?": [final("A", "x")]})
    assert (e.finish, e.searches, e.answer, e.cited) == ("answered", 0, "A", ["x"])
    assert e.prediction() == {"id": "q0", "answer": "A", "cited": ["x"]}
    assert [m["role"] for m in e.messages] == ["system", "user", "assistant"]


def test_search_then_answer():
    retriever = FakeRetriever({"south of Zhejiang": [hit("fj", "Fujian")]})
    [e] = run({"Q?": [call("south of Zhejiang"), final("Fujian", "fj")]}, retriever)
    assert (e.finish, e.searches, e.answer, e.cited) == ("answered", 1, "Fujian", ["fj"])
    assert tool_messages(e) == ["[fj] Fujian\nsome text"]
    assert e.trace()["unretrieved_cited"] == []
    assert e.trace()["retrieved"] == ["fj"]


def test_citing_an_unretrieved_id_is_kept_and_reported():
    [e] = run({"Q?": [call("q"), final("A", "typo1234")]}, FakeRetriever({"q": [hit("real1234")]}))
    assert e.cited == ["typo1234"]
    assert e.trace()["unretrieved_cited"] == ["typo1234"]


def test_two_calls_in_one_turn_get_two_responses_in_one_batch():
    retriever = FakeRetriever({"a": [hit("1")], "b": [hit("2")]})
    [e] = run({"Q?": [call("a") + "\n" + call("b"), final("A", "1", "2")]}, retriever)
    assert e.searches == 2
    assert tool_messages(e) == ["[1] T\nsome text", "[2] T\nsome text"]
    assert retriever.batches == [["a", "b"]]


def test_invalid_call_gets_error_and_counts_toward_limit():
    [e] = run({"Q?": ["<tool_call>oops</tool_call>", final("A")]})
    assert tool_messages(e) == [INVALID_CALL]
    assert e.searches == 1


def test_search_limit():
    turns = [call(f"q{i}") for i in range(7)] + [final("A")]
    retriever = FakeRetriever()
    [e] = run({"Q?": turns}, retriever)
    responses = tool_messages(e)
    assert e.searches == 6 and len(retriever.batches) == 6
    assert responses[:6] == [NO_RESULTS] * 6 and responses[6] == LIMIT_REACHED
    assert e.finish == "answered"


def test_model_that_never_answers_hits_turn_limit():
    [e] = run({"Q?": [call("q")] * 8})
    assert (e.finish, e.answer, e.cited) == ("turn_limit", "", [])
    assert e.searches == 6


def test_repeated_paragraph_across_searches_is_shown_once():
    retriever = FakeRetriever({"a": [hit("1", "One")], "b": [hit("1", "One"), hit("2", "Two")]})
    [e] = run({"Q?": [call("a"), call("b"), final("A", "1", "2")]}, retriever)
    assert tool_messages(e) == ["[1] One\nsome text", "[1] One (shown above)\n\n[2] Two\nsome text"]


def test_episodes_run_in_lockstep_with_batched_retrieval():
    retriever = FakeRetriever({"x": [hit("1")], "y": [hit("2")]})
    scripts = {"Q1?": [call("x"), final("A", "1")],
               "Q2?": [final("B")],
               "Q3?": [call("y"), call("x"), final("C", "1", "2")]}
    questions = [{"id": f"q{i}", "question": q} for i, q in enumerate(scripts)]
    backend = ScriptedBackend(scripts)
    episodes = run_episodes(questions, backend, retriever, load_seed_prompt(), [load_search_tool()])
    assert [e.answer for e in episodes] == ["A", "B", "C"]   # input order kept
    assert retriever.batches == [["x", "y"], ["x"]]          # one search_batch per round
    assert backend.calls == 3


def test_seed_prompt_and_tool_match_design_decisions():
    prompt = load_seed_prompt()
    assert "{question}" not in prompt  # the question is the user message
    assert "up to 6 times" in prompt and "<answer>" in prompt and "<cite>" in prompt
    tool = load_search_tool()["function"]
    assert tool["name"] == "search" and tool["parameters"]["required"] == ["query"]


def xml_call(query, name="search"):
    """A Qwen3.5 tool call, as its chat template writes one."""
    return (f"<tool_call>\n<function={name}>\n<parameter=query>\n{query}\n</parameter>\n"
            f"</function>\n</tool_call>")


def test_qwen3_5_xml_tool_calls():
    assert parse_tool_calls("Let me look.\n\n" + xml_call("Eiffel Tower height")) == ["Eiffel Tower height"]
    assert parse_tool_calls(xml_call("a") + "\n" + xml_call("b")) == ["a", "b"]
    assert parse_tool_calls(xml_call("1984")) == ["1984"]  # stays a string, unlike a JSON-decoded value
    assert parse_tool_calls(xml_call("x", name="lookup")) == [None]
    assert parse_tool_calls(xml_call("  ")) == [None]
    assert parse_tool_calls("<tool_call>\n<function=search>\n<parameter=query>\ncut off") == [None]
    assert parse_tool_calls("<tool_call>\n<function=search>\nstray <parameter=query>\nq\n</parameter>\n"
                            "</function>\n</tool_call>") == [None]
    # Qwen3's JSON calls are read as before
    assert parse_tool_calls('<tool_call>\n{"name": "search", "arguments": {"query": "q"}}\n</tool_call>') == ["q"]
