import numpy as np
import pytest

from perl.retrieval import Retriever, load_retriever, retriever_settings
from perl.retrieval.dense import DenseIndex, query_text
from perl.retrieval.hybrid import HybridRetriever

DOCS = [
    {"doc_id": "d1", "title": "Scania", "text": "Scania is the southernmost province of Sweden."},
    {"doc_id": "d2", "title": "Spettekaka", "text": "Spettekaka is a Scanian cake, called spiddekaga in the dialect."},
    {"doc_id": "d3", "title": "Essence (magazine)", "text": "Essence is a monthly magazine for African-American women."},
    {"doc_id": "d4", "title": "Alt for Damene", "text": "Alt for Damene is a Norwegian weekly women's magazine."},
    {"doc_id": "d5", "title": "Doha", "text": "Doha is the capital city of Qatar."},
]
# Hand-made "meanings": the dense side knows that a dessert is a cake, which BM25 cannot match.
CONCEPTS = {"cake": 0, "dessert": 0, "sweden": 1, "scania": 1, "scanian": 1, "magazine": 2, "qatar": 3, "doha": 3}


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def _vec(self, text):
        v = np.zeros(4, np.float32)
        for word in text.lower().replace(",", " ").replace(".", " ").split():
            if word in CONCEPTS:
                v[CONCEPTS[word]] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_queries(self, queries):
        self.calls.append(list(queries))
        return np.stack([self._vec(q) for q in queries])

    def encode_passages(self, docs):
        return np.stack([self._vec(f"{d['title']} {d['text']}") for d in docs])


@pytest.fixture(scope="module")
def parts():
    bm25 = Retriever.build(DOCS)
    encoder = FakeEncoder()
    return bm25, DenseIndex(encoder.encode_passages(bm25.docs), "fake"), encoder


def test_dense_finds_paraphrase_bm25_misses(parts):
    bm25, dense, encoder = parts
    assert bm25.search("Swedish dessert") == []  # no shared terms after stemming
    hits = HybridRetriever(bm25, dense, encoder).search("Swedish dessert", k=2)
    assert hits[0]["doc_id"] == "d2"


def test_fusion_rewards_agreement_and_keeps_hit_format(parts):
    bm25, dense, encoder = parts
    hits = HybridRetriever(bm25, dense, encoder).search("Scanian cake", k=3)
    assert hits[0]["doc_id"] == "d2"  # top of both lists
    assert set(hits[0]) == {"doc_id", "title", "text", "score"}
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)


def test_batch_matches_single_and_is_deterministic(parts):
    bm25, dense, encoder = parts
    hybrid = HybridRetriever(bm25, dense, encoder)
    queries = ["Scanian cake", "women's magazine", "capital of Qatar"]
    batch = hybrid.search_batch(queries, k=3)
    assert batch == [hybrid.search(q, k=3) for q in queries]
    assert batch == hybrid.search_batch(queries, k=3)


def test_empty_query_and_k_zero(parts):
    bm25, dense, encoder = parts
    hybrid = HybridRetriever(bm25, dense, encoder)
    assert hybrid.search_batch(["", "Doha"], k=2)[0] == []
    assert hybrid.search_batch(["Doha"], k=0) == [[]]


def test_dense_only_ignores_bm25(parts):
    bm25, dense, encoder = parts
    hits = HybridRetriever(bm25, dense, encoder, use_bm25=False).search("Doha", k=1)
    assert hits[0]["doc_id"] == "d5"
    assert retriever_settings(HybridRetriever(bm25, dense, encoder, use_bm25=False))["retriever"] == "dense"
    assert retriever_settings(bm25) == {"retriever": "bm25"}


def test_dense_index_round_trip_and_order_check(parts, tmp_path):
    bm25, dense, _ = parts
    dense.save(tmp_path, bm25.docs)
    loaded = DenseIndex.load(tmp_path, bm25.docs)
    np.testing.assert_allclose(loaded.embeddings, dense.embeddings, atol=1e-3)
    with pytest.raises(ValueError, match="re-embed"):
        DenseIndex.load(tmp_path, list(reversed(bm25.docs)))


def test_query_instruction_format():
    assert query_text("x") == ("Instruct: Given a web search query, retrieve relevant passages that answer "
                               "the query\nQuery:x")


def test_load_retriever_rejects_unknown_kind(monkeypatch):
    monkeypatch.setenv("PERL_RETRIEVER", "colbert")
    with pytest.raises(ValueError, match="PERL_RETRIEVER"):
        load_retriever()


class FakeJev:
    """Stands in for the Jev endpoint: scores a paragraph by whether it mentions the query's last word."""

    def __init__(self, fail=False):
        self.payloads = []
        self.fail = fail

    def __call__(self, payload):
        self.payloads.append(payload)
        if self.fail:
            raise TimeoutError
        query = next(iter(payload["questions"].values()))["criteria"]["true"].split()[-1].lower()
        return {"answers": {line: {"type": "noul", "noul": 0.9 if query in text.lower() else 0.1}
                            for line, text in payload["state"]["lines"].items()},
                "usage": {"cost": 0.001}}


def jev_retriever(parts, transport):
    from perl.retrieval.jev import JevReranker, JevRetriever

    bm25, dense, encoder = parts
    return JevRetriever(HybridRetriever(bm25, dense, encoder),
                        JevReranker("key", transport=transport, retry_pause=0), depth=5)


def test_jev_reorders_candidates_and_caches_repeats(parts):
    transport = FakeJev()
    retriever = jev_retriever(parts, transport)
    hits = retriever.search("magazine Norwegian", k=2)
    assert hits[0]["doc_id"] == "d4" and hits[0]["score"] == 0.9
    payload = transport.payloads[0]
    assert payload["model"] == "typesafe/jev-1.13" and payload["provider"]["data_collection"] == "deny"
    assert len(payload["state"]["lines"]) == len(payload["questions"]) <= 5
    retriever.search("magazine Norwegian", k=2)
    stats = retriever.settings()["jev_stats"]
    assert len(transport.payloads) == 1 and stats["requests"] == 1 and stats["cached_judgments"] > 0
    assert stats["cost"] == pytest.approx(0.001)


def test_jev_failure_keeps_hybrid_order_and_is_counted(parts):
    bm25, dense, encoder = parts
    retriever = jev_retriever(parts, FakeJev(fail=True))
    assert retriever.search_batch(["Scanian cake"], k=3) == HybridRetriever(bm25, dense, encoder).search_batch(
        ["Scanian cake"], k=3)
    assert retriever.settings()["jev_stats"]["failed_searches"] == 1


def test_hybrid_jev_needs_a_key(monkeypatch):
    from perl.retrieval.jev import JevReranker

    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="JEV_API_KEY"):
        JevReranker.from_env()


def test_jev_stops_at_cost_cap(parts):
    from perl.retrieval.jev import JevReranker, JevRetriever

    bm25, dense, encoder = parts
    transport = FakeJev()
    retriever = JevRetriever(HybridRetriever(bm25, dense, encoder),
                             JevReranker("key", transport=transport, max_cost=0.001), depth=5)
    for query in ["Doha", "Scania", "magazine"]:  # one at a time: parallel requests may overshoot by a few
        retriever.search(query, k=2)
    stats = retriever.settings()["jev_stats"]
    assert stats["requests"] == 1 and stats["capped_searches"] == 2 and len(transport.payloads) == 1


@pytest.mark.parametrize("error", [
    lambda: __import__("http.client").client.IncompleteRead(b"partial"),
    lambda: __import__("http.client").client.BadStatusLine("garbage"),
])
def test_jev_http_errors_fall_back_and_are_counted(parts, error):
    calls = []

    def transport(payload):
        calls.append(payload)
        raise error()

    bm25, dense, encoder = parts
    retriever = jev_retriever(parts, transport)
    assert retriever.search_batch(["Scanian cake"], k=3) == HybridRetriever(bm25, dense, encoder).search_batch(
        ["Scanian cake"], k=3)
    from perl.retrieval.jev import ATTEMPTS
    assert len(calls) == ATTEMPTS and retriever.settings()["jev_stats"]["failed_searches"] == 1


def test_jev_unreadable_cost_keeps_the_judgment(parts):
    def transport(payload):
        reply = FakeJev()(payload)
        reply["usage"] = {"cost": None}
        return reply

    retriever = jev_retriever(parts, transport)
    hits = retriever.search("magazine Norwegian", k=2)
    stats = retriever.settings()["jev_stats"]
    assert hits[0]["doc_id"] == "d4" and stats["requests"] == 1 and stats["cost"] == 0.0


def test_check_retriever_stops_on_any_fallback(parts):
    from perl.retrieval import RetrieverDegraded, check_retriever

    bm25, _, _ = parts
    check_retriever(bm25)  # BM25 cannot degrade
    retriever = jev_retriever(parts, FakeJev())
    retriever.search("Doha", k=2)
    check_retriever(retriever)
    failing = jev_retriever(parts, FakeJev(fail=True))
    failing.search("Doha", k=2)
    with pytest.raises(RetrieverDegraded):
        check_retriever(failing)


def test_queries_are_encoded_one_at_a_time():
    from perl.retrieval.dense import Encoder

    seen = []
    encoder = Encoder.__new__(Encoder)
    encoder.encode = lambda texts, batch=64: seen.append(batch) or np.zeros((len(texts), 4), np.float32)
    encoder.encode_queries(["a", "b c"])
    assert seen == [1]


def test_jev_is_not_retried_after_a_failed_search(parts):
    transport = FakeJev(fail=True)
    retriever = jev_retriever(parts, transport)
    retriever.search("Doha", k=2)
    retriever.search("Scania", k=2)
    from perl.retrieval.jev import ATTEMPTS
    assert len(transport.payloads) == ATTEMPTS  # every attempt for the first search, none for the second
    assert retriever.settings()["jev_stats"]["failed_searches"] == 2


def test_jev_retries_a_brief_outage(parts):
    """Five failures in a row are retried; the search is still reranked."""
    from perl.retrieval.jev import ATTEMPTS

    class Flaky(FakeJev):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def __call__(self, payload):
            self.calls += 1
            if self.calls < ATTEMPTS:
                raise TimeoutError
            return super().__call__(payload)

    retriever = jev_retriever(parts, Flaky())
    assert retriever.search("magazine Norwegian", k=2)[0]["doc_id"] == "d4"
    assert retriever.settings()["jev_stats"]["failed_searches"] == 0
