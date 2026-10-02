import json

import pytest

from perl.retrieval import Retriever
from perl.retrieval.bm25 import CORPUS, INDEX_DIR

DOCS = [
    {"doc_id": "d1", "title": "Scania", "text": "Scania is the southernmost province of Sweden."},
    {"doc_id": "d2", "title": "Spettekaka", "text": "Spettekaka is a Scanian cake, called spiddekaga in the dialect."},
    {"doc_id": "d3", "title": "Essence (magazine)", "text": "Essence is a monthly magazine for African-American women."},
    {"doc_id": "d4", "title": "Alt for Damene", "text": "Alt for Damene is a Norwegian weekly women's magazine."},
    {"doc_id": "d5", "title": "Doha", "text": "Doha is the capital city of Qatar."},
]


@pytest.fixture(scope="module")
def retriever():
    return Retriever.build(DOCS)


def test_hit_format(retriever):
    hits = retriever.search("Spettekaka cake")
    assert hits and set(hits[0]) == {"doc_id", "title", "text", "score"}
    assert hits[0]["doc_id"] == "d2"
    assert isinstance(hits[0]["score"], float)


def test_hits_sorted_and_capped_at_k(retriever):
    hits = retriever.search("magazine women Sweden", k=2)
    assert len(hits) == 2
    assert hits[0]["score"] >= hits[1]["score"]


def test_title_is_indexed(retriever):
    assert retriever.search("Damene")[0]["doc_id"] == "d4"


def test_stemming_matches_inflections(retriever):
    assert retriever.search("provinces")[0]["doc_id"] == "d1"


def test_only_matching_paragraphs_are_returned(retriever):
    assert [h["doc_id"] for h in retriever.search("Qatar", k=8)] == ["d5"]


@pytest.mark.parametrize("query", ["", "the of and", "zxqvbnm"])
def test_query_without_indexed_terms_returns_no_hits(retriever, query):
    assert retriever.search(query) == []


def test_k_larger_than_corpus(retriever):
    assert len(retriever.search("magazine", k=100)) <= len(DOCS)


def test_search_batch_matches_search(retriever):
    queries = ["Scania province", "", "weekly magazine"]
    assert retriever.search_batch(queries, k=3) == [retriever.search(q, k=3) for q in queries]


def test_save_load_round_trip(retriever, tmp_path):
    retriever.save(tmp_path)
    loaded = Retriever.load(tmp_path)
    for q in ["Spettekaka", "magazine women", "Doha Qatar capital"]:
        assert loaded.search(q) == retriever.search(q)


def test_load_rejects_other_tokenizer_settings(retriever, tmp_path):
    retriever.save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    meta["stemmer"] = "none"
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        Retriever.load(tmp_path)


@pytest.mark.skipif(not (INDEX_DIR / "meta.json").exists(), reason="build the index first")
def test_saved_index_covers_corpus():
    loaded = Retriever.load()
    with open(CORPUS, encoding="utf-8") as f:
        first = json.loads(f.readline())
    assert len(loaded.docs) == 255_600
    assert first["doc_id"] in {h["doc_id"] for h in loaded.search(f"{first['title']} {first['text']}")}
