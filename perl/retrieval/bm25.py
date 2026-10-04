"""BM25 retrieval tool (the experiment's retrieval tool input, Chapter IV, B.2.a).

Lexical search over data/processed/corpus.jsonl with bm25s. Every condition (A-D)
calls the same index, so retrieval is held fixed across the experiment
(Chapter III, Assumption 2).

Indexing choices:
  * Each paragraph is indexed as "title\\ntext". Titles carry the entity name,
    which is often the only overlap between a multi-hop question and its paragraph.
  * Lowercasing, bm25s English stopwords, Snowball English stemming (PyStemmer),
    and bm25s defaults for the scoring variant and parameters (Lucene, k1=1.5, b=0.75).
  * Only paragraphs sharing at least one term with the query are returned, so a
    search can give fewer than k hits; a query with no indexed terms (empty, only
    stopwords, or unseen words) returns no hits instead of raising.

Index layout (save/load):
  <index_dir>/docs.jsonl     {doc_id, title, text} in index order
  <index_dir>/meta.json      tokenizer settings and corpus size
  <index_dir>/*.index.*      bm25s arrays and vocabulary

Build the index: python -m perl.retrieval --corpus data/processed/corpus.jsonl --out data/index/bm25
"""

import json
from pathlib import Path

import bm25s
import Stemmer

CORPUS = Path("data/processed/corpus.jsonl")
INDEX_DIR = Path("data/index/bm25")
STOPWORDS = "en"
STEMMER = "english"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _tokenize(texts):
    return bm25s.tokenize(texts, stopwords=STOPWORDS, stemmer=Stemmer.Stemmer(STEMMER),
                          return_ids=False, show_progress=False)


class Retriever:
    def __init__(self, docs, model):
        self.docs = docs
        self.model = model

    @classmethod
    def build(cls, corpus=CORPUS):
        """corpus: path to a corpus.jsonl, or a list of {doc_id, title, text}."""
        docs = read_jsonl(corpus) if isinstance(corpus, (str, Path)) else list(corpus)
        model = bm25s.BM25()
        model.index(_tokenize([f"{d['title']}\n{d['text']}" for d in docs]), show_progress=False)
        return cls(docs, model)

    def save(self, index_dir=INDEX_DIR):
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(index_dir, show_progress=False)
        write_jsonl(index_dir / "docs.jsonl", self.docs)
        meta = {"num_docs": len(self.docs), "stopwords": STOPWORDS, "stemmer": STEMMER,
                "bm25s_version": bm25s.__version__}
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir=INDEX_DIR):
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        if (meta["stopwords"], meta["stemmer"]) != (STOPWORDS, STEMMER):
            raise ValueError(f"index at {index_dir} was built with different tokenizer settings; rebuild it")
        docs = read_jsonl(index_dir / "docs.jsonl")
        model = bm25s.BM25.load(index_dir, show_progress=False)
        assert len(docs) == meta["num_docs"], "docs.jsonl does not match the index"
        return cls(docs, model)

    def search(self, query: str, k: int = 8) -> list[dict]:
        return self.search_batch([query], k)[0]

    def search_batch(self, queries: list[str], k: int = 8) -> list[list[dict]]:
        """Top-k hits per query, best first: {"doc_id", "title", "text", "score"}."""
        k = min(k, len(self.docs))
        vocab = self.model.vocab_dict
        tokens = [[t for t in q if t and t in vocab] for q in _tokenize(list(queries))]
        results = [[] for _ in tokens]
        live = [i for i, q in enumerate(tokens) if q]
        if not live or k <= 0:
            return results
        ids, scores = self.model.retrieve([tokens[i] for i in live], k=k, show_progress=False)
        for i, row_ids, row_scores in zip(live, ids, scores):
            results[i] = [{**self.docs[j], "score": float(s)}
                          for j, s in zip(row_ids, row_scores) if s > 0]
        return results

