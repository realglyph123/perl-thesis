import os

from perl.retrieval.bm25 import Retriever

__all__ = ["Retriever", "load_retriever", "RETRIEVERS", "check_retriever", "RetrieverDegraded"]

RETRIEVERS = ("bm25", "dense", "hybrid", "hybrid-jev")


def load_retriever(kind=None):
    """The experiment's retrieval tool, chosen by PERL_RETRIEVER (bm25, dense, hybrid or hybrid-jev).

    Every kind loads the BM25 index (PERL_INDEX_DIR), whose docs.jsonl fixes the corpus; dense and
    hybrid also load the embeddings from PERL_DENSE_DIR; hybrid-jev reranks hybrid results with Jev
    (needs JEV_API_KEY).
    """
    from perl.retrieval.bm25 import INDEX_DIR

    kind = kind or os.environ.get("PERL_RETRIEVER", "bm25")
    if kind not in RETRIEVERS:
        raise ValueError(f"PERL_RETRIEVER must be one of {RETRIEVERS}, not {kind!r}")
    bm25 = Retriever.load(os.environ.get("PERL_INDEX_DIR", INDEX_DIR))
    if kind == "bm25":
        return bm25
    from perl.retrieval.dense import DENSE_DIR, DenseIndex, Encoder
    from perl.retrieval.hybrid import HybridRetriever

    dense = DenseIndex.load(os.environ.get("PERL_DENSE_DIR", DENSE_DIR), bm25.docs)
    retriever = HybridRetriever(bm25, dense, Encoder(dense.model), use_bm25=kind != "dense")
    if kind == "hybrid-jev":
        from perl.retrieval.jev import JevReranker, JevRetriever

        retriever = JevRetriever(retriever, JevReranker.from_env())
    return retriever


def retriever_settings(retriever):
    return retriever.settings() if hasattr(retriever, "settings") else {"retriever": "bm25"}


class RetrieverDegraded(RuntimeError):
    """A hybrid-jev search fell back to plain hybrid order (cost cap reached or Jev failing)."""


def check_retriever(retriever):
    """Stop a run whose retrieval tool changed partway: every condition must use one tool throughout.

    hybrid-jev searches that hit the cost cap or a failing Jev endpoint fall back to plain hybrid order
    and are only counted; this turns that count into an error.
    """
    stats = retriever_settings(retriever).get("jev_stats") or {}
    if stats.get("capped_searches") or stats.get("failed_searches"):
        raise RetrieverDegraded(f"hybrid-jev searches fell back to plain hybrid order: {stats}")
