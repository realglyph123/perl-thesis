"""Hybrid retrieval: BM25 and dense (Qwen3-Embedding-0.6B) results merged by reciprocal rank fusion.

Each retriever returns its top DEPTH paragraphs; a paragraph's fused score is the sum of
1 / (RRF_K + rank) over the lists it appears in (Cormack et al. 2009, k = 60), so exact entity
matches from BM25 and paraphrase matches from the embeddings both reach the top k. Ties are broken
by corpus order, so the same query always returns the same paragraphs.

Hits have the same format as BM25's: {"doc_id", "title", "text", "score"}, with the fused score.
"""

DEPTH = 50
RRF_K = 60


class HybridRetriever:
    def __init__(self, bm25, dense, encoder, depth=DEPTH, rrf_k=RRF_K, use_bm25=True):
        self.bm25 = bm25
        self.dense = dense
        self.encoder = encoder
        self.depth = depth
        self.rrf_k = rrf_k
        self.use_bm25 = use_bm25  # False: dense only
        self.row = {d["doc_id"]: i for i, d in enumerate(bm25.docs)}

    @property
    def docs(self):
        return self.bm25.docs

    def settings(self):
        return {"retriever": "hybrid" if self.use_bm25 else "dense", "embedding_model": self.dense.model,
                "depth": self.depth, "rrf_k": self.rrf_k}

    def search(self, query: str, k: int = 8) -> list[dict]:
        return self.search_batch([query], k)[0]

    def search_batch(self, queries: list[str], k: int = 8) -> list[list[dict]]:
        queries = list(queries)
        if not queries or k <= 0:
            return [[] for _ in queries]
        live = [i for i, q in enumerate(queries) if q.strip()]
        dense_hits = dict(zip(live, self.dense.search(self.encoder.encode_queries([queries[i] for i in live]),
                                                      self.depth))) if live else {}
        lexical = self.bm25.search_batch(queries, k=self.depth) if self.use_bm25 else [[] for _ in queries]
        results = []
        for i in range(len(queries)):
            fused = {}
            for rank, (row, _) in enumerate(dense_hits.get(i, []), 1):
                fused[row] = fused.get(row, 0.0) + 1 / (self.rrf_k + rank)
            for rank, hit in enumerate(lexical[i], 1):
                row = self.row[hit["doc_id"]]
                fused[row] = fused.get(row, 0.0) + 1 / (self.rrf_k + rank)
            top = sorted(fused, key=lambda r: (-fused[r], r))[:k]
            results.append([{**self.docs[r], "score": fused[r]} for r in top])
        return results
