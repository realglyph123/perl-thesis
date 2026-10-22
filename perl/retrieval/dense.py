"""Dense retrieval with Qwen3-Embedding-0.6B (Zhang et al. 2025, arXiv 2506.05176), over the BM25 corpus.

The corpus is embedded once (experiments/embed/app.py) and saved on the perl-data volume next to the
BM25 index; every evaluation and training container loads the same vectors and encodes only the
search query, on the GPU when one is available.

Embedding choices (from the model card):
  * Paragraphs are encoded as "title\\ntext" with no prefix; queries as
    "Instruct: <TASK>\\nQuery:<query>" with the card's web-search retrieval instruction.
  * Last-token pooling with left padding, then L2 normalization; the score is the dot product.
  * Full 1024 dimensions; paragraphs are cut at 1,024 tokens (none of the corpus is longer in practice).

Index layout (save/load):
  <dense_dir>/embeddings.npy   float16 [num_docs, 1024], rows in BM25 docs.jsonl order
  <dense_dir>/meta.json        model, num_docs, sha1 of the doc_id order
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

MODEL = "Qwen/Qwen3-Embedding-0.6B"
DENSE_DIR = Path("data/index/qwen3-embedding-0.6b")
TASK = "Given a web search query, retrieve relevant passages that answer the query"
MAX_LENGTH = 1024


def doc_order_hash(docs):
    return hashlib.sha1("\n".join(d["doc_id"] for d in docs).encode("utf-8")).hexdigest()


def passage_text(doc):
    return f"{doc['title']}\n{doc['text']}"


def query_text(query):
    return f"Instruct: {TASK}\nQuery:{query}"


class Encoder:
    def __init__(self, model=MODEL, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.name = model
        self.device = device or os.environ.get("PERL_EMBED_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model, dtype=dtype).to(self.device).eval()

    def encode(self, texts, batch=64):
        """L2-normalized float32 embeddings, one row per text, in input order.

        Texts are batched by length to keep padding small; left padding puts every text's last
        token in the final position, which is the pooled one.
        """
        torch = self.torch
        texts = list(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), self.model.config.hidden_size), np.float32)
        for start in range(0, len(order), batch):
            rows = order[start:start + batch]
            enc = self.tokenizer([texts[i] for i in rows], max_length=MAX_LENGTH, padding=True,
                                 truncation=True, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model(**enc).last_hidden_state[:, -1]
            out[rows] = torch.nn.functional.normalize(hidden.float(), dim=-1).cpu().numpy()
        return out

    def encode_queries(self, queries):
        # One query per forward pass: in bf16, a padded batch changes each embedding slightly, so the
        # same query would retrieve differently in training (one at a time) and evaluation (batched).
        return self.encode([query_text(q) for q in queries], batch=1)

    def encode_passages(self, docs, batch=64):
        return self.encode([passage_text(d) for d in docs], batch=batch)


class DenseIndex:
    def __init__(self, embeddings, model=MODEL):
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.model = model

    def save(self, dense_dir, docs):
        dense_dir = Path(dense_dir)
        dense_dir.mkdir(parents=True, exist_ok=True)
        np.save(dense_dir / "embeddings.npy", self.embeddings.astype(np.float16))
        meta = {"model": self.model, "num_docs": len(docs), "dim": int(self.embeddings.shape[1]),
                "doc_order_sha1": doc_order_hash(docs)}
        (dense_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, dense_dir, docs):
        """docs: the BM25 index's docs, which fix the row order."""
        dense_dir = Path(dense_dir)
        meta = json.loads((dense_dir / "meta.json").read_text(encoding="utf-8"))
        if meta["num_docs"] != len(docs) or meta["doc_order_sha1"] != doc_order_hash(docs):
            raise ValueError(f"dense index at {dense_dir} does not match the BM25 docs; re-embed")
        return cls(np.load(dense_dir / "embeddings.npy"), meta["model"])

    def search(self, query_vecs, k):
        """Top-k (row, score) per query vector, best first; ties broken by row."""
        scores = np.asarray(query_vecs, dtype=np.float32) @ self.embeddings.T
        k = min(k, scores.shape[1])
        results = []
        for row in scores:
            top = np.argpartition(-row, k - 1)[:k] if k < len(row) else np.arange(len(row))
            results.append([(int(j), float(row[j])) for j in sorted(top, key=lambda j: (-row[j], j))])
        return results
