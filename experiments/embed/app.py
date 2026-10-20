"""Embed the corpus once with Qwen3-Embedding-0.6B and save it on the perl-data volume.

  modal run --detach experiments/embed/app.py                 # embed, then measure recall
  modal run experiments/embed/app.py::recall                  # recall only (index already built)
  modal run experiments/embed/app.py::recall_jev --n 20       # Jev reranking (paid API): pilot, then --n 0

The vectors go to /data/index/qwen3-embedding-0.6b/ next to the BM25 index (/data/index/bm25/,
whose docs.jsonl fixes the row order). Evaluation and training containers load them with
PERL_RETRIEVER=dense or hybrid and encode only the search queries.

recall re-runs the search queries from the deep-research seed prompt's 500-question seed-0
validation run (/runs/eval/deep-val500) through BM25, dense and hybrid retrieval and writes
/runs/retrieval/recall-val500.json; recall_jev does the same for hybrid-jev (OpenRouter key from the
openrouter-secret Modal secret) and writes recall-val500-jev[-n<N>].json. It never reads the test set: the retriever is chosen on
validation data, and the test set stays unused until final scoring.
"""

import modal

app = modal.App("perl-embed")
data = modal.Volume.from_name("perl-data")
hf_cache = modal.Volume.from_name("perl-hf-cache")
runs = modal.Volume.from_name("perl-runs")

DENSE_DIR = "/data/index/qwen3-embedding-0.6b"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.9.0", "transformers==5.18.0", "numpy", "bm25s==0.3.11", "PyStemmer==3.1.0")
    .env({"HF_HOME": "/hf", "PERL_INDEX_DIR": "/data/index/bm25", "PERL_DENSE_DIR": DENSE_DIR,
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("perl")
    .add_local_dir("perl/harness/prompts", "/root/perl/harness/prompts")
    .add_local_file("scripts/retrieval_recall.py", "/root/scripts/retrieval_recall.py")
)


@app.function(image=image, volumes={"/data": data, "/hf": hf_cache}, gpu="L4", cpu=4.0, memory=32768,
              timeout=2 * 60 * 60)
def embed():
    import time

    from perl.retrieval import Retriever
    from perl.retrieval.dense import DenseIndex, Encoder

    docs = Retriever.load("/data/index/bm25").docs
    encoder = Encoder(device="cuda")
    hf_cache.commit()
    start = time.time()
    import numpy as np

    chunk = 25_000
    parts = []
    for i in range(0, len(docs), chunk):
        parts.append(encoder.encode_passages(docs[i:i + chunk], batch=128))
        print(f"{min(i + chunk, len(docs))}/{len(docs)} paragraphs, {time.time() - start:.0f}s", flush=True)
    vectors = np.concatenate(parts)
    DenseIndex(vectors, encoder.name).save(DENSE_DIR, docs)
    data.commit()
    print(f"embedded {len(docs)} paragraphs in {time.time() - start:.0f}s -> {DENSE_DIR}", flush=True)


@app.function(image=image, volumes={"/data": data, "/hf": hf_cache, "/runs": runs}, gpu="L4", cpu=4.0,
              memory=32768, timeout=60 * 60)
def recall(n: int = 0):
    import subprocess
    from pathlib import Path

    Path("/runs/retrieval").mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "/root/scripts/retrieval_recall.py", "--traces", "/runs/eval/deep-val500/traces.jsonl",
                    "--gold", "/data/processed/seed0/val.jsonl", "--n", str(n),
                    "--out", "/runs/retrieval/recall-val500.json"], check=True, cwd="/root")
    runs.commit()


def _recall(retrievers, n, out):
    import subprocess
    from pathlib import Path

    Path("/runs/retrieval").mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "/root/scripts/retrieval_recall.py", "--traces", "/runs/eval/deep-val500/traces.jsonl",
                    "--gold", "/data/processed/seed0/val.jsonl", "--n", str(n), "--retrievers", *retrievers,
                    "--out", out], check=True, cwd="/root")
    runs.commit()


@app.function(image=image, volumes={"/data": data, "/hf": hf_cache, "/runs": runs}, gpu="L4", cpu=4.0,
              memory=32768, timeout=2 * 60 * 60, secrets=[modal.Secret.from_name("openrouter-secret")])
def recall_jev(n: int = 0):
    _recall(["hybrid-jev"], n, f"/runs/retrieval/recall-val500-jev{f'-n{n}' if n else ''}.json")


@app.local_entrypoint()
def main(n: int = 0):
    embed.remote()
    recall.remote(n)
