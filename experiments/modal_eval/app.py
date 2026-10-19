"""Harness evaluation on Modal with vLLM (full-precision Qwen3-4B-Instruct-2507).

  modal run --detach experiments/modal_eval/app.py --split val --n 500 --tag deep-val500

Writes predictions.jsonl, traces.jsonl and summary.json to the perl-runs volume under /eval/<tag>/.
Needs data/processed/seed0/<split>.jsonl and the BM25 index on the perl-data volume.
"""

import modal

app = modal.App("perl-eval")
data = modal.Volume.from_name("perl-data")
hf_cache = modal.Volume.from_name("perl-hf-cache")
runs = modal.Volume.from_name("perl-runs")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.30.0", "transformers==5.18.0", "bm25s==0.3.11", "PyStemmer==3.1.0")
    .env({"HF_HOME": "/hf", "PERL_INDEX_DIR": "/data/index/bm25", "PERL_DATA_DIR": "/data/processed",
          "TOKENIZERS_PARALLELISM": "false",
          # FlashInfer's sampler compiles a kernel on first use, and the slim image has no nvcc.
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("perl")
    .add_local_dir("perl/harness/prompts", "/root/perl/harness/prompts")  # non-.py files
)


@app.function(image=image, volumes={"/data": data, "/hf": hf_cache, "/runs": runs},
              gpu="L4", cpu=2.0, memory=16384, timeout=30 * 60)
def evaluate(split: str, n: int, tag: str, batch: int):
    import sys
    from perl.harness import run

    # The full 262k context needs ~38 GB of KV cache; 32k fits the L4 and is twice the longest episode.
    sys.argv = ["run", "--backend", "vllm", "--split", split, "--n", str(n), "--batch", str(batch),
                "--max-model-len", "32768", "--out", f"/runs/eval/{tag}"]
    run.main()
    runs.commit()


@app.local_entrypoint()
def main(split: str = "val", n: int = 500, tag: str = "deep-val500", batch: int = 100):
    evaluate.remote(split, n, tag, batch)
