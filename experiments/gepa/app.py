"""GEPA prompt evolution on Modal (L4 + vLLM); Condition B and PERL Stage 1. Evaluation-style
inference only: the policy's weights never change.

  modal run --detach experiments/gepa/app.py --seed 0 --tag seed0
  modal run --detach experiments/gepa/app.py --seed 0 --tag smoke --pareto-size 30 --budget 150 --cost-cap 0.5

Writes best_prompt.txt, candidates.json, pareto_history.jsonl, evaluations.jsonl, reflection.json and
summary.json to the perl-runs volume under /gepa/<tag>/ (see perl/gepa/optimize.py). GEPA's state is
saved every iteration and the volume committed at most once a minute, so a preempted run resumes
where it stopped: Modal restarts the function, or rerun the same command.

Reflection calls use OPENAI_API_KEY from the Modal secret named by $PERL_OPENAI_SECRET at launch
(default "openai-secret").

--retriever picks the retrieval tool (perl.retrieval.load_retriever): hybrid-jev by default, the tool
all four conditions share (BM25 + Qwen3-Embedding-0.6B by RRF, top 20 reranked by Jev through
OpenRouter, key from the openrouter-secret Modal secret). Jev spend is capped at $5 per attempt
(PERL_JEV_MAX_COST); a capped or failed Jev search stops the run so it never mixes retrievers.
"""

import os

import modal

app = modal.App("perl-gepa")
data = modal.Volume.from_name("perl-data")
hf_cache = modal.Volume.from_name("perl-hf-cache")
runs = modal.Volume.from_name("perl-runs")
openai_secret = modal.Secret.from_name(os.environ.get("PERL_OPENAI_SECRET", "openai-secret"))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.30.0", "transformers==5.18.0", "bm25s==0.3.11", "PyStemmer==3.1.0",
                 "gepa==0.1.4", "openai==3.35.1")
    .env({"HF_HOME": "/hf", "PERL_INDEX_DIR": "/data/index/bm25", "PERL_DATA_DIR": "/data/processed",
          "PERL_DENSE_DIR": "/data/index/qwen3-embedding-0.6b", "PERL_JEV_MAX_COST": "5",
          "TOKENIZERS_PARALLELISM": "false",
          # FlashInfer's sampler compiles a kernel on first use, and the slim image has no nvcc.
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("perl")
    .add_local_dir("perl/harness/prompts", "/root/perl/harness/prompts")  # non-.py files
)


# 32 GB as in the eval app, which runs the hybrid retriever (embeddings + encoder) on an L4.
@app.function(image=image, volumes={"/data": data, "/hf": hf_cache, "/runs": runs},
              secrets=[openai_secret, modal.Secret.from_name("openrouter-secret")],
              gpu="L4", cpu=4.0, memory=32768, timeout=12 * 60 * 60)
def evolve(seed: int, tag: str, pareto_size: int, budget: int, cost_cap: float, reflection_model: str, batch: int,
           proposals: int, retriever: str):
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set by the Modal secret")
    os.environ["PERL_RETRIEVER"] = retriever
    from perl.gepa import optimize

    optimize.main(["--seed", str(seed), "--out", f"/runs/gepa/{tag}", "--pareto-size", str(pareto_size),
                   "--budget", str(budget), "--cost-cap", str(cost_cap), "--reflection-model", reflection_model,
                   "--backend", "vllm", "--max-model-len", "32768", "--batch", str(batch),
                   "--proposals", str(proposals)],
                  on_checkpoint=runs.commit)
    runs.commit()


@app.local_entrypoint()
def main(seed: int = 0, tag: str = "seed0", pareto_size: int = 300, budget: int = 6000, cost_cap: float = 8.0,
         reflection_model: str = "gpt-6-luna", batch: int = 100, proposals: int = 4, retriever: str = "hybrid-jev"):
    evolve.remote(seed, tag, pareto_size, budget, cost_cap, reflection_model, batch, proposals, retriever)
