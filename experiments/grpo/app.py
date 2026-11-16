"""GRPO training for Condition C (from the seed prompt) and PERL Stage 2 / Condition A (from GEPA's
evolved prompt), on one A100 per run (docs/training-plan.md).

  modal run experiments/grpo/app.py::smoke                                    # 2 steps, validation at 0 and 2
  modal run --detach experiments/grpo/app.py::condition --name c --seed 0 --max-steps 200
  modal run --detach experiments/grpo/app.py::condition --name a --seed 0 --max-steps 200 --prompt <file>

--detach keeps a run alive if the local client disconnects. Outputs go to /runs/grpo/<tag>/ on the
perl-runs volume: log.jsonl (every step), checkpoint-N/ (latest, every 10 steps), validation.json
and val/step-N/ (adapters validated every 50 steps; the best one is the reported model), summary.json.
A preempted container restarts the function, which resumes from the latest checkpoint.
Retrieval defaults to hybrid-jev, the tool all four conditions use, with a $10 Jev cost cap that
counts the whole run across restarts; the run stops if any search falls back to plain hybrid.
A finished tag, or one started with other settings, is refused: use a new --tag.
"""

import modal

app = modal.App("perl-grpo")
data = modal.Volume.from_name("perl-data")
hf_cache = modal.Volume.from_name("perl-hf-cache")
runs = modal.Volume.from_name("perl-runs")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.30.0", "transformers==5.18.0", "trl==1.14.1", "peft==0.21.2", "accelerate",
                 "datasets", "bm25s==0.3.11", "PyStemmer==3.1.0", "jmespath")  # vllm pins torch
    .env({"HF_HOME": "/hf", "PERL_INDEX_DIR": "/data/index/bm25", "PERL_DATA_DIR": "/data/processed",
          "PERL_DENSE_DIR": "/data/index/qwen3-embedding-0.6b",
          "TRL_EXPERIMENTAL_SILENCE": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("perl")
    .add_local_dir("perl/harness/prompts", "/root/perl/harness/prompts")  # non-.py files
)


# One input per container, so a restart never inherits another run's GPU memory. 24 h is Modal's
# maximum; the training time limit below stops cleanly before it. A failed attempt (C once died with an
# unexplained TimeoutError at step 123) is retried, and the retry resumes from the latest checkpoint;
# a finished or plateaued run refuses to continue, so retries cannot extend it.
@app.function(image=image, volumes={"/data": data, "/hf": hf_cache, "/runs": runs}, gpu="A100-80GB",
              cpu=4.0, memory=32768, timeout=24 * 60 * 60, single_use_containers=True,
              retries=modal.Retries(max_retries=3, initial_delay=30.0, backoff_coefficient=1.0),
              secrets=[modal.Secret.from_name("openrouter-secret")])  # Jev, for --retriever hybrid-jev
def train_condition(tag: str, seed: int, max_steps: int, system_prompt: str | None = None,
                    val_every: int = 50, minutes: float = 22 * 60, retriever: str = "hybrid-jev",
                    jev_max_cost: float = 10.0):
    import json
    import os
    from pathlib import Path

    import torch
    os.environ["PERL_RETRIEVER"] = retriever  # read when the first SearchEnv searches
    os.environ["PERL_JEV_MAX_COST"] = str(jev_max_cost)  # hybrid-jev: past this, searches are not reranked
    from perl.train.grpo import PROFILES, train

    summary = train("baseline", f"/data/processed/seed{seed}/train.jsonl", f"/runs/grpo/{tag}",
                    max_steps=max_steps, minutes=minutes, flush=runs.commit,
                    val_path=f"/data/processed/seed{seed}/val.jsonl", cv_seed=seed,
                    system_prompt=system_prompt, val_every=val_every, **PROFILES["a100"])
    from perl.retrieval import retriever_settings
    from perl.train.env import get_retriever

    summary.update(seed=seed, retrieval=retriever_settings(get_retriever()), system_prompt=system_prompt or "seed prompt (perl/harness/prompts/seed.txt)",
                   gpu=torch.cuda.get_device_name(0),
                   peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    Path(f"/runs/grpo/{tag}/summary.json").write_text(json.dumps(summary, indent=2))
    runs.commit()
    return summary


@app.local_entrypoint()
def smoke(tag: str = "smoke", retriever: str = "hybrid-jev"):
    """2 optimizer steps (one generation round with dynamic sampling) and validation at steps 0 and 2."""
    print(train_condition.remote(tag, 0, 2, val_every=2, minutes=30, retriever=retriever))


@app.local_entrypoint()
def condition(name: str, seed: int = 0, max_steps: int = 200, prompt: str = "", tag: str = "",
              retriever: str = "hybrid-jev", jev_max_cost: float = 10.0):
    """name: c (seed prompt) or a (PERL Stage 2: --prompt is the file with GEPA's evolved prompt)."""
    assert name in ("c", "a")
    assert (name == "a") == bool(prompt), "Condition A needs --prompt; Condition C uses the seed prompt"
    system_prompt = open(prompt, encoding="utf-8").read().strip() if prompt else None
    print(train_condition.remote(tag or f"condition-{name}/seed{seed}", seed, max_steps, system_prompt,
                                       retriever=retriever, jev_max_cost=jev_max_cost))
