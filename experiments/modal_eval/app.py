"""Harness evaluation on Modal with vLLM (full-precision Qwen3-4B-Instruct-2507).

  modal run --detach experiments/modal_eval/app.py::main --split val --n 500 --tag deep-val500
  modal run --detach experiments/modal_eval/app.py::main --split test --n 0 --tag d-test               # Condition D
  modal run --detach experiments/modal_eval/app.py::main --split test --n 0 --tag c-seed0-test \\
      --adapter /runs/grpo/condition-c/seed0/val/step-150                                        # a trained run
  modal run experiments/modal_eval/app.py::main --split val --pool grpo-val --tag check \\
      --adapter /runs/grpo/smoke/val/step-2                     # should match that check's validation score
  modal run --detach experiments/modal_eval/app.py::main --split test --n 0 --tag oracle-test --oracle  # gold paragraphs

Qwen3.5-4B trained on Tinker (perl.train.tinker_grpo): upload the downloaded adapter, merge it on a CPU
container, then evaluate the merged model with thinking off, as it was trained:
  modal volume put perl-runs runs/tinker/<tag>/adapter-step-N /tinker-adapters/<name>
  modal run experiments/modal_eval/app.py::merge_tinker --name <name>     # -> /runs/merged/<name>
  modal run --detach experiments/modal_eval/app.py::main --split val --pool grpo-val --n 0 --tag <name>-val \\
      --model /runs/merged/<name> --qwen35 --gpu H100   # should match the run's validation check

--adapter is a LoRA folder on the perl-runs volume (a GRPO run's best val/step-N); it is merged into
the model first. --retriever is hybrid-jev (default: the tool all four conditions use), bm25, dense or hybrid
(Qwen3-Embedding-0.6B, experiments/embed). --jev-max-cost caps the Jev spend (USD); the run stops if any
search falls back to plain hybrid.
--prompt is a local file with a system prompt (GEPA's evolved prompt for B and A).
Writes predictions.jsonl, traces.jsonl and summary.json (with mean scores) to /runs/eval/<tag>/.
Needs the processed data (seed folders and test.jsonl) and the BM25 index on the perl-data volume.
"""

import modal

app = modal.App("perl-eval")
data = modal.Volume.from_name("perl-data")
hf_cache = modal.Volume.from_name("perl-hf-cache")
runs = modal.Volume.from_name("perl-runs")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.30.0", "transformers==5.18.0", "peft==0.21.2", "bm25s==0.3.11", "PyStemmer==3.1.0")
    .env({"HF_HOME": "/hf", "PERL_INDEX_DIR": "/data/index/bm25", "PERL_DATA_DIR": "/data/processed",
          "PERL_DENSE_DIR": "/data/index/qwen3-embedding-0.6b",
          "TOKENIZERS_PARALLELISM": "false",
          # FlashInfer's sampler compiles a kernel on first use, and the slim image has no nvcc.
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("perl")
    .add_local_dir("perl/harness/prompts", "/root/perl/harness/prompts")  # non-.py files
)


# The full test set (3,898 questions) takes ~45 min on an L4; the merge adds a few minutes. Before the
# per-reply cap (backends.MAX_REPLY_TOKENS) a greedy repetition loop held one batch for ~25 min; the 6 h
# limit leaves room for that.
@app.function(image=image, volumes={"/data": data, "/hf": hf_cache, "/runs": runs},
              gpu="L4", cpu=4.0, memory=32768, timeout=6 * 60 * 60,
              secrets=[modal.Secret.from_name("openrouter-secret")])  # Jev, for --retriever hybrid-jev
def evaluate(split: str, n: int, tag: str, batch: int, pool: str = "", adapter: str = "",
             system_prompt: str = "", oracle: bool = False, retriever: str = "hybrid-jev",
             jev_max_cost: float = 10.0, model: str = "", qwen35: bool = False):
    import os
    import sys
    from pathlib import Path

    from perl.harness import run

    os.environ["PERL_RETRIEVER"] = retriever
    os.environ["PERL_JEV_MAX_COST"] = str(jev_max_cost)

    # The full 262k context needs ~38 GB of KV cache; 32k fits the L4 and is twice the longest episode.
    argv = ["run", "--backend", "vllm", "--split", split, "--n", str(n), "--batch", str(batch),
            "--max-model-len", "32768", "--out", f"/runs/eval/{tag}"]
    if pool:
        argv += ["--pool", pool]
    if adapter:
        argv += ["--adapter", adapter]
    if model:
        argv += ["--model", model]
    if qwen35:
        argv += ["--no-thinking", "--text-only"]
    if oracle:
        argv += ["--oracle"]
    if system_prompt:
        path = Path("/tmp/system_prompt.txt")
        path.write_text(system_prompt, encoding="utf-8")
        argv += ["--system-prompt", str(path)]
    sys.argv = argv
    run.main()
    runs.commit()


@app.local_entrypoint()
def main(split: str = "val", n: int = 500, tag: str = "deep-val500", batch: int = 100, pool: str = "",
         adapter: str = "", prompt: str = "", oracle: bool = False, retriever: str = "hybrid-jev",
         jev_max_cost: float = 10.0, model: str = "", qwen35: bool = False, gpu: str = "L4"):
    """--gpu H100 for Qwen3.5: on an L4 its linear-attention layers are slow, and one looping greedy reply
    holds a whole batch (20 min for the first 100 validation questions, vs 51 s for 10 on an H100)."""
    system_prompt = open(prompt, encoding="utf-8").read().strip() if prompt else ""
    evaluate.with_options(gpu=gpu).remote(split, n, tag, batch, pool, adapter, system_prompt, oracle, retriever,
                                          jev_max_cost, model, qwen35)


# tinker-cookbook's merge knows Tinker's adapter layout (Qwen3.5's split linear-attention projections and the
# trained unembedding). It pins an older transformers than vLLM's image, so it gets its own image.
merge_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("tinker-cookbook @ git+https://github.com/thinking-machines-lab/tinker-cookbook"
                 "@54b3cb293038ccf2e49952e46ed5abac7119fdf8")
    .env({"HF_HOME": "/hf"})
)


@app.function(image=merge_image, volumes={"/hf": hf_cache, "/runs": runs}, cpu=4.0, memory=32768,
              timeout=60 * 60)
def merge_tinker_adapter(name: str, base: str = "Qwen/Qwen3.5-4B"):
    """Merges /runs/tinker-adapters/<name> into the base model's bf16 weights at /runs/merged/<name>."""
    import json
    from pathlib import Path

    from tinker_cookbook.weights import build_hf_model
    from transformers import AutoTokenizer

    out = Path(f"/runs/merged/{name}")
    build_hf_model(base_model=base, adapter_path=f"/runs/tinker-adapters/{name}", output_path=str(out))
    if not (out / "tokenizer_config.json").exists():  # vLLM loads the tokenizer from the model folder
        AutoTokenizer.from_pretrained(base).save_pretrained(out)
    (out / "merged_from.json").write_text(json.dumps({"base": base, "adapter": name}))
    runs.commit()
    return sorted(p.name for p in out.iterdir())


@app.local_entrypoint()
def merge_tinker(name: str):
    print(merge_tinker_adapter.remote(name))
