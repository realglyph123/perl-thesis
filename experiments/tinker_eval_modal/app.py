"""Tinker test evaluations (perl.train.tinker_eval) run from a Modal CPU container, so they keep going while the
laptop sleeps. Tinker samples remotely; the container runs the agent loop, retrieval (BM25 + Qwen3-Embedding-0.6B
on CPU, Jev through OpenRouter) and scoring, exactly as on the Mac.

Outputs go to the perl-runs volume under /tinker-eval/<tag>/ and are committed every 2 minutes; a failed attempt
is retried and resumes from the last finished batch (tinker_eval skips questions already in traces.jsonl).

  modal run experiments/tinker_eval_modal/app.py::smoke                 # 2 selection questions, a few cents
  modal deploy experiments/tinker_eval_modal/app.py
  then spawn run_eval with tinker_eval's CLI arguments (no local client, so a sleeping laptop cannot cancel it):
  modal.Function.from_name("perl-tinker-eval", "run_eval").spawn(["--sampler", ..., "--tag", ...], prompt_text)

Keys come from the Modal secrets tinker-api-key (TINKER_API_KEY) and openrouter-secret (OPENROUTER_API_KEY).
"""

import modal

app = modal.App("perl-tinker-eval")
data = modal.Volume.from_name("perl-data")
hf_cache = modal.Volume.from_name("perl-hf-cache")
runs = modal.Volume.from_name("perl-runs")

# The same versions as the Mac's .venv-tinker (requirements-tinker.txt); CPU-only torch for the query encoder.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("tinker==0.35.0",
                 "tinker-cookbook @ git+https://github.com/thinking-machines-lab/tinker-cookbook@54b3cb293038ccf2e49952e46ed5abac7119fdf8",
                 "transformers==5.5.4", "numpy==2.4.6", "bm25s==0.3.11", "PyStemmer==3.1.0", "huggingface_hub==1.33.0",
                 "safetensors==0.8.0")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false", "PERL_EMBED_DEVICE": "cpu"})
    .add_local_python_source("perl")
    .add_local_dir("perl/harness/prompts", "/root/perl/harness/prompts")  # non-.py files
)


@app.function(image=image, volumes={"/data": data, "/hf": hf_cache, "/runs": runs}, cpu=8.0, memory=16384,
              timeout=12 * 60 * 60, retries=modal.Retries(max_retries=3, initial_delay=60.0, backoff_coefficient=1.0),
              secrets=[modal.Secret.from_name("tinker-api-key"), modal.Secret.from_name("openrouter-secret")])
def run_eval(argv: list[str], prompt: str = ""):
    """argv: perl.train.tinker_eval arguments without --data-dir/--runs-dir; prompt: the system prompt's text."""
    import os
    import sys
    import threading
    from pathlib import Path

    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is not set by the tinker-api-key secret")
    stop = threading.Event()

    def commit_every_two_minutes():
        while not stop.wait(120):
            try:
                runs.commit()
            except Exception as error:  # noqa: BLE001 - a failed commit must not stop the evaluation
                print(f"volume commit failed: {error!r}", flush=True)

    threading.Thread(target=commit_every_two_minutes, daemon=True).start()
    if prompt:
        Path("/tmp/prompt.txt").write_text(prompt, encoding="utf-8")
        argv = [*argv, "--prompt", "/tmp/prompt.txt"]
    sys.argv = ["tinker_eval", *argv, "--data-dir", "/data", "--runs-dir", "/runs/tinker-eval"]
    from perl.train import tinker_eval

    try:
        tinker_eval.main()
    finally:
        stop.set()
        runs.commit()


@app.local_entrypoint()
def smoke():
    """A's step-10 sampler on 2 selection questions: checks the keys, retrieval and Tinker from Modal."""
    from pathlib import Path

    prompt = Path("/Users/kernel/thesis-experiment/runs/gepa/qwen35-seed0/best_prompt.txt").read_text(encoding="utf-8")
    run_eval.remote(["--sampler", "tinker://06101fd3-ff3b-5187-8d35-61edb9bbd452:train:0/sampler_weights/val-step-10",
                     "--split", "val", "--pool", "selection", "--limit", "2", "--tag", "modal-smoke", "--batch", "2",
                     "--max-cost", "1", "--jev-max-cost", "0.2", "--stop-at-cite"], prompt)
