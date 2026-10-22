"""DAPO-component ablation on Modal (one L4 per arm). Budget: $5 total.

  modal run experiments/dapo_ablation/app.py::prepare           # CPU: download the model into a volume
  modal run experiments/dapo_ablation/app.py::smoke --gpu a100  # 4 steps of the baseline arm, measures speed
  modal run --detach experiments/dapo_ablation/app.py::ablation --max-steps N --minutes M   # L4 x 4, in parallel
  modal run experiments/dapo_ablation/app.py::resume_smoke      # checkpoint, stop, resume (decision 6)

--detach keeps the run alive if the local client disconnects; metrics are written per step to
/runs/dapo-ablation/<tag>/<arm>/log.jsonl and committed every few steps.

Data must be uploaded first (see README in this folder).
"""

import modal

app = modal.App("perl-dapo-ablation")
data = modal.Volume.from_name("perl-data", create_if_missing=True)
hf_cache = modal.Volume.from_name("perl-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("perl-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.30.0", "transformers==5.18.0", "trl==1.14.1", "peft==0.21.2", "accelerate",
                 "datasets", "bm25s==0.3.11", "PyStemmer==3.1.0", "jmespath")  # vllm pins torch
    .env({"HF_HOME": "/hf", "PERL_INDEX_DIR": "/data/index/bm25", "TRL_EXPERIMENTAL_SILENCE": "1",
          "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("perl")
    .add_local_dir("perl/harness/prompts", "/root/perl/harness/prompts")  # non-.py files
)
VOLUMES = {"/data": data, "/hf": hf_cache, "/runs": runs}
TRAIN = "/data/processed/seed0/train.jsonl"
GPU_KW = {"gpu": "L4", "cpu": 2.0, "memory": 16384}
GPUS = {"l4": {"gpu": "L4", "cpu": 2.0, "memory": 16384},
        "a100": {"gpu": "A100-80GB", "cpu": 4.0, "memory": 32768, "timeout": 30 * 60}}


@app.function(image=image, volumes=VOLUMES, cpu=2.0, memory=4096, timeout=30 * 60)
def download_model():
    from huggingface_hub import snapshot_download
    from perl.train.grpo import MODEL

    path = snapshot_download(MODEL)
    hf_cache.commit()
    return path


# One input per container: a second call must not inherit the first one's GPU memory, and a restart
# after preemption gets a fresh container anyway.
@app.function(image=image, volumes=VOLUMES, timeout=60 * 60, single_use_containers=True, **GPU_KW)
def train_arm(arm: str, max_steps: int, minutes: float, tag: str, profile: str = "l4",
              experiment: str = "dapo-ablation", overrides: dict | None = None):
    """If Modal preempts the container, it reruns this with the same input, which resumes from the
    latest checkpoint in the run folder."""
    import torch
    from perl.train.grpo import ARMS, DEPTH_ARMS, PROFILES, train

    arms = DEPTH_ARMS if experiment == "search-depth" else ARMS
    out = f"/runs/{experiment}/{tag}/{arm}"
    summary = train(arm, TRAIN, out, max_steps=max_steps, minutes=minutes, flush=runs.commit,
                    arms=arms, **{**PROFILES[profile], **(overrides or {})})
    summary["profile"] = profile
    summary["gpu"] = torch.cuda.get_device_name(0)
    summary["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    runs.commit()
    return summary


@app.local_entrypoint()
def prepare():
    print(download_model.remote())


@app.local_entrypoint()
def smoke(gpu: str = "l4"):
    fn = train_arm.with_options(**GPUS[gpu])
    print(fn.remote("baseline", max_steps=4, minutes=12, tag=f"smoke-{gpu}", profile=gpu))


@app.local_entrypoint()
def resume_smoke(gpu: str = "a100", tag: str = "smoke-resume", resume_only: bool = False):
    """Checkpoint after step 2 and stop, as a preemption would, then restart in a new container and
    finish 4 steps. --resume-only runs just the second half on an existing run folder."""
    fn = train_arm.with_options(**GPUS[gpu])
    if not resume_only:
        print(fn.remote("baseline", 4, 12, tag, gpu, overrides={"save_steps": 2, "stop_at": 2}))
    print(fn.remote("baseline", 4, 12, tag, gpu, overrides={"save_steps": 2}))


@app.local_entrypoint()
def ablation(max_steps: int, minutes: float = 45, gpu: str = "l4", tag: str = "run2"):
    fn = train_arm.with_options(**GPUS[gpu])
    arms = ["baseline", "clip_higher", "token_loss", "both"]
    for summary in fn.starmap([(arm, max_steps, minutes, tag, gpu) for arm in arms]):
        print(summary)


@app.local_entrypoint()
def depth(max_steps: int = 60, minutes: float = 18, gpu: str = "a100", tag: str = "depth1",
          arms: str = "current,productive,productive_t1"):
    """Search-depth A/B: current reward / + 0.2 productive searches / same at temperature 1.0."""
    fn = train_arm.with_options(**{**GPUS[gpu], "timeout": 25 * 60})
    arms = arms.split(",")
    for summary in fn.starmap([(arm, max_steps, minutes, tag, gpu, "search-depth") for arm in arms]):
        print(summary)
