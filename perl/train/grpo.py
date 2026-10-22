"""GRPO with TRL on the search tool and decision-3 reward, with DAPO dynamic sampling,
checkpoint/resume and validation with a plateau stop (docs/training-plan.md).

Conditions C and A use the "baseline" arm (manuscript GRPO) on the A100 profile: 8 informative
questions x G per optimizer step. ARMS are the earlier DAPO-component ablation, which ran 2
questions per step without dynamic sampling; the other arms differ only in clipping and loss
aggregation.
"""

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

from perl.harness.format import load_seed_prompt
from perl.train.validation import best_record, plateaued

MODEL = "Qwen/Qwen3-4B-Instruct-2507"

ARMS = {
    # GRPO as written in the manuscript: one clip range, per-sequence loss normalization.
    "baseline": {"loss_type": "grpo", "epsilon": 0.2, "epsilon_high": None},
    "clip_higher": {"loss_type": "grpo", "epsilon": 0.2, "epsilon_high": 0.28},
    "token_loss": {"loss_type": "dapo", "epsilon": 0.2, "epsilon_high": None},
    "both": {"loss_type": "dapo", "epsilon": 0.2, "epsilon_high": 0.28},
}

# Search-depth A/B on top of the chosen GRPO configuration (manuscript GRPO = the ablation's baseline).
DEPTH_ARMS = {
    "current": {**ARMS["baseline"]},
    "productive": {**ARMS["baseline"], "productive_weight": 0.2},
    "productive_t1": {**ARMS["baseline"], "productive_weight": 0.2, "temperature": 1.0},
}

SHARED = {
    "beta": 0.04,                      # KL penalty kept, as in the manuscript; value from Shao et al. (2024)
    "learning_rate": 1e-5,             # TRL's suggestion for GRPO with LoRA
    "num_generations": 5,              # G
    "per_device_train_batch_size": 1,   # one sequence per micro-batch (fits a 24 GB L4)
    "gradient_accumulation_steps": 10,  # 10 rollouts = two groups per optimizer step
    "steps_per_generation": 20,         # 4 questions x G generated, then 2 optimizer steps on them: the second
                                        # is off-policy, so clipping (and clip-higher) can take effect
    # Whole rollout incl. tool results (TRL also uses it as each turn's max_tokens): 8x the longest measured
    # episode (4,164 tokens) and >2x the ~15k design maximum, so it only stops repetition loops sooner.
    "max_completion_length": 32_768,
    "model_init_kwargs": {"dtype": "bfloat16"},
    "max_tool_calling_iterations": 7,  # the environment itself enforces the 6-search limit
    "temperature": 0.7, "top_p": 0.8, "top_k": 20,
    "gradient_checkpointing": True,
    "bf16": True,
    "logging_steps": 1,
    # Decision 6: GPU containers can be preempted, so checkpoint (LoRA, optimizer, schedule, RNG, step)
    # every 10 steps, keep only the latest, and resume from it when the function restarts.
    "save_strategy": "steps",
    "save_steps": 10,
    "save_total_limit": 1,
    "report_to": "none",
    "seed": 0,
}

# Hardware profiles: same algorithm (10 rollouts per optimizer step, 4 questions x G per generation round,
# 2 updates per round), different memory layout.
PROFILES = {
    # 24 GB: plain transformers generation; colocated vLLM had to swap weights every round and was slower.
    "l4": {},
    # 80 GB: vLLM and the trained model both stay resident; 5 sequences per micro-batch.
    # The model's full 262k context fits vLLM's KV cache only at 0.6 of the GPU, and then training peaked
    # at 78.2 of 80 GB on ordinary rollouts (measured). 0.35 with 64k leaves ~20 GB for long sequences;
    # 64k is ~4x the longest possible episode (6 searches x 8 paragraphs x 200 words), so it never binds.
    # Training plan: 8 questions x G = 40 rollouts per optimizer step (8 micro-batches of 5), and 16
    # questions per generation round feeding 2 optimizer steps.
    "a100": {"use_vllm": True, "vllm_mode": "colocate", "vllm_gpu_memory_utilization": 0.35,
             "vllm_max_model_length": 65_536, "per_device_train_batch_size": 5,
             "gradient_accumulation_steps": 8, "steps_per_generation": 16},
}

LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "target_modules": "all-linear", "task_type": "CAUSAL_LM"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def with_prompt(rows, system):
    return [{**r, "prompt": [{"role": "system", "content": system}, {"role": "user", "content": r["question"]}]}
            for r in rows]


def load_dataset(path, n, seed=0, refill=0, system=None):
    """n training questions, plus `refill` further ones for dynamic sampling (disjoint, fixed order).
    Same questions in the same order for every arm and condition."""
    from datasets import Dataset

    rows = random.Random(seed).sample(read_jsonl(path), n + refill)
    rows = with_prompt(rows, system or load_seed_prompt())
    return Dataset.from_list(rows[:n]), rows[n:]


class TimeLimit:
    """Stops training cleanly after `minutes`, so a slow arm cannot overrun the budget."""

    def __new__(cls, minutes):
        from transformers import TrainerCallback

        class _TimeLimit(TrainerCallback):
            def __init__(self):
                self.deadline = time.time() + minutes * 60

            def on_step_end(self, args, state, control, **kwargs):
                if time.time() > self.deadline:
                    control.should_training_stop = True

        return _TimeLimit()


class StopAt:
    """Stops training after `step` (testing only: simulates a preemption right after a checkpoint)."""

    def __new__(cls, step):
        from transformers import TrainerCallback

        class _StopAt(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step >= step:
                    control.should_training_stop = True

        return _StopAt()


class CommitOnSave:
    """Calls `flush` (the volume commit) as soon as each checkpoint is written."""

    def __new__(cls, flush):
        from transformers import TrainerCallback

        class _CommitOnSave(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                flush()

        return _CommitOnSave()


def last_complete_checkpoint(out_dir):
    """Latest checkpoint-N in out_dir that was fully written, or None. Removes partial ones.

    Trainer writes trainer_state.json last and deletes the previous checkpoint only after that,
    so a checkpoint cut off by a preemption lacks the file and the one before it is still there.
    """
    out = Path(out_dir)
    complete = []
    for d in out.glob("checkpoint-*"):
        if (d / "trainer_state.json").exists():
            complete.append((int(d.name.split("-")[1]), d))
        else:
            shutil.rmtree(d)
    return str(max(complete)[1]) if complete else None


def check_run_config(out_dir, config):
    """Refuse to continue a run in out_dir that was started with different settings.

    Resuming silently mixes runs: a different retriever, prompt or step count would continue the old
    checkpoint and validation history (and max_steps changes which questions are sampled). The first
    start records `config` in run_config.json; later starts must match it. A new run needs a new tag.
    """
    path = Path(out_dir) / "run_config.json"
    config = json.loads(json.dumps(config))
    if path.exists():
        saved = json.loads(path.read_text())
        changed = sorted(k for k in set(saved) | set(config) if saved.get(k) != config.get(k))
        if changed:
            raise ValueError(f"{out_dir} holds a run started with different settings ({', '.join(changed)}); "
                             "use a new tag")
    else:
        path.write_text(json.dumps(config, indent=2))


class StepLog:
    """Appends every logged step to log.jsonl as it happens and calls `flush` every few steps,
    so a run that is cut short still keeps its metrics."""

    def __new__(cls, path, flush=None, every=5):
        from transformers import TrainerCallback

        class _StepLog(TrainerCallback):
            def __init__(self):
                self.path, self.count = Path(path), 0
                self.path.parent.mkdir(parents=True, exist_ok=True)

            def on_log(self, args, state, control, logs=None, **kwargs):
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": state.global_step, "time": time.time(), **(logs or {})}) + "\n")
                self.count += 1
                if flush and self.count % every == 0:
                    flush()

        return _StepLog()


def train(arm, data_path, out_dir, max_steps, minutes, model=MODEL, flush=None, arms=ARMS, stop_at=None,
          val_path=None, cv_seed=0, system_prompt=None, validation_backend=None, val_every=50,
          max_extra_rounds=3, **overrides):
    """val_path: the seed's val.jsonl; validation uses its 200 GRPO questions (perl.data.splits).
    Without it, no validation runs (ablations, smoke tests). system_prompt defaults to the seed prompt
    (Condition C); Condition A passes GEPA's evolved prompt. validation_backend(trainer) overrides the
    policy backend used for validation (tests); by default it wraps the trainer's colocated vLLM."""
    from peft import LoraConfig
    from trl import GRPOConfig

    from perl.data.splits import val_pools
    from perl.harness.backends import VLLMBackend
    from perl.train.env import SearchEnv, make_reward
    from perl.train.sampling import DynamicSamplingGRPOTrainer
    from perl.train.validation import Validation

    settings = {**SHARED, **arms[arm], **overrides}
    productive_weight = settings.pop("productive_weight", 0.0)
    # Each generation round samples per_device * steps_per_generation completions (G per question) and
    # feeds steps_per_generation / gradient_accumulation_steps optimizer steps. One spare round of questions.
    per_round = settings["per_device_train_batch_size"] * settings["steps_per_generation"] // settings["num_generations"]
    steps_per_round = settings["steps_per_generation"] // settings["gradient_accumulation_steps"]
    questions = (-(-max_steps // steps_per_round) + 1) * per_round
    # Checkpoints fall between generation rounds, so a resumed run regenerates from a fresh round.
    assert settings["save_steps"] % steps_per_round == 0, "save_steps must be a whole number of rounds"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    system = system_prompt or load_seed_prompt()
    # What makes two starts the same run (the time limit and the Jev cost cap may change on a restart).
    check_run_config(out_dir, {
        "arm": arm, "data_path": str(data_path), "max_steps": max_steps, "model": model, "settings": settings,
        "productive_weight": productive_weight, "max_extra_rounds": max_extra_rounds,
        "system_prompt_sha1": hashlib.sha1(system.encode("utf-8")).hexdigest(),
        "retriever": os.environ.get("PERL_RETRIEVER", "bm25"),
        "val_path": str(val_path) if val_path else None, "cv_seed": cv_seed, "val_every": val_every})
    resume = last_complete_checkpoint(out_dir)
    resumed_step = json.loads((Path(resume) / "trainer_state.json").read_text())["global_step"] if resume else 0
    if resumed_step >= max_steps:
        raise RuntimeError(f"{out_dir} already finished at step {resumed_step}; use a new tag")
    callbacks = [TimeLimit(minutes), StepLog(Path(out_dir) / "log.jsonl", flush)]
    if flush:
        callbacks.append(CommitOnSave(flush))
    if stop_at:
        callbacks.append(StopAt(stop_at))
    # Enough refill questions for every extra round dynamic sampling may run.
    dataset, refill_pool = load_dataset(data_path, questions, refill=max_extra_rounds * questions, system=system)
    args = GRPOConfig(output_dir=str(out_dir), max_steps=max_steps, **settings)
    trainer = DynamicSamplingGRPOTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        reward_funcs=make_reward(productive_weight),
        environment_factory=SearchEnv,
        peft_config=LoraConfig(**LORA),
        callbacks=callbacks,
        refill_pool=refill_pool,
        max_extra_rounds=max_extra_rounds,
    )
    validation = None
    if val_path:
        def policy_backend():
            if validation_backend:
                return validation_backend(trainer)
            trainer.vllm_generation.sync_weights()  # the current policy, LoRA merged
            trainer._last_loaded_step = trainer.state.global_step
            return VLLMBackend(llm=trainer.vllm_generation.llm, temperature=0.0)

        def counters():
            return {k: v for k, v in (trainer.counters or {}).items()
                    if k in ("rollouts_generated", "questions_used")}

        validation = Validation(out_dir, val_pools(cv_seed, read_jsonl(val_path))[1], system, policy_backend,
                                counters=counters, resumed_step=resumed_step, flush=flush, every=val_every)
        trainer.add_callback(validation)
        if plateaued(validation.history):  # a finished run, relaunched: the plateau stop still holds
            raise RuntimeError(f"{out_dir} already stopped on a validation plateau; use a new tag")
    start = time.time()
    # Same data order after a resume: Trainer skips the batches the checkpoint already trained on.
    trainer.train(resume_from_checkpoint=resume)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    summary = {"arm": arm, "settings": settings, "productive_weight": productive_weight, "lora": LORA, "model": model, "max_steps": max_steps,
               "steps_done": trainer.state.global_step, "questions": questions, "resumed_from": resume,
               "train_seconds": round(time.time() - start), "sampling": trainer.counters,
               "best": validation and validation.history and best_record(validation.history),
               "validation_checks": len(validation.history) if validation else 0}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
