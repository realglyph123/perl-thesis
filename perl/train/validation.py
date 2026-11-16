"""Periodic validation, best checkpoint and plateau stop (training plan section 3).

At step 0 and every `every` steps, the current policy answers the 200 fixed GRPO validation
questions (perl.data.splits) greedily, through the same agent loop and scoring as evaluation.
Each validated LoRA adapter is kept under val/step-N/; the reported model is the one with the
best validation Joint F1. Training stops once `patience` checks in a row fail to beat the best
so far by at least `min_delta`.

The history is written to validation.json after every check. A run resumed from a checkpoint
forgets checks made after that checkpoint and redoes them.
"""

import json
import shutil
from pathlib import Path
from statistics import mean

EVERY = 50
MIN_DELTA = 0.005
PATIENCE = 3


def plateaued(history, min_delta=MIN_DELTA, patience=PATIENCE):
    """True once the last `patience` checks each failed to beat the best before them by min_delta."""
    best, stale = float("-inf"), 0
    for record in history:
        stale = 0 if record["joint_f1"] >= best + min_delta else stale + 1
        best = max(best, record["joint_f1"])
    return stale >= patience


def best_record(history):
    """The check with the highest Joint F1 (the earliest one on ties)."""
    return max(history, key=lambda r: (r["joint_f1"], -r["step"])) if history else None


def validate(backend, questions, retriever, system_prompt, tools, trace_path=None):
    """Mean scores of one greedy pass over `questions`; with `trace_path`, each episode's trace and scores."""
    from perl.eval import score
    from perl.harness.loop import run_episodes

    episodes = run_episodes(questions, backend, retriever, system_prompt, tools)
    scores = [score(e.prediction(), q) for e, q in zip(episodes, questions)]
    if trace_path:
        Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(trace_path).write_text("".join(json.dumps({**e.trace(), **s}) + "\n" for e, s in zip(episodes, scores)))
    return {"joint_f1": mean(s["joint_f1"] for s in scores), "joint_em": mean(s["joint_em"] for s in scores),
            "ans_f1": mean(s["ans_f1"] for s in scores), "searches": mean(e.searches for e in episodes),
            "answered": sum(e.finish == "answered" for e in episodes), "rollouts": len(episodes),
            "capped_replies": getattr(backend, "settings", {}).get("capped_replies")}


class Validation:
    """TrainerCallback. `backend()` returns a perl.harness backend for the current policy (called
    at each check, after the trainer has synced its weights); `counters()` the rollout counters."""

    def __new__(cls, out_dir, questions, system_prompt, backend, counters=lambda: {}, model=None,
                resumed_step=0, flush=None, every=EVERY, min_delta=MIN_DELTA, patience=PATIENCE):
        from transformers import TrainerCallback

        from perl.harness.format import load_search_tool
        from perl.retrieval import check_retriever
        from perl.train.env import get_retriever

        out = Path(out_dir)
        path = out / "validation.json"

        class _Validation(TrainerCallback):
            def __init__(self):
                self.history = []
                if path.exists():
                    self.history = [r for r in json.loads(path.read_text())["history"] if r["step"] <= resumed_step]
                for d in (out / "val").glob("step-*"):  # adapters from checks after the checkpoint
                    if int(d.name.split("-")[1]) not in {r["step"] for r in self.history}:
                        shutil.rmtree(d)

            def check(self, state, control, model):
                if any(r["step"] == state.global_step for r in self.history):
                    return
                result = validate(backend(), questions, get_retriever(), system_prompt, [load_search_tool()])
                check_retriever(get_retriever())  # no check made with a degraded retrieval tool
                record = {"step": state.global_step, **result, **counters()}
                model.save_pretrained(out / "val" / f"step-{state.global_step}")
                self.history.append(record)
                best = best_record(self.history)
                stop = plateaued(self.history, min_delta, patience)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"best": best, "plateaued": stop, "history": self.history}, indent=1))
                tmp.replace(path)
                if flush:
                    flush()
                print(f"validation step {state.global_step}: joint F1 {result['joint_f1']:.4f} "
                      f"(best {best['joint_f1']:.4f} at step {best['step']})", flush=True)
                if stop:
                    control.should_training_stop = True

            def on_train_begin(self, args, state, control, model=None, **kwargs):
                if state.global_step == 0:
                    self.check(state, control, model)

            def on_step_end(self, args, state, control, model=None, **kwargs):
                if state.global_step % every == 0:
                    self.check(state, control, model)

        return _Validation()
