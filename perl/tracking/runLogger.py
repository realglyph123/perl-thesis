"""JSONL run tracking and a modular inference interface for pretrained LLMs.

This module keeps the experiment bookkeeping separate from the actual model
backend. The inference layer is intentionally model-agnostic: the evaluation
job accepts a pretrained Hugging Face model name instead of hard-coding a
single baseline such as Qwen3-4B.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_LOG = Path("data/processed/perl-tracking.jsonl")
SPEND_CAP_USD = 300.0
GPU_USD_PER_HOUR = float(os.environ.get("PERL_GPU_USD_PER_HOUR", "1.10"))


def _load_vllm_llm(model_name: str = DEFAULT_MODEL, *, trust_remote_code: bool = True):
    """Construct a vLLM client for any pretrained model id."""
    try:
        from vllm import LLM
    except ImportError as exc:  # pragma: no cover - exercised only when vLLM is absent.
        raise RuntimeError(
            "vLLM must be installed to run model inference. Install it or inject a "
            "different backend object into answer_with_model()."
        ) from exc
    return LLM(model=model_name, trust_remote_code=trust_remote_code)


def answer_with_model(
    question: str,
    model_name: str = DEFAULT_MODEL,
    *,
    max_tokens: int = 512,
    trust_remote_code: bool = True,
    backend: Any | None = None,
) -> str:
    """Answer one question using any pretrained LLM backend."""
    llm = backend if backend is not None else _load_vllm_llm(
        model_name, trust_remote_code=trust_remote_code
    )
    try:
        from vllm import SamplingParams
    except ImportError:
        SamplingParams = None
    params = SamplingParams(max_tokens=max_tokens) if SamplingParams is not None else None
    result = llm.generate([question], params)
    return result[0].outputs[0].text


def answer_with_qwen(question: str, **kwargs: Any) -> str:
    """Backward-compatible alias for the legacy Qwen-only interface."""
    return answer_with_model(question, **kwargs)


class RunLog:
    """Track samples, rollouts, and validation score for a condition/stage/seed."""

    def __init__(self, condition: str, stage: str, seed: int, out_dir: str):
        self.condition = condition
        self.stage = stage
        self.seed = int(seed)
        self.out_dir = Path(out_dir)
        self.path = self.out_dir / f"{self.condition}-{self.stage}-seed{self.seed}.jsonl"
        self.patience = 3
        self.min_delta = 0.0
        self.mode = "max"
        self.samples = 0
        self.rollouts = 0
        self._best_score: float | None = None
        self._stale = 0
        self._plateau = False
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, event: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")

    def add(self, samples: int = 0, rollouts: int = 0) -> None:
        if samples < 0 or rollouts < 0:
            raise ValueError("samples and rollouts must be nonnegative")
        with self._lock:
            self.samples += int(samples)
            self.rollouts += int(rollouts)
            if samples:
                self._append({
                    "event": "samples_seen",
                    "condition": self.condition,
                    "stage": self.stage,
                    "seed": self.seed,
                    "count": int(samples),
                    "total": self.samples,
                    "time": time.time(),
                })
            if rollouts:
                self._append({
                    "event": "rollouts_consumed",
                    "condition": self.condition,
                    "stage": self.stage,
                    "seed": self.seed,
                    "count": int(rollouts),
                    "total": self.rollouts,
                    "time": time.time(),
                })

    def validation(self, step: int, joint_f1: float) -> bool:
        """Record validation metrics and return whether the run has plateaued."""
        score = float(joint_f1)
        with self._lock:
            best = self._best_score
            improved = best is None or (score > best + self.min_delta if self.mode == "max" else score < best - self.min_delta)
            if improved:
                self._best_score = score
                self._stale = 0
                self._plateau = False
                plateau = False
            else:
                self._stale += 1
                plateau = self._stale >= self.patience and not self._plateau
                if plateau:
                    self._plateau = True
            self._append({
                "event": "validation_score",
                "condition": self.condition,
                "stage": self.stage,
                "seed": self.seed,
                "step": int(step),
                "score": score,
                "time": time.time(),
            })
            if plateau:
                self._append({
                    "event": "plateau",
                    "condition": self.condition,
                    "stage": self.stage,
                    "seed": self.seed,
                    "step": int(step),
                    "score": score,
                    "patience": self.patience,
                    "time": time.time(),
                })
            return plateau


class RunTracker(RunLog):
    """Backward-compatible alias for the legacy run-tracker name."""

    def __init__(
        self,
        path: str | Path = DEFAULT_LOG,
        *,
        patience: int = 3,
        min_delta: float = 0.0,
        mode: str = "max",
        spend_cap_usd: float = SPEND_CAP_USD,
    ) -> None:
        self.path = Path(path)
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.spend_cap_usd = spend_cap_usd
        self._lock = threading.RLock()
        self._counts: dict[tuple[str, str, str], int] = {}
        self._scores: dict[tuple[str, str], dict[str, Any]] = {}
        self._spent_usd = 0.0
        self._restore()

    def _append(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")

    def _restore(self) -> None:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = event.get("event")
                if kind in ("samples_seen", "rollouts_consumed"):
                    key = (event["pipeline"], event["stage"], kind)
                    self._counts[key] = self._counts.get(key, 0) + int(event["count"])
                elif kind == "validation_score":
                    self._observe_score(event["pipeline"], event["stage"], float(event["score"]))
                elif kind == "spend":
                    self._spent_usd += float(event["usd"])

    def _observe_score(self, pipeline: str, stage: str, score: float) -> bool:
        state = self._scores.setdefault((pipeline, stage), {"best": None, "stale": 0, "plateau": False})
        best = state["best"]
        improved = best is None or (
            score > best + self.min_delta if self.mode == "max" else score < best - self.min_delta
        )
        if improved:
            state.update(best=score, stale=0, plateau=False)
            return False
        state["stale"] += 1
        if state["stale"] >= self.patience and not state["plateau"]:
            state["plateau"] = True
            return True
        return False

    def _record_count(self, event: str, pipeline: str, stage: str, count: int, run_id: str | None) -> None:
        if count < 0:
            raise ValueError("count must be nonnegative")
        with self._lock:
            key = (pipeline, stage, event)
            total = self._counts.get(key, 0) + count
            self._append({
                "event": event, "pipeline": pipeline, "stage": stage,
                "count": count, "total": total, "run_id": run_id, "time": time.time(),
            })
            self._counts[key] = total

    def record_samples(self, pipeline: str, stage: str, count: int = 1, *, run_id: str | None = None) -> None:
        self._record_count("samples_seen", pipeline, stage, count, run_id)

    def record_rollouts(self, pipeline: str, stage: str, count: int = 1, *, run_id: str | None = None) -> None:
        self._record_count("rollouts_consumed", pipeline, stage, count, run_id)

    def record_validation(self, pipeline: str, stage: str, score: float, *, run_id: str | None = None) -> bool:
        score = float(score)
        with self._lock:
            plateau = self._observe_score(pipeline, stage, score)
            self._append({
                "event": "validation_score", "pipeline": pipeline, "stage": stage,
                "score": score, "run_id": run_id, "time": time.time(),
            })
            if plateau:
                self._append({
                    "event": "plateau", "pipeline": pipeline, "stage": stage,
                    "score": score, "patience": self.patience,
                    "run_id": run_id, "time": time.time(),
                })
            return plateau

    def check_budget(self, estimated_cost_usd: float) -> None:
        with self._lock:
            if estimated_cost_usd < 0 or self._spent_usd + estimated_cost_usd > self.spend_cap_usd:
                raise RuntimeError(
                    f"Budget cap ${self.spend_cap_usd:.2f} would be exceeded "
                    f"(spent ${self._spent_usd:.2f}, estimated ${estimated_cost_usd:.2f})"
                )

    def record_spend(self, run_id: str, usd: float, detail: str = "estimated GPU runtime") -> None:
        with self._lock:
            self.check_budget(usd)
            self._append({
                "event": "spend", "run_id": run_id, "usd": usd,
                "detail": detail, "time": time.time(),
            })
            self._spent_usd += usd


def estimate_gpu_cost(duration_seconds: float) -> float:
    """Estimate cost for a GPU job."""
    if duration_seconds < 0 or GPU_USD_PER_HOUR < 0:
        raise ValueError("GPU rate and duration must be nonnegative")
    return GPU_USD_PER_HOUR * duration_seconds / 3600


# Modal is optional so local tracking works without installing Modal.
try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None


if modal is not None:
    _repo_root = Path(__file__).resolve().parents[2]
    app = modal.App("perl-qwen-eval")
    data_volume = modal.Volume.from_name("perl-data", create_if_missing=True)
    base_image = (
        modal.Image.debian_slim()
        .pip_install_from_requirements(str(_repo_root / "requirements.txt"))
        .pip_install("vllm")
    )

    @app.function(
        image=base_image,
        gpu="A10G",
        timeout=1800,
        volumes={"/data": data_volume},
    )
    def answer_with_pretrained_model(question: str, model_name: str = DEFAULT_MODEL, *, max_tokens: int = 512) -> str:
        """Run a question against any model id available in vLLM."""
        from vllm import SamplingParams

        run_id = str(uuid.uuid4())
        tracker = RunTracker("/data/processed/perl-tracking.jsonl")
        tracker.check_budget(estimate_gpu_cost(1800))
        started = time.monotonic()
        try:
            llm = _load_vllm_llm(model_name, trust_remote_code=True)
            output = llm.generate([question], SamplingParams(max_tokens=max_tokens))
            answer = output[0].outputs[0].text
            model_key = model_name.lower().replace("/", "-").replace(":", "-")
            tracker.record_samples(model_key, "inference", 1, run_id=run_id)
            tracker.record_rollouts(model_key, "inference", 1, run_id=run_id)
            return answer
        finally:
            tracker.record_spend(run_id, estimate_gpu_cost(time.monotonic() - started))
            data_volume.commit()


__all__ = [
    "RunLog",
    "RunTracker",
    "answer_with_model",
    "answer_with_qwen",
    "answer_with_pretrained_model",
    "estimate_gpu_cost",
    "DEFAULT_MODEL",
    "DEFAULT_LOG",
    "SPEND_CAP_USD",
    "GPU_USD_PER_HOUR",
]
