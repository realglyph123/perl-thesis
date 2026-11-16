"""DAPO dynamic sampling for TRL's GRPOTrainer (decision 3; training plan section 2).

Each generation round must supply `groups` informative groups (questions whose G rollouts do not all
get the same reward). Groups with uniform reward are dropped; if too few remain, more questions are
drawn from a fixed refill pool and generated, at most `max_extra_rounds` times per round. If the
round is still short, dropped groups fill the remaining slots: their advantages are zero, so they
add no policy gradient, only the KL term, and they keep the batch shape TRL expects.

Every generated rollout is counted, dropped ones included (`perl/rollouts_generated`). The counters
and the position in the refill pool are stored in trainer_state.json with each checkpoint, so a
resumed run draws the same refill questions as one that was never stopped.
"""

import torch
import torch.nn.functional as F
from trl import GRPOTrainer
from trl.trainer.utils import shuffle_sequence_dict, split_tensor_dict

from perl.reward import informative

STATE_KEY = "DynamicSampling"
JEV_KEY = "JevStats"  # hybrid-jev spend and fallbacks, kept across restarts like the counters


def _jev_reranker():
    """The process-wide hybrid-jev reranker that SearchEnv uses, or None for other retrievers."""
    from perl.train.env import get_retriever

    return getattr(get_retriever(), "reranker", None)


def take(batch, rows):
    """Rows `rows` of a generation batch (tensors indexed on their first dimension; scalars kept)."""
    index = torch.tensor(rows, device=batch["advantages"].device)
    return {k: v[index] if torch.is_tensor(v) and v.ndim > 0 else v for k, v in batch.items()}


def concat(parts, pad_token_id):
    """Concatenate generation batches whose prompt and completion paddings differ.

    Prompts are left-padded and completions right-padded, as TRL builds them; per-token tensors
    follow the completion. `num_items_in_batch` is recomputed for the merged batch.
    """
    out = {}
    for key in parts[0]:
        values = [p[key] for p in parts]
        if key == "num_items_in_batch" or values[0] is None:
            continue
        if values[0].ndim == 1 or (values[0].ndim == 2 and key not in ("prompt_ids", "prompt_mask")
                                    and values[0].shape[1] != parts[0]["completion_ids"].shape[1]):
            out[key] = torch.cat(values)  # per-rollout values (advantages, sequence-level ratios)
            continue
        width = max(v.shape[1] for v in values)
        left = key in ("prompt_ids", "prompt_mask")
        fill = pad_token_id if key in ("prompt_ids", "completion_ids") else 0
        out[key] = torch.cat([F.pad(v, (width - v.shape[1], 0) if left else (0, width - v.shape[1]), value=fill)
                              for v in values])
    mask = out["completion_mask"] if "tool_mask" not in out else out["completion_mask"] * out["tool_mask"]
    out["num_items_in_batch"] = mask.sum()
    return out


class DynamicSamplingGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, refill_pool, max_extra_rounds=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.refill_pool = refill_pool          # rows in a fixed order, disjoint from the train dataset
        self.max_extra_rounds = max_extra_rounds
        self.counters = None                    # read from the trainer state on the first round

    def _load_counters(self):
        saved = self.state.stateful_callbacks.get(STATE_KEY, {})
        self.counters = {"refill_next": 0, "rollouts_generated": 0, "questions_used": 0,
                         "groups_dropped": 0, "filler_groups": 0, **saved}
        # A restarted process continues the Jev spend (so the cost cap counts the whole run) and stats.
        reranker = _jev_reranker()
        if reranker is not None and self.state.stateful_callbacks.get(JEV_KEY):
            with reranker.lock:
                reranker.stats.update(self.state.stateful_callbacks[JEV_KEY])

    def _save_checkpoint(self, model, trial):
        # Written into trainer_state.json, which Trainer saves last: a complete checkpoint has them.
        if self.counters is not None:
            self.state.stateful_callbacks[STATE_KEY] = dict(self.counters)
        reranker = _jev_reranker()
        if reranker is not None:
            with reranker.lock:
                self.state.stateful_callbacks[JEV_KEY] = dict(reranker.stats)
        super()._save_checkpoint(model, trial)

    def _prepare_inputs(self, generation_batch):
        if not self.model.training:
            return super()._prepare_inputs(generation_batch)
        generate_every = self.args.steps_per_generation * self.num_iterations
        if self._step % generate_every == 0 or self._buffered_inputs is None:
            batch = shuffle_sequence_dict(self._dynamic_round(generation_batch))
            self._buffered_inputs = split_tensor_dict(batch, self.args.steps_per_generation)
        return self._buffered_inputs[self._step % self.args.steps_per_generation]

    def _dynamic_round(self, rows):
        if self.counters is None:
            self._load_counters()
        g = self.num_generations
        need = len(rows) // g
        kept, dropped = [], []
        questions = rows
        for extra in range(self.max_extra_rounds + 1):
            if extra:
                start = self.counters["refill_next"]
                fresh = self.refill_pool[start:start + need]
                assert len(fresh) == need, "refill pool exhausted"
                self.counters["refill_next"] = start + need
                questions = [row for row in fresh for _ in range(g)]
            batch = self._generate_and_score_completions(questions)
            self.counters["rollouts_generated"] += len(questions)
            self.counters["questions_used"] += len(questions) // g
            advantages = batch["advantages"].tolist()
            for i in range(0, len(questions), g):
                group = (batch, list(range(i, i + g)))
                (kept if informative(advantages[i:i + g]) else dropped).append(group)
            if len(kept) >= need:
                break
        # One retrieval tool throughout: stop if any hybrid-jev search of this round fell back to hybrid.
        from perl.retrieval import check_retriever
        from perl.train.env import get_retriever

        check_retriever(get_retriever())
        filler = max(0, need - len(kept))
        chosen = kept[:need] + dropped[:filler]
        self.counters["groups_dropped"] += len(dropped)
        self.counters["filler_groups"] += filler

        metrics = self._metrics["train"]
        metrics["perl/extra_rounds"].append(extra)
        metrics["perl/filler_groups"].append(filler)
        for name in ("rollouts_generated", "questions_used", "groups_dropped"):
            metrics[f"perl/{name}"].append(self.counters[name])  # cumulative
        # One part per source batch, in order, keeping each group's rows together.
        parts = {}
        for batch, idx in chosen:
            parts.setdefault(id(batch), (batch, []))[1].extend(idx)
        return concat([take(batch, idx) for batch, idx in parts.values()], self.processing_class.pad_token_id)
