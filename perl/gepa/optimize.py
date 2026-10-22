"""GEPA prompt evolution (Condition B, and PERL Stage 1), Ch. III C.4 and docs/training-plan.md section 4.

python -m perl.gepa.optimize --seed 0 --out runs/gepa/seed0 --backend vllm

Settings: seed prompt perl/harness/prompts/seed.txt; feedback set = the seed's training split,
minibatches of 3; Pareto set = 300 questions of the seed's validation split (perl/data/splits.py);
score = the GRPO reward; reflection model GPT-6 Luna; reflective mutation plus merge.

Parallel proposals (Kernel, 2026-10-19): each iteration makes 4 proposals, each from its own
Pareto-selected parent and its own minibatch, run in one vLLM batch with their reflection calls in
parallel; the best improving proposal (if any) is scored on the Pareto set. Same rollouts per
proposal as classic GEPA (--proposals 1), but the GPU is not idle waiting on 3-question batches
and on the reflection API, so a run takes about a third of the time.

Budget: 6,000 policy rollouts per run, every rollout counted (seed scoring, both minibatch
evaluations of each iteration, Pareto scoring of accepted candidates). An iteration starts only if
its worst case (2 x minibatch x proposals + Pareto set) cannot overrun the budget, so a run never exceeds it. Reflection spend has a hard cap ($8 a run):
once reached, no new candidate is proposed and the run ends with the best candidate so far.

Writes to --out (resumable: rerun the same command and it continues from the last iteration):
  best_prompt.txt       highest-scoring candidate on the Pareto set (the GEPA-discovered prompt)
  candidates.json       every candidate: prompt, parents, Pareto score, Joint F1, rollouts at discovery
  pareto_history.jsonl  per iteration: rollouts, spend, candidates, Pareto front, best so far
  evaluations.jsonl     every evaluation: kind, questions, mean reward components, time
  reflection.json       reflection-model calls, tokens and cost; reflection_calls.jsonl per call
  summary.json          rollouts (efficiency table), spend, stop reason, best and seed scores
  gepa/                 GEPA's own state and log (gepa_state.bin, run_log.txt)
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import gepa
from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
from gepa.strategies.proposal_sampling import IndependentSampling, SingleMutationSampling
from gepa.strategies.proposal_selection import AllImprovements, BestImprovement

from perl.data.splits import PARETO_SIZE, val_pools
from perl.gepa.adapter import COMPONENT, PerlAdapter, prompt_sha
from perl.gepa.reflection import REFLECTION_MODEL, ReflectionModel
from perl.harness.format import load_search_tool, load_seed_prompt
from perl.harness.run import load_questions

ROLLOUT_BUDGET = 6000
MINIBATCH = 3
PROPOSALS = 4  # per iteration; 1 = classic one-at-a-time GEPA
COST_CAP_USD = 8.0
MERGE_SUBSAMPLE = 5  # questions a merge proposal is checked on before full Pareto scoring (GEPA default)
PERFECT_REWARD = 1.15  # joint F1 1 + 0.05 x answer F1 1 + 0.1 x evidence recall 1
# A mutation must beat its parent's minibatch reward sum by at least this much. Greedy vLLM rollouts are
# not batch-invariant (the seed scored 0.184 and 0.195 on the same 30 questions in two runs), so GEPA's
# strict ">" would spend a full Pareto scoring on noise-level gains such as 0.158 -> 0.159.
MIN_GAIN = 0.01
# Jev reranking spend cap per process (PERL_JEV_MAX_COST), separate from the reflection cap. A
# 6,000-rollout run makes ~7,000 searches, ~$1.40 at ~$0.0002 each. Reaching it stops the run
# (check_retriever), so B never mixes reranked and plain-hybrid searches.
JEV_MAX_COST = 5.0

REFLECTION_TEMPLATE = """I provided an assistant with the following system prompt:
```
<curr_param>
```

The assistant is a research agent answering multi-hop questions. It has one tool, `search`, which runs a \
query over a collection of Wikipedia paragraphs and returns up to 8 paragraphs, each starting with its ID \
in square brackets and its title. It may search at most 6 times per question. Its final turn must contain \
<answer> short answer </answer> and <cite> supporting paragraph IDs, separated by commas </cite>; without \
<answer>, joint F1 and answer F1 are 0. The tool definition is fixed; only the system prompt above can change.

Each answer is scored with joint F1 (answer F1 x citation F1 against the gold supporting paragraphs), plus \
small bonuses for answer F1 and for retrieving the gold paragraphs.

The following are questions the assistant answered with this system prompt, its search trajectory, its final \
answer and citations, and feedback comparing them with the gold answer and gold supporting paragraphs:
```
<side_info>
```

Your task is to write a new system prompt for the assistant.

Read the trajectories and feedback carefully. Identify why the assistant lost score (for example: answers \
that are too long or not in the expected form, too few or poorly targeted searches, stopping before every \
part of the question is supported, citing paragraphs it never retrieved, citing too many or too few \
paragraphs) and what worked. Write instructions that fix these failures with strategies that generalize to \
new questions. Future questions will be different, so do not include facts about these particular questions \
or their answers. Keep the required answer and citation format.

Provide the new system prompt within ``` blocks."""


class RolloutBudgetStopper:
    """Stop before an iteration that could take the run past the rollout budget."""

    def __init__(self, budget, max_iteration_rollouts):
        self.budget = budget
        self.max_iteration_rollouts = max_iteration_rollouts
        self.fired = False

    def __call__(self, state):
        self.fired = state.total_num_evals + self.max_iteration_rollouts > self.budget
        return self.fired


class CostCapStopper:
    """Stop proposing candidates once the reflection spend reaches the cap."""

    def __init__(self, reflection_lm, log):
        self.lm = reflection_lm
        self.log = log
        self.fired = False

    def __call__(self, state):
        if self.lm.cap_reached and not self.fired:
            self.fired = True
            self.log(f"Reflection cost cap reached: ${self.lm.total_cost:.4f} >= ${self.lm.cap_usd:.2f}; "
                     "no new candidates will be proposed.")
        return self.fired


class ReflectionFailureStopper:
    """GEPA logs a failed reflection call and moves on, spending rollouts without proposing anything.
    Stop after `iterations` iterations whose calls all failed (each call already retried by the API
    client). A failed iteration makes 2 x proposals failed calls: the batch, then GEPA's per-task retry."""

    def __init__(self, reflection_lm, proposals, iterations=3):
        self.lm = reflection_lm
        self.limit = iterations * 2 * proposals
        self.fired = False

    def __call__(self, state):
        self.fired = getattr(self.lm, "consecutive_failures", 0) >= self.limit
        return self.fired


class RetrieverDegraded(RuntimeError):
    pass


def tool_settings(retriever):
    """The retrieval tool's settings, as perl.retrieval reports them (kind, models, Jev stats)."""
    import perl.retrieval as retrieval

    return retrieval.retriever_settings(retriever)


def check_retriever(retriever):
    """Stop loudly if any Jev search was capped or failed: those searches silently keep the plain
    hybrid order, and Condition B must use one retrieval tool throughout (manuscript assumption 2)."""
    stats = tool_settings(retriever).get("jev_stats") or {}
    if stats.get("capped_searches") or stats.get("failed_searches"):
        raise RetrieverDegraded(f"Jev reranking did not run for every search ({stats}); stopping so the run "
                                "does not mix retrievers. Fix the cause and rerun the same command to resume.")


class StridedBatchSampler(EpochShuffledBatchSampler):
    """GEPA's epoch-shuffled minibatches, advancing `proposals` minibatches per iteration.

    GEPA's sampler moves one minibatch per iteration and hands repeat calls within an iteration the
    next ones, so with 4 proposals consecutive iterations shared 3 of their 4 minibatches. Here the
    k-th minibatch of iteration i is minibatch i * proposals + k of the shuffled training split.
    """

    def __init__(self, minibatch_size, proposals, rng):
        super().__init__(minibatch_size, rng)
        self.proposals = proposals
        self._iteration, self._k = None, 0

    def next_minibatch_ids(self, loader, state):
        if state.i == self._iteration:
            self._k += 1
        else:
            self._iteration, self._k = state.i, 0
        return super().next_minibatch_ids(loader, SimpleNamespace(i=state.i * self.proposals + self._k))


class MarginAcceptance:
    """Accept a mutation only if its minibatch reward sum beats its parent's by at least MIN_GAIN."""

    def should_accept(self, proposal, state):
        return sum(proposal.subsample_scores_after or []) >= sum(proposal.subsample_scores_before or []) + MIN_GAIN


class HistoryRecorder:
    """GEPA callback: one pareto_history.jsonl row per iteration; commits the volume on Modal after
    every state save and after every reflection batch, so the spend ledger survives a preemption."""

    def __init__(self, out_dir, reflection_lm, on_checkpoint=None, commit_every_s=5):
        self.path = Path(out_dir) / "pareto_history.jsonl"
        self.lm = reflection_lm
        self.on_checkpoint = on_checkpoint
        self.commit_every_s = commit_every_s
        self.last_commit = 0.0

    def on_iteration_end(self, event):
        state = event["state"]
        scores = state.program_full_scores_val_set
        best = max(range(len(scores)), key=lambda i: scores[i])
        front = sorted(set().union(*state.program_at_pareto_front_valset.values()))
        row = {"iteration": event["iteration"], "accepted": event["proposal_accepted"],
               "rollouts": state.total_num_evals, "reflection_cost_usd": round(self.lm.total_cost, 6),
               "candidates": len(state.program_candidates), "pareto_front": front,
               "best_idx": best, "best_score": scores[best], "time": time.time()}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def on_state_saved(self, event):
        self._commit()

    def on_proposal_end(self, event):  # once per proposal, right after its reflection batch returned
        self._commit()

    def _commit(self):
        if self.on_checkpoint and time.time() - self.last_commit >= self.commit_every_s:
            self.on_checkpoint()
            self.last_commit = time.time()


def run_gepa(backend, retriever, reflection_lm, out_dir, train, pareto, budget=ROLLOUT_BUDGET,
             minibatch=MINIBATCH, proposals=PROPOSALS, seed=0, batch_size=100, on_checkpoint=None, log=print):
    """Evolve the seed prompt; returns the summary dict (also written to out_dir/summary.json)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    seed_prompt = load_seed_prompt()
    adapter = PerlAdapter(backend, retriever, [load_search_tool()], pareto_ids=[q["id"] for q in pareto],
                          batch_size=batch_size, out_dir=out_dir, check_tool=lambda: check_retriever(retriever))
    # At most one candidate per iteration reaches Pareto scoring (BestImprovement), or a merge.
    max_iteration = len(pareto) + max(2 * minibatch * proposals, MERGE_SUBSAMPLE)
    budget_stop = RolloutBudgetStopper(budget, max_iteration)
    cost_stop = CostCapStopper(reflection_lm, log)
    failure_stop = ReflectionFailureStopper(reflection_lm, proposals)
    if len(pareto) > budget:
        raise ValueError(f"scoring the seed on {len(pareto)} Pareto questions alone exceeds the budget of {budget}")
    # A resumed run must be the same run: refuse to continue GEPA state built with other settings.
    identity = {"seed": seed, "pareto_ids": [q["id"] for q in pareto], "minibatch": minibatch, "proposals": proposals,
                "retriever": tool_settings(retriever)["retriever"]}
    identity_path = out_dir / "run_identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"{out_dir} holds a run with a different seed, Pareto set, minibatch, proposals or "
                             "retriever; "
                             "use another --out")
    else:
        identity_path.write_text(json.dumps(identity) + "\n", encoding="utf-8")

    result = gepa.optimize(
        seed_candidate={COMPONENT: seed_prompt},
        trainset=train,
        valset=pareto,
        adapter=adapter,
        reflection_lm=reflection_lm,
        reflection_prompt_template=REFLECTION_TEMPLATE,
        batch_sampler=StridedBatchSampler(minibatch, proposals, random.Random(seed)),
        candidate_selection_strategy="pareto",
        perfect_score=PERFECT_REWARD,
        skip_perfect_score=True,
        use_merge=True,  # "reflective mutation and system-aware merging" (C.4)
        sampling_strategy=IndependentSampling(proposals) if proposals > 1 else SingleMutationSampling(),
        selection_strategy=BestImprovement() if proposals > 1 else AllImprovements(),
        acceptance_criterion=MarginAcceptance(),
        stop_callbacks=[budget_stop, cost_stop, failure_stop],
        callbacks=[HistoryRecorder(out_dir, reflection_lm, on_checkpoint)],
        run_dir=str(out_dir / "gepa"),
        seed=seed,
        raise_on_exception=True,
    )

    joint = {}  # prompt_sha -> Pareto-set means, from the evaluation log
    with open(out_dir / "evaluations.jsonl", encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row["kind"] == "pareto":
                joint[row["prompt_sha"]] = row
    candidates = []
    for i, cand in enumerate(result.candidates):
        sha = prompt_sha(cand[COMPONENT])
        means = joint.get(sha, {})
        candidates.append({"idx": i, "parents": result.parents[i], "prompt_sha": sha,
                           "pareto_reward": result.val_aggregate_scores[i],
                           "pareto_joint_f1": means.get("joint_f1"), "pareto_ans_f1": means.get("ans_f1"),
                           "pareto_sp_f1": means.get("sp_f1"), "pareto_searches": means.get("searches"),
                           "rollouts_at_discovery": result.discovery_eval_counts[i],
                           "prompt": cand[COMPONENT]})
    (out_dir / "candidates.json").write_text(json.dumps(candidates, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    best = candidates[result.best_idx]
    (out_dir / "best_prompt.txt").write_text(best["prompt"] + "\n", encoding="utf-8")

    stop_reason = ("reflection_cost_cap" if cost_stop.fired else
                   "rollout_budget" if budget_stop.fired else
                   "reflection_failures (see gepa/run_log.txt)" if failure_stop.fired else
                   "other (see gepa/run_log.txt)")
    summary = {
        "seed": seed, "pareto_size": len(pareto), "feedback_set_size": len(train), "minibatch": minibatch,
        "proposals_per_iteration": proposals,
        "rollout_budget": budget,
        "rollouts": result.total_metric_calls,  # efficiency table: all policy rollouts of the run
        "rollouts_generated": adapter.rollouts_generated,  # plus any lost to preemption
        "reflection": reflection_lm.spend(),
        "stop_reason": stop_reason,
        "candidates": len(candidates), "full_pareto_evaluations": result.num_full_val_evals,
        "best_idx": result.best_idx, "best_pareto_reward": best["pareto_reward"],
        "best_pareto_joint_f1": best["pareto_joint_f1"],
        "seed_pareto_reward": candidates[0]["pareto_reward"], "seed_pareto_joint_f1": candidates[0]["pareto_joint_f1"],
        "generation": getattr(backend, "settings", None),
        # kind, models and, for hybrid-jev, this attempt's Jev stats (requests, failed/capped searches, cost)
        "retriever": tool_settings(retriever),
        "seconds_this_attempt": round(time.time() - start),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(json.dumps(summary, indent=2))
    return summary


def main(argv=None, on_checkpoint=None):
    """on_checkpoint: called (at most once a minute) after GEPA saves its state, e.g. a Modal volume commit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="cross-validation seed")
    parser.add_argument("--out", required=True)
    parser.add_argument("--pareto-size", type=int, default=PARETO_SIZE, help="smaller for smoke tests (a prefix)")
    parser.add_argument("--budget", type=int, default=ROLLOUT_BUDGET, help="policy rollouts per run")
    parser.add_argument("--minibatch", type=int, default=MINIBATCH)
    parser.add_argument("--proposals", type=int, default=PROPOSALS, help="per iteration; 1 = classic GEPA")
    parser.add_argument("--cost-cap", type=float, default=COST_CAP_USD, help="reflection spend cap, USD")
    parser.add_argument("--reflection-model", default=REFLECTION_MODEL)
    parser.add_argument("--backend", choices=["mlx", "vllm"], default="vllm")
    parser.add_argument("--max-model-len", type=int, default=32768,
                        help="vllm context; the full 262,144 does not fit an L4's KV cache")
    parser.add_argument("--batch", type=int, default=100, help="questions run in lockstep")
    args = parser.parse_args(argv)

    os.environ.setdefault("PERL_JEV_MAX_COST", str(JEV_MAX_COST))
    from perl.retrieval import load_retriever

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.jsonl", "a", encoding="utf-8") as f:  # one line per attempt (resumes add lines)
        f.write(json.dumps({**vars(args), "retriever": os.environ.get("PERL_RETRIEVER", "bm25"),
                            "jev_max_cost": os.environ["PERL_JEV_MAX_COST"], "time": time.time()}) + "\n")
    reflection = ReflectionModel(args.reflection_model, cap_usd=args.cost_cap, ledger=out / "reflection.json")
    reflection.check()
    pareto, _ = val_pools(args.seed)
    # Greedy, no per-turn token cap (both backends default to the model's context, 262,144 tokens).
    if args.backend == "vllm":
        from perl.harness.backends import VLLMBackend
        backend = VLLMBackend(temperature=0.0, max_model_len=args.max_model_len)
    else:
        from perl.harness.backends import MLXBackend
        backend = MLXBackend(temperature=0.0)
    retriever = load_retriever()  # PERL_RETRIEVER: bm25, dense, hybrid or hybrid-jev
    run_gepa(backend, retriever, reflection, out, load_questions("train", args.seed, 0), pareto[:args.pareto_size],
             budget=args.budget, minibatch=args.minibatch, proposals=args.proposals, seed=args.seed, batch_size=args.batch,
             on_checkpoint=on_checkpoint)


if __name__ == "__main__":
    main()
