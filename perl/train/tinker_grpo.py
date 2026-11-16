"""Condition C (GRPO from the seed prompt) on Tinker with Qwen3.5-4B, based on the tinker-cookbook
search_tool recipe (Search-R1).

Tinker runs sampling and training remotely; this process runs the agent loop, the retrieval tool and
the reward. Rollouts go through perl.harness.loop.run_episodes, the loop evaluation uses, with a
TinkerBackend that renders each turn with the cookbook's qwen3_5_disable_thinking renderer (token for
token Qwen3.5's chat template with enable_thinking=False, tests/test_tinker_grpo.py) and records the
sampled tokens and their log-probabilities for training. So training sees the same prompt, tool,
tool-response format, search limit and reward as evaluation.

One optimizer step (RECIPE; the settings approved for the parallel Modal C run, on Tinker's API):
  - 32 informative questions x G=8 rollouts at temperature 1.0, no top-p/top-k. DAPO dynamic sampling:
    a group whose rewards are all equal is dropped and replaced by the next questions, at most
    3 extra rounds; every generated rollout is counted.
  - Decision-3 reward (perl.reward); GRPO advantages (r - group mean) / (group std + 1e-4).
  - KL penalty to the base model, beta 0.001, as a per-token reward term (the cookbook's
    incorporate_kl_penalty), not the k3 term inside the loss.
  - Tinker's clipped "ppo" surrogate (eps 0.2) with each rollout's tokens weighted 1 / (its sampled
    tokens x rollouts in the step), which is the manuscript GRPO objective's per-sequence mean.
    Tool responses are masked out.
  - One Adam step (lr 4e-5 constant, betas 0.9/0.95) per generation round, so updates are on-policy.
Validation: greedy, on the 200 fixed GRPO validation questions (perl.data.splits), at step 0 and every
`val_every` steps, with the plateau stop and an optional gate (step, minimum gain): the run stops at
that step's check unless its Joint F1 beats the step-0 check by at least the gain.

Checkpoints (weights + optimizer) go to Tinker every `save_every` steps; state.json records the latest
one and the run's counters, and a restarted run resumes from it. Token counts are priced at Tinker's
list prices as the run goes (an estimate: the Tinker console has the billed amount), and the run stops
before a step that would pass `max_cost`.

  python -m perl.train.tinker_grpo --tag smoke --max-steps 2 --groups 4 --val-limit 20 --max-cost 2
"""

import argparse
import asyncio
import json
import math
import os
import random
import re
import time
from pathlib import Path
from statistics import mean, stdev

from perl.harness.backends import MAX_REPLY_TOKENS
from perl.harness.format import load_search_tool, load_seed_prompt
from perl.train.tinker_dashboard import BILLING_KEY, fetch_billing, write_dashboard

MODEL = "Qwen/Qwen3.5-4B"
RENDERER = "qwen3_5_disable_thinking"
# Whole rollout after the first prompt, tool responses included: the approved loop-stopping cap.
MAX_ROLLOUT_TOKENS = 32_768
CITE_STOP = "</cite>"
# A request with no answer after this long raises instead of waiting forever: after the laptop sleeps or changes
# network, Tinker's open connections are dead and their futures never resolve. The run then exits and
# scripts/run_supervised.sh restarts it from the latest checkpoint.
REQUEST_TIMEOUT = 15 * 60
TRAIN_TIMEOUT = 30 * 60
# Tinker list prices for Qwen3.5-4B, $ per million tokens (Oct 2026).
PRICES = {"prefill": 0.33, "sample": 1.005, "train": 0.737}

RECIPE = {
    "learning_rate": 4e-5,        # constant, as in the cookbook
    "lora_rank": 32,
    "group_size": 8,              # G
    "groups_per_step": 32,        # informative questions per optimizer step
    "temperature": 1.0,
    "kl_beta": 0.001,             # manuscript keeps the KL term; value from Search-R1
    "loss_fn": "ppo",
    "clip_epsilon": 0.2,
    "max_extra_rounds": 3,
    "adam": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8},  # the cookbook's Adam settings
}
BILLING_EVERY = 15 * 60  # seconds between billing refreshes (Tinker's records lag anyway)
TRACED_GROUPS = 2  # training rollouts kept per step in rollouts/step-N.jsonl, for reading


def question_type(record):
    """hotpot, 2hop, 3hop or 4hop (MuSiQue ids start with musique_<n>hop)."""
    if record["source"] == "hotpotqa":
        return "hotpot"
    match = re.match(r"musique_(\d)hop", record["id"])
    return f"{match.group(1)}hop" if match else "musique"


def mixed_order(rows, weights, seed):
    """`rows` (already in the run's fixed order) re-drawn so question types come up in proportion to `weights`,
    e.g. {"hotpot": 0.15, "2hop": 0.35, "3hop": 0.3, "4hop": 0.2}. Each type keeps its own order; a type that runs
    out drops out and the others are drawn in proportion."""
    pools = {}
    for r in rows:
        pools.setdefault(question_type(r), []).append(r)
    pools = {k: v for k, v in pools.items() if weights.get(k, 0) > 0}
    rng, out, next_index = random.Random(seed + 1), [], {k: 0 for k in pools}
    while True:
        live = [k for k in pools if next_index[k] < len(pools[k])]
        if not live:
            return out
        kind = rng.choices(live, weights=[weights[k] for k in live])[0]
        out.append(pools[kind][next_index[kind]])
        next_index[kind] += 1


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def estimate_cost(tokens):
    return sum(tokens[k] * PRICES[k] for k in PRICES) / 1e6


class TinkerBackend:
    """perl.harness backend on a Tinker sampling client.

    `tokens` counts prefill and sampled tokens for pricing. With `record`, every turn's prompt, sampled
    tokens and log-probabilities are kept per conversation (keyed by the Episode's message list).
    A conversation past MAX_ROLLOUT_TOKENS gets an empty reply, which ends the episode unanswered.
    With `stop_at_cite`, a reply also ends at its first </cite> (kept in the text): the final answer is complete
    there, and greedy decoding would only add a loop of repeated answers (12% of C's test episodes); stopping
    leaves C's test Joint F1 at 0.4692 instead of 0.4694, computed from its traces.
    """

    def __init__(self, client, renderer, temperature=0.0, record=False, tokens=None,
                 max_rollout_tokens=MAX_ROLLOUT_TOKENS, stop_at_cite=False):
        self.client = client
        self.renderer = renderer
        self.temperature = temperature
        self.record = record
        self.tokens = tokens if tokens is not None else {"prefill": 0, "sample": 0, "train": 0}
        self.max_rollout_tokens = max_rollout_tokens
        self.turns = {}
        self.start = {}
        self.eos = renderer.get_stop_sequences()  # token ids, stripped from the reply text
        # Tinker takes stop token ids or stop strings, not both; with strings it still stops at end-of-turn.
        self.stop = [CITE_STOP] if stop_at_cite else self.eos
        self.settings = {"backend": "tinker", "model": MODEL, "renderer": RENDERER, "temperature": temperature,
                         "stop_at_cite": stop_at_cite,
                         "max_reply_tokens": MAX_REPLY_TOKENS, "max_rollout_tokens": max_rollout_tokens,
                         "capped_replies": 0}

    def prompt(self, messages, tools):
        """The generation prompt: the system message carries the tool declarations, as the template does."""
        system = self.renderer.create_conversation_prefix_with_tools(tools, messages[0]["content"])
        return self.renderer.build_generation_prompt(system + messages[1:])

    def chat(self, conversations, tools):
        import tinker

        pending = []
        for messages in conversations:
            prompt = self.prompt(messages, tools)
            start = self.start.setdefault(id(messages), prompt.length)
            budget = min(MAX_REPLY_TOKENS, self.max_rollout_tokens - (prompt.length - start))
            if budget <= 0:
                pending.append(None)
                continue
            params = tinker.SamplingParams(max_tokens=budget, temperature=self.temperature, stop=self.stop)
            pending.append((messages, prompt, self.client.sample(prompt, 1, params)))
            self.tokens["prefill"] += prompt.length
        replies = []
        for item in pending:
            if item is None:
                replies.append("")
                continue
            messages, prompt, future = item
            seq = future.result(timeout=REQUEST_TIMEOUT).sequences[0]
            tokens = list(seq.tokens)
            self.tokens["sample"] += len(tokens)
            self.settings["capped_replies"] += seq.stop_reason == "length"
            if self.record:
                self.turns.setdefault(id(messages), []).append((prompt, tokens, list(seq.logprobs)))
            replies.append(self.renderer.tokenizer.decode(tokens[:-1] if tokens and tokens[-1] in self.eos
                                                          else tokens))
        return replies


def advantages(rewards):
    """GRPO: rewards standardized within the group."""
    m, s = mean(rewards), stdev(rewards)
    return [(r - m) / (s + 1e-4) for r in rewards]


def group_metrics(questions, episodes, rewards):
    from perl.eval import score
    from perl.reward import evidence_recall

    scores = [score(e.prediction(), q) for e, q in zip(episodes, questions)]
    return {"reward": mean(rewards), "joint_f1": mean(s["joint_f1"] for s in scores),
            "ans_f1": mean(s["ans_f1"] for s in scores),
            "evidence_recall": mean(evidence_recall(e.seen, q) for e, q in zip(episodes, questions)),
            "searches": mean(e.searches for e in episodes),
            "answered": mean(e.finish == "answered" for e in episodes)}


def generate(questions, backend, retriever, system, tools, group_size, reward_version=1):
    """G rollouts per question through the harness loop. Returns one group per question."""
    from perl.harness.loop import run_episodes
    from perl.reward import episode_reward

    episodes = run_episodes([q for q in questions for _ in range(group_size)], backend, retriever, system, tools)
    groups = []
    for i, q in enumerate(questions):
        eps = episodes[i * group_size:(i + 1) * group_size]
        groups.append({"question": q, "episodes": eps, "rewards": [episode_reward(e, q, version=reward_version) for e in eps],
                       "turns": [backend.turns.get(id(e.messages), []) for e in eps]})
    return groups


def build_data(groups, reference=None, beta=0.0, tokens=None):
    """Training datums for the step's groups: GRPO advantages, the KL term, per-sequence normalization.

    Returns (datums, metrics). A rollout whose later prompt does not extend its earlier turns splits
    into several datums (tinker-cookbook trajectory_to_data); its normalization counts all of them.
    """
    import tinker
    from tinker_cookbook.completers import TokensWithLogprobs
    from tinker_cookbook.rl.data_processing import trajectory_to_data
    from tinker_cookbook.rl.metrics import incorporate_kl_penalty
    from tinker_cookbook.rl.types import Trajectory, Transition

    data, owner, rollouts = [], [], 0
    for group in groups:
        for turns, adv in zip(group["turns"], advantages(group["rewards"])):
            transitions = [Transition(ob=p, ac=TokensWithLogprobs(t, lp), reward=0.0, episode_done=False)
                           for p, t, lp in turns]
            for datum in trajectory_to_data(Trajectory(transitions, tinker.ModelInput.empty()), adv):
                data.append(datum)
                owner.append(rollouts)
            rollouts += 1
    metrics = {}
    if beta and data:
        metrics = asyncio.run(incorporate_kl_penalty(data, reference, beta, 0.0))
        if tokens is not None:
            tokens["prefill"] += sum(d.model_input.length + 1 for d in data)
    sampled = [0] * rollouts
    for datum, o in zip(data, owner):
        sampled[o] += int(datum.loss_fn_inputs["mask"].to_torch().sum())
    for datum, o in zip(data, owner):
        adv = datum.loss_fn_inputs["advantages"].to_torch() / (max(sampled[o], 1) * rollouts)
        datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_torch(adv)
    metrics.update(datums=len(data), sampled_tokens_mean=mean(sampled) if sampled else 0)
    return data, metrics


def train_step(training, data, recipe, tokens):
    import tinker

    inputs = [tinker.Datum(model_input=d.model_input,
                           loss_fn_inputs={k: v for k, v in d.loss_fn_inputs.items() if k != "mask"})
              for d in data]
    eps = recipe["clip_epsilon"]
    fb = training.forward_backward(inputs, loss_fn=recipe["loss_fn"],
                                   loss_fn_config={"clip_low_threshold": 1 - eps, "clip_high_threshold": 1 + eps})
    opt = training.optim_step(tinker.AdamParams(learning_rate=recipe["learning_rate"], **recipe["adam"]))
    result = fb.result(timeout=TRAIN_TIMEOUT)
    opt.result(timeout=TRAIN_TIMEOUT)
    tokens["train"] += sum(d.model_input.length for d in data)
    return {k: v for k, v in (result.metrics or {}).items()}


def gate_failed(history, gate):
    """True if the check at the gate's step did not beat the step-0 check by at least the gate's gain."""
    if not gate:
        return False
    step, gain = gate
    start = next(r["joint_f1"] for r in history if r["step"] == 0)
    return any(r["step"] == step and r["joint_f1"] < start + gain for r in history)


def load_env_file(path):
    """KEY=VALUE lines (TINKER_API_KEY, OPENROUTER_API_KEY) into the environment, unless already set."""
    path = Path(path).expanduser()
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip().removeprefix("export ").strip(), value.strip().strip("'\""))


def train(out_dir, train_path, val_path, seed=0, max_steps=60, val_every=10, save_every=10, gate=None,
          max_cost=150.0, recipe=None, system_prompt=None, val_limit=None, service=None, retriever=None,
          renderer=None, init=None):
    """Runs (or resumes) one Condition C run into out_dir. `service`, `retriever` and `renderer` are for tests.

    `init` starts a new run from another run's checkpoint: {"checkpoint": tinker path (weights + optimizer), "step",
    "cursor", "rollouts_generated"}; it continues from that step on the same fixed question order, without a step-0
    validation."""
    import tinker
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from perl.data.splits import val_pools
    from perl.retrieval import check_retriever, retriever_settings
    from perl.train.validation import best_record, plateaued, validate

    recipe = {**RECIPE, **(recipe or {})}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    system = system_prompt or load_seed_prompt()
    tools = [load_search_tool()]
    config = {"model": MODEL, "renderer": RENDERER, "recipe": recipe, "seed": seed, "max_steps": max_steps,
              "val_every": val_every, "save_every": save_every, "gate": list(gate) if gate else None,
              "val_limit": val_limit, "train_path": str(train_path), "val_path": str(val_path),
              "system_prompt": system, "max_rollout_tokens": MAX_ROLLOUT_TOKENS,
              "max_reply_tokens": MAX_REPLY_TOKENS, "retriever": os.environ.get("PERL_RETRIEVER", "bm25"),
              "billing_run": f"{out.parent.name}/{out.name}", "max_cost": max_cost, "started_at": time.time(),
              "init": init}
    config_path = out / "run_config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        changed = {k for k in config if k not in ("max_steps", "max_cost", "save_every", "started_at", "billing_run")
                   and saved.get(k) != config[k]}
        if changed:
            raise RuntimeError(f"{out} was started with other settings ({sorted(changed)}); use a new tag")
        config["started_at"] = saved.get("started_at", config["started_at"])
        config["billing_run"] = saved.get("billing_run", config["billing_run"])
    config_path.write_text(json.dumps(config, indent=1))

    rows = read_jsonl(train_path)
    random.Random(seed).shuffle(rows)  # one fixed question order; dynamic sampling refills from it too
    if recipe.get("mix"):
        # Oversample harder question types; the first `mix_skip` questions of the plain order (those an earlier
        # run already trained on, for a run started from its checkpoint) are left out.
        rows = mixed_order(rows[recipe.get("mix_skip", 0):], recipe["mix"], seed)
    val_questions = val_pools(seed, read_jsonl(val_path))[1][:val_limit]

    # Position counters roll back to the latest checkpoint on a restart; spend (tokens, Jev) never does.
    position = {"step": 0, "cursor": 0, "rollouts_generated": 0, "questions_used": 0}
    state_path = out / "state.json"
    if init and not state_path.exists():
        position = {"step": init["step"], "cursor": init["cursor"], "rollouts_generated": init["rollouts_generated"],
                    "questions_used": init["cursor"]}
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        **position, "checkpoint": init["checkpoint"] if init else None, "at_checkpoint": position, "history": [],
        "tokens": {"prefill": 0, "sample": 0, "train": 0}, "jev_cost": 0.0, "stopped": None}
    if state["stopped"] in ("plateau", "gate"):
        raise RuntimeError(f"{out} already stopped ({state['stopped']}); use a new tag")
    # A cost-cap stop resumes with a higher --max-cost; a finished run continues with a higher --max-steps.
    state["stopped"] = None
    state.update(state["at_checkpoint"])
    if state["step"] >= max_steps:
        raise RuntimeError(f"{out} already finished at step {state['step']}; use a new tag")

    if retriever is None:
        from perl.retrieval import load_retriever
        retriever = load_retriever()
    reranker = getattr(retriever, "reranker", None)
    if reranker is not None:
        reranker.stats["cost"] = state["jev_cost"]  # the Jev cap counts the whole run, across restarts

    # The session tag lets the dashboard find this run's rows in Tinker's billing records.
    service = service or tinker.ServiceClient(user_metadata={BILLING_KEY: config["billing_run"]})
    if state["checkpoint"]:
        training = service.create_training_client_from_state_with_optimizer(state["checkpoint"])
    else:
        training = service.create_lora_training_client(MODEL, rank=recipe["lora_rank"], seed=seed)
    renderer = renderer or get_renderer(RENDERER, get_tokenizer(MODEL))
    reference = service.create_sampling_client(base_model=MODEL) if recipe["kl_beta"] else None
    sampler = training.save_weights_and_get_sampling_client()
    tokens = state["tokens"]
    history = [r for r in state["history"] if r["step"] <= state["step"]]
    log_path = out / "log.jsonl"
    if log_path.exists():  # steps after the checkpoint are redone
        kept = [line for line in log_path.read_text().splitlines() if json.loads(line)["step"] <= state["step"]]
        log_path.write_text("".join(line + "\n" for line in kept))

    def save_state(checkpoint=False, **changes):
        if checkpoint:
            path = training.save_state(f"step-{state['step']}").result(timeout=REQUEST_TIMEOUT).path
            changes.update(checkpoint=path, at_checkpoint={k: state[k] for k in position})
        state.update(changes, history=history, tokens=tokens,
                     jev_cost=reranker.stats["cost"] if reranker is not None else 0.0)
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_path)

    billing_checked = [0.0]

    def refresh_dashboard():
        """Never lets a dashboard or billing problem stop training."""
        try:
            if time.time() - billing_checked[0] > BILLING_EVERY:
                billing_checked[0] = time.time()
                fetch_billing(out, config["billing_run"], service)
        except Exception as error:  # noqa: BLE001
            print(f"billing fetch failed: {error!r}", flush=True)
        try:
            write_dashboard(out, max_cost)
        except Exception as error:  # noqa: BLE001
            print(f"dashboard failed: {error!r}", flush=True)

    def run_validation(step):
        backend = TinkerBackend(sampler, renderer, 0.0, tokens=tokens, stop_at_cite=recipe.get("stop_at_cite", False))
        result = validate(backend, val_questions, retriever, system, tools, trace_path=out / f"val/step-{step}.jsonl")
        check_retriever(retriever)
        path = training.save_weights_for_sampler(f"val-step-{step}").result(timeout=REQUEST_TIMEOUT).path
        history.append({"step": step, **result, "sampler_path": path,
                        "rollouts_generated": state["rollouts_generated"], "questions_used": state["questions_used"],
                        "cost_estimate": round(estimate_cost(tokens), 4)})
        best = best_record(history)
        stop = "plateau" if plateaued(history) else "gate" if gate_failed(history, gate) else None
        (out / "validation.json").write_text(json.dumps({"best": best, "stopped": stop, "history": history}, indent=1))
        print(f"validation step {step}: joint F1 {result['joint_f1']:.4f} "
              f"(best {best['joint_f1']:.4f} at step {best['step']})", flush=True)
        refresh_dashboard()
        return stop

    save_state()  # a resumed or extended run shows as running, not as its earlier stop
    refresh_dashboard()  # the page exists from the start, before the first check
    stopped = None
    if state["step"] == 0 and not history:
        stopped = run_validation(0)
        save_state()
    last_step_cost = 0.0
    while not stopped and state["step"] < max_steps:
        if estimate_cost(tokens) + last_step_cost > max_cost:
            stopped = "cost_cap"
            break
        started, cost_before = time.time(), estimate_cost(tokens)
        step = state["step"] + 1
        backend = TinkerBackend(sampler, renderer, recipe["temperature"], record=True, tokens=tokens,
                                stop_at_cite=recipe.get("stop_at_cite", False))
        G, need = recipe["group_size"], recipe["groups_per_step"]
        kept, dropped, rounds, generated, cursor = [], [], 0, [], state["cursor"]
        while len(kept) < need and rounds <= recipe["max_extra_rounds"]:
            # first round: exactly `need` questions; refills: enough for the keep rate seen so far
            rate = len(kept) / len(generated) if generated else 1.0
            n = need if not rounds else min(4 * need, math.ceil((need - len(kept)) / max(rate, 0.25)))
            if cursor + n > len(rows):
                raise RuntimeError("ran out of training questions")
            questions, cursor = rows[cursor:cursor + n], cursor + n
            groups = generate(questions, backend, retriever, system, tools, G, recipe.get("reward_version", 1))
            check_retriever(retriever)
            generated += groups
            for g in groups:
                (kept if len(kept) < need and _informative(g["rewards"]) else dropped).append(g)
            rounds += 1
        data, data_metrics = build_data(kept, reference, recipe["kl_beta"], tokens) if kept else ([], {})
        train_metrics = train_step(training, data, recipe, tokens) if data else {}
        sampler = training.save_weights_and_get_sampling_client()
        state["rollouts_generated"] += len(generated) * G
        state["questions_used"] += len(generated)
        state.update(step=step, cursor=cursor)
        all_eps = [(e, g["question"]) for g in generated for e in g["episodes"]]
        record = {"step": step, "kept_groups": len(kept), "generated_groups": len(generated), "rounds": rounds,
                  **group_metrics([q for _, q in all_eps], [e for e, _ in all_eps],
                                  [r for g in generated for r in g["rewards"]]),
                  **{f"data/{k}": v for k, v in data_metrics.items()},
                  **{f"train/{k}": v for k, v in train_metrics.items()},
                  "capped_replies": backend.settings["capped_replies"],
                  "rollouts_generated": state["rollouts_generated"], "questions_used": state["questions_used"],
                  "tokens": dict(tokens), "cost_estimate": round(estimate_cost(tokens), 4),
                  "jev_cost": reranker.stats["cost"] if reranker is not None else 0.0,
                  "seconds": round(time.time() - started, 1)}
        with log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        traced = out / f"rollouts/step-{step}.jsonl"
        traced.parent.mkdir(exist_ok=True)
        traced.write_text("".join(json.dumps({**e.trace(), "reward": r}) + "\n" for g in generated[:TRACED_GROUPS]
                                  for e, r in zip(g["episodes"], g["rewards"])))
        print(f"step {step}: reward {record['reward']:.3f} joint F1 {record['joint_f1']:.3f} "
              f"searches {record['searches']:.2f} kept {len(kept)}/{len(generated)} "
              f"cost ${record['cost_estimate']:.2f} {record['seconds']:.0f}s", flush=True)
        last_step_cost = estimate_cost(tokens) - cost_before
        refresh_dashboard()
        if step % val_every == 0 or step == max_steps:
            stopped = run_validation(step)
        save_state(checkpoint=step % save_every == 0)
    if state["at_checkpoint"]["step"] != state["step"]:
        save_state(checkpoint=True)  # so a cost-cap stop resumes where it stopped
    save_state(stopped=stopped or "finished")
    summary = {"stopped": stopped or "finished", "steps_done": state["step"], "best": best_record(history),
               "rollouts_generated": state["rollouts_generated"], "questions_used": state["questions_used"],
               "tokens": tokens, "cost_estimate": round(estimate_cost(tokens), 4), "prices": PRICES,
               "retrieval": retriever_settings(retriever), "config": config}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    billing_checked[0] = 0.0
    refresh_dashboard()
    return summary


def _informative(rewards):
    from perl.reward import informative
    return informative(rewards)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=60)
    p.add_argument("--groups", type=int, default=RECIPE["groups_per_step"], help="informative questions per step")
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=1, help="Tinker checkpoint every N steps; a restart redoes later steps")
    p.add_argument("--val-limit", type=int, default=None, help="first N validation questions (smoke tests)")
    p.add_argument("--gate-step", type=int, default=0)
    p.add_argument("--gate-gain", type=float, default=0.01, help="Joint F1 gain over step 0 needed at --gate-step")
    p.add_argument("--max-cost", type=float, required=True, help="stop before a step would pass this Tinker $")
    p.add_argument("--jev-max-cost", type=float, default=10.0)
    p.add_argument("--retriever", default="hybrid-jev")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--runs-dir", default="runs/tinker")
    p.add_argument("--env-file", default="~/.config/perl/tinker.env")
    p.add_argument("--stop-at-cite", action="store_true", help="end each reply at its first </cite> (rollouts "
                                                                    "and validation)")
    p.add_argument("--reward-v3", action="store_true", help="reward v2 plus 0.2 x Joint EM (perl.reward)")
    p.add_argument("--reward-v4", action="store_true", help="reward v2 with answer F1 weighted 0.3 (perl.reward)")
    p.add_argument("--init-from", default=None, help="start from this run's checkpoint: tinker://.../weights/step-N")
    p.add_argument("--init-step", type=int, default=0)
    p.add_argument("--init-cursor", type=int, default=0, help="questions the earlier run had used by that step")
    p.add_argument("--init-rollouts", type=int, default=0)
    p.add_argument("--mix", default=None, help="training question mix, e.g. hotpot=0.15,2hop=0.35,3hop=0.3,4hop=0.2")
    p.add_argument("--mix-skip", type=int, default=0, help="leave out the first N questions of the plain order")
    p.add_argument("--reward-v2", action="store_true", help="evidence credit only for answered episodes, "
                                                             "-0.1 for running out of turns (perl.reward)")
    p.add_argument("--kl-beta", type=float, default=None, help=f"KL penalty (recipe: {RECIPE['kl_beta']}; 0 = none)")
    p.add_argument("--prompt", default=None, help="system prompt file (Condition A: GEPA's best prompt); default: the seed prompt")
    args = p.parse_args()

    load_env_file(args.env_file)
    data = Path(args.data_dir)
    os.environ.setdefault("PERL_INDEX_DIR", str(data / "index/bm25"))
    os.environ.setdefault("PERL_DENSE_DIR", str(data / "index/qwen3-embedding-0.6b"))
    os.environ["PERL_RETRIEVER"] = args.retriever
    os.environ["PERL_JEV_MAX_COST"] = str(args.jev_max_cost)
    summary = train(Path(args.runs_dir) / args.tag, data / f"processed/seed{args.seed}/train.jsonl",
                    data / f"processed/seed{args.seed}/val.jsonl", seed=args.seed, max_steps=args.max_steps,
                    val_every=args.val_every, save_every=args.save_every, max_cost=args.max_cost,
                    gate=(args.gate_step, args.gate_gain) if args.gate_step else None,
                    recipe={"groups_per_step": args.groups, **({"stop_at_cite": True} if args.stop_at_cite else {}),
                            **({"mix": {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))},
                                "mix_skip": args.mix_skip} if args.mix else {}),
                            **({"reward_version": 4} if args.reward_v4 else {"reward_version": 3} if args.reward_v3
                               else {"reward_version": 2} if args.reward_v2 else {}),
                            **({"kl_beta": args.kl_beta} if args.kl_beta is not None else {})},
                    val_limit=args.val_limit,
                    init={"checkpoint": args.init_from, "step": args.init_step, "cursor": args.init_cursor,
                          "rollouts_generated": args.init_rollouts} if args.init_from else None,
                    system_prompt=Path(args.prompt).read_text(encoding="utf-8").strip() if args.prompt else None)
    print(json.dumps({k: summary[k] for k in ("stopped", "steps_done", "best", "rollouts_generated",
                                              "tokens", "cost_estimate")}, indent=2))


if __name__ == "__main__":
    main()
