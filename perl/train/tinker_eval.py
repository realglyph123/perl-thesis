"""Evaluate a Tinker-trained Qwen3.5 policy (a sampler checkpoint) on a split, through the harness loop.

Same backend as the trainer's validation checks (perl.train.tinker_grpo.TinkerBackend: greedy, the
qwen3_5_disable_thinking renderer, the 8,192-token reply and 32,768-token rollout caps), so a checkpoint's
test score is comparable with its validation score. Output matches perl.harness.run: predictions.jsonl,
traces.jsonl and summary.json (mean perl.eval scores, finish reasons, searches) in runs/tinker-eval/<tag>/.

Questions are run in batches of --batch; each finished batch is appended to the output files, so a restarted
run skips the questions already done. It stops before a batch that would pass --max-cost (Tinker list prices,
full-rate prefill: an upper bound on the bill).

  python -m perl.train.tinker_eval --sampler tinker://.../sampler_weights/val-step-10 --split test \\
      --tag c-qwen35-step10-test --max-cost 20 --jev-max-cost 5
"""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path


def summarize(traces):
    cited = sum(len(t["cited"]) for t in traces)
    unretrieved = sum(len(t["unretrieved_cited"]) for t in traces)
    return {"questions": len(traces), "finish": dict(Counter(t["finish"] for t in traces)),
            "with_answer": sum(bool(t["answer"]) for t in traces),
            "mean_searches": sum(t["searches"] for t in traces) / len(traces),
            "searches_used": dict(sorted(Counter(t["searches"] for t in traces).items())),
            "cited_ids": cited, "unretrieved_cited_rate": unretrieved / cited if cited else None}


def evaluate(sampler_path, questions, out_dir, batch=100, max_cost=20.0, service=None, retriever=None,
             renderer=None, settings=None, system_prompt=None, stop_at_cite=False, max_searches=None):
    """Runs (or resumes) the evaluation into out_dir. `service`, `retriever` and `renderer` are for tests.
    max_searches: the harness's search limit (default perl.harness.format.MAX_SEARCHES, 6); a different limit also
    needs a system prompt that states it."""
    import tinker
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from perl.eval import score
    from perl.harness.format import MAX_SEARCHES, load_search_tool, load_seed_prompt
    from perl.harness.loop import run_episodes
    from perl.retrieval import check_retriever, retriever_settings
    from perl.train.tinker_grpo import MODEL, RENDERER, TinkerBackend, estimate_cost

    max_searches = max_searches or MAX_SEARCHES
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "sampler": sampler_path, "system_prompt": system_prompt, "stop_at_cite": stop_at_cite,
        "max_searches": max_searches, "tokens": {"prefill": 0, "sample": 0, "train": 0}, "jev_cost": 0.0,
        "capped_replies": 0, "seconds": 0.0}
    if (state["sampler"], state.get("system_prompt"), state.get("stop_at_cite", False),
            state.get("max_searches", MAX_SEARCHES)) != (sampler_path, system_prompt, stop_at_cite, max_searches):
        raise RuntimeError(f"{out} was started with another checkpoint or prompt; use a new tag")
    traces_path, predictions_path = out / "traces.jsonl", out / "predictions.jsonl"
    done = set()
    if traces_path.exists():
        done = {json.loads(line)["id"] for line in traces_path.read_text().splitlines() if line.strip()}
    todo = [q for q in questions if q["id"] not in done]

    if retriever is None:
        from perl.retrieval import load_retriever
        retriever = load_retriever()
    reranker = getattr(retriever, "reranker", None)
    if reranker is not None:
        reranker.stats["cost"] = state["jev_cost"]  # the Jev cap counts the whole evaluation, across restarts
    service = service or tinker.ServiceClient(user_metadata={"perl_run": f"tinker-eval/{out.name}"})
    sampler = service.create_sampling_client(model_path=sampler_path)
    renderer = renderer or get_renderer(RENDERER, get_tokenizer(MODEL))
    system, tools = system_prompt or load_seed_prompt(), [load_search_tool()]
    tokens = state["tokens"]

    stopped, last_batch_cost = None, 0.0
    for i in range(0, len(todo), batch):
        if estimate_cost(tokens) + last_batch_cost > max_cost:
            stopped = "cost_cap"
            break
        started, cost_before = time.time(), estimate_cost(tokens)
        chunk = todo[i:i + batch]
        backend = TinkerBackend(sampler, renderer, 0.0, tokens=tokens, stop_at_cite=stop_at_cite)
        episodes = run_episodes(chunk, backend, retriever, system, tools, max_searches=max_searches)
        check_retriever(retriever)  # stop rather than score the rest with plain hybrid order
        with traces_path.open("a", encoding="utf-8") as tf, predictions_path.open("a", encoding="utf-8") as pf:
            for e in episodes:
                tf.write(json.dumps(e.trace(), ensure_ascii=False) + "\n")
                pf.write(json.dumps(e.prediction(), ensure_ascii=False) + "\n")
        state["capped_replies"] += backend.settings["capped_replies"]
        state["seconds"] += time.time() - started
        state.update(tokens=tokens, jev_cost=reranker.stats["cost"] if reranker is not None else 0.0)
        state_path.write_text(json.dumps(state, indent=1))
        last_batch_cost = estimate_cost(tokens) - cost_before
        print(f"{len(done) + i + len(chunk)}/{len(questions)} questions, ${estimate_cost(tokens):.2f} Tinker "
              f"(estimate), ${state['jev_cost']:.2f} Jev, {time.time() - started:.0f}s", flush=True)

    traces = [json.loads(line) for line in traces_path.read_text().splitlines() if line.strip()]
    gold = {q["id"]: q for q in questions}
    scores = [score({"answer": t["answer"], "cited": t["cited"]}, gold[t["id"]]) for t in traces]
    summary = {"sampler": sampler_path, "model": MODEL, "renderer": RENDERER, **(settings or {}),
               "stop_at_cite": stop_at_cite, "max_searches": max_searches,
               "system_prompt": system,
               "complete": len(traces) == len(questions), "stopped": stopped,
               "scores": {k: sum(s[k] for s in scores) / len(scores) for k in scores[0]} if scores else {},
               **(summarize(traces) if traces else {}),
               "capped_replies": state["capped_replies"], "seconds": round(state["seconds"]),
               "tokens": tokens, "cost_estimate": round(estimate_cost(tokens), 4), "jev_cost": state["jev_cost"],
               "retrieval": retriever_settings(retriever)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    from perl.harness.run import load_questions
    from perl.train.tinker_grpo import load_env_file

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sampler", required=True, help="tinker://.../sampler_weights/<name>")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--pool", choices=["grpo-val", "pareto", "selection"], default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", required=True)
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--max-cost", type=float, required=True, help="Tinker $ (full-rate estimate) to stop before")
    p.add_argument("--jev-max-cost", type=float, default=5.0)
    p.add_argument("--retriever", default="hybrid-jev")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--runs-dir", default="runs/tinker-eval")
    p.add_argument("--env-file", default="~/.config/perl/tinker.env")
    p.add_argument("--stop-at-cite", action="store_true", help="end each reply at its first </cite>")
    p.add_argument("--prompt", default=None, help="system prompt file (Condition A: GEPA's best prompt); default: the seed prompt")
    p.add_argument("--limit", type=int, default=None, help="only the first N questions (of the pool's fixed order)")
    p.add_argument("--types", default=None, help="only these question types, e.g. musique_3hop,musique_4hop")
    p.add_argument("--max-searches", type=int, default=None, help="search limit (default 6); state it in --prompt")
    args = p.parse_args()

    load_env_file(args.env_file)
    data = Path(args.data_dir)
    os.environ.setdefault("PERL_INDEX_DIR", str(data / "index/bm25"))
    os.environ.setdefault("PERL_DENSE_DIR", str(data / "index/qwen3-embedding-0.6b"))
    os.environ["PERL_RETRIEVER"] = args.retriever
    os.environ["PERL_JEV_MAX_COST"] = str(args.jev_max_cost)
    import perl.harness.run as run_module
    run_module.DATA = data / "processed"
    questions = load_questions(args.split, args.seed, 0, pool=args.pool)[:args.limit]
    if args.types:
        from perl.data.splits import question_type
        questions = [q for q in questions if question_type(q) in args.types.split(",")]
    summary = evaluate(args.sampler, questions, Path(args.runs_dir) / args.tag, batch=args.batch,
                       max_cost=args.max_cost, settings={"split": args.split, "pool": args.pool, "seed": args.seed,
                                                         "limit": args.limit, "types": args.types},
                       system_prompt=Path(args.prompt).read_text(encoding="utf-8").strip() if args.prompt else None,
                       stop_at_cite=args.stop_at_cite, max_searches=args.max_searches)
    print(json.dumps({k: summary.get(k) for k in ("complete", "stopped", "scores", "questions", "finish",
                                                  "mean_searches", "capped_replies", "cost_estimate", "jev_cost")},
                     indent=2))


if __name__ == "__main__":
    main()
