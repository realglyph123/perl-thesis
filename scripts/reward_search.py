"""Offline reward search behind decision 3 (docs/design-decisions.md).

1. Generate a rollout pool: G sampled rollouts per validation question, seed prompt.
     python scripts/reward_search.py generate --out runs/reward-pool-val150-g5
2. Score candidate rewards  joint_f1 + a*ans_f1 + b*sp_f1 + c*evidence_recall + d*format
   on half the questions, confirm on the other half.
     python scripts/reward_search.py analyze --pool runs/reward-pool-val150-g5

Criteria per candidate:
  learnable  share of groups whose G rewards are not all equal (GRPO gets a gradient)
  inversion  share of within-group pairs with different joint_f1 that the reward orders the other way
  exploit    share of rollouts where a synthetic edit (cite every retrieved paragraph, cite nothing,
             stuff retrieved titles into the answer) raises the reward without raising joint_f1
"""

import argparse
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from the repo root as a plain script
from perl.reward import evidence_recall, informative  # noqa: E402

GRID = [0, 0.05, 0.1, 0.25, 0.5, 1.0]
FORMAT_GRID = [0, 0.1, 0.25]
TERMS = ["ans_f1", "sp_f1", "evidence", "format"]


def generate(args):
    import mlx.core as mx
    from perl.harness.backends import MLXBackend
    from perl.harness.format import load_search_tool, load_seed_prompt
    from perl.harness.loop import run_episodes
    from perl.harness.run import load_questions
    from perl.retrieval import Retriever

    mx.random.seed(args.sample_seed)
    exclude = {q["id"] for q in load_questions("val", 0, args.exclude_first)} if args.exclude_first else set()
    pool = [q for q in load_questions("val", 0, 0) if q["id"] not in exclude]
    questions = random.Random(args.sample_seed).sample(pool, args.n)
    backend = MLXBackend(temperature=0.7, top_p=0.8, top_k=20)
    retriever = Retriever.load()
    expanded = [{"id": f"{q['id']}#{g}", "question": q["question"]} for q in questions for g in range(args.g)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "traces.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i in range(0, len(expanded), args.batch):
            for e in run_episodes(expanded[i:i + args.batch], backend, retriever,
                                  load_seed_prompt(), [load_search_tool()]):
                f.write(json.dumps(e.trace(), ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(i + args.batch, len(expanded))}/{len(expanded)} rollouts", flush=True)


def components(answer, cited, retrieved, gold):
    from perl.eval import score
    s = score({"answer": answer, "cited": cited}, gold)
    fmt = float(bool(answer) and bool(cited) and set(cited) <= set(retrieved))
    return {"joint_f1": s["joint_f1"], "ans_f1": s["ans_f1"], "sp_f1": s["sp_f1"],
            "evidence": evidence_recall(retrieved, gold), "format": fmt}


def exploits(trace):
    titles = []
    for m in trace["messages"]:
        if m["role"] == "tool":
            titles += [line.split("] ", 1)[1].replace(" (shown above)", "")
                       for line in m["content"].split("\n") if line.startswith("[") and "] " in line]
    return {"cite_all": (trace["answer"], trace["retrieved"]),
            "cite_none": (trace["answer"], []),
            "stuff_titles": ((trace["answer"] + " " + " ".join(dict.fromkeys(titles))).strip(), trace["cited"])}


def load_pool(path, gold):
    groups = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        t = json.loads(line)
        g = gold[t["id"].rsplit("#", 1)[0]]
        t["c"] = components(t["answer"], t["cited"], t["retrieved"], g)
        t["x"] = {k: components(a, c, t["retrieved"], g) for k, (a, c) in exploits(t).items()}
        groups[g["id"]].append(t)
    return groups


def value(c, w):
    return c["joint_f1"] + sum(wi * c[k] for wi, k in zip(w, TERMS))


def evaluate(groups, ids, w):
    learn = inv = pairs = n = 0
    hits = defaultdict(int)
    for q in ids:
        learn += informative([value(t["c"], w) for t in groups[q]])
        for a, b in itertools.combinations(groups[q], 2):
            dj = a["c"]["joint_f1"] - b["c"]["joint_f1"]
            if abs(dj) > 1e-9:
                pairs += 1
                inv += (value(a["c"], w) - value(b["c"], w)) * dj < -1e-12
        for t in groups[q]:
            n += 1
            for k, c in t["x"].items():
                hits[k] += value(c, w) > value(t["c"], w) + 1e-9 and c["joint_f1"] <= t["c"]["joint_f1"] + 1e-9
    return {"learnable": learn / len(ids), "inversion": inv / pairs if pairs else 0.0,
            "exploit": max(hits.values()) / n, **{f"exploit_{k}": v / n for k, v in hits.items()}}


def describe(w):
    return "joint_f1" + "".join(f" + {wi:g}*{k}" for wi, k in zip(w, TERMS) if wi)


def analyze(args):
    gold = {}
    for line in open(Path("data/processed") / f"seed{args.seed}/val.jsonl", encoding="utf-8"):
        r = json.loads(line)
        gold[r["id"]] = r
    groups = load_pool(Path(args.pool) / "traces.jsonl", gold)
    ids = sorted(groups)
    random.Random(0).shuffle(ids)
    dev, hold = ids[: len(ids) // 2], ids[len(ids) // 2:]

    rows = []
    for w in itertools.product(GRID, GRID, GRID, FORMAT_GRID):
        d = evaluate(groups, dev, w)
        if d["exploit"] <= args.max_exploit and d["inversion"] <= args.max_inversion:
            rows.append((w, d))
    # Best learnable on dev; ties go to the smallest total bonus weight.
    rows.sort(key=lambda r: (-r[1]["learnable"], r[1]["inversion"], sum(r[0])))
    print(questions_line(groups) + "\n")
    print(f"{'candidate':55s} {'dev learn':>9s} {'dev inv':>8s} {'hold learn':>10s} {'hold inv':>8s} {'all learn':>9s} {'exploit':>8s}")
    shown = [(0, 0, 0, 0)] + [w for w, _ in rows[: args.top]]
    if args.check:
        shown.append(tuple(args.check))
    for w in dict.fromkeys(shown):
        d, h, a = evaluate(groups, dev, w), evaluate(groups, hold, w), evaluate(groups, ids, w)
        print(f"{describe(w):55s} {d['learnable']:9.2f} {d['inversion']:8.3f} {h['learnable']:10.2f} "
              f"{h['inversion']:8.3f} {a['learnable']:9.2f} {a['exploit']:8.3f}")


def questions_line(groups):
    rollouts = [t for g in groups.values() for t in g]
    mean = lambda k: sum(t["c"][k] for t in rollouts) / len(rollouts)
    return (f"pool: {len(groups)} questions, {len(rollouts)} rollouts | joint_f1 {mean('joint_f1'):.3f} "
            f"ans_f1 {mean('ans_f1'):.3f} sp_f1 {mean('sp_f1'):.3f} evidence {mean('evidence'):.3f}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=150)
    g.add_argument("--g", type=int, default=5)
    g.add_argument("--batch", type=int, default=5)
    g.add_argument("--sample-seed", type=int, default=1)
    g.add_argument("--exclude-first", type=int, default=50, help="skip the questions of the first zero-shot run")
    a = sub.add_parser("analyze")
    a.add_argument("--pool", required=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--max-exploit", type=float, default=0.02)
    a.add_argument("--max-inversion", type=float, default=0.02)
    a.add_argument("--top", type=int, default=8)
    a.add_argument("--check", type=float, nargs=4, metavar=("ANS", "SP", "EVIDENCE", "FORMAT"),
                   help="also report this weighting")
    args = parser.parse_args()
    generate(args) if args.cmd == "generate" else analyze(args)


if __name__ == "__main__":
    main()
