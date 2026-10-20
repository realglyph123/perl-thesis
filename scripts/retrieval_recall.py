"""Gold-paragraph recall of each retriever on the search queries an evaluation run actually made.

For a sample of questions from a run's traces.jsonl, every search query the agent issued is re-run
through each retriever; a gold supporting paragraph counts as found if any of that question's
queries returns it in the top k. The raw question as a single query is reported too.

  python scripts/retrieval_recall.py --traces runs/eval/deep-val500/traces.jsonl \\
      --gold data/processed/seed0/val.jsonl --retrievers bm25 dense hybrid

Use validation traces only: choosing a retriever on test-set queries would let the test set shape a
design decision.

The queries were written by a model reading BM25 results, so the comparison slightly favours BM25.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perl.harness.format import parse_tool_calls  # noqa: E402

KS = (8, 20, 50)


def agent_queries(trace):
    return [q for m in trace["messages"] if m["role"] == "assistant"
            for q in parse_tool_calls(m["content"]) if q]


def recall(retriever, items, gold, ks=KS):
    found = {k: 0 for k in ks}
    total = 0
    for sample_id, queries in items:
        g = set(gold[sample_id])
        total += len(g)
        hits = retriever.search_batch(queries, k=max(ks)) if queries else []
        for k in ks:
            found[k] += len(g & {h["doc_id"] for row in hits for h in row[:k]})
    return {f"@{k}": round(found[k] / total, 4) for k in ks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--retrievers", nargs="+", default=["bm25", "dense", "hybrid"])
    parser.add_argument("--n", type=int, default=0, help="questions to sample (0: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args()

    from perl.retrieval import load_retriever, retriever_settings

    gold = {}
    for line in open(args.gold, encoding="utf-8"):
        row = json.loads(line)
        gold[row["id"]] = row["supporting_facts"]
    traces = [json.loads(line) for line in open(args.traces, encoding="utf-8")]
    traces = [t for t in traces if t["searches"] > 0]
    if args.n:
        traces = random.Random(args.seed).sample(traces, args.n)
    by_source = {}
    for t in traces:
        by_source.setdefault(t["id"].split("_")[0], []).append(t)
    question = {t["id"]: next(m["content"] for m in t["messages"] if m["role"] == "user") for t in traces}

    report = {"traces": args.traces, "questions": len(traces), "seed": args.seed, "results": {}}
    for kind in args.retrievers:
        retriever = load_retriever(kind)
        result = {"agent_queries": recall(retriever, [(t["id"], agent_queries(t)) for t in traces], gold),
                  "question_as_query": recall(retriever, [(t["id"], [question[t["id"]]]) for t in traces], gold)}
        for source, rows in sorted(by_source.items()):
            result[f"agent_queries_{source}"] = recall(retriever, [(t["id"], agent_queries(t)) for t in rows], gold)
        result["settings"] = retriever_settings(retriever)
        report["results"][kind] = result
        print(kind, json.dumps(result), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
