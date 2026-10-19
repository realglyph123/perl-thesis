"""Run the agent loop over a split and write predictions for perl.eval.

python -m perl.harness.run --split val --seed 0 --n 50 --out runs/zero-shot-val50

Writes to --out:
  predictions.jsonl   {id, answer, cited}, the input format of perl.eval
  traces.jsonl        full conversation and search count per question
  summary.json        settings, finish reasons, searches used, unretrieved-citation rate
"""

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

from perl.harness.format import MAX_SEARCHES, TOP_K, load_search_tool, load_seed_prompt
from perl.harness.loop import run_episodes

DATA = Path(os.environ.get("PERL_DATA_DIR", "data/processed"))


def load_questions(split, seed, n, sample_seed=0):
    path = DATA / "test.jsonl" if split == "test" else DATA / f"seed{seed}/{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    if n and n < len(records):
        # Files are sorted by source, so take a random sample rather than the first n.
        records = random.Random(sample_seed).sample(records, n)
    return records


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize(episodes):
    cited = sum(len(e.cited) for e in episodes)
    unretrieved = sum(len(e.trace()["unretrieved_cited"]) for e in episodes)
    return {
        "questions": len(episodes),
        "finish": dict(Counter(e.finish for e in episodes)),
        "with_answer": sum(bool(e.answer) for e in episodes),
        "mean_searches": sum(e.searches for e in episodes) / len(episodes),
        "searches_used": dict(sorted(Counter(e.searches for e in episodes).items())),
        "cited_ids": cited,
        "unretrieved_cited_rate": unretrieved / cited if cited else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--seed", type=int, default=0, help="cross-validation seed (train/val)")
    parser.add_argument("--n", type=int, default=50, help="questions to sample; 0 = all")
    parser.add_argument("--batch", type=int, default=5, help="questions run in lockstep (10 ran out of memory on a 16 GB Mac)")
    parser.add_argument("--backend", choices=["mlx", "vllm"], default="mlx")
    parser.add_argument("--model", default=None,
                        help="model repo (default: 4-bit Qwen3-4B-Instruct-2507 for mlx, full precision for vllm)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="vllm only: context length, if the model's full 262,144 does not fit the GPU")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from perl.retrieval import Retriever
    from perl.retrieval.bm25 import INDEX_DIR

    questions = load_questions(args.split, args.seed, args.n)
    if args.backend == "vllm":
        from perl.harness.backends import VLLMBackend as Backend
    else:
        from perl.harness.backends import MLXBackend as Backend
    options = {"model": args.model} if args.model else {}
    if args.backend == "vllm" and args.max_model_len:
        options["max_model_len"] = args.max_model_len
    backend = Backend(**options, temperature=args.temperature)
    retriever = Retriever.load(os.environ.get("PERL_INDEX_DIR", INDEX_DIR))
    system_prompt, tools = load_seed_prompt(), [load_search_tool()]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    episodes, start = [], time.time()
    for i in range(0, len(questions), args.batch):
        episodes += run_episodes(questions[i:i + args.batch], backend, retriever, system_prompt, tools)
        print(f"{len(episodes)}/{len(questions)} questions, {time.time() - start:.0f}s", flush=True)

    write_jsonl(out / "predictions.jsonl", [e.prediction() for e in episodes])
    write_jsonl(out / "traces.jsonl", [e.trace() for e in episodes])
    summary = {"split": args.split, "seed": args.seed, "max_searches": MAX_SEARCHES, "retrieval_k": TOP_K,
               "generation": backend.settings, "seconds": round(time.time() - start), **summarize(episodes)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
