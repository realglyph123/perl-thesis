"""Run the agent loop over a split and write predictions for perl.eval.

python -m perl.harness.run --split val --seed 0 --n 50 --out runs/zero-shot-val50

Writes to --out:
  predictions.jsonl   {id, answer, cited}, the input format of perl.eval
  traces.jsonl        full conversation and search count per question
  summary.json        settings, finish reasons, searches used, unretrieved-citation rate
"""

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

from perl.harness.format import MAX_SEARCHES, TOP_K, load_search_tool, load_seed_prompt
from perl.harness.loop import run_episodes

DATA = Path(os.environ.get("PERL_DATA_DIR", "data/processed"))


def load_questions(split, seed, n, sample_seed=0, pool=None):
    """pool: "pareto", "grpo-val" or "selection", the seed's fixed validation pools (perl.data.splits); n is ignored."""
    path = DATA / "test.jsonl" if split == "test" else DATA / f"seed{seed}/{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    if pool:
        from perl.data.splits import selection_set, val_pools

        assert split == "val", "the pools come from the validation split"
        if pool == "selection":
            return selection_set(seed, records)
        pareto, validation = val_pools(seed, records)
        return pareto if pool == "pareto" else validation
    if n and n < len(records):
        # Files are sorted by source, so take a random sample rather than the first n.
        records = random.Random(sample_seed).sample(records, n)
    return records


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def mean_scores(episodes, questions):
    """Mean perl.eval scores (Joint EM/F1 and components) over the episodes."""
    from perl.eval import score

    scores = [score(e.prediction(), q) for e, q in zip(episodes, questions)]
    return {k: sum(s[k] for s in scores) / len(scores) for k in scores[0]}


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
    parser.add_argument("--pool", choices=["pareto", "grpo-val"], default=None,
                        help="a fixed validation pool (GEPA Pareto set or GRPO validation) instead of --n")
    parser.add_argument("--batch", type=int, default=5, help="questions run in lockstep (10 ran out of memory on a 16 GB Mac)")
    parser.add_argument("--backend", choices=["mlx", "vllm"], default="mlx")
    parser.add_argument("--model", default=None,
                        help="model repo (default: 4-bit Qwen3-4B-Instruct-2507 for mlx, full precision for vllm)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="vllm only: context length, if the model's full 262,144 does not fit the GPU")
    parser.add_argument("--adapter", default=None,
                        help="vllm only: a trained LoRA adapter folder (e.g. a GRPO run's val/step-N), merged into the model")
    parser.add_argument("--no-thinking", action="store_true",
                        help="vllm only: enable_thinking=False in the chat template (Qwen3.5, as trained on Tinker)")
    parser.add_argument("--text-only", action="store_true",
                        help="vllm only: skip the vision inputs of a vision-language model (Qwen3.5)")
    parser.add_argument("--system-prompt", default=None,
                        help="file with the system prompt (default: the seed prompt), e.g. GEPA's evolved prompt")
    parser.add_argument("--oracle", action="store_true",
                        help="oracle-retrieval reference: give each question its gold paragraphs, no search tool")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from perl.retrieval import check_retriever, load_retriever, retriever_settings

    questions = load_questions(args.split, args.seed, args.n, pool=args.pool)
    if args.adapter:
        assert args.backend == "vllm", "adapters are evaluated with the vllm backend"
        from perl.harness.backends import VLLM_MODEL, merge_adapter

        import tempfile  # local disk: the merged model is 8 GB and is not kept

        args.model = merge_adapter(args.adapter, tempfile.mkdtemp(), base=args.model or VLLM_MODEL)
    if args.backend == "vllm":
        from perl.harness.backends import VLLMBackend as Backend
    else:
        from perl.harness.backends import MLXBackend as Backend
    options = {"model": args.model} if args.model else {}
    if args.backend == "vllm" and args.max_model_len:
        options["max_model_len"] = args.max_model_len
    if args.no_thinking:
        options["chat_template_kwargs"] = {"enable_thinking": False}
    if args.text_only:
        options["text_only"] = True
    backend = Backend(**options, temperature=args.temperature)
    retriever = load_retriever()
    if args.system_prompt:
        system_prompt = Path(args.system_prompt).read_text(encoding="utf-8").strip()
    elif args.oracle:
        from perl.harness.oracle import load_oracle_prompt

        system_prompt = load_oracle_prompt()
    else:
        system_prompt = load_seed_prompt()
    tools = [load_search_tool()]
    if args.oracle:
        from perl.harness.oracle import run_oracle

        docs_by_id = {d["doc_id"]: d for d in retriever.docs}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    episodes, start = [], time.time()
    for i in range(0, len(questions), args.batch):
        batch = questions[i:i + args.batch]
        if args.oracle:
            episodes += run_oracle(batch, backend, docs_by_id, system_prompt)
        else:
            episodes += run_episodes(batch, backend, retriever, system_prompt, tools)
        check_retriever(retriever)  # stop rather than score the rest with plain hybrid order
        print(f"{len(episodes)}/{len(questions)} questions, {time.time() - start:.0f}s", flush=True)

    write_jsonl(out / "predictions.jsonl", [e.prediction() for e in episodes])
    write_jsonl(out / "traces.jsonl", [e.trace() for e in episodes])
    summary = {"split": args.split, "seed": args.seed, "pool": args.pool, "adapter": args.adapter,
               "oracle": args.oracle, "system_prompt": args.system_prompt or ("oracle" if args.oracle else "seed"),
               "system_prompt_text": system_prompt,
               "system_prompt_sha1": hashlib.sha1(system_prompt.encode("utf-8")).hexdigest(),
               "max_searches": 0 if args.oracle else MAX_SEARCHES, "retrieval_k": TOP_K,
               "retrieval": retriever_settings(retriever),
               "generation": backend.settings, "seconds": round(time.time() - start),
               "scores": mean_scores(episodes, questions), **summarize(episodes)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
