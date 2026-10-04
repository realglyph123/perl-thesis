"""Preprocessing module (Chapter IV, B.1).

Turns 20% of HotpotQA (distractor) and all of MuSiQue-Ans into one working
dataset in a unified format, plus the paragraph corpus used by the retrieval tool.

Deviations from the manuscript, agreed 2026-09-28:
  * Test set = official dev splits (MuSiQue-Ans dev + 20% of HotpotQA dev), which
    avoids sub-question leakage and keeps a single fixed test set for paired tests.
    Train/val are drawn 70:20 from the official train splits; only these are
    re-shuffled per cross-validation seed.
  * Supporting facts are paragraph-level for both datasets and identified by a
    doc_id (hash of title + text), because MuSiQue titles are not unique and
    MuSiQue has no sentence-level labels.

As in the manuscript (B.1.a), dataset-exclusive fields are removed from the output,
including HotpotQA's type/difficulty labels and MuSiQue's answer aliases and
answerability flag. Type/level (HotpotQA) and hop count (MuSiQue) are used only
internally, as `stratum`, to stratify sampling and splitting.

Outputs (data/processed/):
  corpus.jsonl             {doc_id, title, text}  unique paragraphs for retrieval
  test.jsonl               fixed held-out set
  seed{k}/train.jsonl      per cross-validation seed
  seed{k}/val.jsonl
  stats.json
Question records: {id, source, question, answer, supporting_facts: [doc_id]}

Usage: python -m perl.data.preprocess --seeds 0 1 2
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")

HOTPOT_FRACTION = 0.2
SAMPLE_SEED = 2026  # fixes the working dataset; independent of the CV seed
TRAIN_SHARE = 7 / 9  # 70:20 train:val within the non-test pool


def doc_id(title, text):
    return hashlib.sha1(f"{title}\n{text}".encode()).hexdigest()[:16]


def convert_hotpot(row, missing):
    """row: dict with HotpotQA fields; context/supporting_facts as parallel lists."""
    paragraphs = [
        {"doc_id": doc_id(t, "".join(s).strip()), "title": t, "text": "".join(s).strip()}
        for t, s in zip(row["context"]["title"], row["context"]["sentences"])
    ]
    by_title = {p["title"]: p["doc_id"] for p in paragraphs}  # titles are unique per HotpotQA question
    support = []
    for title in dict.fromkeys(row["supporting_facts"]["title"]):  # sentence labels collapse to paragraphs
        if title in by_title:
            support.append(by_title[title])
        else:
            missing["hotpotqa"] += 1
    record = {
        "id": f"hotpotqa_{row['id']}",
        "source": "hotpotqa",
        "stratum": f"{row['type']}-{row['level']}",
        "question": row["question"],
        "answer": row["answer"],
        "supporting_facts": support,
    }
    return record, paragraphs


def convert_musique(row, missing):
    paragraphs = [
        {"doc_id": doc_id(p["title"], p["paragraph_text"].strip()), "title": p["title"], "text": p["paragraph_text"].strip()}
        for p in row["paragraphs"]
    ]
    by_idx = {p["idx"]: para["doc_id"] for p, para in zip(row["paragraphs"], paragraphs)}
    # Hop order from the decomposition; fall back to the is_supporting flags.
    support = [by_idx[step["paragraph_support_idx"]] for step in row["question_decomposition"]
               if step.get("paragraph_support_idx") in by_idx]
    flagged = [by_idx[p["idx"]] for p in row["paragraphs"] if p["is_supporting"]]
    if set(support) != set(flagged):
        missing["musique_decomp_mismatch"] += 1
        support = flagged
    record = {
        "id": f"musique_{row['id']}",
        "source": "musique",
        "stratum": row["id"].split("__")[0],  # 2hop, 3hop1, ...
        "question": row["question"],
        "answer": row["answer"],
        "supporting_facts": list(dict.fromkeys(support)),
    }
    return record, paragraphs


def stratified_sample(records, fraction, seed):
    groups = defaultdict(list)
    for r in sorted(records, key=lambda r: r["id"]):
        groups[r["stratum"]].append(r)
    rng = random.Random(seed)
    sample = []
    for key in sorted(groups):
        group = groups[key]
        sample += rng.sample(group, round(len(group) * fraction))
    return sample


def stratified_split(records, share, seed):
    groups = defaultdict(list)
    for r in sorted(records, key=lambda r: r["id"]):
        groups[(r["source"], r["stratum"])].append(r)
    rng = random.Random(seed)
    first, second = [], []
    for key in sorted(groups):
        group = groups[key][:]
        rng.shuffle(group)
        cut = round(len(group) * share)
        first += group[:cut]
        second += group[cut:]
    return first, second


def load_hotpot(split):
    files = sorted((RAW / "hotpotqa/distractor").glob(f"{split}-*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for row in df.to_dict("records"):
        row["context"] = {"title": list(row["context"]["title"]),
                          "sentences": [list(s) for s in row["context"]["sentences"]]}
        row["supporting_facts"] = {"title": list(row["supporting_facts"]["title"])}
        yield row


def load_musique(split):
    with open(RAW / f"musique/musique_ans_v1.0_{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def convert_all(rows, convert, missing, dropped):
    """Converted records, each carrying its context paragraphs under "_paragraphs"."""
    records = []
    for row in rows:
        record, paragraphs = convert(row, missing)
        if not record["supporting_facts"]:
            dropped[record["source"]] += 1
            continue
        record["_paragraphs"] = paragraphs
        records.append(record)
    return records


def collect_corpus(records):
    """Move each record's paragraphs into one deduplicated corpus."""
    corpus = {}
    for r in records:
        for p in r.pop("_paragraphs"):
            corpus.setdefault(p["doc_id"], p)
    return corpus


INTERNAL_FIELDS = {"stratum"}  # used for stratification only; not part of the unified format


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit UTF-8 and LF so output matches SHA256SUMS on every OS, including Windows.
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            r = {k: v for k, v in r.items() if k not in INTERNAL_FIELDS}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def validate(splits, corpus):
    ids = [set(r["id"] for r in rows) for rows in splits.values()]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert not ids[i] & ids[j], "question id appears in two splits"
    for q in (q for rows in splits.values() for q in rows):
        assert q["supporting_facts"], q["id"]
        assert all(d in corpus for d in q["supporting_facts"]), q["id"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="cross-validation seeds for train/val")
    args = parser.parse_args()

    missing, dropped = Counter(), Counter()
    hotpot_train = stratified_sample(convert_all(load_hotpot("train"), convert_hotpot, missing, dropped),
                                     HOTPOT_FRACTION, SAMPLE_SEED)
    hotpot_dev = stratified_sample(convert_all(load_hotpot("validation"), convert_hotpot, missing, dropped),
                                   HOTPOT_FRACTION, SAMPLE_SEED)
    musique_train = convert_all(load_musique("train"), convert_musique, missing, dropped)
    musique_dev = convert_all(load_musique("dev"), convert_musique, missing, dropped)

    # The corpus holds the paragraphs of the working dataset only (sampled HotpotQA + all MuSiQue).
    pool = hotpot_train + musique_train
    test = sorted(hotpot_dev + musique_dev, key=lambda r: r["id"])
    corpus = collect_corpus(pool + test)
    write_jsonl(OUT / "test.jsonl", test)
    write_jsonl(OUT / "corpus.jsonl", [corpus[k] for k in sorted(corpus)])

    stats = {
        "sample_seed": SAMPLE_SEED,
        "hotpot_fraction": HOTPOT_FRACTION,
        "corpus_paragraphs": len(corpus),
        "missing_supporting_titles": dict(missing),
        "dropped_no_support": dict(dropped),
        "test": dict(Counter(r["source"] for r in test)),
        "working_dataset_total": len(pool) + len(test),
        "seeds": {},
    }
    for seed in args.seeds:
        train, val = stratified_split(pool, TRAIN_SHARE, seed)
        validate({"train": train, "val": val, "test": test}, corpus)
        write_jsonl(OUT / f"seed{seed}/train.jsonl", train)
        write_jsonl(OUT / f"seed{seed}/val.jsonl", val)
        stats["seeds"][seed] = {"train": dict(Counter(r["source"] for r in train)),
                                "val": dict(Counter(r["source"] for r in val))}

    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
