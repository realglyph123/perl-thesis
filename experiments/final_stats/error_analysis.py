"""Test-set error analysis for the thesis conditions, from saved traces (descriptive; no settings are chosen from it).

Each episode gets one outcome:
  exact   - Joint EM 1 (right answer, exactly the gold paragraphs cited)
  cite    - answer right (answer F1 >= 0.5) but the cited set is not exact
  reason  - answer wrong although every gold paragraph was retrieved
  search  - answer wrong and some gold paragraph was never retrieved
  none    - no answer, a hedge ("not found", "unknown", ...) or ran out of turns
Also: behaviour per condition (answer rate, searches, words written before the answer, evidence recall, citing),
"wrong hop" answers (a wrong answer whose text appears in a gold paragraph: usually an intermediate entity),
scores by question type with paired differences for --pairs (bootstrap CI, Wilcoxon, Holm across the types),
and A-vs-C outcome flips and examples.

  .venv/bin/python experiments/final_stats/error_analysis.py --out runs/final-stats/errors.json \
      D=runs/eval/d-qwen35-test B=runs/eval/b-qwen35-test C=runs/tinker-eval/c-v2-qwen35-step20-test \
      A=runs/tinker-eval/a-qwen35-v2-step10-test
"""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perl.eval import score  # noqa: E402
from final_stats import bootstrap_ci, holm, wilcoxon_p  # noqa: E402

HEDGE = re.compile(r"unknown|not (found|available|stated|specified|mentioned|determined|provided)|insufficient|cannot|"
                   r"unable|no (information|evidence)|n/a|unclear", re.I)
OUTCOMES = ("exact", "cite", "reason", "search", "none")


def clean(s):
    return re.sub(r"[^a-z0-9 ]", "", (s or "").lower()).strip()


def qtype(g):
    if g["source"] == "hotpotqa":
        return "HotpotQA yes/no" if g["answer"].strip().lower() in ("yes", "no") else "HotpotQA other"
    hops = len(g["supporting_facts"])
    return f"MuSiQue {hops}-hop"


def group(g):
    return "HotpotQA" if g["source"] == "hotpotqa" else qtype(g)


def words_before_answer(t):
    replies = [m["content"] for m in t["messages"] if m["role"] == "assistant"]
    return len(replies[-1].split("<answer>")[0].split()) if replies else 0


def outcome(t, g):
    s = score({"answer": t["answer"], "cited": t["cited"]}, g)
    if not t["answer"] or HEDGE.search(t["answer"]) or t["finish"] == "turn_limit":
        return "none", s
    if s["joint_em"] == 1:
        return "exact", s
    if s["ans_f1"] >= 0.5:
        return "cite", s
    return ("reason" if set(g["supporting_facts"]) <= set(t["retrieved"]) else "search"), s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", metavar="NAME=RUN_DIR")
    p.add_argument("--test", default="data/processed/test.jsonl")
    p.add_argument("--docs", default="data/index/bm25/docs.jsonl")
    p.add_argument("--pairs", default="A-C,A-B,C-B", help="paired by-type comparisons, X-Y = X minus Y")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    gold = {q["id"]: q for q in map(json.loads, Path(args.test).read_text(encoding="utf-8").splitlines()) if q}
    ids = sorted(gold)
    docs = {}
    for line in open(args.docs, encoding="utf-8"):
        d = json.loads(line)
        docs[d["doc_id"]] = clean(d["title"] + " " + d["text"])
    T, O = {}, {}
    for entry in args.runs:
        name, run_dir = entry.split("=", 1)
        T[name] = {t["id"]: t for t in map(json.loads, Path(run_dir, "traces.jsonl").read_text().splitlines()) if t}
        missing = set(ids) - set(T[name])
        if missing:
            raise SystemExit(f"{name}: {len(missing)} test questions have no trace")
        O[name] = {i: outcome(T[name][i], gold[i]) for i in ids}
    names = list(T)
    out = {"n": len(ids), "outcomes": [], "behaviour": {}, "wrong_hop": {}, "by_type": {}, "pairs": {}}

    groups = {"All": ids}
    for i in ids:
        groups.setdefault(group(gold[i]), []).append(i)
    for grp in ["All", "HotpotQA", "MuSiQue 2-hop", "MuSiQue 3-hop", "MuSiQue 4-hop"]:
        members = groups[grp]
        row = {"group": grp, "n": len(members)}
        for name in names:
            row[name] = {k: sum(O[name][i][0] == k for i in members) for k in OUTCOMES}
        out["outcomes"].append(row)

    for name in names:
        t, answered = T[name], [i for i in ids if T[name][i]["answer"]]
        cited = [len(t[i]["cited"]) for i in answered]
        words = [words_before_answer(t[i]) for i in answered]
        wrong = [i for i in ids if O[name][i][0] in ("reason", "search")]
        hop = sum(any(clean(t[i]["answer"]) and clean(t[i]["answer"]) in docs.get(d, "") for d in gold[i]["supporting_facts"])
                  for i in wrong)
        finishes = {}
        for i in ids:
            finishes[t[i]["finish"]] = finishes.get(t[i]["finish"], 0) + 1
        out["behaviour"][name] = {
            "answered_pct": round(100 * len(answered) / len(ids), 1),
            "finish": finishes,
            "searches_mean": round(mean(t[i]["searches"] for i in ids), 2),
            "words_before_answer_mean": round(mean(words)) if words else 0,
            "words_before_answer_median": round(median(words)) if words else 0,
            "zero_words_before_answer_pct": round(100 * mean(w == 0 for w in words), 1) if words else 0,
            "evidence_recall_pct": round(100 * mean(len(set(gold[i]["supporting_facts"]) & set(t[i]["retrieved"]))
                                                    / len(gold[i]["supporting_facts"]) for i in ids), 1),
            "all_gold_retrieved_pct": round(100 * mean(set(gold[i]["supporting_facts"]) <= set(t[i]["retrieved"])
                                                       for i in ids), 1),
            "cited_per_answer": round(mean(cited), 2) if cited else 0,
            "gold_per_question": round(mean(len(gold[i]["supporting_facts"]) for i in ids), 2),
            "over_cite_pct": round(100 * mean(bool(set(t[i]["cited"]) - set(gold[i]["supporting_facts"]))
                                              for i in answered), 1) if answered else 0,
            "under_cite_pct": round(100 * mean(bool(set(gold[i]["supporting_facts"]) - set(t[i]["cited"]))
                                               for i in answered), 1) if answered else 0,
            "unretrieved_cite_pct": round(100 * sum(len(t[i]["unretrieved_cited"]) for i in ids) / max(sum(cited), 1), 1),
            "answer_words_mean": round(mean(len(t[i]["answer"].split()) for i in answered), 1) if answered else 0,
        }
        out["wrong_hop"][name] = {"wrong": len(wrong), "intermediate": hop,
                                  "pct": round(100 * hop / len(wrong), 1) if wrong else 0}

    types = ["HotpotQA yes/no", "HotpotQA other", "MuSiQue 2-hop", "MuSiQue 3-hop", "MuSiQue 4-hop"]
    by_type = {}
    for i in ids:
        by_type.setdefault(qtype(gold[i]), []).append(i)
    for ty in types:
        members = by_type[ty]
        out["by_type"][ty] = {"n": len(members), **{name: {m: round(100 * mean(O[name][i][1][m] for i in members), 1)
                                                             for m in ("joint_f1", "joint_em", "ans_f1", "sp_f1")}
                                                     for name in names}}
    for pair in [x for x in args.pairs.split(",") if all(c in T for c in x.split("-"))]:
        x, y = pair.split("-")
        out["pairs"][pair] = {}
        for m in ("joint_f1", "joint_em"):
            rows, raw = [], []
            for ty in types:
                members = by_type[ty]
                d = np.array([O[x][i][1][m] - O[y][i][1][m] for i in members])
                lo, hi = bootstrap_ci(d)
                rows.append({"type": ty, "n": len(members), "diff": round(100 * d.mean(), 1),
                             "ci": [round(100 * lo, 1), round(100 * hi, 1)]})
                raw.append(wilcoxon_p(d))
            for row, padj in zip(rows, holm(raw)):
                row["p_holm"] = float(f"{padj:.2g}")
            out["pairs"][pair][m] = rows

    if "A" in T and "C" in T:
        fa = {i: O["A"][i][1]["joint_f1"] for i in ids}
        fc = {i: O["C"][i][1]["joint_f1"] for i in ids}
        flips = {}
        for i in ids:
            if O["A"][i][0] != O["C"][i][0]:
                key = f"A {O['A'][i][0]} / C {O['C'][i][0]}"
                flips[key] = flips.get(key, 0) + 1
        out["A_vs_C"] = {"A_better": sum(fa[i] > fc[i] + 1e-9 for i in ids), "C_better": sum(fc[i] > fa[i] + 1e-9 for i in ids),
                         "tie": sum(abs(fa[i] - fc[i]) <= 1e-9 for i in ids),
                         "flips": dict(sorted(flips.items(), key=lambda kv: -kv[1])[:10])}
        examples = {"C right, A wrong": [], "A right, C wrong": []}
        for i in ids:
            a, c = O["A"][i][0], O["C"][i][0]
            key = ("C right, A wrong" if c == "exact" and a in ("reason", "search") else
                   "A right, C wrong" if a == "exact" and c in ("reason", "search", "none") else None)
            if key and len(examples[key]) < 5 and (gold[i]["source"] != "hotpotqa" or len(examples[key]) < 2):
                examples[key].append({"type": qtype(gold[i]), "question": gold[i]["question"], "gold": gold[i]["answer"],
                                      "A": T["A"][i]["answer"][:80], "C": (T["C"][i]["answer"] or "")[:80],
                                      "A_outcome": a, "C_outcome": c, "A_words": words_before_answer(T["A"][i]),
                                      "C_words": words_before_answer(T["C"][i])})
        out["examples"] = examples
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for row in out["outcomes"]:
        print(row["group"], row["n"], {name: [row[name][k] for k in OUTCOMES] for name in names})
    for name in names:
        print(name, out["behaviour"][name], out["wrong_hop"][name])


if __name__ == "__main__":
    main()
