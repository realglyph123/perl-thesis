"""Final test-set statistics for the four PERL conditions (plus C v2), in the dashboard's STATS format.

Per question: perl.eval.score on predictions.jsonl against data/processed/test.jsonl (3,898 questions).
Per dataset (all / hotpotqa / musique) and metric: condition means (x100) and paired differences with
  - a paired bootstrap 95% CI of the mean difference (10,000 resamples, percentile, seed 0);
  - a two-sided Wilcoxon signed-rank test (zero_method="wilcox", continuity correction, differences rounded to
    12 places), as in perl/eval/stats.py on origin/testing-and-eval;
  - Holm correction within each family of pairs, separately per dataset and metric.

Run with a Python that has numpy and scipy (the main .venv):
  .venv/bin/python experiments/final_stats/final_stats.py --out runs/final-stats/stats.json NAME=run_dir ...
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perl.eval import score  # noqa: E402

METRICS = ("joint_f1", "joint_em", "ans_em", "ans_f1", "sp_em", "sp_f1")
# The thesis's four conditions; C is the GRPO run with A's recipe (runs/tinker-eval/c-v2-qwen35-step20-test).
DEFAULT_FAMILIES = [["B-D", "C-D", "C-B"], ["A-D", "A-B", "A-C"]]


def holm(pvalues):
    adjusted, previous = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        previous = max(previous, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = previous
    return adjusted


def wilcoxon_p(differences):
    d = np.round(differences, 12)
    if not np.any(d):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided", correction=True, method="auto").pvalue)


def bootstrap_ci(differences, rounds=10_000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(differences)
    means = np.empty(rounds)
    for start in range(0, rounds, 500):
        idx = rng.integers(0, n, size=(min(500, rounds - start), n))
        means[start:start + len(idx)] = differences[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", metavar="NAME=RUN_DIR")
    p.add_argument("--test", default="data/processed/test.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--families", default=json.dumps(DEFAULT_FAMILIES),
                   help="JSON list of pair lists; pairs whose conditions are missing are dropped")
    args = p.parse_args()

    gold = {q["id"]: q for q in map(json.loads, Path(args.test).read_text(encoding="utf-8").splitlines()) if q}
    ids = sorted(gold)
    scores = {}
    for entry in args.runs:
        name, run_dir = entry.split("=", 1)
        preds = {r["id"]: r for r in map(json.loads, Path(run_dir, "predictions.jsonl").read_text().splitlines()) if r}
        missing = set(ids) - set(preds)
        if missing:
            raise SystemExit(f"{name}: {len(missing)} of {len(ids)} test questions have no prediction")
        rows = [score({"answer": preds[i]["answer"], "cited": preds[i]["cited"]}, gold[i]) for i in ids]
        scores[name] = {m: np.array([float(r[m]) for r in rows]) for m in METRICS}

    datasets = {"all": np.ones(len(ids), bool),
                "hotpotqa": np.array([gold[i]["source"] == "hotpotqa" for i in ids]),
                "musique": np.array([gold[i]["source"] != "hotpotqa" for i in ids])}
    families = [[pair for pair in fam if all(c in scores for c in pair.split("-"))] for fam in json.loads(args.families)]
    families = [fam for fam in families if fam]
    out = {"settings": {"bootstrap": 10_000, "ci": "percentile 95%", "test": "two-sided Wilcoxon signed-rank",
                        "zero_method": "wilcox", "correction": True, "holm": "within each family, per dataset and metric",
                        "families": families}}
    for ds, mask in datasets.items():
        block = {"n": int(mask.sum()),
                 "means": {c: {m: round(100 * float(s[m][mask].mean()), 1) for m in METRICS} for c, s in scores.items()},
                 "diff": {m: [] for m in METRICS}}
        for m in METRICS:
            for fam in families:
                rows, raw = [], []
                for pair in fam:
                    x, y = pair.split("-")
                    d = scores[x][m][mask] - scores[y][m][mask]
                    lo, hi = bootstrap_ci(d)
                    rows.append([pair, round(100 * float(d.mean()), 1), round(100 * lo, 1), round(100 * hi, 1)])
                    raw.append(wilcoxon_p(d))
                for row, padj in zip(rows, holm(raw)):
                    row.append(float(f"{padj:.2g}") if padj > 0 and math.isfinite(padj) else 0.0)
                    block["diff"][m].append(row)
        out[ds] = block
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for ds in datasets:
        print(ds, out[ds]["n"], {c: out[ds]["means"][c]["joint_f1"] for c in scores})
        for row in out[ds]["diff"]["joint_f1"]:
            print("   joint_f1", row)


if __name__ == "__main__":
    main()
