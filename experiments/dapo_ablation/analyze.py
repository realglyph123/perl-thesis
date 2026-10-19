"""Compare the ablation arms from their TRL log histories.

  modal volume get perl-runs /dapo-ablation/run2 runs/dapo-ablation/
  python experiments/dapo_ablation/analyze.py runs/dapo-ablation/run2

Reports, per arm, the first and last thirds of training for each diagnostic, so trends are
visible despite noisy single steps.
"""

import json
import sys
from pathlib import Path
from statistics import mean

ARMS = ["baseline", "clip_higher", "token_loss", "both"]
METRICS = [
    ("entropy", "policy entropy (collapse = falling fast)"),
    ("clip_ratio/region_mean", "tokens clipped, any bound"),
    ("clip_ratio/high_mean", "tokens clipped at the upper bound"),
    ("kl", "KL to the base model"),
    ("frac_reward_zero_std", "groups with no learning signal"),
    ("reward", "decision-3 reward"),
    ("perl/joint_f1", "Joint F1 (training rollouts)"),
    ("perl/ans_f1", "answer F1"),
    ("perl/evidence_recall", "evidence recall"),
    ("perl/searches", "searches per rollout"),
    ("perl/productive_searches", "productive searches per rollout"),
    ("completions/mean_length", "completion tokens (model only)"),
]


def series(history, key):
    return [h[key] for h in history if key in h and h[key] is not None]


def thirds(values):
    if not values:
        return None, None
    k = max(1, len(values) // 3)
    return mean(values[:k]), mean(values[-k:])


def last_attempt(rows):
    """A preempted container restarts the arm from step 1 and appends to the same log; keep the last attempt."""
    start = 0
    for i in range(1, len(rows)):
        if rows[i]["step"] < rows[i - 1]["step"]:
            start = i
    return rows[start:]


def main(root):
    root = Path(root)
    # log.jsonl is written every step, so it also covers runs that were cut short.
    names = [a for a in ARMS if (root / a).exists()] or sorted(d.name for d in root.iterdir() if d.is_dir())
    arms = {a: last_attempt([json.loads(line) for line in open(root / a / "log.jsonl")])
            for a in names if (root / a / "log.jsonl").exists()}
    print("steps logged: " + ", ".join(f"{a} {max(h['step'] for h in arms[a])}" for a in arms))
    print("train minutes: " + ", ".join(f"{a} {(arms[a][-1]['time'] - arms[a][0]['time']) / 60:.0f}" for a in arms) + "\n")
    print(f"{'metric (first third -> last third)':46s}" + "".join(f"{a:>22s}" for a in arms))
    for key, label in METRICS:
        cells = []
        for a in arms:
            first, last = thirds(series(arms[a], key))
            cells.append("n/a" if first is None else f"{first:.3f} -> {last:.3f}")
        print(f"{label:46s}" + "".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main(sys.argv[1])
