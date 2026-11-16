"""Offline check of search-depth reward terms on a rollout pool (see scripts/reward_search.py).

  python scripts/search_depth_reward.py --pool runs/reward-pool-val150-g5

Terms added to the current reward (joint_f1 + 0.05*ans_f1 + 0.1*evidence_recall):
  productive  searches that surfaced a gold paragraph not seen earlier in the rollout, / number of gold paragraphs
  count       min(searches, number of gold paragraphs) / number of gold paragraphs  (ungated; expected to be gameable)

Per candidate: learnable groups, inversions against joint_f1, and exploit rates for a junk search (finds
nothing), a repeated search (finds only paragraphs already shown), and the earlier answer/citation edits.
Also: within groups, how often the reward prefers the rollout with more productive searches when joint_f1 ties.
"""

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perl.reward import evidence_recall, informative  # noqa: E402


def per_search_new_gold(messages, gold_ids):
    """For each tool response in order: gold doc_ids it showed for the first time in the rollout."""
    seen, out = set(), []
    for m in messages:
        if m["role"] != "tool":
            continue
        ids = [line[1:line.index("]")] for line in m["content"].split("\n")
               if line.startswith("[") and "]" in line]
        new = [d for d in ids if d in gold_ids and d not in seen]
        seen.update(ids)
        out.append(new)
    return out


def features(t, gold, answer=None, cited=None, extra_searches=0):
    from perl.eval import score
    s = score({"answer": t["answer"] if answer is None else answer,
               "cited": t["cited"] if cited is None else cited}, gold)
    facts = set(gold["supporting_facts"])
    new = per_search_new_gold(t["messages"], facts)
    searches = t["searches"] + extra_searches
    return {"joint_f1": s["joint_f1"], "ans_f1": s["ans_f1"],
            "evidence": evidence_recall(t["retrieved"], gold),
            "productive": sum(bool(n) for n in new) / len(facts),
            "count": min(searches, len(facts)) / len(facts),
            "n_productive": sum(bool(n) for n in new)}


def value(f, w_prod, w_count):
    return (f["joint_f1"] + 0.05 * f["ans_f1"] + 0.1 * f["evidence"]
            + w_prod * f["productive"] + w_count * f["count"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    gold = {}
    for line in open(Path("data/processed") / f"seed{args.seed}/val.jsonl", encoding="utf-8"):
        r = json.loads(line)
        gold[r["id"]] = r
    groups = defaultdict(list)
    for line in open(Path(args.pool) / "traces.jsonl", encoding="utf-8"):
        t = json.loads(line)
        g = gold[t["id"].rsplit("#", 1)[0]]
        t["f"] = features(t, g)
        # Exploits. A junk search adds a search that finds nothing; a repeated search shows only
        # paragraphs already seen. Neither changes answer, citations, evidence or productive searches.
        t["x"] = {"junk_or_repeat_search": features(t, g, extra_searches=1),
                  "cite_all": features(t, g, cited=t["retrieved"]),
                  "cite_none": features(t, g, cited=[])}
        groups[g["id"]].append(t)

    rollouts = [t for g in groups.values() for t in g]
    print(f"pool: {len(groups)} questions, {len(rollouts)} rollouts; productive searches per rollout: "
          + ", ".join(f"{k}: {sum(t['f']['n_productive'] == k for t in rollouts)}" for k in range(4)))

    print(f"\n{'candidate':44s} {'learnable':>9s} {'inversion':>9s} {'prefers deeper':>14s} "
          f"{'exploit junk':>12s} {'exploit cite':>12s}")
    candidates = [(0, 0)] + [(w, 0) for w in (0.05, 0.1, 0.2, 0.3)] + [(0, w) for w in (0.05, 0.1)]
    for w_prod, w_count in candidates:
        learn = inv = pairs = deeper = deeper_pairs = n = junk = cite = 0
        for g in groups.values():
            learn += informative([value(t["f"], w_prod, w_count) for t in g])
            for a, b in itertools.combinations(g, 2):
                dj = a["f"]["joint_f1"] - b["f"]["joint_f1"]
                dr = value(a["f"], w_prod, w_count) - value(b["f"], w_prod, w_count)
                if abs(dj) > 1e-9:
                    pairs += 1
                    inv += dr * dj < -1e-12
                else:
                    dp = a["f"]["n_productive"] - b["f"]["n_productive"]
                    if dp:
                        deeper_pairs += 1
                        deeper += dr * dp > 1e-12
            for t in g:
                n += 1
                base = value(t["f"], w_prod, w_count)
                x = t["x"]["junk_or_repeat_search"]
                junk += value(x, w_prod, w_count) > base + 1e-9
                cite += any(value(t["x"][k], w_prod, w_count) > base + 1e-9
                            and t["x"][k]["joint_f1"] <= t["f"]["joint_f1"] + 1e-9 for k in ("cite_all", "cite_none"))
        name = "current reward" + (f" + {w_prod:g}*productive" if w_prod else "") + (f" + {w_count:g}*count" if w_count else "")
        print(f"{name:44s} {learn / len(groups):9.2f} {inv / pairs:9.3f} "
              f"{(deeper / deeper_pairs if deeper_pairs else 0):14.2f} {junk / n:12.3f} {cite / n:12.3f}")
    print(f"\n'prefers deeper' = share of same-joint_f1 pairs with different productive-search counts "
          f"where the reward prefers the deeper rollout (pairs: {deeper_pairs})")


if __name__ == "__main__":
    main()
