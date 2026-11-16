"""Fixed question pools from each seed's validation split: GEPA's Pareto set and GRPO's validation set.

Rule (agreed 2026-10-19 between the GEPA and GRPO work): read data/processed/seed{S}/val.jsonl in
file order, take random.Random(S).sample(records, 500), and slice it: the first 300 are the GEPA
Pareto set, the next 200 GRPO's validation set. One sample sliced in two, so the sets never overlap
(random.sample with a different k is not a prefix of this one). A smaller Pareto set for smoke
tests is a prefix of the full one.
"""

import json
import os
import random
from pathlib import Path

DATA = Path(os.environ.get("PERL_DATA_DIR", "data/processed"))
PARETO_SIZE = 300
GRPO_VAL_SIZE = 200


def val_pools(seed, records=None):
    """(pareto, validation) for cross-validation seed `seed`; `records` defaults to the seed's val split."""
    if records is None:
        with open(DATA / f"seed{seed}/val.jsonl", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
    pool = random.Random(seed).sample(records, PARETO_SIZE + GRPO_VAL_SIZE)
    return pool[:PARETO_SIZE], pool[PARETO_SIZE:]


# Selection set (2026-10-26). GRPO's 200 validation questions put Condition A 0.021 Joint F1 ahead of C, and the
# test set put it 0.017 behind: 200 questions are too few for gaps this size, and their mix is not the test set's
# (2 yes/no questions, 2% 4-hop). These 1,000 questions come from the rest of the validation split, outside both
# pools, drawn per question type in the test set's proportions (only its type counts: 1,481 / 1,252 / 760 / 405).
SELECTION_MIX = {"hotpotqa": 380, "musique_2hop": 321, "musique_3hop": 195, "musique_4hop": 104}


def question_type(record):
    """hotpotqa, or musique_<k>hop from a MuSiQue id (musique_3hop1__..., musique_4hop2__...)."""
    return "hotpotqa" if record["source"] == "hotpotqa" else record["id"].split("__")[0][:len("musique_2hop")]


def selection_set(seed, records=None):
    """The seed's selection set, in shuffled order (the split is sorted by source, so a partial run is not)."""
    if records is None:
        with open(DATA / f"seed{seed}/val.jsonl", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
    used = {r["id"] for pool in val_pools(seed, records) for r in pool}
    rng = random.Random(1000 + seed)
    chosen = []
    for kind, n in SELECTION_MIX.items():
        chosen += rng.sample([r for r in records if r["id"] not in used and question_type(r) == kind], n)
    rng.shuffle(chosen)
    return chosen


# GEPA aimed at multi-hop questions (2026-10-26): the round-1 and round-2 Pareto sets are the first pool above
# (49% HotpotQA, 2% 4-hop), so GEPA never scored a prompt on the 3- and 4-hop questions where A loses to C. This
# Pareto set and feedback set are in the test mix: the Pareto set from the validation split outside both pools and
# the selection set, the feedback set from the training split.
GEPA_MIX_PARETO = {"hotpotqa": 114, "musique_2hop": 96, "musique_3hop": 59, "musique_4hop": 31}
GEPA_MIX_FEEDBACK = {"hotpotqa": 1140, "musique_2hop": 963, "musique_3hop": 585, "musique_4hop": 312}
# Hard mix (2026-10-27): 75% 3- and 4-hop. With the test mix, the base-model GEPA run's gains all landed on HotpotQA and
# 2-hop, where most of the Pareto score is; A loses to C only on 3- and 4-hop. The feedback set takes 850 of the
# training split's 914 4-hop questions.
GEPA_HARD_PARETO = {"hotpotqa": 40, "musique_2hop": 35, "musique_3hop": 135, "musique_4hop": 90}
GEPA_HARD_FEEDBACK = {"hotpotqa": 400, "musique_2hop": 350, "musique_3hop": 1400, "musique_4hop": 850}


def _by_mix(records, mix, rng, exclude=frozenset()):
    chosen = []
    for kind, n in mix.items():
        chosen += rng.sample([r for r in records if r["id"] not in exclude and question_type(r) == kind], n)
    rng.shuffle(chosen)
    return chosen


def gepa_mix_sets(seed, val_records=None, train_records=None, hard=False):
    """(Pareto set, feedback set) in the test mix (or, hard=True, the hard mix), for GEPA on multi-hop questions."""
    def read(split):
        with open(DATA / f"seed{seed}/{split}.jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    val_records = val_records if val_records is not None else read("val")
    train_records = train_records if train_records is not None else read("train")
    used = {r["id"] for pool in val_pools(seed, val_records) for r in pool}
    used |= {r["id"] for r in selection_set(seed, val_records)}
    if hard:
        return (_by_mix(val_records, GEPA_HARD_PARETO, random.Random(4000 + seed), used),
                _by_mix(train_records, GEPA_HARD_FEEDBACK, random.Random(5000 + seed)))
    return (_by_mix(val_records, GEPA_MIX_PARETO, random.Random(2000 + seed), used),
            _by_mix(train_records, GEPA_MIX_FEEDBACK, random.Random(3000 + seed)))
