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
