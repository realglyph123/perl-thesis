"""The validation split's fixed question sets (perl/data/splits.py)."""

from collections import Counter

from perl.data.splits import SELECTION_MIX, question_type, selection_set, val_pools


def records():
    rows = [{"id": f"hotpotqa_{i}", "source": "hotpotqa"} for i in range(900)]
    for k, n in ((2, 700), (3, 450), (4, 250)):
        rows += [{"id": f"musique_{k}hop{1 if k > 2 else ''}__{i}", "source": "musique"} for i in range(n)]
    return rows


def test_selection_set_is_outside_both_pools_and_in_the_test_mix():
    rows = records()
    chosen = selection_set(0, rows)
    used = {r["id"] for pool in val_pools(0, rows) for r in pool}
    assert len({r["id"] for r in chosen}) == len(chosen) == sum(SELECTION_MIX.values())
    assert not used & {r["id"] for r in chosen}
    assert Counter(map(question_type, chosen)) == Counter(SELECTION_MIX)
    assert question_type(chosen[0]) != question_type(chosen[1]) or len({question_type(r) for r in chosen[:20]}) > 1


def test_selection_set_is_fixed():
    assert [r["id"] for r in selection_set(0, records())] == [r["id"] for r in selection_set(0, records())]
    assert [r["id"] for r in selection_set(0, records())] != [r["id"] for r in selection_set(1, records())]


def test_gepa_mix_sets_are_in_the_test_mix_and_held_apart():
    from perl.data.splits import GEPA_MIX_FEEDBACK, GEPA_MIX_PARETO, gepa_mix_sets

    val = records()
    train = [{**r, "id": f"{r['id']}_train{n}"} for n, r in enumerate(records() * 3)]
    pareto, feedback = gepa_mix_sets(0, val, train)
    assert Counter(map(question_type, pareto)) == Counter(GEPA_MIX_PARETO)
    assert Counter(map(question_type, feedback)) == Counter(GEPA_MIX_FEEDBACK)
    held = {r["id"] for pool in val_pools(0, val) for r in pool} | {r["id"] for r in selection_set(0, val)}
    assert not held & {r["id"] for r in pareto}


def test_gepa_hard_sets_are_mostly_three_and_four_hop():
    from perl.data.splits import GEPA_HARD_FEEDBACK, GEPA_HARD_PARETO, gepa_mix_sets

    val = records()
    train = [{**r, "id": f"{r['id']}_train{n}"} for n, r in enumerate(records() * 4)]
    pareto, feedback = gepa_mix_sets(0, val, train, hard=True)
    assert Counter(map(question_type, pareto)) == Counter(GEPA_HARD_PARETO)
    assert Counter(map(question_type, feedback)) == Counter(GEPA_HARD_FEEDBACK)
    hard = sum(question_type(r) in ("musique_3hop", "musique_4hop") for r in pareto) / len(pareto)
    assert hard == 0.75
