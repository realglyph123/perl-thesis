import csv
import json

import pytest

from perl.eval.descriptives import describe, write_tables


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def record(key, source='hotpotqa', stratum='bridge-hard'):
    return dict(id=key, source=source, stratum=stratum)


def test_counts_are_by_stratum_and_shared_test_is_not_added_across_seeds(tmp_path):
    write(tmp_path / 'test.jsonl', [record('t1')])
    for seed in (0, 1):
        write(tmp_path / f'seed{seed}/train.jsonl', [record('a1'), record('a2', 'musique', '2hop')])
        write(tmp_path / f'seed{seed}/val.jsonl', [record('v1')])
    rows = describe(tmp_path)
    assert rows[0] == dict(seed=0, source='hotpotqa', stratum='bridge-hard', train=1, val=1, test=1, total=3)
    assert rows[1]['source'] == 'musique' and rows[1]['test'] == 0
    assert sum(r['total'] for r in rows if r['seed'] == 0) == 4
    write_tables(rows, tmp_path / 'tables')
    with (tmp_path / 'tables/dataset_descriptives.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 4
    assert '| **Total** | All | 2 | 1 | 1 | 4 |' in (tmp_path / 'tables/dataset_descriptives.md').read_text()


def test_missing_stratum_requires_regeneration(tmp_path):
    write(tmp_path / 'test.jsonl', [dict(id='t1', source='hotpotqa')])
    (tmp_path / 'seed0').mkdir()
    with pytest.raises(ValueError, match='regenerate'):
        describe(tmp_path)


def test_duplicate_ids_fail(tmp_path):
    write(tmp_path / 'test.jsonl', [record('t1'), record('t1')])
    (tmp_path / 'seed0').mkdir()
    with pytest.raises(ValueError, match='duplicate'):
        describe(tmp_path)
