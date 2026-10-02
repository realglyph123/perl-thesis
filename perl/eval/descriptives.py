"""Count processed questions by cross-validation seed, source, stratum and split."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def describe(processed: str | Path) -> list[dict]:
    """Repeat the shared test counts per seed; never sum those repetitions."""
    root = Path(processed)
    seed_dirs = sorted((p for p in root.glob('seed*') if p.is_dir()),
                       key=lambda p: int(p.name[4:]))
    if not seed_dirs:
        raise ValueError('no seed directories in processed data')
    counts = {}
    paths = [root / 'test.jsonl'] + [p / f'{split}.jsonl' for p in seed_dirs for split in ('train', 'val')]
    for path in paths:
        counter, ids = Counter(), set()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['id'] in ids:
                    raise ValueError(f'duplicate id in {path}: {row["id"]}')
                if 'stratum' not in row:
                    raise ValueError(f'{path} lacks stratum; regenerate processed data')
                ids.add(row['id'])
                counter[row['source'], row['stratum']] += 1
        counts[path] = counter
    rows = []
    for directory in seed_dirs:
        split_counts = {'train': counts[directory / 'train.jsonl'],
                        'val': counts[directory / 'val.jsonl'], 'test': counts[root / 'test.jsonl']}
        groups = sorted(set().union(*(c.keys() for c in split_counts.values())))
        for source, stratum in groups:
            parts = {split: counter[source, stratum] for split, counter in split_counts.items()}
            rows.append(dict(seed=int(directory.name[4:]), source=source, stratum=stratum,
                             **parts, total=sum(parts.values())))
    return rows


def write_tables(rows: list[dict], output: str | Path) -> None:
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'dataset_descriptives.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['seed', 'source', 'stratum', 'train', 'val', 'test', 'total'])
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Dataset descriptives', '',
             'Counts read from processed JSONL records. The official-dev test set is fixed across seeds.',
             'Each seed partitions the same working dataset; do not add totals across seeds.', '']
    for seed in sorted({r['seed'] for r in rows}):
        current = [r for r in rows if r['seed'] == seed]
        lines += [f'## Seed {seed}', '', '| Source | Stratum | Train | Validation | Test | Total |',
                  '|---|---|---:|---:|---:|---:|']
        for row in current:
            lines.append(f"| {row['source']} | {row['stratum']} | " +
                         ' | '.join(f"{row[k]:,}" for k in ('train', 'val', 'test', 'total')) + ' |')
        for source in sorted({r['source'] for r in current}):
            totals = [sum(r[k] for r in current if r['source'] == source) for k in ('train', 'val', 'test', 'total')]
            lines.append(f'| **{source} subtotal** | All | ' + ' | '.join(f'{v:,}' for v in totals) + ' |')
        totals = [sum(r[k] for r in current) for k in ('train', 'val', 'test', 'total')]
        lines += ['| **Total** | All | ' + ' | '.join(f'{v:,}' for v in totals) + ' |', '']
    (directory / 'dataset_descriptives.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', default='data/processed')
    parser.add_argument('--output-dir', default='docs/evaluation')
    args = parser.parse_args()
    rows = describe(args.processed)
    write_tables(rows, args.output_dir)
    print(f'Wrote {len(rows)} source/stratum/seed rows to {args.output_dir}')


if __name__ == '__main__':
    main()
