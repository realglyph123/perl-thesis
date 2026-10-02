"""Paired per-example Wilcoxon tests and descriptive score summaries."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import wilcoxon
from .joint_metrics import load_records


def holm_correction(pvalues: list[float]) -> list[float]:
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in pvalues):
        raise ValueError('p-values must be finite and in [0, 1]')
    adjusted = [0.0] * len(pvalues)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        previous = max(previous, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = previous
    return adjusted


def analyze(conditions: dict[str, dict[str, dict]], baseline: str = 'PERL',
            metrics: tuple[str, ...] = ('joint_em', 'joint_f1'), alpha: float = 0.05) -> dict:
    """Align by example ID; correct all requested comparisons as one Holm family.

    SD is sample SD across examples (ddof=1), not across training seeds.
    Two-sided tests follow Ch. III; equal pairs use zero_method='wilcox'.
    Rounded differences prevent floating-point noise from breaking rank ties.
    """
    if baseline not in conditions or len(conditions) < 2:
        raise ValueError('baseline and at least one comparison condition are required')
    if not 0 < alpha < 1 or not metrics or len(set(metrics)) != len(metrics):
        raise ValueError('require 0 < alpha < 1 and distinct metrics')
    ids = sorted(conditions[baseline])
    if not ids or any(set(rows) != set(ids) for rows in conditions.values()):
        raise ValueError('conditions require the same nonempty set of example IDs')
    values, aggregate, tests = {}, [], []
    for condition, rows in conditions.items():
        for metric in metrics:
            scores = [float(rows[key][metric]) for key in ids]
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores):
                raise ValueError('scores must be finite and in [0, 1]')
            values[condition, metric] = scores
            aggregate.append({'condition': condition, 'metric': metric, 'n': len(ids),
                              'mean': mean(scores), 'std': stdev(scores) if len(ids) > 1 else None})
    for condition in conditions:
        if condition == baseline:
            continue
        for metric in metrics:
            differences = [round(a - b, 12) for a, b in zip(values[baseline, metric], values[condition, metric])]
            nonzero = sum(d != 0 for d in differences)
            if nonzero:
                result = wilcoxon(differences, zero_method='wilcox', alternative='two-sided',
                                  correction=True, method='auto')
                statistic, pvalue = float(result.statistic), float(result.pvalue)
            else:
                statistic, pvalue = 0.0, 1.0
            tests.append({'baseline': baseline, 'condition': condition, 'metric': metric,
                          'n': len(ids), 'n_nonzero': nonzero, 'statistic': statistic,
                          'pvalue': pvalue, 'mean_difference': mean(differences)})
    for row, corrected in zip(tests, holm_correction([t['pvalue'] for t in tests])):
        row.update(pvalue_holm=corrected, reject=corrected <= alpha)
    return {'settings': {'alpha': alpha, 'alternative': 'two-sided', 'zero_method': 'wilcox',
                         'method': 'auto', 'continuity_correction': True,
                         'difference_rounding': 12, 'std_ddof': 1,
                         'holm_family_size': len(tests)}, 'aggregate': aggregate, 'tests': tests,
            'per_example': [dict(id=key, **{f'{condition}.{metric}': conditions[condition][key][metric]
                                           for condition in conditions for metric in metrics}) for key in ids]}


def write_report(result: dict, output: str | Path) -> None:
    """Save the full JSON report plus CSV tables and readable aggregate/test tables."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name in ('aggregate', 'tests', 'per_example'):
        rows = result[name]
        with path.with_name(f'{path.stem}_{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ['# Evaluation report', '',
             'Scores use the 0-1 scale. SD is sample SD across examples, not training seeds.', '',
             '| Condition | Metric | n | Mean | SD |', '|---|---|---:|---:|---:|']
    for row in result['aggregate']:
        sd = f"{row['std']:.6f}" if row['std'] is not None else 'undefined (n=1)'
        lines.append(f"| {row['condition']} | {row['metric']} | {row['n']} | {row['mean']:.6f} | {sd} |")
    lines += ['', '| Comparison | Metric | W | Raw p | Holm p | Reject |',
              '|---|---|---:|---:|---:|---|']
    for row in result['tests']:
        lines.append(f"| {row['baseline']} vs {row['condition']} | {row['metric']} | "
                     f"{row['statistic']:.6g} | {row['pvalue']:.6g} | {row['pvalue_holm']:.6g} | {row['reject']} |")
    lines += ['', f"Two-sided Wilcoxon tests; Holm family size = {result['settings']['holm_family_size']}; "
              f"alpha = {result['settings']['alpha']}. All-zero differences yield W=0, p=1 by convention.", '']
    path.with_suffix('.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', action='append', required=True, metavar='NAME=JSONL')
    parser.add_argument('--baseline', default='PERL')
    parser.add_argument('--metrics', nargs='+', default=['joint_em', 'joint_f1'])
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    conditions = {}
    for entry in args.condition:
        name, path = entry.split('=', 1)
        if name in conditions:
            parser.error(f'duplicate condition: {name}')
        conditions[name] = load_records(path)
    result = analyze(conditions, args.baseline, tuple(args.metrics), args.alpha)
    write_report(result, args.output)


if __name__ == '__main__':
    main()
