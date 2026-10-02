import math

import pytest

from perl.eval.stats import analyze, holm_correction, write_report


def records(values):
    return {f'q{i}': {'joint_em': float(v > 0.5), 'joint_f1': v} for i, v in enumerate(values)}


def test_holm_hand_calculation_preserves_input_order():
    assert holm_correction([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert holm_correction([0.5, 0.5, 0.8]) == [1, 1, 1]


def test_known_exact_signed_rank_and_sample_sd():
    result = analyze({'PERL': records([0.1, 0.2, 0.3, 0.4, 0.5]),
                      'GEPA': records([0, 0, 0, 0, 0])}, metrics=('joint_f1',))
    test = result['tests'][0]
    # All five distinct nonzero differences are positive: two-sided p=2/2**5.
    assert test['statistic'] == 0
    assert test['pvalue'] == pytest.approx(1/16)
    assert result['aggregate'][0]['mean'] == pytest.approx(0.3)
    assert result['aggregate'][0]['std'] == pytest.approx(math.sqrt(0.025))


def test_all_equal_scores_have_finite_null_result():
    result = analyze({'PERL': records([0, 1, 0]), 'GEPA': records([0, 1, 0])})
    assert all(t['pvalue_holm'] == 1 and t['n_nonzero'] == 0 and not t['reject'] for t in result['tests'])


def test_four_conditions_have_six_comparisons_and_align_by_id():
    base = records([0.2, 0.7, 1.0])
    reordered = dict(reversed(list(base.items())))
    result = analyze({'PERL': base, 'GEPA': reordered, 'GRPO': base, 'zero-shot': base})
    assert result['settings']['holm_family_size'] == 6
    assert len(result['aggregate']) == 8
    assert all(t['pvalue'] == 1 for t in result['tests'])
    assert [r['id'] for r in result['per_example']] == ['q0', 'q1', 'q2']


def test_binary_ties_and_zeros_are_supported():
    result = analyze({'PERL': records([1, 0, 1, 1, 1, 0, 1, 0]),
                      'GEPA': records([0, 1, 1, 0, 0, 0, 0, 0])})
    assert result['tests'][0]['n_nonzero'] == 5
    assert all(math.isfinite(t['pvalue']) for t in result['tests'])


def test_decimal_noise_does_not_create_nonzero_pairs():
    result = analyze({'PERL': records([0.1 + 0.2]), 'GEPA': records([0.3])}, metrics=('joint_f1',))
    assert result['tests'][0]['n_nonzero'] == 0
    assert result['aggregate'][0]['std'] is None


def test_mismatched_examples_fail():
    with pytest.raises(ValueError, match='same nonempty'):
        analyze({'PERL': records([0, 1]), 'GEPA': records([1])})


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -0.1, 1.1])
def test_invalid_scores_fail(value):
    with pytest.raises(ValueError, match='finite'):
        analyze({'PERL': records([value]), 'GEPA': records([0])})


def test_report_writes_all_deliverable_tables(tmp_path):
    result = analyze({'PERL': records([0, 1]), 'GEPA': records([0, 1])})
    write_report(result, tmp_path / 'report.json')
    assert {p.name for p in tmp_path.iterdir()} == {'report.json', 'report.md', 'report_aggregate.csv',
                                                   'report_tests.csv', 'report_per_example.csv'}
    assert 'PERL.joint_f1' in (tmp_path / 'report_per_example.csv').read_text()
