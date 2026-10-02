import json
import subprocess
import sys

import pytest

from perl.eval import score
from perl.eval.joint_metrics import answer_metrics, load_records, normalize_answer, score_records


@pytest.fixture
def gold():
    return {'id': 'q1', 'source': 'hotpotqa', 'stratum': 'bridge-hard',
            'answer': 'red blue green', 'supporting_facts': ['d1', 'd2', 'd3']}


def test_gold_predictions_score_one(gold):
    assert set(score({'answer': gold['answer'], 'cited': gold['supporting_facts']}, gold).values()) == {1.0}


def test_empty_predictions_score_zero(gold):
    assert set(score({}, gold).values()) == {0.0}


def test_hand_worked_partial_case_uses_joint_precision_and_recall(gold):
    # Answer P=1/2, R=1/3; evidence P=1, R=1/3. Joint P=1/2, R=1/9.
    result = score({'answer': 'red yellow', 'cited': ['d1']}, gold)
    assert result == pytest.approx({'ans_em': 0, 'ans_f1': 2/5, 'sp_em': 0,
                                   'sp_f1': 1/2, 'joint_em': 0, 'joint_f1': 2/11})
    assert result['joint_f1'] != pytest.approx(result['ans_f1'] * result['sp_f1'])


def test_official_normalization():
    assert normalize_answer('  THE, Blue-Bird! An apple.  ') == 'bluebird apple'


@pytest.mark.parametrize('answer', ['!!!', 'The The'])
def test_real_hotpot_empty_normalization_edge_cases(answer, gold):
    gold['answer'] = answer
    result = score({'answer': answer, 'cited': gold['supporting_facts']}, gold)
    assert result['ans_em'] == result['joint_em'] == 1
    assert result['ans_f1'] == result['joint_f1'] == 0
    assert score({}, gold)['ans_em'] == 0  # absent predictions receive no credit


@pytest.mark.parametrize('pred,reference', [('yes indeed', 'yes'), ('no', 'no blue'),
                                           ('noanswer', 'noanswer here')])
def test_categorical_answers_do_not_receive_partial_credit(pred, reference):
    assert answer_metrics(pred, reference) == (0, 0, 0, 0)


def test_repeated_tokens_count_as_multiset_overlap():
    assert answer_metrics('red red blue', 'red blue blue') == pytest.approx((0, 2/3, 2/3, 2/3))


def test_citation_duplicates_are_ignored_and_unknown_ids_penalized(gold):
    pred = {'answer': gold['answer'], 'cited': ['d1', 'd1', 'd2', 'd3']}
    assert score(pred, gold)['joint_em'] == 1
    pred['cited'].append('unknown')
    result = score(pred, gold)
    assert result['sp_em'] == 0
    assert result['sp_f1'] == pytest.approx(6/7)
    assert result['joint_f1'] == pytest.approx(6/7)


def test_musique_alias_is_deliberately_not_accepted(gold):
    gold.update(source='musique', answer='London', answer_aliases=['Londres'])
    assert score({'answer': 'Londres', 'cited': gold['supporting_facts']}, gold)['ans_em'] == 0
    assert score({'answer': 'London', 'cited': gold['supporting_facts']}, gold)['joint_em'] == 1


def test_missing_predictions_preserve_denominator_and_unknown_ids_fail(gold):
    rows = score_records({}, {'q1': gold})
    assert len(rows) == 1 and rows[0]['joint_f1'] == 0
    with pytest.raises(ValueError, match='absent'):
        score_records({'typo': {}}, {'q1': gold})


@pytest.mark.parametrize('pred', [{'answer': None}, {'cited': 'd1'}, {'cited': [3]}])
def test_malformed_predictions_fail(pred, gold):
    with pytest.raises(ValueError):
        score(pred, gold)


def test_empty_gold_support_is_invalid(gold):
    gold['supporting_facts'] = []
    with pytest.raises(ValueError, match='nonempty'):
        score({}, gold)


def test_duplicate_example_ids_are_rejected(tmp_path):
    path = tmp_path / 'rows.jsonl'
    path.write_text('{"id":"q1"}\n{"id":"q1"}\n')
    with pytest.raises(ValueError, match='duplicate'):
        load_records(path)


def test_scoring_cli(tmp_path, gold):
    gold_path, pred_path, output = [tmp_path / name for name in ('gold.jsonl', 'pred.jsonl', 'scores.jsonl')]
    gold_path.write_text(json.dumps(gold) + '\n')
    pred_path.write_text(json.dumps({'id': 'q1', 'answer': gold['answer'], 'cited': gold['supporting_facts']}) + '\n')
    subprocess.run([sys.executable, '-m', 'perl.eval.joint_metrics', '--gold', str(gold_path),
                    '--predictions', str(pred_path), '--output', str(output)], check=True, capture_output=True)
    assert json.loads(output.read_text())['joint_f1'] == 1
