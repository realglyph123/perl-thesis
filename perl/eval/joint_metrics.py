"""Paragraph-level adaptation of the official HotpotQA joint evaluator."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string


def normalize_answer(text: str) -> str:
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def answer_metrics(prediction: str, reference: str) -> tuple[float, float, float, float]:
    """Return EM, F1, precision, recall, including HotpotQA categorical rules."""
    pred, gold = normalize_answer(prediction), normalize_answer(reference)
    em = float(pred == gold and bool(prediction.strip()))
    if pred != gold and ({pred, gold} & {'yes', 'no', 'noanswer'}):
        return em, 0.0, 0.0, 0.0
    overlap = sum((Counter(pred.split()) & Counter(gold.split())).values())
    if not overlap:
        return em, 0.0, 0.0, 0.0
    precision, recall = overlap / len(pred.split()), overlap / len(gold.split())
    return em, 2 * precision * recall / (precision + recall), precision, recall


def score(pred: dict, gold: dict) -> dict:
    """Score {answer, cited} against a processed record; all metrics are in [0, 1].

    Only the canonical answer is scored for both datasets. MuSiQue aliases
    are deliberately ignored, per Mark's instruction on 2026-10-02.
    """
    answer = pred.get('answer', '')
    cited = pred.get('cited', [])
    if not isinstance(answer, str) or not isinstance(cited, list) or not all(isinstance(d, str) for d in cited):
        raise ValueError('prediction requires a string answer and a list of string doc_ids')
    if not isinstance(gold['answer'], str):
        raise ValueError('gold answer must be a string')
    facts = gold['supporting_facts']
    if not isinstance(facts, list) or not facts or not all(isinstance(d, str) for d in facts):
        raise ValueError('gold requires a nonempty list of string supporting doc_ids')
    predicted, expected = set(cited), set(facts)
    overlap = len(predicted & expected)
    sp_p = overlap / len(predicted) if predicted else 0.0
    sp_r = overlap / len(expected) if expected else 0.0
    sp_f1 = 2 * sp_p * sp_r / (sp_p + sp_r) if sp_p + sp_r else 0.0
    sp_em = float(predicted == expected)
    ans_em, ans_f1, ans_p, ans_r = answer_metrics(answer, gold['answer'])
    joint_p, joint_r = ans_p * sp_p, ans_r * sp_r
    joint_f1 = (2 * joint_p * joint_r / (joint_p + joint_r)
                if joint_p + joint_r else 0.0)
    return {'ans_em': ans_em, 'ans_f1': ans_f1,
            'sp_em': sp_em, 'sp_f1': sp_f1,
            'joint_em': ans_em * sp_em, 'joint_f1': joint_f1}


def load_records(path: str | Path) -> dict[str, dict]:
    records = {}
    with open(path) as stream:
        for line in stream:
            record = json.loads(line)
            if record['id'] in records:
                raise ValueError(f"duplicate example id: {record['id']}")
            records[record['id']] = record
    return records


def score_records(predictions: dict, gold: dict) -> list[dict]:
    """Missing predictions score as empty; unknown IDs fail instead of disappearing."""
    if predictions.keys() - gold.keys():
        raise ValueError('prediction IDs are absent from gold')
    if not gold:
        raise ValueError('gold examples must not be empty')
    return [dict(id=key, source=record['source'], stratum=record.get('stratum', 'unknown'),
                 **score(predictions.get(key, {}), record)) for key, record in sorted(gold.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', required=True)
    parser.add_argument('--predictions', required=True, help='JSONL: {id, answer, cited}')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rows = score_records(load_records(args.predictions), load_records(args.gold))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    print(f'Scored {len(rows)} examples -> {path}')


if __name__ == '__main__':
    main()
