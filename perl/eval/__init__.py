"""Evaluation interface shared with the agent harness."""


def score(pred: dict, gold: dict) -> dict:
    """Score one prediction without loading statistical dependencies."""
    from .joint_metrics import score as score_example
    return score_example(pred, gold)

__all__ = ['score']
