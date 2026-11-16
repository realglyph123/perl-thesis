"""Oracle-retrieval reference (open decision 10): the same model, given the gold paragraphs.

Not one of the four conditions. Each question comes with its gold supporting paragraphs,
rendered exactly as search results are (ID, title, 200-word truncation) and shuffled so their
order does not reveal the hops. The search tool is off. Scoring the result gives a ceiling:
how well Qwen3-4B answers when retrieval is perfect.
"""

import random

from perl.harness.format import PROMPTS, render_results
from perl.harness.loop import run_episodes


def load_oracle_prompt():
    return (PROMPTS / "oracle.txt").read_text(encoding="utf-8").strip()


def oracle_question(record, docs_by_id):
    """The user message: the question, then its gold paragraphs in a per-question shuffled order."""
    gold = list(record["supporting_facts"])
    random.Random(record["id"]).shuffle(gold)
    paragraphs = render_results([docs_by_id[d] for d in gold], set())
    return f"{record['question']}\n\nParagraphs:\n\n{paragraphs}"


def run_oracle(records, backend, docs_by_id, system_prompt=None):
    """One finished Episode per record; `seen` is the gold set, so invented citations still show up."""
    questions = [{"id": r["id"], "question": oracle_question(r, docs_by_id)} for r in records]
    episodes = run_episodes(questions, backend, None, system_prompt or load_oracle_prompt(), [],
                            max_searches=0)
    for episode, record in zip(episodes, records):
        episode.seen = set(record["supporting_facts"])
    return episodes
