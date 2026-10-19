"""GEPA adapter: runs the shared agent loop with a candidate system prompt and scores it.

The candidate is one component, the system prompt; the search tool definition stays fixed
(decision 2). Each question is one policy rollout through perl.harness.run_episodes, scored
with the GRPO reward (perl/reward.py, decision 3), so GEPA and GRPO optimize the same quantity.

Every rollout is counted. GEPA's own counter (state.total_num_evals) is the count for the
efficiency table; `rollouts_generated` also includes rollouts lost when a preempted run
resumes, i.e. all policy compute spent.
"""

import hashlib
import json
import re
import time
from pathlib import Path

from gepa.core.adapter import EvaluationBatch

from perl.eval import score
from perl.harness.format import INVALID_CALL, LIMIT_REACHED, MAX_SEARCHES, NO_RESULTS
from perl.harness.loop import run_episodes
from perl.reward import ANSWER_F1_WEIGHT, EVIDENCE_WEIGHT, evidence_recall, reward

COMPONENT = "system_prompt"
RESULT_HEADER = re.compile(r"^\[([0-9a-f]{16})\] (.*)$")  # "[doc_id] Title" lines of render_results


PROMPT_SLOT = "<PERL_GEPA_SYSTEM_PROMPT>"


class PerQuestionPrompts:
    """Lets one run_episodes call use a different system prompt per question.

    run_episodes is called with PROMPT_SLOT as the system prompt; on its first round every episode
    is active and in question order, so the slot of conversation k is filled with prompts[k] before
    the backend sees it. Episodes and their traces then hold the real prompt.
    """

    def __init__(self, backend, prompts):
        self.backend = backend
        self.prompts = prompts

    def chat(self, conversations, tools):
        if conversations and conversations[0][0]["content"] == PROMPT_SLOT:
            assert len(conversations) == len(self.prompts)
            for messages, prompt in zip(conversations, self.prompts):
                messages[0]["content"] = prompt
        return self.backend.chat(conversations, tools)


def prompt_sha(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()[:12]


class PerlAdapter:
    propose_new_texts = None  # GEPA's default reflective proposer writes the new prompt

    def __init__(self, backend, retriever, tools, pareto_ids=(), batch_size=100, out_dir=None):
        self.backend = backend
        self.retriever = retriever
        self.tools = tools
        self.pareto_ids = list(pareto_ids)
        self.batch_size = batch_size
        self.out_dir = Path(out_dir) if out_dir else None
        self._titles = None
        self.rollouts_generated = 0
        if self.out_dir and self._counter_path.exists():
            self.rollouts_generated = json.loads(self._counter_path.read_text())["rollouts_generated"]

    # GEPA calls evaluate() for single evaluations and batch_evaluate() for several (candidate, batch)
    # pairs at once (parallel proposals, Pareto scoring); both share one lockstep run per chunk.
    def evaluate(self, batch, candidate, capture_traces=False):
        result = self.batch_evaluate([(candidate, batch)])[0]
        return result if capture_traces else EvaluationBatch(outputs=result.outputs, scores=result.scores)

    def batch_evaluate(self, items):
        results = [None] * len(items)
        todo = []  # (item index, prompt, question)
        for i, (candidate, batch) in enumerate(items):
            prompt = candidate[COMPONENT]
            if self._kind(batch) == "pareto" and (cached := self._load_pareto_cache(prompt)) is not None:
                results[i] = cached  # a resumed run re-scores the seed prompt; reuse the first scoring
            else:
                todo += [(i, prompt, q) for q in batch]

        start = time.time()
        episodes = []
        for c in range(0, len(todo), self.batch_size):
            chunk = todo[c:c + self.batch_size]
            backend = PerQuestionPrompts(self.backend, [prompt for _, prompt, _ in chunk])
            episodes += run_episodes([q for _, _, q in chunk], backend, self.retriever, PROMPT_SLOT, self.tools)
        self.rollouts_generated += len(todo)
        seconds = time.time() - start

        for i, (candidate, batch) in enumerate(items):
            if results[i] is not None:
                continue
            mine = [e for (j, _, _), e in zip(todo, episodes) if j == i]
            results[i] = self._score(mine, batch)
            kind = self._kind(batch)
            self._log(kind, candidate[COMPONENT], results[i].outputs, seconds * len(batch) / len(todo))
            if kind == "pareto":
                self._save_pareto_cache(candidate[COMPONENT], results[i])
        return results

    def _score(self, episodes, batch):
        outputs, scores, trajectories = [], [], []
        for episode, gold in zip(episodes, batch):
            pred = episode.prediction()
            metrics = score(pred, gold)
            r = reward(pred, episode.seen, gold, score=lambda p, g: metrics)
            outputs.append({"id": gold["id"], "answer": episode.answer, "cited": episode.cited,
                            "finish": episode.finish, "searches": episode.searches, "reward": r,
                            "evidence_recall": evidence_recall(episode.seen, gold), **metrics})
            scores.append(r)
            trajectories.append({"gold": gold, "trace": episode.trace()})
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records = [self._feedback(t["trace"], t["gold"], out)
                   for t, out in zip(eval_batch.trajectories, eval_batch.outputs)]
        return {name: records for name in components_to_update}

    # Reflection feedback for one rollout: question, trajectory, answer and citations, gold
    # answer and supporting paragraphs, and the reward broken into its components.
    def _feedback(self, trace, gold, out):
        gold_ids = gold["supporting_facts"]
        retrieved = set(trace["retrieved"])
        gold_lines = [f"[{d}] {self._title(d)} ({'retrieved' if d in retrieved else 'never retrieved'})"
                      for d in gold_ids]
        unretrieved = trace["unretrieved_cited"]
        feedback = "\n".join([
            f"Gold answer: {gold['answer']}",
            "Gold supporting paragraphs:\n" + "\n".join(gold_lines),
            f"Reward {out['reward']:.3f} = joint F1 {out['joint_f1']:.3f}"
            f" + {ANSWER_F1_WEIGHT} x answer F1 {out['ans_f1']:.3f}"
            f" + {EVIDENCE_WEIGHT} x evidence recall {out['evidence_recall']:.3f}"
            " (evidence recall: share of gold paragraphs that appeared in any search result).",
            f"Answer exact match {out['ans_em']:.0f}; citation F1 {out['sp_f1']:.3f}"
            f" (exact citation match {out['sp_em']:.0f}).",
            f"Searches used: {trace['searches']} of {MAX_SEARCHES}. Episode ended: {trace['finish']}.",
            *([f"Cited IDs that were never retrieved (invented or miscopied): {', '.join(unretrieved)}"]
              if unretrieved else []),
        ])
        return {
            "Inputs": {"Question": gold["question"]},
            "Generated Outputs": {
                "Trajectory": self._trajectory(trace["messages"], set(gold_ids)),
                "Final answer": trace["answer"] or "(no <answer> tag)",
                "Cited paragraph IDs": ", ".join(trace["cited"]) or "(none)",
            },
            "Feedback": feedback,
        }

    def _trajectory(self, messages, gold_ids):
        """The agent's turns verbatim; search results shortened to one line per paragraph."""
        lines = []
        for m in messages[2:]:  # skip the system prompt and the question
            if m["role"] == "assistant":
                lines.append(f"ASSISTANT:\n{m['content'].strip()}")
            elif m["content"] in (NO_RESULTS, INVALID_CALL, LIMIT_REACHED):
                lines.append(f"SEARCH RESULT: {m['content']}")
            else:
                hits = []
                for line in m["content"].split("\n"):
                    match = RESULT_HEADER.match(line)
                    if match:
                        hits.append(f"  {line}{' [GOLD]' if match.group(1) in gold_ids else ''}")
                lines.append("SEARCH RESULTS (paragraph text omitted):\n" + "\n".join(hits))
        return "\n\n".join(lines)

    def _title(self, doc_id):
        if self._titles is None:
            self._titles = {d["doc_id"]: d["title"] for d in self.retriever.docs}
        return self._titles.get(doc_id, "?")

    def _kind(self, batch):
        ids = [g["id"] for g in batch]
        if ids == self.pareto_ids:
            return "pareto"
        if set(ids) <= set(self.pareto_ids):
            return "pareto_subsample"  # a merge proposal's check on a few Pareto questions
        return "feedback"

    # Persistence (only with out_dir): counters, per-evaluation log, Pareto scoring cache.
    @property
    def _counter_path(self):
        return self.out_dir / "rollouts.json"

    def _log(self, kind, prompt, outputs, seconds):
        if not self.out_dir:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        n = len(outputs)
        mean = {k: sum(o[k] for o in outputs) / n
                for k in ("reward", "joint_f1", "ans_f1", "ans_em", "sp_f1", "evidence_recall", "searches")}
        row = {"kind": kind, "prompt_sha": prompt_sha(prompt), "questions": n,
               "rollouts_generated": self.rollouts_generated, "seconds": round(seconds, 1), **mean}
        with open(self.out_dir / "evaluations.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self._counter_path.write_text(json.dumps({"rollouts_generated": self.rollouts_generated}) + "\n")

    def _pareto_cache_path(self, prompt):
        return self.out_dir / "pareto_cache" / f"{prompt_sha(prompt)}.json"

    def _save_pareto_cache(self, prompt, result):
        if not self.out_dir:
            return
        path = self._pareto_cache_path(prompt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"ids": self.pareto_ids, "outputs": result.outputs, "scores": result.scores}),
                        encoding="utf-8")

    def _load_pareto_cache(self, prompt):
        if not self.out_dir or not (self.out_dir / "gepa" / "gepa_state.bin").exists():
            return None  # only a resumed run reuses a scoring
        path = self._pareto_cache_path(prompt)
        if not path.exists():
            return None
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["ids"] != self.pareto_ids:
            return None
        return EvaluationBatch(outputs=saved["outputs"], scores=saved["scores"], trajectories=None)
