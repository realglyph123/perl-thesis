"""The agent loop shared by all four conditions (docs/design-decisions.md).

Episodes advance in lockstep: each round, every unfinished episode gets one
assistant turn from the backend, and all the searches requested that round go
to the retriever in one search_batch() call.
"""

from dataclasses import dataclass, field

from perl.harness.format import (
    INVALID_CALL, LIMIT_REACHED, MAX_SEARCHES, TOP_K,
    parse_final, parse_tool_calls, render_results,
)


@dataclass
class Episode:
    id: str
    messages: list
    searches: int = 0          # tool calls answered, valid or not (counts toward the limit)
    seen: set = field(default_factory=set)
    answer: str = ""
    cited: list = field(default_factory=list)
    finish: str = ""           # "answered", "turn_limit" or "context_full"

    @property
    def done(self):
        return bool(self.finish)

    def prediction(self):
        """Input record for perl.eval: {id, answer, cited}."""
        return {"id": self.id, "answer": self.answer, "cited": self.cited}

    def trace(self):
        unretrieved = [d for d in self.cited if d not in self.seen]
        return {"id": self.id, "finish": self.finish, "searches": self.searches,
                "answer": self.answer, "cited": self.cited, "unretrieved_cited": unretrieved,
                "retrieved": sorted(self.seen), "messages": self.messages}


def run_episodes(questions, backend, retriever, system_prompt, tools,
                 max_searches=MAX_SEARCHES, k=TOP_K):
    """questions: [{"id", "question"}]. Returns one finished Episode per question, in order.

    system_prompt: one prompt for all questions, or a list with one per question (GEPA scores
    several candidate prompts in one lockstep run).
    """
    prompts = [system_prompt] * len(questions) if isinstance(system_prompt, str) else list(system_prompt)
    assert len(prompts) == len(questions)
    episodes = [Episode(q["id"], [{"role": "system", "content": prompt},
                                  {"role": "user", "content": q["question"]}])
                for q, prompt in zip(questions, prompts)]
    # A turn without a tool call ends an episode; past the search limit the model is
    # told to answer, and this cap stops a model that keeps calling the tool anyway.
    max_turns = max_searches + 2

    for _ in range(max_turns):
        active = [e for e in episodes if not e.done]
        if not active:
            break
        replies = backend.chat([e.messages for e in active], tools)

        pending = []  # (episode, tool-message slot, query) awaiting retrieval
        for episode, reply in zip(active, replies):
            episode.messages.append({"role": "assistant", "content": reply})
            calls = parse_tool_calls(reply)
            if not calls:
                episode.answer, episode.cited = parse_final(reply)
                # the backend returns an empty reply only when the conversation fills the model's context
                episode.finish = "answered" if reply else "context_full"
                continue
            for query in calls:
                slot = {"role": "tool", "content": ""}
                episode.messages.append(slot)
                if episode.searches >= max_searches:
                    slot["content"] = LIMIT_REACHED
                    continue
                episode.searches += 1
                if query is None:
                    slot["content"] = INVALID_CALL
                else:
                    pending.append((episode, slot, query))

        if pending:
            results = retriever.search_batch([query for _, _, query in pending], k=k)
            for (episode, slot, _), hits in zip(pending, results):
                slot["content"] = render_results(hits, episode.seen)

    for episode in episodes:
        if not episode.done:
            episode.finish = "turn_limit"
    return episodes
