"""GEPA's reflection model: GPT-6 Luna through the OpenAI API, with a hard per-run cost cap.

Cost is computed from the token usage in every response at the budgeted rates (decision 8),
not estimated. The running total is written to a ledger after every call, so a resumed run
keeps counting from where it stopped. The optimizer stops proposing candidates once the total
reaches the cap (CostCapStopper in perl/gepa/optimize.py); as a second guard, a call made at or
over the cap raises instead of reaching the API.

The API key comes from OPENAI_API_KEY (locally, or from a Modal secret); it is never stored here.
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REFLECTION_MODEL = "gpt-6-luna"
# Budgeted rates, USD per token: the higher of the published figures (decision 8).
PRICE_IN = 0.20 / 1e6
PRICE_OUT = 1.00 / 1e6


class CostCapReached(RuntimeError):
    pass


class ReflectionModel:
    """Callable as GEPA's reflection_lm: prompt (str or chat messages) -> reply text."""

    def __init__(self, model=REFLECTION_MODEL, cap_usd=8.0, ledger=None, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=5, timeout=900)
        self.client = client
        self.model = model
        self.cap_usd = cap_usd
        self.ledger = Path(ledger) if ledger else None
        self.calls = self.tokens_in = self.tokens_out = 0
        self.cost = 0.0
        self.consecutive_failures = 0  # GEPA swallows reflection errors; the run stops after a few in a row
        self.lock = threading.Lock()
        if self.ledger and self.ledger.exists():
            saved = json.loads(self.ledger.read_text(encoding="utf-8"))
            self.calls, self.tokens_in, self.tokens_out = saved["calls"], saved["tokens_in"], saved["tokens_out"]
            self.cost = saved["cost_usd"]

    # GEPA's MaxReflectionCostStopper and logging read these names.
    @property
    def total_cost(self):
        return self.cost

    @property
    def total_tokens_in(self):
        return self.tokens_in

    @property
    def total_tokens_out(self):
        return self.tokens_out

    @property
    def cap_reached(self):
        return self.cost >= self.cap_usd

    def check(self):
        """Fail fast if the model name or key is wrong (one metadata request, no tokens)."""
        self.client.models.retrieve(self.model)

    def __call__(self, prompt):
        if self.cap_reached:
            raise CostCapReached(f"reflection spend ${self.cost:.4f} has reached the ${self.cap_usd:.2f} cap")
        start = time.time()
        try:
            response = self.client.responses.create(model=self.model, input=prompt)
            usage = response.usage
            if usage is None:
                raise RuntimeError("the API response has no token usage, so the cost cap cannot be enforced")
        except Exception:
            with self.lock:
                self.consecutive_failures += 1
            raise
        cost = usage.input_tokens * PRICE_IN + usage.output_tokens * PRICE_OUT
        text = response.output_text
        with self.lock:
            self.consecutive_failures = 0
            self.calls += 1
            self.tokens_in += usage.input_tokens
            self.tokens_out += usage.output_tokens
            self.cost += cost
            self._record({"call": self.calls, "input_tokens": usage.input_tokens,
                          "output_tokens": usage.output_tokens, "cost_usd": cost, "total_cost_usd": self.cost,
                          "seconds": round(time.time() - start, 1), "reply": text})
        return text

    def batch_complete(self, messages_list):
        """Parallel proposals: GEPA sends one iteration's reflection prompts together. They run
        concurrently; the cap is checked before the batch, so a batch can end at most
        len(messages_list) - 1 calls past it."""
        if self.cap_reached:
            raise CostCapReached(f"reflection spend ${self.cost:.4f} has reached the ${self.cap_usd:.2f} cap")
        with ThreadPoolExecutor(max_workers=len(messages_list)) as pool:
            return list(pool.map(self, messages_list))

    def spend(self):
        return {"model": self.model, "calls": self.calls, "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out, "cost_usd": round(self.cost, 6), "cap_usd": self.cap_usd,
                "cap_reached": self.cap_reached,
                "price_per_1m": {"input": PRICE_IN * 1e6, "output": PRICE_OUT * 1e6}}

    def _record(self, call):
        if not self.ledger:
            return
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger.with_name("reflection_calls.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(call, ensure_ascii=False) + "\n")
        tmp = self.ledger.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.spend(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.ledger)
