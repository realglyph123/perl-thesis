"""Per-reply token limit in the vLLM backend, with vllm replaced by a stand-in (it is not installed locally)."""

import sys
import types

import pytest

from perl.harness.backends import MAX_REPLY_TOKENS, reply_budget


def test_reply_budget():
    assert reply_budget(100, 32_768) == MAX_REPLY_TOKENS == 8_192
    assert reply_budget(30_000, 32_768) == 2_768  # what is left of the context
    assert reply_budget(32_768, 32_768) == 0
    assert reply_budget(40_000, 32_768) == 0


class FakeParams:
    def __init__(self, temperature=0.0, top_p=1.0, top_k=-1, max_tokens=16):
        self.temperature, self.top_p, self.top_k, self.max_tokens = temperature, top_p, top_k, max_tokens

    def clone(self):
        return FakeParams(self.temperature, self.top_p, self.top_k, self.max_tokens)


class FakeTokenizer:
    def apply_chat_template(self, messages, tools, add_generation_prompt, tokenize):
        return messages[-1]["content"]

    def encode(self, text):
        return text.split()


class FakeLLM:
    def __init__(self, max_model_len):
        self.llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(max_model_len=max_model_len))
        self.calls = []

    def get_tokenizer(self):
        return FakeTokenizer()

    def generate(self, prompts, params, use_tqdm):
        self.calls.append([(p, sp.max_tokens) for p, sp in zip(prompts, params)])
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(
            text=f"reply to {p[:5]}", finish_reason="length" if p.startswith("b") else "stop")]) for p in prompts]


@pytest.fixture
def fake_vllm(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=None, SamplingParams=FakeParams))


def test_vllm_backend_caps_each_reply_and_skips_full_conversations(fake_vllm):
    from perl.harness.backends import VLLMBackend

    llm = FakeLLM(max_model_len=10_000)
    backend = VLLMBackend(llm=llm)
    short, near_full, full = "a " * 10, "b " * 9_000, "c " * 10_000
    replies = backend.chat([[{"role": "user", "content": t}] for t in (short, near_full, full)], tools=[])
    assert llm.calls == [[(short, 8_192), (near_full, 1_000)]]
    assert replies[2] == ""  # no room for another turn: the episode ends unanswered
    assert backend.settings["max_reply_tokens"] == 8_192
    assert backend.settings["capped_replies"] == 1  # the near-full conversation hit its limit
    assert backend.params.max_tokens == 16  # the shared params object is never mutated
