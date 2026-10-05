"""Model backends for the agent loop.

A backend has one method, chat(conversations, tools) -> list[str]: for each
conversation (a list of chat messages), the text of the next assistant turn,
including any <tool_call> blocks. The model's own chat template is applied, so
tool definitions and tool responses use its native format.

Only the MLX backend exists so far (local runs on Apple Silicon). A vLLM backend
for GPU runs is added when a GPU machine is set up.
"""

MLX_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"  # Qwen/Qwen3-4B-Instruct-2507, 4-bit
MAX_TURN_TOKENS = 1024


class MLXBackend:
    def __init__(self, model=MLX_MODEL, temperature=0.0, top_p=0.8, top_k=20,
                 max_tokens=MAX_TURN_TOKENS):
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        self.model, self.tokenizer = load(model)
        # temperature 0 = greedy, for deterministic evaluation; top_p/top_k only apply when sampling
        self.sampler = (make_sampler(temp=temperature, top_p=top_p, top_k=top_k)
                        if temperature > 0 else None)
        self.max_tokens = max_tokens
        self.settings = {"backend": "mlx", "model": model, "temperature": temperature,
                         "top_p": top_p, "top_k": top_k, "max_tokens": max_tokens}

    def chat(self, conversations, tools):
        from mlx_lm.generate import batch_generate

        prompts = [self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True)
                   for messages in conversations]
        kwargs = {"sampler": self.sampler} if self.sampler else {}
        return batch_generate(self.model, self.tokenizer, prompts,
                              max_tokens=self.max_tokens, **kwargs).texts
