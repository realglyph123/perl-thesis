"""Model backends for the agent loop.

A backend has one method, chat(conversations, tools) -> list[str]: for each
conversation (a list of chat messages), the text of the next assistant turn,
including any <tool_call> blocks. The model's own chat template is applied, so
tool definitions and tool responses use its native format.

MLXBackend runs locally on Apple Silicon; VLLMBackend runs on an NVIDIA GPU (Modal).
Both render prompts with the model's own chat template, so they see identical text.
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


VLLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


class VLLMBackend:
    def __init__(self, model=VLLM_MODEL, temperature=0.0, top_p=0.8, top_k=20,
                 max_tokens=MAX_TURN_TOKENS, max_model_len=8192, gpu_memory_utilization=0.85):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization)
        self.tokenizer = self.llm.get_tokenizer()
        # temperature 0 = greedy, for deterministic evaluation; top_p/top_k only apply when sampling
        self.params = (SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens)
                       if temperature > 0 else SamplingParams(temperature=0.0, max_tokens=max_tokens))
        self.settings = {"backend": "vllm", "model": model, "temperature": temperature,
                         "top_p": top_p, "top_k": top_k, "max_tokens": max_tokens}

    def chat(self, conversations, tools):
        prompts = [self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                                      tokenize=False)
                   for messages in conversations]
        outputs = self.llm.generate(prompts, self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]
