"""Model backends for the agent loop.

A backend has one method, chat(conversations, tools) -> list[str]: for each
conversation (a list of chat messages), the text of the next assistant turn,
including any <tool_call> blocks. The model's own chat template is applied, so
tool definitions and tool responses use its native format.

MLXBackend runs locally on Apple Silicon; VLLMBackend runs on an NVIDIA GPU (Modal).
Both render prompts with the model's own chat template, so they see identical text.
"""

MLX_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"  # Qwen/Qwen3-4B-Instruct-2507, 4-bit
MODEL_CONTEXT = 262_144
# Per-reply limit: 8x the longest normal reply measured on 2,000 validation episodes (1,024 tokens; median
# 33), so it never cuts a normal reply, only a greedy repetition loop, which would otherwise run to the end
# of the context (~30k tokens, ~24 min on an L4) and still never answer. Episode length is bounded by the
# search limit and paragraph truncation (decisions 1 and 4).
MAX_REPLY_TOKENS = 8_192


def reply_budget(prompt_tokens, max_model_len, cap=MAX_REPLY_TOKENS):
    """Tokens the next reply may use: the per-reply cap, or what is left of the context if less."""
    return max(0, min(cap, max_model_len - prompt_tokens))


class MLXBackend:
    def __init__(self, model=MLX_MODEL, temperature=0.0, top_p=0.8, top_k=20,
                 max_tokens=MAX_REPLY_TOKENS):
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


def merge_adapter(adapter, out_dir, base=VLLM_MODEL):
    """Fold a trained LoRA adapter into the bf16 base model and save it to out_dir for vLLM.

    The adapter is merged into a freshly loaded base. During training TRL instead merges and unmerges
    the adapter in place in bf16 at every sync into vLLM, which leaves rounding drift in the training
    model's base weights, so the merged model scored here can differ from the one validation saw by
    about one bf16 ulp in a few percent of weights. Runs on the CPU, before vLLM takes the GPU.
    """
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)
    del model
    gc.collect()
    return str(out_dir)


class VLLMBackend:
    """max_model_len is the model's context unless it does not fit the GPU's KV cache; then pass the
    largest length that does (32k on an L4: still twice the ~15k-token longest possible episode).

    `llm` wraps an existing engine instead of starting one (GRPO validation uses the trainer's).
    `chat_template_kwargs` go to the chat template ({"enable_thinking": False} for Qwen3.5, as in its
    Tinker training); `text_only` skips the vision inputs of a vision-language checkpoint such as Qwen3.5.
    """

    def __init__(self, model=VLLM_MODEL, temperature=0.0, top_p=0.8, top_k=20,
                 max_model_len=MODEL_CONTEXT, gpu_memory_utilization=0.85, llm=None, chat_template_kwargs=None,
                 text_only=False):
        from vllm import LLM, SamplingParams

        if llm is None:
            extra = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if text_only else {}
            llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                      **extra)
        self.llm = llm
        self.tokenizer = self.llm.get_tokenizer()
        self.max_model_len = max_model_len = self.llm.llm_engine.model_config.max_model_len
        # temperature 0 = greedy, for deterministic evaluation; top_p/top_k only apply when sampling.
        # max_tokens is set per prompt in chat() (reply_budget).
        self.params = (SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k)
                       if temperature > 0 else SamplingParams(temperature=0.0))
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.settings = {"backend": "vllm", "model": model, "temperature": temperature,
                         "chat_template_kwargs": self.chat_template_kwargs,
                         "top_p": top_p, "top_k": top_k, "max_model_len": max_model_len,
                         "max_reply_tokens": MAX_REPLY_TOKENS,
                         "capped_replies": 0}  # replies cut by the token limit (vLLM finish_reason "length")

    def chat(self, conversations, tools):
        prompts = [self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                                      tokenize=False, **self.chat_template_kwargs)
                   for messages in conversations]
        # A conversation that already fills the context cannot take another turn (vLLM would reject the
        # whole batch); it gets an empty reply, which ends the episode unanswered.
        budgets = [reply_budget(len(self.tokenizer.encode(p)), self.max_model_len) for p in prompts]
        fits = [i for i, b in enumerate(budgets) if b > 0]
        params = [self.params.clone() for _ in fits]
        for i, sp in zip(fits, params):
            sp.max_tokens = budgets[i]
        outputs = self.llm.generate([prompts[i] for i in fits], params, use_tqdm=False)
        replies = [""] * len(prompts)
        for i, o in zip(fits, outputs):
            replies[i] = o.outputs[0].text
            self.settings["capped_replies"] += getattr(o.outputs[0], "finish_reason", None) == "length"
        return replies
