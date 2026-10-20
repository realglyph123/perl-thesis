"""merge_adapter folds a trained LoRA into the base model: the merged model must compute what the
adapter model computes, and differ from the base model."""

import pytest

pytest.importorskip("peft")

import torch

from perl.harness.backends import merge_adapter

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def test_merged_model_matches_the_adapter_model(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        base = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
    except OSError as e:  # offline
        pytest.skip(str(e))
    base.save_pretrained(tmp_path / "base")
    AutoTokenizer.from_pretrained(TINY).save_pretrained(tmp_path / "base")

    peft_model = get_peft_model(base, LoraConfig(r=4, target_modules="all-linear"))
    torch.manual_seed(0)
    for name, p in peft_model.named_parameters():
        if "lora_B" in name:  # zero at init; make the adapter do something
            p.data.normal_(0, 0.5)
    peft_model.save_pretrained(tmp_path / "adapter")

    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        with_adapter = peft_model(ids).logits
        with peft_model.disable_adapter():
            base_logits = peft_model(ids).logits

    merged_dir = merge_adapter(tmp_path / "adapter", tmp_path / "merged", base=str(tmp_path / "base"))
    merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32)
    with torch.no_grad():
        merged_logits = merged(ids).logits
    assert not torch.allclose(base_logits, with_adapter, atol=1e-3)
    # merge_adapter works in bf16, as TRL's sync into vLLM does; compare at bf16 precision.
    assert torch.allclose(merged_logits, with_adapter, atol=5e-2, rtol=5e-2)
    assert (merged_logits - with_adapter).abs().max() < (base_logits - with_adapter).abs().max() / 10
