"""TEST_DEVICE=mps pytest tests runs what the other tests check on the CPU, in double precision, on that device instead."""
import dataclasses
import json
import os

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"]


if DEVICE := os.environ.get("TEST_DEVICE"):
    from duplex_infer import Engine

    load = Engine.load.__func__

    def elsewhere(cls, model_dir, cfg):
        if cfg.tensor_parallel > 1 or cfg.prefill_gpu or getattr(cfg, "nodes", 1) > 1:
            pytest.skip("needs several devices")
        if cfg.sleep and DEVICE != "cuda":
            pytest.skip("only CUDA gives memory back")
        dtype = torch.float32 if cfg.dtype == torch.float64 else cfg.dtype
        return load(cls, model_dir, dataclasses.replace(cfg, device=DEVICE, dtype=dtype))

    Engine.load = classmethod(elsewhere)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Tiny random Qwen2 checkpoint with a byte-level tokenizer using DeepSeek's markers."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    d = tmp_path_factory.mktemp("tiny")
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    corpus = ["hello world, how are you today? hello there, how is the weather"] * 4
    tk.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=320, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk.save(str(d / "tokenizer.json"))
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=tk.get_vocab_size(), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048))
    m.save_pretrained(d)
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["model_type"] == "qwen2"
    return str(d)
