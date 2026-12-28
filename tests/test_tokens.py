import base64
import json

import pytest
from tokenizers import Tokenizer, models

from duplex_infer.tokens import load_tokenizer


def test_tokens_from_a_list(tmp_path):
    """Kimi's tokenizer comes as a list of tokens in the order in which they are put together."""
    tokens = [bytes([i]) for i in range(256)] + [b"he", b"ll", b"hell", b" w", "\u4f60".encode()[:2], "\u4f60".encode(), b"hello", b"12"]
    (tmp_path / "tiktoken.model").write_bytes(b"\n".join(base64.b64encode(t) + b" %d" % i for i, t in enumerate(tokens)))
    config = {"tokenizer_class": "TikTokenTokenizer", "added_tokens_decoder": {str(len(tokens) + 1): {"content": "<|im_end|>", "special": True}}}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    tk = load_tokenizer(str(tmp_path))
    text = "hello hell w\u4f60\u597d 1234\n<|im_end|>\U0001f642"
    ids = tk.encode(text).ids
    assert tk.decode(ids, skip_special_tokens=False) == text
    # Digits go in threes, so that no token is made of the last two.
    assert ids[:1] == [262] and [tokens.index("\u4f60".encode()), 256 + 8 + 1] == [i for i in ids if i in (261, 265)] and ids.count(263) == 1
    assert tk.token_to_id("<|reserved_token_264|>") == 264 and tk.get_vocab_size() == len(tokens) + 256
    config["tokenizer_class"] = "Other"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="unknown kind"):
        load_tokenizer(str(tmp_path))


def test_tokens_from_pairs(tmp_path):
    """Qwen's Omni models come without tokenizer.json, but with what that is made from."""
    from duplex_infer.tokens import _letters

    letters = _letters()
    pairs = [("h", "e"), ("l", "l"), ("he", "ll"), (letters[32], "w"), ("1", "2")]
    vocab = {t: i for i, t in enumerate(letters + [a + b for a, b in pairs])}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\n" + "\n".join(map(" ".join, pairs)) + "\n")
    config = {"tokenizer_class": "Qwen2Tokenizer", "added_tokens_decoder": {str(len(vocab)): {"content": "<|im_end|>", "special": True},
                                                                            str(len(vocab) + 1): {"content": "<think>", "special": False}}}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    tk = load_tokenizer(str(tmp_path))
    text = "hello w\u4f60 12\n<think><|im_end|>"
    ids = tk.encode(text).ids
    assert tk.decode(ids, skip_special_tokens=False) == text and ids[0] == vocab["hell"] and ids[-2:] == [len(vocab) + 1, len(vocab)]
    assert vocab["12"] not in ids, "every digit is a token of its own"
    config["tokenizer_class"] = "GPT2Tokenizer"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="only Qwen's"):
        load_tokenizer(str(tmp_path))


def test_tokens_that_only_the_config_has(tmp_path):
    """As in Qwen2-Audio."""
    tk = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    tk.add_special_tokens(["<|end|>"])
    tk.save(str(tmp_path / "tokenizer.json"))
    named = {"2": "<|end|>", "3": "<|audio|>", "4": "<|more|>", "9": "<|far|>"}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {i: {"content": t, "special": True} for i, t in named.items()}}))
    tk = load_tokenizer(str(tmp_path))
    assert tk.encode("a<|audio|>b<|more|><|end|>").ids == [0, 3, 1, 4, 2]
    assert tk.token_to_id("<|far|>") is None and tk.decode([0, 3, 1]).replace(" ", "") == "ab"
