"""The tokenizer of a model: ``tokenizer.json``, or what Kimi has instead, a list of its tokens in tiktoken's format,
or Qwen's older files."""
from __future__ import annotations

import base64
import json
import os

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

RESERVED = 256  # tokens after those in the list
# How Qwen does; its Omni models come with vocab.json and merges.txt only.
QWEN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# How Kimi cuts a text into words, as its own code says.
WORDS = "|".join((
    r"[\p{Han}]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"\p{N}{1,3}", r" ?[^\s\p{L}\p{N}]+[\r\n]*", r"\s*[\r\n]+", r"\s+(?!\S)", r"\s+"))


def _letters() -> list[str]:
    """The character that stands for each byte, as GPT-2 has it."""
    shown = [*range(33, 127), *range(161, 173), *range(174, 256)]
    out, extra = [], 256
    for b in range(256):
        out.append(chr(b) if b in shown else chr(extra))
        extra += b not in shown
    return out


def _halves(token: bytes, ranks: dict[bytes, int]) -> tuple[bytes, bytes] | None:
    """The two tokens that this one is put together from: what is left if only earlier ones are."""
    parts, own = [token[i:i + 1] for i in range(len(token))], ranks[token]
    while len(parts) > 2:
        best, at = min((ranks.get(a + b, own), i) for i, (a, b) in enumerate(zip(parts, parts[1:])))
        if best >= own:
            return None  # only found as a whole word
        parts[at:at + 2] = [parts[at] + parts[at + 1]]
    return (parts[0], parts[1])


def _from_pairs(vocab: str, merges: str, config: dict) -> Tokenizer:
    if "Qwen" not in str(config.get("tokenizer_class")):
        raise ValueError(f"{vocab}: only Qwen's tokenizers can be read from this; convert it to tokenizer.json")
    with open(vocab, encoding="utf-8") as f:
        ids = json.load(f)
    with open(merges, encoding="utf-8") as f:
        pairs = [tuple(line.rstrip("\n").split(" ")) for line in f if line.strip() and not line.startswith("#version")]
    tk = Tokenizer(models.BPE(ids, pairs))
    tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN), "isolated"),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    named = sorted((int(i), t) for i, t in config["added_tokens_decoder"].items())
    tk.add_tokens([AddedToken(t["content"], special=t.get("special", True), normalized=False) for _, t in named])
    if any(tk.token_to_id(t["content"]) != i for i, t in named):
        raise ValueError(f"{vocab}: the special tokens do not follow the others")
    return tk


def _from_ranks(path: str, config: dict) -> Tokenizer:
    with open(path, "rb") as f:
        ranks = {base64.b64decode(t): int(rank) for t, rank in (line.split() for line in f if line.strip())}
    letters = _letters()

    def shown(token: bytes) -> str:
        return "".join(letters[b] for b in token)

    merges = [_halves(t, ranks) for t in sorted(ranks, key=ranks.get) if len(t) > 1]
    tk = Tokenizer(models.BPE({shown(t): i for t, i in ranks.items()}, [(shown(a), shown(b)) for a, b in filter(None, merges)],
                              ignore_merges=True))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(WORDS), "isolated"),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    named = {int(i): t for i, t in (config.get("added_tokens_decoder") or {}).items()}
    known = [named.get(i) or {"content": f"<|reserved_token_{i}|>", "special": True} for i in range(len(ranks), len(ranks) + RESERVED)]
    # Each gets the next number.
    tk.add_tokens([AddedToken(t["content"], special=t.get("special", True), normalized=False) for t in known])
    if tk.get_vocab_size() != len(ranks) + RESERVED:
        raise ValueError(f"{path}: some special tokens are among the others")
    return tk


def _complete(tk: Tokenizer, config: dict) -> Tokenizer:
    """Adds the tokens that only tokenizer_config.json has, like those of Qwen2-Audio around a recording."""
    more, size = [], tk.get_vocab_size()
    for i, t in sorted((int(i), t) for i, t in (config.get("added_tokens_decoder") or {}).items()):
        if i == size + len(more) and tk.token_to_id(t["content"]) is None:  # each gets the next number, so none may be missing in between
            more.append(AddedToken(t["content"], special=t.get("special", True), **{k: t.get(k, False) for k in ("normalized", "lstrip", "rstrip", "single_word")}))
    tk.add_tokens(more)
    return tk


def load_tokenizer(model_dir: str) -> Tokenizer:
    path, ranks, vocab, merges, config = (os.path.join(model_dir, name) for name in (
        "tokenizer.json", "tiktoken.model", "vocab.json", "merges.txt", "tokenizer_config.json"))
    pairs = os.path.exists(vocab) and os.path.exists(merges)
    if os.path.exists(path) or not os.path.exists(ranks) and not pairs:
        tk = Tokenizer.from_file(path)
        if not os.path.exists(config):
            return tk
        with open(config, encoding="utf-8") as f:
            return _complete(tk, json.load(f))
    with open(config, encoding="utf-8") as f:
        config = json.load(f)
    if not os.path.exists(ranks):
        return _from_pairs(vocab, merges, config)
    if not str(config.get("tokenizer_class", "")).startswith("TikToken"):
        raise ValueError(f"{model_dir} has a tokenizer of an unknown kind")
    return _from_ranks(ranks, config)
