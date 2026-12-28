"""Token selection: penalties, grammar masks, truncated sampling, log-probabilities."""
from __future__ import annotations

import functools
import math
import random
import warnings
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
try:
    # Dozens about what FlashInfer itself uses would bury our messages. It insists on them, so filters do not help.
    with warnings.catch_warnings(record=True):
        from flashinfer.sampling import top_p_sampling_from_probs as fast
except ImportError:
    fast = None

from .ops import upload


@dataclass
class SamplingParams:
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0  # 0 = off
    min_p: float = 0.0
    repetition_penalty: float = 1.0  # over prompt and output
    presence_penalty: float = 0.0  # over output
    frequency_penalty: float = 0.0
    seed: int | None = None
    stop_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    logprobs: int | None = None  # number of alternatives to report; None = no logprobs
    grammar: tuple[str, str] | None = None  # (json | json_schema | call | regex | ebnf, source)
    priority: int = 0  # higher goes first, and may take the memory of lower ones
    labels: tuple[int, ...] = ()  # report how likely each of these is as the first token
    embed: bool = False  # report the last hidden state of the input
    classify: bool = False  # report the scores of the model's classes, if it has any
    prompt_logprobs: int | None = None  # as logprobs, for the input

    def __post_init__(self):
        ok = (self.max_tokens >= 1 and self.temperature >= 0 and 0 < self.top_p <= 1 and self.top_k >= 0
              and 0 <= self.min_p <= 1 and self.repetition_penalty > 0
              and all(n is None or 0 <= n <= 20 for n in (self.logprobs, self.prompt_logprobs)))
        if not ok:
            raise ValueError(f"sampling parameter out of range: {self}")
        if self.grammar and self.ignore_eos:
            raise ValueError("a grammar needs the end-of-sequence token; drop ignore_eos")

    @property
    def needs_history(self) -> bool:
        """The distribution depends on every token so far, not just on the logits."""
        return bool(self.repetition_penalty != 1 or self.presence_penalty or self.frequency_penalty
                    or self.grammar)

    @property
    def plain_greedy(self) -> bool:
        return self.temperature == 0 and self.logprobs is None and not self.needs_history


class Grammars:
    """Compiles output constraints with xgrammar (optional dependency)."""

    def __init__(self, model_dir: str, vocab_size: int, stop_ids: tuple[int, ...]):
        try:
            import xgrammar
        except ImportError as e:
            raise ValueError("structured output needs the xgrammar package") from e

        from .tokens import load_tokenizer

        self.xgr = xgrammar
        vocab = [""] * vocab_size
        for token, i in load_tokenizer(model_dir).get_vocab(with_added_tokens=True).items():
            vocab[i] = token
        self.compiler = xgrammar.GrammarCompiler(xgrammar.TokenizerInfo(
            vocab, xgrammar.VocabType.BYTE_LEVEL, vocab_size=vocab_size, stop_token_ids=list(stop_ids)))

    def matcher(self, grammar: tuple[str, str]):
        kind, source = grammar
        compilers = {"json": lambda _: self.compiler.compile_builtin_json_grammar(),
                     "json_schema": self.compiler.compile_json_schema,
                     "call": functools.partial(self.compiler.compile_json_schema, any_whitespace=False),
                     "regex": self.compiler.compile_regex, "ebnf": self.compiler.compile_grammar}
        if kind not in compilers:
            raise ValueError(f"unknown grammar kind {kind!r}")
        try:
            return self.xgr.GrammarMatcher(compilers[kind](source))
        except (RuntimeError, ValueError) as e:
            raise ValueError(f"invalid {kind}: {e}") from None


class SampleState:
    """Per-response sampling state. Lives on the CPU, so preempting a session does not touch it."""

    def __init__(self, params: SamplingParams, matcher=None):
        self.rng = random.Random(params.seed)
        self.matcher = matcher
        self.counts: Counter = Counter()
        self.ahead: list[float] = []  # random numbers used for tokens that are not accepted yet

    def uniform(self, nth: int) -> float:
        """The random number for the nth token from here. Stays the same until a token is accepted,
        so that discarded guesses do not change what a seed produces."""
        while len(self.ahead) <= nth:
            self.ahead.append(self.rng.random())
        return self.ahead[nth]

    def accept(self, token: int) -> None:
        if self.ahead:
            del self.ahead[0]
        self.counts[token] += 1
        if self.matcher:
            self.matcher.accept_token(token)


def tally(logits):
    """How many tokens of a row have each bfloat16 value: [rows, 65536], in ascending order of value.

    Models compute logits in bfloat16, so a row holds few different values, and equal ones are
    equally likely. Choosing a value first saves computing 150 thousand probabilities per row.
    Finer differences, as penalties can make, are rounded away.
    """
    bits, (n, size) = logits.view(torch.int16), logits.shape
    counts = torch.zeros(n, 1 << 16, dtype=torch.int32, device=logits.device)
    if triton and bits.is_cuda:
        _count[(n, -(-size // 1024))](bits.contiguous(), counts, size, 1024)
        return counts
    key = bits ^ (bits >> 15 & 0x7FFF)  # sign-magnitude to ascending integers
    index = (key ^ -0x8000).view(torch.uint16).long()  # from 0
    return counts.scatter_add_(1, index, torch.ones_like(counts[:, :1]).expand_as(index))


if triton:
    @triton.jit
    def _count(bits, counts, size, wide: tl.constexpr):
        row, at = tl.program_id(0), tl.program_id(1) * wide + tl.arange(0, wide)
        b = tl.load(bits + row * size + at, mask=at < size, other=0).to(tl.int32)
        tl.atomic_add(counts + row * 65536 + (b ^ (b >> 15 & 0x7FFF)) + 0x8000, 1, mask=at < size)


@lru_cache
def ladder(device):
    """The bits and the value of every entry that tally counts."""
    key = torch.arange(-0x8000, 0x8000, device=device).short()
    bits = key ^ (key >> 15 & 0x7FFF)
    value = bits.view(torch.bfloat16).float()
    return bits, value.where(value.isfinite(), -torch.inf)


def nucleus(mass, top_p):
    """The first entry to keep per row, when dropping entries from the front while the rest still
    reaches top_p of the total."""
    def lowest(mass, above):
        """The first entry with less than the target after it, and how much that is."""
        after = above + mass.sum(1, keepdim=True) - mass.cumsum(1)
        i = ((mass > 0) & (after < target)).int().argmax(1, keepdim=True)  # the first of the largest
        return i, after.gather(1, i)

    blocks = mass.unflatten(1, (256, 256))
    sums = blocks.sum(2)
    target = top_p * sums.sum(1, keepdim=True)
    high, above = lowest(sums, 0.0)
    low, _ = lowest(blocks[torch.arange(len(mass), device=mass.device), high[:, 0]], above)
    return high * 256 + low


def nth(mask, rank):
    """Index of the set entry that has `rank` set ones before it, per row. Counts blocks first."""
    size = 512
    blocks = torch.nn.functional.pad(mask, (0, -mask.shape[1] % size)).unflatten(1, (-1, size))
    before = blocks.sum(2, dtype=torch.int32).cumsum(1, dtype=torch.int32)
    block = torch.searchsorted(before, rank, right=True)
    inside = blocks[torch.arange(len(mask), device=mask.device), block[:, 0]]
    rank = rank - torch.where(block > 0, before.gather(1, (block - 1).clamp(min=0)), 0)
    return block * size + torch.searchsorted(inside.cumsum(1, dtype=torch.int32), rank, right=True)


def draw(weights, u):
    """Inverse-CDF sampling: one index per row for u in [0, 1). Sums blocks first, because only
    the block that is hit needs its cumulative sums."""
    n, size = weights.shape[1], 512
    whole = n // size * size
    sums = weights[:, :whole].unflatten(1, (-1, size)).sum(2)
    if whole < n:
        sums = torch.cat((sums, weights[:, whole:].sum(1, keepdim=True)), 1)

    def pick(w, at):
        cdf = w.cumsum(1)
        # Rounding may push the target past the end; stay on the last entry with any weight.
        i = torch.searchsorted(cdf, at, right=True).minimum(torch.searchsorted(cdf, cdf[:, -1:].contiguous()))
        return i, at - cdf.gather(1, i) + w.gather(1, i)

    block, rest = pick(sums, u * sums.sum(1, keepdim=True))
    at = block * size + torch.arange(size, device=u.device)
    inside, _ = pick(weights.gather(1, at.clamp(max=n - 1)) * (at < n), rest)
    return block * size + inside


@torch.inference_mode()
def sample(logits, rows):
    """rows: (params, state, tokens so far, how many tokens are being sampled before this one) per
    row of logits.

    Returns the chosen ids and, if any row wants them, log-probabilities of the unmodified
    distribution as (chosen, top values, top ids).
    """
    if all(p.plain_greedy for p, *_ in rows):
        return logits.argmax(-1), None
    dev, raw = logits.device, logits

    def put(x, dtype=None):
        return upload(x, dev, dtype)

    if any(p.needs_history for p, *_ in rows):
        logits = raw.float().clone()
    for i, (p, state, tokens, _) in enumerate(rows):
        if p.repetition_penalty != 1:
            ids = put(sorted(t for t in set(tokens) if t < logits.shape[1]))  # not the parts of pictures
            v = logits[i, ids]
            logits[i, ids] = torch.where(v > 0, v / p.repetition_penalty, v * p.repetition_penalty)
        if (p.presence_penalty or p.frequency_penalty) and state.counts:
            ids = put(list(state.counts))
            n = put(list(state.counts.values()), torch.float32)
            logits[i, ids] -= p.presence_penalty + p.frequency_penalty * n
    constrained = [i for i, (_, s, *_) in enumerate(rows) if s.matcher]
    if constrained:
        words = -(-logits.shape[1] // 32)
        bits = torch.full((len(constrained), words), -1, dtype=torch.int32)
        for j, i in enumerate(constrained):
            rows[i][1].matcher.fill_next_token_bitmask(bits, j)
        shift = torch.arange(32, device=dev, dtype=torch.int32)
        allowed = ((put(bits)[:, :, None] >> shift) & 1).bool().view(len(constrained), -1)
        at = put(constrained)
        logits[at] = logits[at].masked_fill(~allowed[:, :logits.shape[1]], float("-inf"))

    hot = [i for i, (p, *_) in enumerate(rows) if p.temperature > 0]
    pick = logits.argmax(-1) if len(hot) < len(rows) else torch.empty(len(rows), dtype=torch.long, device=dev)
    if hot:
        def column(f, dtype=torch.float32):
            return put([f(rows[i]) for i in hot], dtype)[:, None]

        at = put(hot)
        scores = logits if len(hot) == len(rows) else logits[at]
        params = [rows[i][0] for i in hot]
        warmth = column(lambda r: r[0].temperature)
        # Per-request generators, so that a seed gives the same text in any batch.
        lots = [rows[i][1].uniform(rows[i][3]) for i in hot]
        lot = put(lots, torch.float32)[:, None]
        if fast and scores.is_cuda and all(  # it has no seeds per row
                p.seed is None and not p.top_k and not p.min_p for p in params):
            pick[at] = fast(torch.softmax(scores.float() / warmth, -1), column(lambda r: r[0].top_p)[:, 0]).to(pick.dtype)
        elif any(p.top_k for p in params):
            size = scores.shape[1]
            probs = torch.softmax(scores / warmth, -1)
            probs, order = probs.topk(min(size, max(p.top_k or size for p in params)), -1)
            keep = torch.arange(probs.shape[1], device=dev) < column(lambda r: r[0].top_k or size, torch.long)
            keep &= probs.cumsum(-1) - probs < column(lambda r: r[0].top_p)
            keep &= probs >= probs[:, :1] * column(lambda r: r[0].min_p)
            pick[at] = order.gather(1, draw(probs * keep, lot))[:, 0]
        else:
            scores = scores.bfloat16()
            counts, (bits, value) = tally(scores), ladder(dev)
            best = scores.amax(-1, keepdim=True).float()
            # Without the limit, values above the best one could overflow, and inf * 0 is not 0.
            mass = counts * torch.exp(((value - best) / warmth).clamp(max=0))
            first = nucleus(mass, column(lambda r: r[0].top_p))
            keep = torch.arange(1 << 16, device=dev) >= first
            if any(p.min_p for p in params):
                keep &= value >= best + warmth * column(lambda r: math.log(r[0].min_p or 1e-300))
            chosen = draw(mass * keep, lot)
            # The low bits of the same number, still random, choose among equally likely tokens.
            n = counts.gather(1, chosen)
            rank = (put([x * 2 ** 24 % 1 for x in lots], torch.float32)[:, None] * n).int().minimum(n - 1)
            pick[at] = nth(scores.view(torch.int16) == bits[chosen], rank)[:, 0]

    most = max((p.logprobs for p, *_ in rows if p.logprobs is not None), default=None)
    if most is None:
        return pick, None
    lp = torch.log_softmax(raw.float(), -1)
    top, ids = lp.topk(max(most, 1), -1)
    return pick, (lp.gather(1, pick[:, None])[:, 0], top, ids)
