"""Full-duplex engine core.

A session is an editable token log plus a watermark, ``kv_len``: tokens below it have valid KV
entries, tokens at or above it are pending. Every duplex behaviour is an edit of that log,
applied atomically between two forward passes. The scheduler only ever moves the watermark
towards the end of the log, whatever caused the gap (new speech, a splice, a rollback,
a preemption).
"""
from __future__ import annotations

import os
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from .eagle import Pace, read_draft_config
from .kv import BlockPool, HostCache, chain_hash
from .model import Model, Runner, read_config
from .ops import download, upload
from .parallel import ParallelRunner, Prefiller, RemotePrefiller, apart, close, load
from .sampling import Grammars, SampleState, SamplingParams, sample


@dataclass
class EngineConfig:
    max_len: int = 8192
    block_size: int = 16
    num_blocks: int | None = None  # default: derived from kv_memory_gb
    kv_memory_gb: float = 8.0  # per GPU
    host_kv_gb: float = 0.0  # host memory per GPU, for blocks that no longer fit on it
    max_batch: int = 128
    prefill_budget: int = 2048  # prefill tokens per step; bounds the stall seen by decoders...
    max_prefill: int = 8192  # ...and grows up to this when many wait
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    cuda_graphs: bool = True
    random_weights: bool = False
    tensor_parallel: int = 1  # GPUs that answer, in all
    expert_parallel: bool = False  # give each GPU some of the experts rather than a slice of all
    spare_experts: int | None = None  # with that, room per layer and GPU for copies; balances the load. None = off
    balance_every: int = 2000  # steps
    prefill_gpu: int = 0  # leave inputs longer than local_prefill to this many other sets of tensor_parallel GPUs, spread over the machines that do not answer, if any
    local_prefill: int = 256
    prefill_size: int = 0  # GPUs in each of these sets, if not tensor_parallel
    answer_nodes: int = 1  # with sets for prefill on machines of their own: how many machines answer
    nodes: int = 1  # machines, each with the same number of GPUs
    node_rank: int = 0
    master: str = "127.0.0.1:29500"  # host:port on the first machine; the next port is used as well
    quantize: bool = False  # while loading, dense models to 4 bits and experts to FP8
    keep_unpacked: bool = False  # next to 4-bit weights, for speed with many sessions
    lora: dict[str, str] = field(default_factory=dict)  # adapter name -> directory
    speculative: int = 0  # most tokens to guess ahead per step, from the session's text or an MTP layer; 0 = off
    draft_model: str | None = None  # directory of an EAGLE-3 model that does the guessing instead


@dataclass
class Edit:
    """One atomic change to a session, applied in field order.

    keep: truncate the log to this index, or to ``(mark, offset)``.
    close: append this token unless the log already ends with it.
    append / mark / tail: append tokens, name the resulting position, append more tokens.
    generate: start a response with these params, ``False`` stops, ``None`` leaves it running.
    tag: attached to every event of the response started here.
    """
    keep: int | tuple[str, int] | None = None
    close: int | None = None
    append: list[int] = field(default_factory=list)
    mark: str | None = None
    tail: list[int] = field(default_factory=list)
    generate: SamplingParams | bool | None = None
    tag: str | None = None


@dataclass
class TokenEvent:
    sid: str
    tag: str | None
    token: int | None
    end: int  # log length including this token; pass it as Edit.keep to roll back to here
    finish: str | None = None  # stop | length | overloaded | error: <reason>
    logprob: float | None = None
    top: list[tuple[int, float]] | None = None  # most likely alternatives


@dataclass
class Session:
    sid: str
    tokens: list[int] = field(default_factory=list)
    kv_len: int = 0
    blocks: list[int] = field(default_factory=list)
    hashes: list[bytes] = field(default_factory=list)
    marks: dict[str, int] = field(default_factory=dict)
    params: SamplingParams | None = None
    state: SampleState | None = None
    tag: str | None = None
    produced: int = 0
    last_used: float = 0.0
    flying: int = 0  # tokens being sampled on the GPU, not yet in the log
    epoch: int = 0  # bumped when a response ends, which disowns its tokens in flight
    guess: list[int] = field(default_factory=list)  # tokens computed ahead of being sampled
    reach: int = 1  # how many to guess next
    draft: tuple[int, int] | None = None  # a log length, and what the MTP layer expects there
    seen: dict[tuple, int] = field(default_factory=dict, repr=False)  # n-gram -> where it ended
    indexed: int = 0  # ends up to here are in seen
    adapter: int = 0  # 1 + index into the loaded LoRA adapters; 0 is the base model
    mirrored: dict[int, int] = field(default_factory=dict)  # up to where the prefill GPUs have the keys too
    away: int | None = None  # the prefill GPU reading it
    parked: bool = False  # idle and evicted: stay off the GPU until the next edit

    @property
    def length(self) -> int:
        return len(self.tokens) + self.flying

    @property
    def pending(self) -> int:
        return self.length - self.kv_len

    @property
    def order(self) -> tuple[bool, int, float]:
        """Who goes first: those who are to answer, by priority, then whoever has waited longest."""
        return self.params is None, -self.params.priority if self.params else 0, self.last_used

    @property
    def origin(self) -> bytes:
        """Start of the hash chain. Keys computed with different adapters must never be mixed up."""
        return b"" if not self.adapter else b"adapter %d" % self.adapter

    def continuation(self, most: int, n: int = 3) -> list[int]:
        """What followed the last n tokens where they occurred before."""
        t = self.tokens
        for end in range(self.indexed + 1, len(t)):
            if end >= n:
                self.seen[tuple(t[end - n:end])] = end
        self.indexed = max(self.indexed, len(t) - 1)
        key = tuple(t[-n:])
        at = self.seen.get(key)
        # The log may have been edited since, so check.
        if most < 1 or at is None or at >= len(t) or tuple(t[at - n:at]) != key:
            return []
        out = []
        for i in range(at, at + most):  # past the end, the repetition repeats
            out.append(t[i] if i < len(t) else out[i - len(t)])
        return out

    @property
    def runnable(self) -> bool:
        # While idle, a lone token (the last of an answer, say) can wait and join whatever is next.
        return self.params is not None or (self.pending > 1 and not self.parked)


@dataclass
class Flight:
    """Tokens a running step will produce: who gets them, and where they are."""
    owners: list[tuple[Session, int, int | None]]  # with the epoch, and the guess to be confirmed
    ids: torch.Tensor
    arrived: Callable[[], list[torch.Tensor]]  # waits; ids, and if wanted values, top values, top ids
    index: dict[str, int]  # session -> row in ids
    size: tuple[int, int]  # steps of the same size take about as long
    began: float  # when the GPU started on it
    drafted: bool = False  # the draft model's guesses arrive as well
    paced: tuple[int, int] | None = None  # how many sessions made how many guesses each, if all did the same


class Engine:
    def __init__(self, runner: Runner | ParallelRunner, cfg: EngineConfig, num_blocks: int):
        self.cfg, self.runner = cfg, runner
        self.pool = BlockPool(num_blocks)
        if runner.host_slots:
            self.pool.host = HostCache(runner.host_slots)
        self.sessions: dict[str, Session] = {}
        self.stats = Counter()
        self.flight: Flight | None = None
        self.trace: list[tuple[Session, int, int, int]] = []  # what ran last: from where, and its place there
        self.guesses: torch.Tensor | None = None  # by the draft model, for the next step
        self.pace = Pace(cfg.speculative) if cfg.draft_model else None
        self.paced, self.ended = None, 0.0
        self.busy = self.aim = 0  # how many sessions want answers, and how far to guess for them
        self.prefillers: list[Prefiller | RemotePrefiller] = []
        # the step each of them is busy with
        self.away: dict[int, tuple[Flight | None, list[tuple[Session, int]], Callable[[bool], bool]]] = {}
        self.spans: dict[tuple[int, int], float] = {}  # seconds steps of a size take on the GPU
        self.lead = 0.0  # seconds it takes to prepare and queue a step
        self.events: list[TokenEvent] = []
        self.model_dir: str | None = None
        self._grammars: Grammars | None = None

    @classmethod
    def load(cls, model_dir: str, cfg: EngineConfig) -> "Engine":
        mc, tp = read_config(model_dir), cfg.tensor_parallel
        if apart(cfg) and mc.mtp and cfg.speculative:
            raise ValueError("an MTP layer needs the GPUs for prefill on the same machine, and as many as answer")
        answering, others = cfg.answer_nodes if cfg.prefill_gpu else cfg.nodes, cfg.nodes - cfg.answer_nodes
        if answering < 1 or tp % answering:
            raise ValueError(f"cannot spread {tp} GPUs over {answering} machines")
        if cfg.prefill_gpu and cfg.nodes > 1 and (others < 1 or cfg.prefill_gpu % others):
            raise ValueError(f"cannot spread {cfg.prefill_gpu} sets of GPUs for prefill over {others} machines")
        if cfg.max_len > mc.max_position:
            raise ValueError(f"max_len {cfg.max_len} exceeds model limit {mc.max_position}")
        if cfg.draft_model and (cfg.prefill_gpu or not cfg.speculative):
            raise ValueError("a draft model needs speculative > 0 and no GPU for prefill")
        extra = read_draft_config(cfg.draft_model, mc)[1] if cfg.draft_model else mc if mc.mtp and cfg.speculative else None
        n = cfg.num_blocks or int(cfg.kv_memory_gb * 2**30 // Model.kv_bytes_per_block(mc, cfg.block_size, cfg.dtype, tp, extra))
        if cfg.spare_experts is not None and not (cfg.expert_parallel and tp > 1 and mc.is_moe(mc.num_layers - 1)):
            raise ValueError("balancing experts needs a mixture of experts and expert_parallel on several GPUs")
        runner, helpers = load(model_dir, cfg, n)
        engine = cls(runner, cfg, n)
        engine.model_dir, engine.prefillers = model_dir, helpers
        engine._rehearse()
        return engine

    def _rehearse(self) -> None:
        """NCCL connects two GPUs when they first talk, which can take a second. Have each set for
        prefill read one token, in a block that nobody uses yet, before there are any requests."""
        one = [torch.tensor([x], dtype=kind) for x, kind in (
            (0, torch.int32), (0, torch.int32), (0, torch.int64), (1, torch.int32), (0, torch.int32))]
        one += [torch.zeros(1, dtype=torch.int32)] if self.cfg.lora else []
        for helper in self.prefillers:
            helper.fetch([0])
            if helper.remote:
                arrived = helper.start(one, [0])
            else:
                with helper.active():
                    helper.runner.run(one)
                arrived = helper.deliver([0])
            arrived(True)

    def shut_down(self) -> None:
        close(self.runner, self.prefillers)

    def _matcher(self, p: SamplingParams):
        if not p.grammar:
            return None
        if self._grammars is None:
            self._grammars = Grammars(os.path.join(self.model_dir, "tokenizer.json"),
                                      self.runner.model.cfg.vocab_size, p.stop_ids)
        return self._grammars.matcher(p.grammar)

    # ---- control plane -------------------------------------------------------------------

    def open(self, sid: str, adapter: str | None = None) -> None:
        if sid in self.sessions:
            raise KeyError(f"session {sid} already open")
        choice = 1 + list(self.cfg.lora).index(adapter) if adapter else 0
        self.sessions[sid] = Session(sid, last_used=time.monotonic(), adapter=choice)

    def close(self, sid: str) -> None:
        s = self.sessions.pop(sid, None)
        if s:
            if s.away is not None:
                self._return(s.away)  # its blocks are about to be written
            self._end(s)
            self._drop_kv(s)

    def edit(self, sid: str, e: Edit) -> list[TokenEvent]:
        s = self.sessions[sid]
        if s.away is not None:
            self._return(s.away)
        if s.flying:
            self._land()  # edits see a settled log
        state = SampleState(e.generate, self._matcher(e.generate)) if e.generate else None
        s.last_used, s.parked = time.monotonic(), False
        if e.keep is not None:
            keep = e.keep if isinstance(e.keep, int) else s.marks[e.keep[0]] + e.keep[1]
            self._truncate(s, keep)
        base = len(s.tokens)
        if e.close is not None and (not s.tokens or s.tokens[-1] != e.close):
            s.tokens.append(e.close)
        s.tokens.extend(e.append)
        if e.mark is not None:
            s.marks[e.mark] = len(s.tokens)
        s.tokens.extend(e.tail)
        if e.generate is False:
            self._end(s)
        elif e.generate is not None:
            s.params, s.state, s.tag, s.produced = e.generate, state, e.tag, 0
        if len(s.tokens) >= self.cfg.max_len:
            self._truncate(s, base)
            self._end(s)
            self.events.append(TokenEvent(sid, e.tag or s.tag, None, base, "error: context is full"))
        return self._take_events()

    def _take_events(self) -> list[TokenEvent]:
        events, self.events = self.events, []
        return events

    def _end(self, s: Session) -> None:
        s.params, s.flying = None, 0
        s.epoch += 1

    @property
    def has_work(self) -> bool:
        return self.flight is not None or bool(self.away) or any(s.runnable for s in self.sessions.values())

    # ---- KV bookkeeping ------------------------------------------------------------------

    def _truncate(self, s: Session, n: int) -> None:
        if not 0 <= n <= len(s.tokens):
            raise ValueError(f"keep={n} outside session log of length {len(s.tokens)}")
        del s.tokens[n:]
        s.marks = {k: v for k, v in s.marks.items() if v <= n}
        s.indexed = min(s.indexed, n)
        self._rewind(s, n)

    def _rewind(self, s: Session, n: int) -> None:
        """Invalidate KV at and beyond position n."""
        if s.kv_len <= n:
            return
        bs = self.cfg.block_size
        full, part = divmod(n, bs)
        if part and self.pool.ref[s.blocks[full]] > 1:
            part, n = 0, full * bs  # tail block is shared: recompute it rather than write to it
        for b in s.blocks[full + bool(part):]:
            self.pool.release(b)
        del s.blocks[full + bool(part):]
        if part:
            self.pool.forget(s.blocks[full])  # contents are about to diverge from the hash
        del s.hashes[full:]
        s.kv_len, s.mirrored = n, {i: min(m, n) for i, m in s.mirrored.items()}
        self.stats["rewinds"] += 1

    def _drop_kv(self, s: Session) -> None:
        # Tail first, so the LRU evicts leaves before the prefixes they depend on.
        for b in reversed(s.blocks):
            self.pool.release(b)
        s.blocks, s.hashes, s.kv_len, s.mirrored = [], [], 0, {}

    def _match_prefix(self, s: Session, protected: set[str]) -> None:
        bs, h, host = self.cfg.block_size, s.origin, self.pool.host
        found = []  # hashes, and their blocks unless they are in host memory
        while (len(found) + 1) * bs < len(s.tokens):  # keep >= 1 token to compute
            i = len(found) * bs
            h = chain_hash(h, s.tokens[i:i + bs])
            b = self.pool.acquire(h)
            if b is None and not (host and host.hold(h)):
                break
            found.append((h, b))
        away = [i for i, (_, b) in enumerate(found) if b is None]
        if away and not self._make_room(s, len(away), protected) and len(away) > self.pool.available:
            cut = away[self.pool.available]  # as far as there is room
            for h, b in reversed(found[cut:]):
                host.release(h) if b is None else self.pool.release(b)
            del found[cut:]
            s.parked = s.parked and not found
        for h, b in found:
            if b is None:
                b = self.pool.alloc()
                host.load(h, b)
                self.pool.publish(b, h)
                self.stats["host_hit_tokens"] += bs
            s.blocks.append(b)
            s.hashes.append(h)
        s.kv_len = len(s.blocks) * bs
        self.stats["prefix_hit_tokens"] += s.kv_len

    def _swap(self) -> None:
        """Makes the copies to and from host memory that were decided on. Has to come before whatever
        writes to the blocks given out since, and before whatever reads those brought back."""
        if self.pool.host:
            saves, loads = self.pool.host.take()
            if saves or loads:
                self.runner.swap(saves, loads)
                self.stats["host_saved_blocks"] += len(saves)

    def _advance(self, s: Session, n: int) -> None:
        s.kv_len += n
        self._publish(s)

    def _publish(self, s: Session) -> None:
        """Offer s's full blocks to other sessions, once their tokens are known."""
        bs = self.cfg.block_size
        while (len(s.hashes) + 1) * bs <= min(s.kv_len, len(s.tokens)):
            i = len(s.hashes)
            h = chain_hash(s.hashes[-1] if i else s.origin, s.tokens[i * bs:(i + 1) * bs])
            s.hashes.append(h)
            self.pool.publish(s.blocks[i], h)

    def _reserve(self, s: Session, upto: int, protected: set[str]) -> bool:
        """Grow s to hold ``upto`` tokens."""
        need = -(-upto // self.cfg.block_size) - len(s.blocks)
        if not self._make_room(s, need, protected):
            return False
        for _ in range(need):
            s.blocks.append(self.pool.alloc())
        return True

    def _make_room(self, s: Session, need: int, protected: set[str]) -> bool:
        """Have that many blocks available for s. Only responding sessions may reclaim others' KV."""
        while need > self.pool.available:
            if not s.params:
                s.parked = True
                return False
            victims = [v for v in self.sessions.values()
                       if v.blocks and v.sid != s.sid and v.sid not in protected and v.away is None]
            idle = [v for v in victims if not v.params]
            if idle:
                victim = min(idle, key=lambda v: v.last_used)
            elif victims:
                victim = max(victims, key=lambda v: v.order)
                if victim.order <= s.order:
                    return False  # only ever preempt what comes later, so the first progresses
            else:
                return False
            self._drop_kv(victim)
            victim.parked = not victim.params
            self.stats["evictions" if idle else "preemptions"] += 1
        return True

    # ---- data plane ----------------------------------------------------------------------

    def step(self) -> list[TokenEvent]:
        """Queue the next batches on the GPU, then collect the tokens of the previous step.

        Preparing a step while the one before it runs keeps the GPU busy. The price: a stop token
        is noticed one step late, and what was computed past it is thrown away.
        """
        for i in [i for i, (*_, arrived) in self.away.items() if arrived(False)]:
            self._return(i)
        if self.pace:
            self.busy = sum(s.params is not None for s in self.sessions.values())
            self.aim = self.pace.depth(self.busy)
            wait = self.aim or self.trace  # or else the draft model reads along with the main one
        else:
            wait = self.cfg.speculative
        if self.flight and (wait or
                            any(s.flying and s.params.needs_history for s in self.sessions.values())):
            self._land()  # the last token shapes the next distribution, or the next guess
        if len(self.away) < len(self.prefillers):
            self._delegate()
        start = time.perf_counter()
        batch = self._schedule()
        flight = self._launch(batch) if batch else None
        if flight:
            took = flight.began - start
            self.lead = max(took, self.lead + (took - self.lead) / 8)
        if self.flight:
            self._land()
            if flight:
                flight.began = max(flight.began, time.perf_counter())
        self.flight = flight
        return self._take_events()

    def slack(self) -> float:
        """Seconds until the next step has to be prepared to keep the GPU busy. Preparing it
        sooner gains nothing, and whoever speaks in the meantime would miss it."""
        if not self.flight:
            alone = self.away and not any(arrived(False) for *_, arrived in self.away.values()) and not any(
                s.runnable and s.away is None for s in self.sessions.values())
            return 3e-3 if alone else 0.0  # look again soon
        ends = self.flight.began + self.spans.get(self.flight.size, 0.0)
        return max(0.0, ends - 1.5 * self.lead - time.perf_counter())

    def _delegate(self) -> None:
        """Have the idle prefill GPUs read the longest waiting inputs."""
        waiting = [s for s in self.sessions.values() if s.runnable and not s.flying and s.away is None
                   and s.pending > self.cfg.local_prefill]
        waiting.sort(key=lambda s: s.order)
        idle = [i for i in range(len(self.prefillers)) if i not in self.away]
        # Whoever starts takes a fair share, rather than all there is.
        share = min(self.cfg.max_prefill, max(self.cfg.prefill_budget, -(-sum(s.pending for s in waiting) // len(idle))))
        protected = set()
        for i in idle:
            self._send_away(i, waiting, share, protected)

    def _send_away(self, i: int, waiting: list[Session], budget: int, protected: set[str]) -> None:
        batch = []
        for s in waiting:
            if s.away is not None:
                continue
            if s.kv_len == 0:
                self._match_prefix(s, protected)
            n = min(s.pending, budget)
            if not n or not s.runnable or not self._reserve(s, s.kv_len + n, protected):
                continue
            protected.add(s.sid)
            batch.append((s, n))
            budget -= n
        if not batch:
            return
        self._swap()
        bs, helper = self.cfg.block_size, self.prefillers[i]
        stale = {b for s, _ in batch for b in s.blocks[s.mirrored.get(i, 0) // bs:-(-s.kv_len // bs)]}
        fresh = [b for s, n in batch for b in s.blocks[s.kv_len // bs:-(-(s.kv_len + n) // bs)]]
        if stale:
            helper.fetch(sorted(stale))
        for s, n in batch:
            s.away = i
        if helper.remote:  # its tokens are sampled here, once it is done
            self.away[i] = None, batch, helper.start(self._inputs(batch)[0], fresh)
        else:
            with helper.active():
                flight = self._launch(batch, helper.runner)
            self.away[i] = flight, batch, helper.deliver(fresh)
        self.stats["prefill_tokens"] += sum(n for _, n in batch)
        self.stats["delegated_tokens"] += sum(n for _, n in batch)

    def _return(self, i: int) -> None:
        """Take over what a prefill GPU has read."""
        flight, batch, arrived = self.away.pop(i)
        arrived(True)
        flight = flight or self._launch(batch, self.prefillers[i])
        for s, n in batch:
            s.away = None
            self._advance(s, n)
            s.mirrored[i] = s.kv_len
        self._collect(flight)

    def _schedule(self) -> list[tuple[Session, int]]:
        """Pick (session, tokens to process) for one forward pass, with KV space reserved: whoever
        is answering, plus a bounded amount of prefill."""
        cfg = self.cfg
        decode, prefill = [], []
        for s in self.sessions.values():
            if s.away is not None:
                continue
            if s.params:
                if s.flying and (s.produced + s.flying >= s.params.max_tokens or s.length >= cfg.max_len):
                    continue  # the token in flight is the last one
                if not s.pending:
                    self._rewind(s, len(s.tokens) - 1)
            if not s.runnable:
                continue
            if s.kv_len == 0:
                self._match_prefix(s, set())
            if self.prefillers and s.pending > cfg.local_prefill:
                continue
            (decode if s.params and s.pending == 1 else prefill).append(s)
        # With equal priority those who already speak come first. A more important newcomer has to come
        # before them, or else it would find all memory taken by this very step, every time.
        line = [(s.order[:2], reading, s.last_used, s) for reading, group in enumerate((decode, prefill)) for s in group]
        line.sort(key=lambda x: x[:3])

        protected: set[str] = set()
        batches: tuple[list, list] = [], []
        waiting = sum(s.params is not None for s in prefill)
        # Many small prefill steps would interrupt those who listen more often, and end no sooner.
        budget = cfg.prefill_budget
        if waiting * 4 >= len(decode):
            budget = max(budget, min(budget * waiting, cfg.max_prefill))
        for *_, reading, _, s in line:
            n = min(s.pending, budget) if reading else 1
            # An earlier _reserve in this step may have taken this session's blocks.
            if not n or len(batches[reading]) == cfg.max_batch or not s.runnable or (not reading and s.pending != 1):
                continue
            if not self._reserve(s, s.kv_len + n, protected):
                continue
            protected.add(s.sid)
            batches[reading].append((s, n))
            if reading:
                budget -= n
        batch = batches[0] + batches[1]
        if cfg.speculative:
            batch = self._look_ahead(batch, protected) if cfg.draft_model else self._guess(batch, protected)
        if batch:
            decoding = sum(s.params is not None and s.pending == 1 for s, _ in batch)
            self.stats["decode_tokens"] += decoding
            self.stats["prefill_tokens"] += sum(n - len(s.guess) for s, n in batch) - decoding
            return batch
        # Nothing fits even after reclaiming: fail the oldest request instead of spinning. With a
        # step in flight, wait for it first; it may free some space.
        stuck = [s for s in self.sessions.values() if s.params and s.runnable]
        if stuck and not self.flight and not self.away:
            s = min(stuck, key=lambda s: s.order)
            self._end(s)
            self._drop_kv(s)
            self.events.append(TokenEvent(s.sid, s.tag, None, len(s.tokens), "overloaded"))
        return []

    def _guess(self, batch, protected):
        """Let sessions that repeat themselves decode several tokens at once: whatever followed the
        last few tokens earlier in the log is computed along, and kept as far as it proves right."""
        room = self.cfg.max_batch - len(batch)
        for i, (s, n) in enumerate(batch):
            s.guess = []
            if not s.params or n != 1 or s.pending != 1 or s.params.needs_history:
                continue
            most = min(s.reach, room, s.params.max_tokens - s.produced - 1, self.cfg.max_len - s.length - 1)
            guess = s.continuation(most)
            if s.draft and s.draft[0] == len(s.tokens) and guess[:1] != [s.draft[1]]:
                guess = [s.draft[1]][:max(0, most)]
            spare = len(guess) <= self.pool.available * self.cfg.block_size  # not worth evicting for
            if guess and spare and self._reserve(s, s.kv_len + 1 + len(guess), protected):
                s.guess, room = guess, room - len(guess)
                batch[i] = s, 1 + len(guess)
                self.stats["guessed_tokens"] += len(guess)
        return batch

    def _look_ahead(self, batch, protected):
        """The draft model's guesses for whoever is answering. They stay on the GPU; a session's guess
        list holds their places, as -1 - index."""
        cfg, bs = self.cfg, self.cfg.block_size
        ran, self.trace, self.guesses = self.trace, [], None
        known = {s.sid for s, *_ in ran}
        answering = [s for s, n in batch if s.params and n == s.pending == 1 and not s.params.needs_history and s.sid in known]
        for s, _ in batch:
            s.guess = []
        room, depth, aim = 4 * cfg.max_batch - len(batch), {}, self.aim
        for s in answering:
            most = min(aim, room // len(answering), s.params.max_tokens - s.produced - 1, cfg.max_len - s.length - 1)
            spare = most * len(answering) <= self.pool.available * bs  # not worth evicting for
            if most > 0 and spare and self._reserve(s, s.kv_len + 1 + most, protected):
                depth[s.sid] = most
        self.paced = (self.busy, aim) if len(batch) == len(answering) else None
        if not aim and not ran:  # nothing to wait for
            only = all(s.params and n == s.pending == 1 for s, n in batch)
            self.paced = (self.busy, 0) if only and self.flight else None
            return batch
        # First what the last batch computed, as far as it held true, so that no keys are missing.
        rows = []
        for s, a, n, at in ran:
            end = min(a + n, s.kv_len, len(s.tokens) - 1)
            if self.sessions.get(s.sid) is s and end > a:
                rows.append((s, a, end, at))
            if end != len(s.tokens) - 1:
                depth.pop(s.sid, None)
        if not rows:
            return batch
        if any(depth.get(s.sid, 0) != aim for s in answering):
            self.paced = None  # tells nothing about the time that takes
        rows.sort(key=lambda r: -depth.get(r[0].sid, 0))
        ahead = [s for s, *_ in rows if s.sid in depth]

        def tensors(*columns):
            return [torch.tensor(x, dtype=kind) for x, kind in columns]

        def slots(s, places):
            return [s.blocks[p // bs] * bs + p % bs for p in places]

        passes = [tensors(
            ([at + p - a for s, a, end, at in rows for p in range(a, end)], torch.int64),
            ([t for s, a, end, _ in rows for t in s.tokens[a + 1:end + 1]], torch.int64),
            ([p for _, a, end, _ in rows for p in range(a, end)], torch.int32),
            ([x for s, a, end, _ in rows for x in slots(s, range(a, end))], torch.int64),
            ([end - a for _, a, end, _ in rows], torch.int32),
            ([b for s, _, end, _ in rows for b in s.blocks[:-(-end // bs)]], torch.int32))]
        for i in range(1, max(depth.values(), default=1)):
            more = [(s, s.kv_len - 1 + i) for s in ahead if depth[s.sid] > i]
            passes.append(tensors(([p for _, p in more], torch.int32), ([x for s, p in more for x in slots(s, [p])], torch.int64),
                                  ([b for s, p in more for b in s.blocks[:p // bs + 1]], torch.int32)))
        self._swap()
        self.guesses = self.runner.speculate(passes, len(ahead)).flatten()
        if not ahead:
            self.guesses = None
        for i, s in enumerate(ahead):
            s.guess = [-1 - i * len(passes) - j for j in range(depth[s.sid])]
            self.stats["guessed_tokens"] += len(s.guess)
        return [(s, n + len(s.guess)) for s, n in batch]

    def _follow(self, batch) -> bool:
        """Has the draft model read a batch right after the main one."""
        bs, row, at = self.cfg.block_size, 0, 0
        source, following, pos, slots, lens, blocks = [], [], [], [], [], []
        for s, n in batch:
            a = s.kv_len
            known = s.tokens[a + 1:a + n + 1]
            if s.params and n == s.pending:
                known.append(-1 - row)  # what this batch will say
                row += 1
            if known:
                end = a + len(known)
                source += range(at, at + len(known))
                following += known
                pos += range(a, end)
                slots += [s.blocks[p // bs] * bs + p % bs for p in range(a, end)]
                lens.append(len(known))
                blocks += s.blocks[:-(-end // bs)]
            at += n
        if not row:
            return False
        i32, i64 = torch.int32, torch.int64
        self.runner.follow(*(torch.tensor(x, dtype=t) for x, t in (
            (source, i64), (following, i64), (pos, i32), (slots, i64), (lens, i32), (blocks, i32))))
        return True

    def _launch(self, batch, runner=None) -> Flight:
        """Runs a batch, on the second GPU if that is given as runner."""
        delegated, runner = runner is not None, runner or self.runner
        if not delegated:
            self._swap()
        follow = self.pace and not self.aim and self._follow(batch)
        logits = self._forward(batch, runner)
        # Every guessed token is a row of its own; the others have one row per session.
        ready, owners, rows, i = [], [], [], 0
        for s, n in batch:
            if s.params and n - len(s.guess) == s.pending:
                for j, guess in enumerate((*s.guess, None)):
                    ready.append(i + j)
                    owners.append((s, s.epoch, guess))
                    rows.append((s.params, s.state, s.tokens, s.flying + j))
            i += 1 + len(s.guess)
        ids, lp = logits[:0, 0], None  # reading only: nothing to collect, but it marks the end
        if ready:
            if len(ready) < len(logits):
                logits = logits[upload(ready, logits.device)]
            ids, lp = sample(logits, rows)
        extras = list(lp or ())
        if follow:
            runner.followed(ids)
        elif self.pace:
            at = 0
            for s, n in batch:
                self.trace.append((s, s.kv_len, n, at))
                at += n
            if self.guesses is not None:
                extras.append(self.guesses)
        if runner.model.mtp:
            # Rows that end inside the log are followed by a token that is known already.
            known = [t for s, n in batch for t in (
                [0] * n if s.guess else s.tokens[s.kv_len + n:s.kv_len + n + 1] or [0])]
            following = upload(known, ids.device, torch.int32)
            if ready:
                following[upload(ready, ids.device)] = ids.int()
            drafts = runner.draft(following)
            if ready:
                extras.insert(0, drafts[upload(ready, ids.device)])
        for s, n in batch if not delegated else ():
            self._advance(s, n)
        for s, _, _ in owners:
            s.flying += 1
        self.stats["steps"] += 1
        if self.cfg.spare_experts is not None and (layer := self.stats["steps"] % self.cfg.balance_every) <= self.runner.model.cfg.num_layers:
            self.runner.balance(layer)  # one layer per step, to hold up answers for less long at a time
        extra = sum(n for _, n in batch) - i
        return Flight(owners, ids, download([ids, *extras]),
                      {s.sid: i for i, (s, _, _) in enumerate(owners)},
                      (-1 if delegated else i.bit_length(), -(-extra // 64)), time.perf_counter(), self.guesses is not None, self.paced)

    def _land(self) -> None:
        """Wait for the step in flight and append its tokens."""
        f, self.flight = self.flight, None
        if f:
            self._collect(f)

    def _collect(self, f: Flight) -> None:
        start = time.perf_counter()
        chosen, *lp = [x.tolist() for x in f.arrived()]  # the only point that waits for the GPU
        drafts = lp.pop(0) if self.runner.model.mtp and lp else None
        guesses = lp.pop() if f.drafted else None
        now = time.perf_counter()
        if f.paced and self.ended:
            self.pace.took(*f.paced, now - self.ended)
        self.ended = now if f.paced else 0.0
        # Expecting too long a step leaves the GPU idle, so follow drops at once and rises slowly.
        # A step that was over before we looked was shorter than thought, by an unknown amount.
        known, span = self.spans.get(f.size), now - f.began
        if now - start < 1e-4:
            self.spans[f.size] = 0.9 * min(known or 0.0, span)
        else:
            self.spans[f.size] = min(span, known + (span - known) / 8) if known else span
        for i, (s, epoch, guess) in enumerate(f.owners):
            if s.epoch != epoch or not s.flying:
                continue  # stopped, or a guess before this one was wrong
            if guess is not None and guess < 0:
                guess = guesses[-1 - guess]
            if f.drafted and guess is not None:
                self.pace.guessed(len(s.guess) + 1 - s.flying, guess == chosen[i])
            if guess is not None and guess != chosen[i]:
                self._rewind(s, len(s.tokens))  # forget the keys of what was not said
                s.flying = 1
            n = s.params.logprobs
            ev = self._accept(s, chosen[i])
            if n is not None:
                value, top, ids = (x[i] for x in lp)
                ev.logprob, ev.top = value, list(zip(ids, top))[:n]
            self.events.append(ev)
            if drafts:
                s.draft = len(s.tokens), drafts[i]
            if s.guess:
                self.stats["confirmed_tokens"] += guess == chosen[i]
                if not s.flying:  # guess further while it works
                    s.reach = min(2 * s.reach, self.cfg.speculative) if guess is None else max(1, s.reach // 2)
                    self._rewind(s, len(s.tokens))
                    s.guess = []

    def _accept(self, s: Session, tok: int) -> TokenEvent:
        p = s.params
        s.tokens.append(tok)
        s.flying -= 1
        s.state.accept(tok)
        s.produced += 1
        self._publish(s)
        finish = None
        if tok in p.stop_ids and not p.ignore_eos:
            finish = "stop"
        elif s.produced >= p.max_tokens or len(s.tokens) >= self.cfg.max_len:
            finish = "length"
        if finish:
            self._end(s)
        return TokenEvent(s.sid, s.tag, tok, len(s.tokens), finish)

    def _forward(self, batch, runner):
        inputs, carried = self._inputs(batch)
        return runner.run(inputs, None if not carried else self.flight.ids if self.guesses is None else self.guesses)

    def _inputs(self, batch):
        """The batch as tensors, and whether some of its tokens are still on the GPU."""
        bs = self.cfg.block_size
        tokens, pos, slots, blocks = [], [], [], []
        carried = False
        lens = []
        for s, n in batch:
            a, end = s.kv_len, s.kv_len + n
            if s.guess:  # keys are written before they are read, so one step can chain rows
                tokens += [s.tokens[a], *s.guess]
                lens += [1] * n
                for stop in range(a + 1, end):
                    blocks += s.blocks[:-(-stop // bs)]
            else:
                tokens += s.tokens[a:end]
                lens.append(n)
                if end > len(s.tokens):  # still on the GPU, see model._fill
                    tokens.append(-1 - self.flight.index[s.sid])
                    carried = True
            pos += range(a, end)
            slots += [s.blocks[p // bs] * bs + p % bs for p in range(a, end)]
            blocks += s.blocks[:-(-end // bs)]
            carried = carried or bool(s.guess) and s.guess[0] < 0
        return [torch.tensor(x, dtype=kind) for x, kind in (
            (tokens, torch.int32), (pos, torch.int32), (slots, torch.int64),
            (lens, torch.int32), (blocks, torch.int32),
            *([([s.adapter for s, n in batch for _ in range(n)], torch.int32)] if self.cfg.lora else []))], carried


class EngineLoop:
    """Applies queued commands at step boundaries. Runs in the engine process."""

    def __init__(self, engine: Engine, recv, send):
        self.engine, self.recv, self.send = engine, recv, send
        self.inbox: deque = deque()

    def run(self) -> None:
        while True:
            # Take everything that has arrived; block only if there is nothing else to do. While a
            # step runs, wait a little for more. Polling rounds up to milliseconds, hence the 1.
            wait = 0 if self.inbox else max(0, self.engine.slack() - 1e-3) if self.engine.has_work else None
            while self.recv.poll(wait):
                self.inbox.extend(self.recv.recv())
                wait = 0
            events = []
            while self.inbox:
                op, *args = self.inbox.popleft()
                if op == "shutdown":
                    return
                if op == "stats":
                    pool = self.engine.pool
                    self.send.send(("stats", args[0], dict(
                        self.engine.stats, sessions=len(self.engine.sessions),
                        kv_blocks_total=pool.num_blocks - 1,
                        kv_blocks_in_use=pool.num_blocks - 1 - pool.available,
                        kv_blocks_cached=len(pool.lru))))
                    continue
                try:
                    events += getattr(self.engine, op)(*args) or []
                except (KeyError, ValueError) as err:  # bad command: report, keep serving
                    events.append(TokenEvent(args[0], None, None, 0, f"error: {err}"))
            if self.engine.slack() < 2e-3:
                events += self.engine.step()
            if events:
                self.send.send(("events", events))
