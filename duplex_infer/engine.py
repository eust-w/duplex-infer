"""Full-duplex engine core.

A session is an editable token log plus a watermark, ``kv_len``: tokens below it have valid KV
entries, tokens at or above it are pending. Every duplex behaviour is an edit of that log,
applied atomically between two forward passes. The scheduler only ever moves the watermark
towards the end of the log, whatever caused the gap (new speech, a splice, a rollback,
a preemption).
"""
from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import torch

from .disk import Catalog
from .store import Shared
from .eagle import Pace, read_draft_config
from .kv import BlockPool, HostCache, chain_hash
from .lora import fingerprint
from .model import Model, Runner, read_config
from .ops import download, upload
from .parallel import ParallelRunner, Prefiller, RemotePrefiller, apart, close, command, load
from .recurrent import States
from .sampling import Grammars, SampleState, SamplingParams, sample
from .vision import INDEX, MARK, Gallery, Picture, View, digest, places

log = logging.getLogger("duplex_infer")


@dataclass
class EngineConfig:
    max_len: int = 8192
    block_size: int = 16
    num_blocks: int | None = None  # default: derived from kv_memory_gb
    kv_memory_gb: float = 8.0  # per GPU
    num_states: int | None = None  # for models with recurrent layers, how many of their states to keep; default: half of that memory
    host_kv_gb: float = 0.0  # host memory per GPU, for blocks that no longer fit on it
    disk_kv: str | None = None  # a directory for keys that no longer fit there either, and for after a restart; or tcp://host:port,... for stores
    disk_kv_gb: float = 100.0  # how much to keep there
    max_batch: int = 128
    prefill_budget: int = 2048  # prefill tokens per step; bounds the stall seen by decoders...
    max_prefill: int = 32768  # ...and grows up to this when many wait
    waves: int = 3  # steps in which those who came at once are read; 0: as many as prefill_budget for each of them takes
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
    lora_slots: int = 0  # how many more can be loaded while the engine runs...
    lora_rank: int = 16  # ...up to this rank
    speculative: int = 0  # most tokens to guess ahead per step, from the session's text or an MTP layer; 0 = off
    draft_model: str | None = None  # directory of an EAGLE-3 model that does the guessing instead
    sleep: bool = False  # allow GPU memory to be given back for a while, see refresh.py
    image_tokens: int = 16384  # how many tokens' worth of encoded images each GPU keeps at hand, for models that see any


@dataclass
class Edit:
    """One atomic change to a session, applied in field order.

    keep: truncate the log to this index, or to ``(mark, offset)``.
    instead: take the last token off the log if it is one of these.
    close: append this token unless the log already ends with it.
    append / mark / tail: append tokens, name the resulting position, append more tokens.
    generate: start a response with these params, ``False`` stops, ``None`` leaves it running.
    tag: attached to every event of the response started here.
    pictures: those among the tokens that the session has not had before, see vision.py.
    """
    keep: int | tuple[str, int] | None = None
    instead: tuple[int, ...] = ()
    close: int | None = None
    append: list[int] = field(default_factory=list)
    mark: str | None = None
    tail: list[int] = field(default_factory=list)
    generate: SamplingParams | bool | None = None
    tag: str | None = None
    pictures: list[Picture] = field(default_factory=list)


@dataclass
class TokenEvent:
    sid: str
    tag: str | None
    token: int | None
    end: int  # log length including this token; pass it as Edit.keep to roll back to here
    finish: str | None = None  # stop | length | aborted | overloaded | error: <reason>
    logprob: float | None = None
    top: list[tuple[int, float]] | None = None  # most likely alternatives
    cached: int | None = None  # with the first token of an answer: how much of the input was known already
    values: list[float] | None = None  # log-probabilities of SamplingParams.labels, the scores of classes, or the hidden state
    prompt: list[tuple[float, list[tuple[int, float]]]] | None = None  # logprob and top of the input from its second token on


@dataclass
class Session:
    sid: str
    tokens: list[int] = field(default_factory=list)
    kv_len: int = 0
    blocks: list[int] = field(default_factory=list)
    hashes: list[bytes] = field(default_factory=list)
    chain: list[bytes] = field(default_factory=list)  # hashes of the log, as far as they were needed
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
    adapter: int = 0  # 1 + the slot of a LoRA adapter; 0 is the base model
    sought: bool = False  # whether the disk was asked for its keys since it lost them
    fetching: bool = False  # they are on the way from there
    origin: bytes = b""  # start of the hash chain. Keys computed with different adapters must never be mixed up
    mirrored: dict[int, int] = field(default_factory=dict)  # up to where the prefill GPUs have the keys too
    away: int | None = None  # the prefill GPU reading it
    cached: int = 0  # tokens whose keys were known when it came in
    prompt: int = 0  # how long the log was when the answer was asked for
    values: list[float] | None = field(default=None, repr=False)  # on the way to an event
    scored: dict[int, tuple] = field(default_factory=dict, repr=False)  # place in the prompt -> logprob and alternatives
    pictures: dict[bytes, Picture] = field(default_factory=dict, repr=False)  # all that it was ever given
    views: list[View] = field(default_factory=list, repr=False)  # those in the log, in order
    cell: int = 0  # where the state at kv_len is, for models that have one; see recurrent.py
    target: int = 0  # and where the step being prepared will leave the next
    kept: dict[int, int] = field(default_factory=dict)  # length -> cell of a state to be offered to others once the log is known up to there
    parked: bool = False  # idle and evicted: stay off the GPU until the next edit

    @property
    def length(self) -> int:
        return len(self.tokens) + self.flying

    @property
    def pending(self) -> int:
        return self.length - self.kv_len

    @property
    def unscored(self) -> bool:
        """Whether every token has to be computed, even if its keys are known."""
        return self.params is not None and self.params.prompt_logprobs is not None and len(self.scored) < self.prompt - 1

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
            if out[-1] >= MARK:  # a picture, which nobody says
                return out[:-1]
        return out

    @property
    def runnable(self) -> bool:
        # While idle, a lone token (the last of an answer, say) can wait and join whatever is next.
        return not self.fetching and (self.params is not None or (self.pending > 1 and not self.parked))


@dataclass
class Flight:
    """Tokens a running step will produce: who gets them, and where they are."""
    owners: list[tuple[Session, int, int | None]]  # with the epoch, and the guess to be confirmed
    ids: torch.Tensor
    arrived: Callable[[], list[torch.Tensor]]  # waits; ids, and if wanted values, top values, top ids
    index: dict[str, int]  # session -> row in ids
    size: tuple[int, int]  # steps of the same size take about as long
    began: float  # when the GPU started on it
    extras: list = field(default_factory=list)  # functions that take in what else was asked for
    drafted: bool = False  # the draft model's guesses arrive as well
    paced: tuple[int, int] | None = None  # how many sessions made how many guesses each, if all did the same


class Engine:
    WORTH = 128  # tokens to read that justify fetching a session from host memory before it has to answer
    FAR = 64  # tokens that justify a way to the disk
    GROW = 4  # blocks to leave free for each answer under way
    SCORED = 512  # input tokens per step whose probabilities are wanted; each takes a row of logits
    LOOK = 4096  # tokens' worth of images to encode per step, or one image if that is more
    TURN = 32  # tokens, which take longer to listen to than others need for theirs

    def __init__(self, runner: Runner | ParallelRunner, cfg: EngineConfig, num_blocks: int):
        self.cfg, self.runner = cfg, runner
        self.pool = BlockPool(num_blocks)
        self.cells = BlockPool(cfg.num_states) if runner.model.states else None
        if runner.host_slots:
            self.pool.host = HostCache(runner.host_slots)
        self.wave = self.crowd = 0  # tokens to read per step while many wait, and how many those many had left
        self.disk: Catalog | Shared | None = None
        self.fetching: dict[int, tuple[list[Session], list[int], list[bytes]]] = {}  # ticket -> for whom, slots in host memory, and what comes there
        self.tickets = 0
        self.sessions: dict[str, Session] = {}
        self.stats = Counter()
        self.latest = 0.0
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
        self.paused = False
        self.away_memory: set[str] = set()  # what was given back: weights, kv_cache
        self.blank = False  # the weights were given up, or changed in part
        self.fresh: set[str] = set()  # which of them were sent since
        self.version = "default"  # of the weights
        self._grammars: Grammars | None = None
        self.adapters = {name: (i, fingerprint(path)) for i, (name, path) in enumerate(cfg.lora.items())}  # name -> slot, and what is there
        self.galleries: dict[int | None, Gallery] = {}  # of each set for prefill, and None: of the GPUs that answer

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
        if mc.states:
            if cfg.speculative or cfg.prefill_gpu or cfg.host_kv_gb or cfg.disk_kv or cfg.lora or cfg.lora_slots or cfg.sleep:
                raise ValueError("recurrent layers do not go with guessing ahead, GPUs for prefill, keys off the GPU, adapters or sleep")
            size = States.bytes_per_cell(mc, cfg.dtype, tp)
            if not cfg.num_states:
                cfg = replace(cfg, num_states=int(cfg.kv_memory_gb * 2**29 // size))
                cfg.kv_memory_gb -= cfg.num_states * size / 2**30
            if cfg.num_states < 8:
                raise ValueError(f"kv_memory_gb leaves room for {cfg.num_states} recurrent states, and at least 8 are needed")
        n = cfg.num_blocks or int(cfg.kv_memory_gb * 2**30 // Model.kv_bytes_per_block(mc, cfg.block_size, cfg.dtype, tp, extra))
        if cfg.spare_experts is not None and not (cfg.expert_parallel and tp > 1 and mc.is_moe(mc.num_layers - 1)):
            raise ValueError("balancing experts needs a mixture of experts and expert_parallel on several GPUs")
        if cfg.sleep and torch.device(cfg.device).type not in ("cuda", "cpu"):
            raise ValueError(f"memory cannot be given back for a while on {cfg.device}")
        if mc.sees and (cfg.draft_model or cfg.random_weights):
            raise ValueError("models that see images or hear can be used neither with a draft model nor with random weights")
        runner, helpers = load(model_dir, cfg, n)
        engine = cls(runner, cfg, n)
        engine.model_dir, engine.prefillers = model_dir, helpers
        if cfg.disk_kv:
            if not runner.shelf:
                raise ValueError("keys on disk need some host memory to pass through; see host_kv_gb")
            engine._catalog()
        if mc.sees:
            engine.galleries = {i: Gallery(cfg.image_tokens) for i in (None, *range(len(helpers)))}
        engine._rehearse()
        return engine

    def _rehearse(self) -> None:
        """NCCL connects two GPUs when they first talk, which can take a second. Have each set for
        prefill read one token, in a block that nobody uses yet, before there are any requests."""
        one = [torch.tensor([x], dtype=kind) for x, kind in (
            (0, torch.int32), (0, torch.int32), (0, torch.int64), (1, torch.int32), (0, torch.int32))]
        one += [torch.zeros(1, dtype=torch.int32)] * (3 * self.runner.model.cfg.directions + bool(self.cfg.lora or self.cfg.lora_slots))
        if self.runner.model.cfg.together:
            one.append(torch.zeros(0, 3, dtype=torch.int32))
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
        if self.disk:
            self._swap()
        close(self.runner, self.prefillers)

    def _catalog(self) -> None:
        """Looks at what is on disk for the weights in use."""
        shelf, ranks = self.runner.shelf, self.cfg.tensor_parallel
        self.disk = self.pool.lasting = shelf.catalog(ranks, self.cfg.disk_kv_gb * 2**30) if shelf.directory else None

    def _seek(self, s: Session, known: int) -> bool:
        """Has keys brought from disk that follow the first ``known`` blocks, if that is worth it."""
        s.sought, bs = True, self.cfg.block_size
        end = min((len(s.tokens) - 1) // bs, known + self.pool.host.slots // 2)
        if (end - known) * bs < self.FAR:
            return False
        for i in range(len(s.chain), end):
            s.chain.append(chain_hash(s.chain[-1] if i else s.origin, s.tokens[i * bs:(i + 1) * bs]))
        for others, _, coming in self.fetching.values():
            if s.chain[known] in coming:  # wait for the same, and then look again
                others.append(s)
                s.sought, s.fetching = False, True
                return True
        names = s.chain[known:end]
        names = names[:self.disk.first(names)]
        slots = self.pool.host.reserve(len(names)) if len(names) * bs >= self.FAR else []
        if not slots:
            return False
        self.tickets += 1
        self.runner.fetch(self.tickets, list(zip(slots, names)))
        self.fetching[self.tickets] = [s], slots, names
        s.fetching = True
        return True

    def _arrive(self, ticket: int) -> None:
        sessions, slots, names = self.fetching.pop(ticket)
        for s in sessions:
            s.fetching = False
        try:
            command(self.runner, [], "arrived", ticket)
        except ValueError as e:
            log.warning("keys on disk cannot be used: %s", e)
            self.pool.host.fill(slots, names, False)
            for h in names:
                self.disk.drop(h)
            return
        self.pool.host.fill(slots, names, True)
        self.stats["disk_hit_tokens"] += len(names) * self.cfg.block_size

    def _matcher(self, p: SamplingParams):
        if not p.grammar:
            return None
        if self._grammars is None:
            self._grammars = Grammars(self.model_dir,
                                      self.runner.model.cfg.vocab_size, p.stop_ids)
        return self._grammars.matcher(p.grammar)

    # ---- control plane -------------------------------------------------------------------

    def _now(self) -> float:
        """Never the same twice, for nobody could make way among equals."""
        self.latest = max(time.monotonic(), self.latest + 1e-6)
        return self.latest

    def open(self, sid: str, adapter: str | None = None) -> None:
        if sid in self.sessions:
            raise KeyError(f"session {sid} already open")
        if adapter and adapter not in self.adapters:
            raise ValueError(f"there is no adapter {adapter!r}")
        slot, origin = self.adapters[adapter] if adapter else (-1, b"")
        self.sessions[sid] = Session(sid, last_used=self._now(), adapter=1 + slot, origin=origin)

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
        if e.generate and e.generate.classify and self.runner.model.score is None:
            raise ValueError("this model does not classify")
        state = SampleState(e.generate, self._matcher(e.generate)) if e.generate else None
        known = {**s.pictures, **{p.digest: p for p in e.pictures}} if e.pictures else s.pictures
        found = [self._pictures(part, known) for part in (e.append, e.tail)]
        s.last_used, s.parked, s.pictures = self._now(), False, known
        if e.keep is not None:
            keep = e.keep if isinstance(e.keep, int) else s.marks[e.keep[0]] + e.keep[1]
            self._truncate(s, keep)
        base = len(s.tokens)
        if e.instead and s.tokens and s.tokens[-1] in e.instead:
            self._truncate(s, len(s.tokens) - 1)
            base = len(s.tokens)
        if e.close is not None and (not s.tokens or s.tokens[-1] != e.close):
            s.tokens.append(e.close)
        self._hang(s, found[0])
        s.tokens.extend(e.append)
        if e.mark is not None:
            s.marks[e.mark] = len(s.tokens)
        self._hang(s, found[1])
        s.tokens.extend(e.tail)
        if e.generate is False:
            self._end(s)
        elif e.generate is not None:
            s.params, s.state, s.tag, s.produced = e.generate, state, e.tag, 0
            s.prompt, s.scored = len(s.tokens), {}
        if len(s.tokens) >= self.cfg.max_len:
            self._truncate(s, base)
            self._end(s)
            self.events.append(TokenEvent(sid, e.tag or s.tag, None, base, "error: context is full"))
        return self._take_events()

    def _pictures(self, tokens: list[int], known: dict[bytes, Picture]) -> list[tuple[int, Picture]]:
        """The pictures among tokens, and where they start."""
        out, i = [], 0
        if not tokens or max(tokens) < MARK:
            return out
        while i < len(tokens):
            if tokens[i] < MARK:
                i += 1
                continue
            p = known.get(digest(tokens[i]))
            if p is None or not self.galleries or tokens[i] & INDEX or tokens[i:i + len(p)] != p.tokens:
                raise ValueError("tokens of an image that is not there")
            if len(p) > self.cfg.image_tokens:
                raise ValueError(f"an image takes {len(p)} tokens, and there is room for {self.cfg.image_tokens}")
            out.append((i, p))
            i += len(p)
        return out

    @staticmethod
    def _hang(s: Session, found) -> None:
        """Notes the pictures among the tokens that are about to be added."""
        for i, p in found:
            shift = s.views[-1].shift if s.views else 0
            s.views.append(View(len(s.tokens) + i, p, shift + p.shift))

    def _look(self, s: Session, n: int, shown: dict[bytes, Picture], gallery: Gallery | None) -> int:
        """How many of the next n tokens can be computed in a step that shows these pictures already. Adds theirs."""
        end = s.kv_len + n
        for v in s.views:
            if v.end <= s.kv_len or v.start >= end or v.picture.digest in shown:
                continue
            room = gallery.size - sum(map(len, shown.values()))
            new = sum(len(p) for d, p in shown.items() if d not in gallery.places)
            if len(v.picture) > room or new and v.picture.digest not in gallery.places and new + len(v.picture) > self.LOOK:
                return max(0, v.start - s.kv_len)
            shown[v.picture.digest] = v.picture
        if n and self.runner.model.cfg.together:  # no step may end inside a picture
            end = s.kv_len + n
            for v in s.views:
                if v.start < end < v.end:
                    return v.start - s.kv_len if v.start > s.kv_len else v.end - s.kv_len
        return n

    def _show(self, batch, gallery: Gallery | None, runner) -> None:
        """Has pictures encoded that a batch needs and that the GPU does not have at hand."""
        shown = {v.picture.digest: v.picture for s, n in batch for v in s.views if v.start < s.kv_len + n and v.end > s.kv_len}
        if shown and (new := gallery.hang(list(shown.values()))):
            runner.see([(p.pixels, at) for p, at in new])
            self.stats["encoded_images"] += len(new)

    def _take_events(self) -> list[TokenEvent]:
        events, self.events = self.events, []
        return events

    def _end(self, s: Session) -> None:
        s.params, s.flying = None, 0
        s.epoch += 1

    # ---- weights and memory --------------------------------------------------------------

    @property
    def held(self) -> bool:
        """Whether nothing can be computed for now. Sessions stay, take edits, and go on afterwards."""
        return self.paused or self.blank or bool(self.away_memory) or bool(self.runner.model.arrived)

    def _settle(self) -> None:
        for ticket in list(self.fetching):
            self._arrive(ticket)
        for i in list(self.away):
            self._return(i)
        self._land()
        self.trace, self.guesses = [], None
        self._swap()

    def _forget_keys(self) -> None:
        """Sessions keep their logs, so whatever is still wanted is computed again."""
        for s in self.sessions.values():
            self._drop_kv(s)
            s.draft = None
        self.pool.clear()
        if self.cells:
            self.cells.clear()
        for gallery in self.galleries.values():
            gallery.clear()

    def about(self) -> dict:
        return {"weight_version": self.version, "is_paused": self.paused, "is_sleeping": bool(self.away_memory),
                "gpus": self.cfg.tensor_parallel,
                "waits_for_weights": self.blank or bool(self.runner.model.arrived)}

    def flush_cache(self) -> dict:
        self._settle()
        self.pool.forget_cached()
        if self.cells:
            self.cells.forget_cached()
        if self.pool.host:
            self.pool.host = HostCache(self.pool.host.slots)
        return {"message": "Cache flushed."}

    def abort(self, prefix: str = "", everything: bool = False) -> dict:
        """Ends the answers of all sessions, or of those whose names begin like that."""
        self._settle()
        chosen = [s for s in self.sessions.values() if s.params and (everything or prefix and s.sid.startswith(prefix))]
        for s in chosen:
            self._end(s)
            self.events.append(TokenEvent(s.sid, s.tag, None, len(s.tokens), "aborted"))
        return {"message": f"Aborted {len(chosen)} answers."}

    def pause(self, mode: str = "abort") -> dict:
        if mode not in ("abort", "in_place", "retract"):
            raise ValueError(f"unknown mode {mode!r}")
        self._settle()
        if mode == "abort":
            self.abort(everything=True)
        elif mode == "retract":
            self._forget_keys()
        self.paused = True
        return {"message": "Generation paused successfully.", "status": "ok"}

    def proceed(self) -> dict:
        self.paused = False
        return {"message": "Generation continued successfully.", "status": "ok"}

    def _tags(self, tags) -> list[str]:
        if not self.cfg.sleep:
            raise ValueError("start the server with --enable-sleep for this")
        tags = list(dict.fromkeys(tags or ("weights", "kv_cache")))
        if unknown := [t for t in tags if t not in ("weights", "kv_cache")]:
            raise ValueError(f"unknown tags {unknown}; there are weights and kv_cache")
        return tags

    def release(self, tags=None, keep: bool = True) -> dict:
        """Gives back GPU memory. keep: leave a copy of the weights in host memory, or else they have to be sent anew."""
        tags = [t for t in self._tags(tags) if t not in self.away_memory]
        self._settle()
        if "kv_cache" in tags:
            self._forget_keys()
        self.away_memory |= set(tags)
        if "weights" in tags and not keep:
            self.blank, self.fresh = True, set()
        if tags:
            command(self.runner, self.prefillers, "release", tags, keep)
        return {"message": f"Released {', '.join(tags) or 'nothing more'}."}

    def restore(self, tags=None) -> dict:
        tags = [t for t in self._tags(tags) if t in self.away_memory]
        if tags:
            command(self.runner, self.prefillers, "restore", tags)
        self.away_memory -= set(tags)
        return {"message": f"Restored {', '.join(tags) or 'nothing more'}." + " The weights have yet to be sent." * self.blank}

    def _renew(self, version: str | None, abort: bool, change: Callable[[], None], path: str | None = None) -> int:
        """Changes weights, to those at path if they are from there. Returns how many answers go on with the new ones."""
        self._settle()
        if abort:
            self.abort(everything=True)
        self._forget_keys()  # computed with the old ones
        if self.pool.host:
            self.pool.host = HostCache(self.pool.host.slots)
        was, self.blank = self.blank, True
        try:
            if self.cfg.disk_kv:
                command(self.runner, [], "shelve", path and [path] + [self.cfg.draft_model] * bool(self.cfg.draft_model))
                self._catalog()
            change()
        except BaseException:  # some are new and some old, which only a whole new set can mend
            self.fresh = set()
            raise
        self.blank = was
        self.version = version or self.version
        return sum(s.params is not None for s in self.sessions.values())

    def _writable(self) -> None:
        if "weights" in self.away_memory:
            raise ValueError("the memory for weights was released; resume it first")

    def update_from_disk(self, path: str, version: str | None = None, abort: bool = False, keep_pause: bool = False) -> dict:
        self._writable()
        command(self.runner, self.prefillers, "check", path)
        n = self._renew(version, abort, lambda: command(self.runner, self.prefillers, "load", path), path)
        self.blank, self.paused = False, self.paused or keep_pause
        return {"message": "Succeeded to update model weights.", "num_paused_requests": n}

    def load_adapter(self, name: str, path: str) -> dict:
        self._writable()
        if name in self.adapters:
            raise ValueError(f"there is an adapter {name!r} already; unload it first")
        command(self.runner, self.prefillers, "fits", name, path)
        taken = {slot for slot, _ in self.adapters.values()}
        slot = next((i for i in range(len(self.cfg.lora) + self.cfg.lora_slots) if i not in taken), None)
        if slot is None:
            raise ValueError("there is no room for another adapter; unload one, or start with a larger --max-loaded-loras")
        self._settle()
        origin = fingerprint(path)
        command(self.runner, self.prefillers, "attach", slot, name, path)
        self.adapters[name] = slot, origin
        return {"message": f"Loaded {name}."}

    def unload_adapter(self, name: str) -> dict:
        self._writable()
        if name not in self.adapters:
            raise ValueError(f"there is no adapter {name!r}")
        if not self.cfg.lora_slots:
            raise ValueError("start the server with --max-loaded-loras for this")
        slot, _ = self.adapters[name]
        if n := sum(s.adapter == slot + 1 for s in self.sessions.values()):
            raise ValueError(f"{n} sessions still use {name}")
        if any("experts" in k[1] and "shared" not in k[1] for k in self.runner.model.adapters.weights[slot]):
            raise ValueError(f"{name} changes experts, which only works from start to end")
        self._settle()
        command(self.runner, self.prefillers, "attach", slot, name, None)
        del self.adapters[name]
        return {"message": f"Unloaded {name}."}

    def join_group(self, name: str, address: str, port: int, first: int, world: int, backend: str) -> dict:
        """first: the rank in that group of the first GPU here."""
        if any(h.remote for h in self.prefillers) or self.cfg.nodes > 1:
            raise ValueError("weights can only be sent to servers on one machine, whose GPUs for prefill are as many as answer")
        command(self.runner, self.prefillers, "join", name, address, port, first, world, backend)
        return {"message": "Succeeded to initialize the group."}

    def leave_group(self, name: str) -> dict:
        command(self.runner, self.prefillers, "leave", name)
        return {"message": "Succeeded to destroy the group."}

    def update_from_group(self, group: str, names, dtypes, shapes, version: str | None = None, abort: bool = False) -> dict:
        self._writable()
        command(self.runner, self.prefillers, "expect", group, names, dtypes, shapes)
        self._renew(version, abort, lambda: command(self.runner, self.prefillers, "receive", group, names, dtypes, shapes))
        self.fresh |= set(names)
        if self.blank and all(n in self.fresh for part in self.runner.model.sources.values() for n in part):
            self.blank = False
        rest = len(self.runner.model.arrived)
        return {"message": "Succeeded to update parameters online." + (
            f" {rest} of them wait for others of the same layer, and answers wait with them." if rest else "")}

    @property
    def has_work(self) -> bool:
        if self.held:
            return False
        return self.flight is not None or bool(self.away) or bool(self.fetching) or bool(self.disk and self.pool.host.saves) or any(s.runnable for s in self.sessions.values())

    # ---- KV bookkeeping ------------------------------------------------------------------

    def _truncate(self, s: Session, n: int) -> None:
        if not 0 <= n <= len(s.tokens):
            raise ValueError(f"keep={n} outside session log of length {len(s.tokens)}")
        if any(v.start < n < v.end for v in s.views):
            raise ValueError(f"keep={n} would cut an image in two")
        while s.views and s.views[-1].start >= n:
            s.views.pop()
        del s.tokens[n:]
        s.marks = {k: v for k, v in s.marks.items() if v <= n}
        s.indexed = min(s.indexed, n)
        del s.chain[n // self.cfg.block_size:]
        self._rewind(s, n)

    def _rewind(self, s: Session, n: int) -> None:
        """Invalidate KV at and beyond position n."""
        if s.kv_len <= n:
            return
        bs = self.cfg.block_size
        if self.cells:
            n = self._recall(s, n)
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

    # Recurrent states, see recurrent.py. One is kept after reading, and every so often while answering.

    EVERY = 4  # blocks

    def _recall(self, s: Session, n: int) -> int:
        """Goes back to the last state that was kept before n. Returns where that was."""
        bs, old = self.cfg.block_size, s.cell
        for at in [at for at in s.kept if at > n]:
            self.cells.release(s.kept.pop(at))
        at, s.cell = max(s.kept, default=0), 0
        for i in range(n // bs, at // bs, -1):
            if i <= len(s.hashes) and (cell := self.cells.acquire(s.hashes[i - 1])) is not None:
                at, s.cell = i * bs, cell
                break
        else:
            if at:
                s.cell = s.kept[at]
                self.cells.ref[s.cell] += 1
        if old:
            self.cells.release(old)
        return at

    def _own(self, s: Session, protected: set[str]) -> int | None:
        """A cell to write the next state to."""
        cells = self.cells
        if s.cell and cells.ref[s.cell] == 1 and s.cell not in cells.hash_of:
            return s.cell
        while not cells.available:
            others = [v for v in self.sessions.values() if v.cell and v is not s and v.sid not in protected
                      and (not v.params or s.params and self._order(v) > self._order(s))]
            if not others:
                return None
            v = max(others, key=self._order)
            self._drop_kv(v)
            v.parked = not v.params
            self.stats["preemptions" if v.params else "evictions"] += 1
        return cells.alloc()

    def _drop_kv(self, s: Session) -> None:
        for cell in (s.cell, *s.kept.values()):
            if cell:
                self.cells.release(cell)
        s.cell, s.kept = 0, {}
        # Tail first, so the LRU evicts leaves before the prefixes they depend on.
        for b in reversed(s.blocks):
            self.pool.release(b)
        s.blocks, s.hashes, s.kv_len, s.mirrored, s.sought = [], [], 0, {}, False

    def _order(self, s: Session) -> tuple[bool, int, int, float]:
        """Who goes first: those who are to answer, by priority, then whoever has waited longest. If making way
        costs only a copy to host memory, answers take turns, so that nobody waits for others to finish."""
        if not s.params:
            return True, 0, 0, s.last_used
        return False, -s.params.priority, s.produced // self.TURN if self.pool.host else 0, s.last_used

    def _admit(self, s: Session, protected: set[str]) -> bool:
        """Takes in a session that has nothing on the GPU, with the keys that are still known. All of it has to
        fit, with some room for the answers under way to grow: a part would be pushed out again before it is
        of use, and in the meantime push out others."""
        bs, h, host = self.cfg.block_size, s.origin, self.pool.host
        found = []  # hashes, and their blocks unless they are in host memory
        while (len(found) + 1) * bs < len(s.tokens) and not s.unscored:  # keep >= 1 token to compute
            i = len(found)
            if i == len(s.chain):
                s.chain.append(chain_hash(s.chain[-1] if i else h, s.tokens[i * bs:(i + 1) * bs]))
            b = self.pool.acquire(s.chain[i])
            if b is None and not (host and host.hold(s.chain[i])):
                break
            found.append((s.chain[i], b))
        cell = 0
        if self.cells:  # keys are of use only up to where there is a state as well
            while found and not (cell := self.cells.acquire(found[-1][0])):
                self.pool.release(found.pop()[1])
            cell = cell or 0
        if self.disk and not s.sought and not s.unscored and self._seek(s, len(found)):
            for h, b in reversed(found):
                host.release(h) if b is None else self.pool.release(b)
            return False
        need = -(-len(s.tokens) // bs) - sum(b is not None for _, b in found)
        spare = self.GROW * sum(v.params is not None and bool(v.blocks) and self._order(v) < self._order(s) for v in self.sessions.values())
        if not self._make_room(s, need + spare, protected, len(s.tokens) - len(found) * bs):
            for h, b in reversed(found):
                host.release(h) if b is None else self.pool.release(b)
            if cell:
                self.cells.release(cell)
            return False
        s.cell = cell
        for h, b in found:
            if b is None:
                b = self.pool.alloc()
                host.load(h, b)
                self.pool.publish(b, h)
                self.stats["host_hit_tokens"] += bs
            s.blocks.append(b)
            s.hashes.append(h)
        s.kv_len = len(s.blocks) * bs
        if not s.produced:
            s.cached = s.kv_len
        self.stats["prefix_hit_tokens"] += s.kv_len
        return True

    def _swap(self) -> None:
        """Makes the copies to and from host memory that were decided on. Has to come before whatever
        writes to the blocks given out since, and before whatever reads those brought back."""
        if self.pool.host:
            saves, loads = self.pool.host.take()
            if saves or loads:
                names = ()
                if self.disk and self.runner.shelf.backlog < self.pool.host.slots // 4:
                    names = [h if h not in self.disk.names else None for h in self.pool.host.names(saves)]
                    for h in filter(None, names):
                        self.disk.add(h)
                    self.stats["disk_saved_blocks"] += sum(h is not None for h in names)
                if self.disk:
                    dropped, self.disk.dropped = self.disk.dropped, []
                    if dropped and self.cfg.nodes > 1:
                        self.runner.forget(dropped)
                self.runner.swap(saves, loads, names)
                self.stats["host_saved_blocks"] += len(saves)

    def _advance(self, s: Session, n: int) -> None:
        s.kv_len += n
        if self.cells:
            if s.cell and s.cell != s.target:
                self.cells.release(s.cell)
            s.cell, bs = s.target, self.cfg.block_size
            if s.kv_len % (bs if n > 1 else bs * self.EVERY) == 0:
                self.cells.ref[s.cell] += 1
                s.kept[s.kv_len] = s.cell
        self._publish(s)

    def _publish(self, s: Session) -> None:
        """Offer s's full blocks to other sessions, once their tokens are known."""
        bs = self.cfg.block_size
        while (len(s.hashes) + 1) * bs <= min(s.kv_len, len(s.tokens)):
            i = len(s.hashes)
            h = chain_hash(s.hashes[-1] if i else s.origin, s.tokens[i * bs:(i + 1) * bs])
            s.hashes.append(h)
            self.pool.publish(s.blocks[i], h)
        for at in [at for at in s.kept if at <= len(s.tokens)]:
            self.cells.publish(s.kept[at], s.hashes[at // bs - 1])
            self.cells.release(s.kept.pop(at))

    def _reserve(self, s: Session, upto: int, protected: set[str]) -> bool:
        """Grow s to hold ``upto`` tokens."""
        need = -(-upto // self.cfg.block_size) - len(s.blocks)
        if not self._make_room(s, need, protected, s.pending):
            return False
        for _ in range(need):
            s.blocks.append(self.pool.alloc())
        return True

    def _make_room(self, s: Session, need: int, protected: set[str], unread: int) -> bool:
        """Have that many blocks available for s, at the expense of others if need be, or else change nothing.

        Answers take from whoever is idle, then from answers that come later. Input that nobody waits for yet
        takes only from the idle, and only if they lose nothing, having a copy in host memory. One that has
        to come back from there itself first waits until there is enough to read to be worth the way."""
        short = need - self.pool.available
        if short <= 0:
            return True
        others = [v for v in self.sessions.values() if v.blocks and v is not s and v.sid not in protected and v.away is None]
        victims = []
        if s.params or self.pool.host and (s.blocks or unread >= self.WORTH):
            victims = sorted((v for v in others if not v.params), key=lambda v: v.last_used)
        if s.params:
            victims += sorted((v for v in others if v.params and self._order(v) > self._order(s)), key=self._order, reverse=True)
        dropped, chosen = Counter(), []
        for v in victims:
            if short <= 0:
                break
            chosen.append(v)
            dropped.update(v.blocks)
            short -= sum(dropped[b] == self.pool.ref[b] for b in v.blocks)
        if short > 0:
            s.parked = not s.params
            return False
        for v in chosen:
            self._drop_kv(v)
            v.parked = not v.params
            self.stats["preemptions" if v.params else "evictions"] += 1
        return True

    # ---- data plane ----------------------------------------------------------------------

    def step(self) -> list[TokenEvent]:
        """Queue the next batches on the GPU, then collect the tokens of the previous step.

        Preparing a step while the one before it runs keeps the GPU busy. The price: a stop token
        is noticed one step late, and what was computed past it is thrown away.
        """
        if self.held:
            return self._take_events()
        for i in [i for i, (*_, arrived) in self.away.items() if arrived(False)]:
            self._return(i)
        for ticket in [t for t in self.fetching if self.runner.shelf.done(t)]:
            self._arrive(ticket)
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
        if not batch and self.disk:
            self._swap()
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
            alone = (self.away or self.fetching) and not any(arrived(False) for *_, arrived in self.away.values()) and not any(
                self.runner.shelf.done(t) for t in self.fetching) and not any(
                s.runnable and s.away is None for s in self.sessions.values())
            return 3e-3 if alone else 0.0  # look again soon
        ends = self.flight.began + self.spans.get(self.flight.size, 0.0)
        return max(0.0, ends - 1.5 * self.lead - time.perf_counter())

    def _delegate(self) -> None:
        """Have the idle prefill GPUs read the longest waiting inputs."""
        waiting = [s for s in self.sessions.values() if s.runnable and not s.flying and s.away is None
                   and s.pending > self.cfg.local_prefill and not self._inspected(s)]
        waiting.sort(key=self._order)
        idle = [i for i in range(len(self.prefillers)) if i not in self.away]
        # Whoever starts takes a fair share, rather than all there is.
        share = min(self.cfg.max_prefill, max(self.cfg.prefill_budget, -(-sum(s.pending for s in waiting) // len(idle))))
        protected = set()
        for i in idle:
            self._send_away(i, waiting, share, protected)

    def _send_away(self, i: int, waiting: list[Session], budget: int, protected: set[str]) -> None:
        batch, shown, gallery = [], {}, self.galleries.get(i)
        for s in waiting:
            if s.away is not None:
                continue
            if not budget or s.kv_len == 0 and not self._admit(s, protected):
                continue
            n = self._look(s, min(s.pending, budget), shown, gallery)
            if not n or not s.runnable or not self._reserve(s, s.kv_len + n, protected):
                continue
            protected.add(s.sid)
            batch.append((s, n))
            budget = max(0, budget - n)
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
        self._show(batch, gallery, helper)
        if helper.remote:  # its tokens are sampled here, once it is done
            self.away[i] = None, batch, helper.start(self._inputs(batch, gallery)[0], fresh)
        else:
            with helper.active():
                flight = self._launch(batch, helper.runner, gallery)
            self.away[i] = flight, batch, helper.deliver(fresh)
        self.stats["prefill_tokens"] += sum(n for _, n in batch)
        self.stats["delegated_tokens"] += sum(n for _, n in batch)

    def _return(self, i: int) -> None:
        """Take over what a prefill GPU has read."""
        flight, batch, arrived = self.away.pop(i)
        arrived(True)
        flight = flight or self._launch(batch, self.prefillers[i], self.galleries.get(i))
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
            if self.prefillers and s.pending > cfg.local_prefill and not self._inspected(s):
                continue
            (decode if s.params and s.pending == 1 else prefill).append(s)
        # With equal priority those who already speak come first. A more important newcomer has to come
        # before them, or else it would find all memory taken by this very step, every time.
        line = [(self._order(s)[:3], reading, s.last_used, s) for reading, group in enumerate((decode, prefill)) for s in group]
        line.sort(key=lambda x: x[:3])

        protected: set[str] = set()
        batches: tuple[list, list] = [], []
        waiting = sum(s.params is not None for s in prefill)
        # Many small prefill steps would interrupt those who listen more often, and end no sooner.
        budget = cfg.prefill_budget
        if waiting and waiting * 4 >= len(decode):
            if cfg.waves:
                # Everyone who speaks already pauses once per step, so there should be few. What is left shrinks
                # from step to step, but these must not, nor may the last ones to wait be read bit by bit.
                self.crowd = sum(s.pending for s in prefill if s.params)
                self.wave = min(max(self.wave, -(-self.crowd // cfg.waves)), cfg.max_prefill, max(self.wave, budget * waiting))
            else:
                budget = max(budget, min(budget * waiting, cfg.max_prefill))
        elif not waiting or self.crowd <= 0:
            self.wave = 0
        budget = whole = max(budget, self.wave)
        scored, shown = self.SCORED, {}
        for *_, reading, _, s in line:
            if reading and s.kv_len == 0:
                if not budget or not self._admit(s, protected):
                    continue
            n = min(s.pending, budget, scored if s.unscored else budget) if reading else 1
            if s.views:
                n = self._look(s, n, shown, self.galleries.get(None))
            if self.cells and reading and (rest := (s.kv_len + n) % cfg.block_size) and n - rest >= cfg.block_size:
                n -= rest  # the state is worth keeping where blocks end
            # An earlier _reserve in this step may have taken this session's blocks.
            if not n or len(batches[reading]) == cfg.max_batch or not s.runnable or (not reading and s.pending != 1):
                continue
            if not self._reserve(s, s.kv_len + n, protected):
                continue
            if self.cells:
                if (target := self._own(s, protected)) is None:
                    continue
                s.target = target
            protected.add(s.sid)
            batches[reading].append((s, n))
            if reading:
                budget = max(0, budget - n)
                scored = max(0, scored - n) if s.unscored else scored
        self.crowd -= whole - budget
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
            s = min(stuck, key=self._order)
            self._end(s)
            self._drop_kv(s)
            self.events.append(TokenEvent(s.sid, s.tag, None, len(s.tokens), "overloaded"))
        return []

    @staticmethod
    def _inspected(s: Session) -> bool:
        """Whether more is wanted of its input than sampling needs, which only the GPUs that answer provide."""
        return s.params is not None and (s.params.embed or s.params.classify or bool(s.params.labels) or s.unscored)

    def _more(self, batch) -> tuple[torch.Tensor | None, list]:
        """The places of tokens in a batch whose successors' probabilities are wanted, see Runner.run, and who
        wants them: (session, first and last + 1 place in its log)."""
        rows, spans, at, embed = [], [], 0, False
        for s, n in batch:
            if s.unscored:
                stop = min(s.kv_len + n, s.prompt - 1)
                if stop > s.kv_len:
                    rows += range(at, at + stop - s.kv_len)
                    spans.append((s, s.kv_len, stop))
            embed = embed or s.params is not None and (s.params.embed or s.params.classify) and not s.produced
            at += n
        return torch.tensor(rows, dtype=torch.int32) if rows or embed else None, spans

    def _inspect(self, batch, logits, spans) -> list:
        """Has the GPU work out what is wanted besides tokens. Returns functions that take it in."""
        out, i, D = [], 0, logits.device
        first = []  # rows, and sessions
        for s, n in batch:
            if s.params and not s.produced and not s.flying and n - len(s.guess) == s.pending:
                if s.params.embed or s.params.classify:
                    model = self.runner.model
                    ready = download([model.final[i].float() if s.params.embed else model.score.float() @ model.final[i].float()])
                    out.append(lambda s=s, ready=ready: setattr(s, "values", ready()[0].tolist()))
                elif s.params.labels:
                    first.append((i, s))
            i += 1 + len(s.guess)
        if first:
            most = max(len(s.params.labels) for _, s in first)
            ids = upload([x for _, s in first for x in (*s.params.labels, *[0] * (most - len(s.params.labels)))], D, torch.int64)
            likely = download([logits[upload([r for r, _ in first], D)].float().log_softmax(-1).gather(1, ids.view(-1, most))])

            def take():
                for (_, s), row in zip(first, likely()[0].tolist()):
                    s.values = row[:len(s.params.labels)] if s.params else None
            out.append(take)
        if spans:
            k = max(s.params.prompt_logprobs for s, *_ in spans)
            following = upload([t if t < MARK else 0 for s, a, end in spans for t in s.tokens[a + 1:end + 1]], D, torch.int64)
            lp = logits[i:].float().log_softmax(-1)
            top = lp.topk(k)
            ready = download([lp.gather(1, following[:, None])[:, 0], *top])

            def note():
                value, tops, ids = (x.tolist() for x in ready())
                r = 0
                for s, a, end in spans:
                    for p in range(a + 1, end + 1):
                        if s.params:
                            s.scored[p] = value[r], list(zip(ids[r], tops[r]))[:s.params.prompt_logprobs]
                        r += 1
            out.append(note)
        return out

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

    def _launch(self, batch, runner=None, gallery=None) -> Flight:
        """Runs a batch, on the second GPU if that is given as runner, with its gallery."""
        delegated, runner = runner is not None, runner or self.runner
        if not delegated:
            self._swap()
            gallery = self.galleries.get(None)
            self._show(batch, gallery, runner)
        follow = self.pace and not self.aim and self._follow(batch)
        more, spans = self._more(batch) if not delegated else (None, [])
        logits = self._forward(batch, runner, more, gallery)
        inspected = self._inspect(batch, logits, spans) if not delegated else []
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
                      (-1 if delegated else i.bit_length(), -(-extra // 64)), time.perf_counter(), inspected, self.guesses is not None, self.paced)

    def _land(self) -> None:
        """Wait for the step in flight and append its tokens."""
        f, self.flight = self.flight, None
        if f:
            self._collect(f)

    def _collect(self, f: Flight) -> None:
        start = time.perf_counter()
        chosen, *lp = [x.tolist() for x in f.arrived()]  # the only point that waits for the GPU
        for take in f.extras:
            take()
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
            p, n = s.params, s.params.logprobs
            ev = self._accept(s, chosen[i])
            if n is not None:
                value, top, ids = (x[i] for x in lp)
                ev.logprob, ev.top = value, list(zip(ids, top))[:n]
            ev.values, s.values = s.values, None
            if s.produced == 1:
                ev.cached = s.cached
            if p.prompt_logprobs is not None and s.produced == 1:
                ev.prompt = [s.scored[i] for i in range(1, s.prompt) if i in s.scored]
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

    def _forward(self, batch, runner, more=None, gallery=None):
        inputs, carried = self._inputs(batch, gallery)
        carry = None if not carried else self.flight.ids if self.guesses is None else self.guesses
        return runner.run(inputs, carry) if more is None else runner.run(inputs, carry, more)

    def _inputs(self, batch, gallery=None):
        """The batch as tensors, and whether some of its tokens are still on the GPU."""
        bs = self.cfg.block_size
        tokens, pos, slots, blocks = [], [], [], []
        carried = False
        lens, where = [], ([], [], []) if self.runner.model.cfg.directions else ()
        whole, together = [], self.runner.model.cfg.together
        for s, n in batch:
            a, end = s.kv_len, s.kv_len + n
            if s.guess:  # keys are written before they are read, so one step can chain rows
                tokens += [s.tokens[a], *s.guess]
                lens += [1] * n
                for stop in range(a + 1, end):
                    blocks += s.blocks[:-(-stop // bs)]
            else:
                if s.views and a < s.views[-1].end:
                    first = self.runner.model.cfg.vocab_size  # pictures come behind the vocabulary
                    tokens += [t if t < MARK else first + gallery.places[digest(t)][t & INDEX] for t in s.tokens[a:end]]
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
            if together:
                whole += [(len(lens) - 1, v.start, v.end) for v in s.views if v.start < end and v.end > max(a, end - n)]
            if where:
                for x, more in zip(where, places(s.views, a, end)):
                    x += more
        return [torch.tensor(x, dtype=kind) if x is not whole or x else torch.zeros(0, 3, dtype=kind) for x, kind in (
            (tokens, torch.int32), (pos, torch.int32), (slots, torch.int64),
            (lens, torch.int32), (blocks, torch.int32),
            *((x, torch.int32) for x in where), *([([s.adapter for s, n in batch for _ in range(n)], torch.int32)] if self.cfg.lora or self.cfg.lora_slots else []),
            *([([[s.cell for s, _ in batch], [s.target for s, _ in batch]], torch.int32)] if self.cells else []),
            *([(whole, torch.int32)] if together else []))], carried


class EngineLoop:
    """Applies queued commands at step boundaries. Runs in the engine process."""

    def __init__(self, engine: Engine, recv, send):
        self.engine, self.recv, self.send = engine, recv, send
        self.inbox: deque = deque()
        self.arrived = threading.Event()

    def _read(self) -> None:
        """Takes commands in at once, on a thread of its own: an image is larger than what fits into a pipe, so
        whoever sends one could not go on before the end of a step."""
        try:
            while True:
                self.inbox.extend(self.recv.recv())
                if not self.recv.poll():  # those who come at once go into the same step
                    self.arrived.set()
        except (EOFError, OSError):
            self.inbox.append(("shutdown",))
            self.arrived.set()

    def run(self) -> None:
        threading.Thread(target=self._read, daemon=True).start()
        while True:
            # Take everything that has arrived; block only if there is nothing else to do. While a
            # step runs, wait a little for more.
            wait = None if not self.engine.has_work else 0 if self.inbox else max(0, self.engine.slack() - 1e-3)
            if wait != 0:
                self.arrived.wait(wait)
            self.arrived.clear()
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
                if op == "ask":  # someone waits for what this returns
                    i, what, options = args
                    try:
                        reply = {"success": True, **getattr(self.engine, what)(**options)}
                    except Exception as err:  # not worth ending the sessions for
                        reply = {"success": False, "message": str(err) or repr(err)}
                    self.send.send(("stats", i, reply))
                    events += self.engine._take_events()
                    continue
                try:
                    events += getattr(self.engine, op)(*args) or []
                except (KeyError, ValueError) as err:  # bad command: report, keep serving
                    events.append(TokenEvent(args[0], None, None, 0, f"error: {err}"))
            if self.engine.slack() < 2e-3:
                events += self.engine.step()
            if events:
                self.send.send(("events", events))
