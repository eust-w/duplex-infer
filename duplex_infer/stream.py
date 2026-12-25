"""The runtime for models that watch a stream and keep a latent state, whatever the model: sessions, memory, scheduling.

Input and output are independent. Observations are taken in, by one thread, while a batch runs on another; both only
hold the lock for bookkeeping. What comes too fast ends up in a bounded queue, and nothing is lost without an event.

A session's state is a window of blocks (say, 2 frames each), whose contents only the backend understands. Every
reset starts a new generation: results that belong to an older one are thrown away, wherever they were at the time.
"""
from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Hashable

import numpy as np
import torch

log = logging.getLogger("duplex_infer")

MODALITIES = {"video": "video_input", "image": "image_input", "audio": "audio_input"}
POLICIES = ("drop-oldest", "drop-newest", "block")
OUTPUTS = ("pooled", "full", "none")
ENCODE, PREDICT, ROLLOUT, OFFLINE = range(4)  # priorities
FAIR = 4  # every so many batches, whoever has waited longest goes first, so that nobody waits forever
REQUESTS = 32  # that a session may have waiting
DEADLY = 3  # so many batches failing in a row mean that the worker is beyond help


class Unsupported(ValueError):
    """The model cannot do this."""


@dataclass
class StreamConfig:
    max_sessions: int = 32
    memory_gb: float = 8.0  # for what sessions remember
    num_blocks: int = 0  # overrides memory_gb
    max_window: int = 64  # frames
    batch_tokens: int = 1 << 16
    max_wait_ms: float = 0.0  # hold back a batch that is not full, for others to join
    streaming: str = "exact"  # or "cached"
    device: str = "cuda"
    dtype: torch.dtype = torch.float16


@dataclass
class StreamOptions:
    """What a session wants."""
    window_frames: int = 16  # that the model looks at
    chunk_frames: int = 2  # that are encoded together
    horizon_frames: int = 0  # predict so far ahead after every chunk
    task: str | None = None  # run this after every chunk
    output: str = "pooled"  # the mean over the patches of each step, or "full" latents, or "none"
    queue_frames: int = 16  # that may wait to be encoded: more would only be seen later
    policy: str = "drop-oldest"  # when that is not enough
    deadline_ms: float | None = None  # goes first the closer it gets
    offline: bool = False  # yields to everybody else

    def __post_init__(self):
        for name in ("window_frames", "chunk_frames", "horizon_frames", "queue_frames"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or not (name != "horizon_frames") <= v <= 4096:
                raise ValueError(f"{name} has to be a whole number, not {v!r}")
        for name, known in (("policy", POLICIES), ("output", OUTPUTS)):
            if getattr(self, name) not in known:
                raise ValueError(f"{name} has to be one of {', '.join(known)}")
        if self.deadline_ms is not None:
            self.deadline_ms = float(self.deadline_ms)
            if not 0 < self.deadline_ms < 1e9:
                raise ValueError("deadline_ms has to be positive")
        if self.queue_frames < self.chunk_frames:
            raise ValueError("queue_frames has to hold a chunk at least")


@dataclass
class Observation:
    session_id: str
    sequence_id: int  # rises
    timestamp: int  # microseconds; never falls
    modality: str
    payload: np.ndarray  # frames [T, H, W, 3], 8-bit
    metadata: dict = field(default_factory=dict)
    generation: int | None = None  # if given, dropped unless it is the current one

    @property
    def shape(self) -> tuple:
        return self.payload.shape


@dataclass
class Event:
    type: str
    sid: str
    generation: int = 0
    sequence_id: int | None = None
    timestamp: int | None = None
    data: dict = field(default_factory=dict)
    array: np.ndarray | None = None
    latency: dict | None = None
    error: dict | None = None  # code, message


@dataclass(frozen=True)
class Capabilities:
    streaming: bool = False
    temporal_cache: bool = False
    latent_prediction: bool = False
    action_conditioned_rollout: bool = False
    image_input: bool = False
    video_input: bool = False
    audio_input: bool = False
    variable_resolution: bool = False
    variable_horizon: bool = False
    tasks: tuple = ()


@dataclass(eq=False)
class WorkUnit:
    """kind: "encode" the last `fresh` blocks; "predict" what follows; "rollout" actions; run a "task"."""
    kind: str
    sid: str
    generation: int
    priority: int = ENCODE
    created: float = 0.0
    deadline: float = float("inf")
    id: str | None = None
    blocks: list[int] = field(default_factory=list)  # the context, oldest first
    metadata: list[dict] = field(default_factory=list)  # of the last frame in each of them
    fresh: int = 0
    frames: list[np.ndarray] = field(default_factory=list)
    horizon: int = 0  # blocks
    context: int = 0  # blocks, 0 for all there are
    actions: Any = None
    goal: int | None = None  # a sequence id until this runs, then a block
    task: str | None = None
    output: str = "pooled"
    key: Hashable = None
    automatic: bool = False
    cancelled: bool = False
    sequence_id: int | None = None
    timestamp: int | None = None
    started: float = 0.0
    pins: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


@dataclass
class Result:
    array: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    more: bool = False  # not done yet: run this unit again, after anything more urgent


class Backend(ABC):
    """A model. It owns memory for `num_blocks` blocks and is told which to use; it keeps nothing else about sessions."""
    name: str
    model: str
    revision: str
    capabilities: Capabilities
    frames_per_block: int
    max_window: int  # blocks
    num_blocks: int

    @abstractmethod
    def plan(self, held: list[int], fresh: int, window: int) -> tuple[Hashable, int]:
        """For encoding `fresh` more blocks after those held: a key, where units with equal ones can share a batch; and
        how many blocks, new ones included, to go on with."""

    @abstractmethod
    def limit(self, key: Hashable) -> int:
        """The largest batch with this key."""

    @abstractmethod
    def encode(self, units: list[WorkUnit]) -> list[Result]: ...

    @abstractmethod
    def request_key(self, unit: WorkUnit) -> Hashable:
        """Units with equal keys can share a batch. The unit has its blocks and their metadata by now; ValueError if
        they will not do."""

    @abstractmethod
    def request(self, units: list[WorkUnit]) -> list[Result]:
        """Anything but encoding. Should not take long, as nobody can observe meanwhile: see Result.more."""

    def check(self, unit: WorkUnit) -> None:
        """Raises ValueError if a request makes no sense."""

    def warm_up(self) -> None: ...


@dataclass(eq=False)
class Block:
    id: int
    generation: int
    revision: str
    first: int  # sequence ids
    last: int
    since: int  # timestamps
    until: int
    metadata: dict
    pins: int = 0
    dead: bool = False


class BlockCache:
    """Who holds which blocks. Sessions never share any. A block that is in use is only freed afterwards."""

    def __init__(self, num_blocks: int, revision: str):
        self.free, self.revision = list(range(num_blocks - 1, -1, -1)), revision
        self.num_blocks = num_blocks
        self.held: dict[str, deque[Block]] = {}
        self.stats = Counter(hits=0, misses=0, evictions=0)

    def slide(self, sid: str, keep: int) -> None:
        """Let go of all but the newest."""
        held = self.held.get(sid, deque())
        while len(held) > keep:
            self._drop(held.popleft())

    def _drop(self, b: Block) -> None:
        if b.pins:
            b.dead = True
        else:
            self.free.append(b.id)

    def forget(self) -> bool:
        """Whoever holds most gives up the oldest. False if everything is in use."""
        victims = [(len(h), s) for s, h in self.held.items() if len(h) > 1 and not h[0].pins]
        if not victims:
            return False
        self._drop(self.held[max(victims)[1]].popleft())
        self.stats["evictions"] += 1
        return True

    def take(self, n: int) -> list[int]:
        return [self.free.pop() for _ in range(n)]

    def give_back(self, ids: list[int]) -> None:
        self.free += ids

    def add(self, sid: str, b: Block) -> None:
        self.held.setdefault(sid, deque()).append(b)

    def pin(self, blocks: list[Block]) -> list[Block]:
        for b in blocks:
            b.pins += 1
        return blocks

    def unpin(self, blocks: list[Block]) -> None:
        for b in blocks:
            b.pins -= 1
            if b.dead and not b.pins:
                b.dead = False
                self.free.append(b.id)

    def clear(self, sid: str) -> None:
        self.slide(sid, 0)
        self.held.pop(sid, None)


@dataclass(eq=False)
class _Frame:
    sequence_id: int
    timestamp: int
    arrived: float
    pixels: np.ndarray
    metadata: dict


@dataclass(eq=False)
class Session:
    sid: str
    options: StreamOptions
    window: int  # blocks
    chunk: int  # blocks
    generation: int = 0
    interrupted: bool = False
    queue: deque = field(default_factory=deque)  # of _Frame
    waiting: Observation | None = None  # that found no room, with the policy "block"
    full: bool = False
    shape: tuple | None = None
    input_cursor: int = -1  # the last sequence id that came in
    input_time: int = -1
    output_cursor: int = -1  # the last one that is part of the state
    requests: list[WorkUnit] = field(default_factory=list)
    running: list[WorkUnit] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)


class Scheduler:
    """observe() and other calls come from any thread; run() is the loop of the worker. emit(events) must not block for long."""

    def __init__(self, backend: Backend, cfg: StreamConfig, emit):
        self.backend, self.cfg, self.emit = backend, cfg, emit
        need = cfg.max_sessions + backend.max_window
        if backend.num_blocks < need:
            raise ValueError(f"memory for {backend.num_blocks} blocks is too little for {cfg.max_sessions} sessions and windows "
                             f"of {backend.max_window}: that takes {need}")
        self.cache = BlockCache(backend.num_blocks, backend.revision)
        self.sessions: dict[str, Session] = {}
        self.changed = threading.Condition()
        self.stopped, self.turn, self.failures = False, 0, 0
        self.stats = Counter(frames=0, batches=0, units=0, dropped=0, cancelled=0, errors=0, stale=0, late=0)
        self.busy, self.waits = 0.0, deque(maxlen=2000)

    # --- what sessions ask for ---

    def open(self, sid: str, options: dict) -> dict:
        try:
            o = StreamOptions(**options)
        except TypeError as e:
            raise ValueError(str(e).replace("StreamOptions.__init__() ", "")) from None
        b, per = self.backend, self.backend.frames_per_block
        if o.chunk_frames % per:
            raise ValueError(f"chunk_frames has to be a multiple of {per} for this model")
        window = max(1, o.window_frames // per)
        if window > b.max_window:
            raise ValueError(f"window_frames may be at most {b.max_window * per}")
        if o.chunk_frames > window * per:
            raise ValueError("chunk_frames must not exceed window_frames")
        with self.changed:
            if len(self.sessions) >= self.cfg.max_sessions:
                raise ValueError("all sessions are taken")
            s = Session(sid, o, window, o.chunk_frames // per)
            for unit in self._automatic(s):  # so that it fails now if the model cannot do it
                self._check(s, unit)
            self.sessions[sid] = s
            return self._describe(s)

    def describe(self, sid: str) -> dict:
        with self.changed:
            return self._describe(self._get(sid))

    def _describe(self, s: Session) -> dict:
        held = self.cache.held.get(s.sid, ())
        per = self.backend.frames_per_block
        return {"session_id": s.sid, "generation": s.generation, "state": "interrupted" if s.interrupted else "active",
                "model": self.backend.model, "backend": self.backend.name, "options": vars(s.options),
                "input_cursor": s.input_cursor, "output_cursor": s.output_cursor, "queued_frames": len(s.queue),
                "context_frames": len(held) * per, "pending_requests": len(s.requests), "counts": dict(s.counts),
                "blocks": [{"sequence_ids": [b.first, b.last], "timestamps": [b.since, b.until]} for b in held]}

    def _get(self, sid: str) -> Session:
        if sid not in self.sessions:
            raise KeyError(f"no session {sid}")
        return self.sessions[sid]

    def observe(self, o: Observation) -> None:
        with self.changed:
            s = self.sessions.get(o.session_id)
            if s is None:
                return
            problem = self._refuse(s, o)
            if problem:
                self._drop(s, o.sequence_id, o.timestamp, len(o.payload) if o.payload.ndim else 0, *problem)
                return self._accept(s)
            s.input_cursor, s.input_time, s.shape = o.sequence_id, o.timestamp, o.payload.shape[1:]
            s.counts["observations"] += 1
            if s.waiting:
                self._drop(s, o.sequence_id, o.timestamp, len(o.payload), "queue_full", "sent before there was room")
            elif not self._enqueue(s, o):
                s.waiting = o
            self.changed.notify()

    def _refuse(self, s: Session, o: Observation):
        per = self.backend.frames_per_block
        if o.generation is not None and o.generation != s.generation:
            return "stale_generation", f"meant for generation {o.generation}, but this is {s.generation}"
        if not getattr(self.backend.capabilities, MODALITIES.get(o.modality, ""), False):
            return "unsupported", f"this model does not take {o.modality!r}"
        x = o.payload
        if x.dtype != np.uint8 or x.ndim != 4 or x.shape[3] != 3 or not x.size or not 16 <= min(x.shape[1:3]) <= max(x.shape[1:3]) <= 4096:
            return "bad_payload", f"needs 8-bit frames [T, H, W, 3] of 16 to 4096 pixels, not {x.dtype} {list(x.shape)}"
        if o.modality == "image" and len(x) != 1:
            return "bad_payload", "an image is a single frame"
        if o.sequence_id == s.input_cursor:
            return "duplicate_sequence", f"{o.sequence_id} was sent before"
        if o.sequence_id < s.input_cursor or o.timestamp < s.input_time:
            return "out_of_order", f"came after {s.input_cursor}, at {s.input_time}"
        if s.shape and x.shape[1:] != s.shape:
            return "shape_changed", f"frames were {list(s.shape)}; reset the session to change that"
        if len(x) * (per if o.modality == "image" else 1) > s.options.queue_frames:
            return "too_large", f"the queue only holds {s.options.queue_frames} frames"

    def _enqueue(self, s: Session, o: Observation) -> bool:
        """False if it has to wait."""
        frames = np.repeat(o.payload, self.backend.frames_per_block, 0) if o.modality == "image" else o.payload
        room = s.options.queue_frames
        if len(s.queue) + len(frames) > room:
            if not s.full:
                s.full = True
                self._event("backpressure", s, o.sequence_id, o.timestamp, data={"state": "on", "queued_frames": len(s.queue), "capacity": room,
                                                                                "policy": s.options.policy})
            if s.options.policy == "block":
                return False
            if s.options.policy == "drop-newest":
                self._drop(s, o.sequence_id, o.timestamp, len(frames), "queue_full", "the queue is full")
                return True
            while len(s.queue) + len(frames) > room:
                self._drop_queued(s, "queue_full", "made room for newer ones")
        now = time.monotonic()
        s.queue.extend(_Frame(o.sequence_id, o.timestamp, now, x, o.metadata) for x in frames)
        self._accept(s)
        return True

    def _accept(self, s: Session) -> None:
        if s.options.policy == "block":
            self._event("accepted", s)  # for the connection, which only now reads on

    def _drop_queued(self, s: Session, code: str, why: str) -> None:
        """The oldest observation."""
        f = s.queue.popleft()
        n = 1
        while s.queue and s.queue[0].sequence_id == f.sequence_id:
            s.queue.popleft()
            n += 1
        self._drop(s, f.sequence_id, f.timestamp, n, code, why)

    def _drop(self, s: Session, sequence_id, timestamp, frames: int, code: str, why: str) -> None:
        self.stats["dropped"] += 1
        s.counts["dropped"] += 1
        self._event("observation_dropped", s, sequence_id, timestamp, data={"frames": frames}, error={"code": code, "message": why})

    def _automatic(self, s: Session) -> list[WorkUnit]:
        o, per, out = s.options, self.backend.frames_per_block, []
        if o.horizon_frames:
            if o.horizon_frames % per:
                raise ValueError(f"horizon_frames has to be a multiple of {per} for this model")
            out.append(WorkUnit("predict", s.sid, s.generation, PREDICT, horizon=o.horizon_frames // per))
        if o.task:
            out.append(WorkUnit("task", s.sid, s.generation, PREDICT, task=o.task))
        for u in out:
            u.automatic, u.output = True, o.output
            if o.offline:
                u.priority = OFFLINE
            if o.deadline_ms:
                u.deadline = time.monotonic() + o.deadline_ms / 1000
        return out

    def _check(self, s: Session, u: WorkUnit) -> None:
        c = self.backend.capabilities
        if u.kind == "predict" and not c.latent_prediction:
            raise Unsupported("this model does not predict without actions")
        if u.kind == "rollout" and not c.action_conditioned_rollout:
            raise Unsupported("this model knows nothing about actions")
        if u.kind == "task" and u.task not in c.tasks:
            raise Unsupported(f"this model has no task {u.task!r}, only {list(c.tasks)}")
        self.backend.check(u)

    def predict(self, sid: str, request_id: str | None = None, horizon_frames: int | None = None, actions=None, task: str | None = None,
                context_frames: int = 0, goal_sequence_id: int | None = None, output: str | None = None,
                deadline_ms: float | None = None, offline: bool = False) -> None:
        """One of horizon_frames, actions (a rollout, for models of what actions do) and task."""
        if sum(x is not None for x in (horizon_frames, actions, task)) != 1:
            raise ValueError("ask for either horizon_frames, actions or a task")
        per = self.backend.frames_per_block
        for name, v in (("horizon_frames", horizon_frames), ("context_frames", context_frames)):
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < (name == "horizon_frames") or v % per):
                raise ValueError(f"{name} has to be a multiple of {per}, not {v!r}")
        if output is not None and output not in OUTPUTS:
            raise ValueError(f"output has to be one of {', '.join(OUTPUTS)}")
        kind = "predict" if horizon_frames else "rollout" if actions is not None else "task"
        with self.changed:
            s = self._get(sid)
            now = time.monotonic()
            u = WorkUnit(kind, sid, s.generation, OFFLINE if offline or s.options.offline else ROLLOUT if kind == "rollout" else PREDICT,
                         now, now + float(deadline_ms) / 1000 if deadline_ms else float("inf"), request_id, horizon=(horizon_frames or 0) // per,
                         # A planner starts from where the robot is now.
                         context=context_frames // per or int(kind == "rollout"), actions=actions, task=task, goal=goal_sequence_id,
                         output=output or s.options.output)
            self._check(s, u)
            if s.interrupted:
                raise ValueError("the session is interrupted; resume it first")
            if len(s.requests) >= REQUESTS:
                raise ValueError("too many requests are waiting")
            if not s.output_cursor >= 0 and not s.running and len(s.queue) < s.options.chunk_frames:
                raise ValueError("nothing has been observed yet")
            s.requests.append(u)
            self.changed.notify()

    def _cancel(self, s: Session, units, reason: str) -> None:
        for u in units:
            if not u.cancelled:
                u.cancelled = True
                if u not in s.running:  # nobody else will do it
                    self._unpin(u)
                self.stats["cancelled"] += 1
                s.counts["cancelled"] += 1
                self._event("cancelled", s, u.sequence_id, u.timestamp, u, data={"kind": u.kind, "reason": reason})

    def _unpin(self, u: WorkUnit) -> None:
        self.cache.unpin(u.pins)
        u.pins = []

    def interrupt(self, sid: str) -> dict:
        """Output stops now. The session goes on watching, so that it is up to date when it resumes."""
        with self.changed:
            s = self._get(sid)
            s.interrupted = True
            self._cancel(s, s.requests + [u for u in s.running if u.kind != "encode"], "interrupted")
            s.requests.clear()
            return self._describe(s)

    def resume(self, sid: str) -> dict:
        with self.changed:
            s = self._get(sid)
            s.interrupted = False
            return self._describe(s)

    def reset(self, sid: str) -> dict:
        """Forget everything."""
        with self.changed:
            s = self._get(sid)
            self._cancel(s, s.requests + [u for u in s.running if u.kind != "encode"], "reset")
            for u in s.running:
                u.cancelled = True
            dropped = sorted({f.sequence_id for f in s.queue} | ({s.waiting.sequence_id} if s.waiting else set())
                             | {b.sequence_id for u in s.running if u.kind == "encode" for b in u.info["frames"]})
            waiting, s.waiting = s.waiting, None
            s.requests.clear()
            s.queue.clear()
            self.cache.clear(sid)
            s.generation += 1
            s.interrupted, s.full, s.shape, s.input_cursor, s.input_time, s.output_cursor = False, False, None, -1, -1, -1
            self.stats["dropped"] += len(dropped)
            self._event("session_reset", s, data={"dropped_sequence_ids": dropped})
            if waiting:
                self._accept(s)
            return self._describe(s)

    def close(self, sid: str) -> dict:
        with self.changed:
            s = self._get(sid)
            for u in s.running:
                u.cancelled = True
            for u in s.requests:
                self._unpin(u)
            self.cache.clear(sid)
            del self.sessions[sid]
            return {"session_id": sid, "closed": True}

    # --- the worker ---

    def _event(self, type: str, s: Session, sequence_id=None, timestamp=None, unit: WorkUnit | None = None, **rest) -> None:
        data = rest.pop("data", {})
        if unit and unit.id is not None:
            data = {**data, "request_id": unit.id}
        self.emit([Event(type, s.sid, unit.generation if unit else s.generation, sequence_id, timestamp, data, **rest)])

    def _ready(self, now: float) -> list[WorkUnit]:
        """All that could run now."""
        out = []
        for s in self.sessions.values():
            n = s.options.chunk_frames
            if len(s.queue) >= n:
                since = s.queue[n - 1].arrived
                out.append(WorkUnit("encode", s.sid, s.generation, OFFLINE if s.options.offline else ENCODE, since,
                                    since + s.options.deadline_ms / 1000 if s.options.deadline_ms else float("inf"), fresh=s.chunk, output=s.options.output))
            expired = [u for u in s.requests if u.deadline < now and not u.automatic]
            if expired:
                self._cancel(s, expired, "deadline")
                s.requests = [u for u in s.requests if not u.cancelled]
            if s.output_cursor >= 0:
                out += s.requests
        return out

    def _prepare(self, u: WorkUnit, key=None) -> bool:
        """Gives a unit what it needs to run, if that makes its key the wanted one."""
        s = self.sessions[u.sid]
        held = self.cache.held.setdefault(u.sid, deque())
        if u.kind == "encode":
            while True:
                k, total = self.backend.plan([b.id for b in held], u.fresh, s.window)
                k = "encode", s.shape, k
                if key is not None and k != key:
                    return False
                self.cache.slide(u.sid, total - u.fresh)
                if len(self.cache.free) >= u.fresh:
                    break
                if not self.cache.forget():  # from this session, maybe
                    return False
            u.key, u.pins = k[2], self.cache.pin(list(held))
            new = self.cache.take(u.fresh)
            u.blocks = [b.id for b in u.pins] + new
            frames = [s.queue.popleft() for _ in range(s.options.chunk_frames)]
            u.frames, u.info = [f.pixels for f in frames], {"frames": frames}
            u.sequence_id, u.timestamp = frames[-1].sequence_id, frames[-1].timestamp
            self._drained(s)
        elif u.pins:  # goes on
            if key is not None:
                return False
            s.requests.remove(u)
        else:
            blocks = list(held)[-u.context if u.context else 0:]
            goal = None
            if u.goal is not None:
                goal = next((b for b in held if b.first <= u.goal <= b.last), None)
                if goal is None:
                    raise ValueError(f"observation {u.goal} is not in the window (any more)")
            before = u.blocks, u.goal
            u.blocks, u.metadata, u.goal = [b.id for b in blocks], [b.metadata for b in blocks], goal and goal.id
            k = u.kind, None, self.backend.request_key(u)
            if key is not None and k != key:
                u.blocks, u.goal = before
                return False
            u.key = k[2]
            u.pins = self.cache.pin(blocks + [goal] * (goal is not None))
            u.sequence_id, u.timestamp = blocks[-1].last, blocks[-1].until
            s.requests.remove(u)
        s.running.append(u)
        u.started = u.started or time.monotonic()
        return True

    def _drained(self, s: Session) -> None:
        if s.waiting:
            o, s.waiting = s.waiting, None
            if not self._enqueue(s, o):
                s.waiting = o
        if s.full and not s.waiting and len(s.queue) <= s.options.queue_frames // 2:
            s.full = False
            self._event("backpressure", s, s.input_cursor, s.input_time, data={"state": "off", "queued_frames": len(s.queue),
                                                                              "capacity": s.options.queue_frames, "policy": s.options.policy})

    def _pick(self) -> tuple[list[WorkUnit], float | None]:
        """The next batch, or how long to wait for one."""
        now = time.monotonic()
        units = self._ready(now)
        if not units:
            return [], None
        if self.turn % FAIR == FAIR - 1:
            units.sort(key=lambda u: u.created)
        else:
            units.sort(key=lambda u: (u.priority, u.deadline, u.created))
        batch, key, limit = [], None, 1
        for u in units:
            if len(batch) >= limit:
                break
            s = self.sessions[u.sid]
            if u.kind != "encode" and u.generation != s.generation:
                continue
            try:
                if not self._prepare(u, key):
                    continue
            except ValueError as e:
                s.requests.remove(u)
                self._failed(s, u, "invalid_request", str(e))
                continue
            batch.append(u)
            if key is None:
                key, limit = (u.kind, s.shape if u.kind == "encode" else None, u.key), self.backend.limit(u.key)
        return batch, 0.0

    def _hold_back(self) -> float:
        """How long a batch should wait for others: not at all when everybody is in it already."""
        if not self.cfg.max_wait_ms:
            return 0.0
        now = time.monotonic()
        units = self._ready(now)
        encodes = [u for u in units if u.kind == "encode"]
        if not units or len(units) > len(encodes) or len(encodes) >= len(self.sessions):
            return 0.0
        return max(0.0, min(min(u.created + self.cfg.max_wait_ms / 1000, u.deadline) for u in encodes) - now)

    def step(self) -> bool:
        """Runs one batch, if there is one."""
        with self.changed:
            batch, _ = self._pick()
        if not batch:
            return False
        start = time.monotonic()
        results = self._run(batch)
        with self.changed:
            self.stats["batches"] += 1
            self.stats["units"] += len(batch)
            self.turn += 1
            self.busy += time.monotonic() - start
            for u, r in zip(batch, results):
                self._finish(u, r, len(batch))
        if any(isinstance(r, Exception) and not isinstance(r, torch.OutOfMemoryError) for r in results):
            self.failures += 1
            if self.failures >= DEADLY:
                raise RuntimeError(f"{DEADLY} batches failed in a row") from next(r for r in results if isinstance(r, Exception))
        else:
            self.failures = 0
        return True

    def _run(self, batch: list[WorkUnit]) -> list:
        try:
            return self.backend.encode(batch) if batch[0].kind == "encode" else self.backend.request(batch)
        except torch.OutOfMemoryError as e:
            error = e.with_traceback(None)
        except Exception as e:  # noqa: BLE001 - whatever it is, only these units are affected
            log.exception("a batch failed")
            return [e] * len(batch)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(batch) == 1:
            return [error]
        half = len(batch) // 2
        return self._run(batch[:half]) + self._run(batch[half:])

    def _failed(self, s: Session, u: WorkUnit, code: str, message: str) -> None:
        self.stats["errors"] += 1
        self._event("worker_error", s, u.sequence_id, u.timestamp, u, data={"kind": u.kind}, error={"code": code, "message": message})

    def _finish(self, u: WorkUnit, r, size: int) -> None:
        s = self.sessions.get(u.sid)
        if s:
            s.running = [x for x in s.running if x is not u]
            if isinstance(r, Result) and r.more and not u.cancelled:
                return s.requests.append(u)
        self._unpin(u)
        new = u.blocks[len(u.blocks) - u.fresh:] if u.kind == "encode" else []
        if u.cancelled or s is None or s.generation != u.generation:
            self.stats["stale"] += 1
            return self.cache.give_back(new)
        now = time.monotonic()
        latency = {"queue_ms": round((u.started - u.created) * 1000, 3), "run_ms": round((now - u.started) * 1000, 3),
                   "total_ms": round((now - u.created) * 1000, 3), "batch": size}
        frames = u.info.pop("frames", [])
        if isinstance(r, Exception):
            self.cache.give_back(new)
            self._failed(s, u, "out_of_memory" if isinstance(r, torch.OutOfMemoryError) else "backend_error", str(r)[:500])
            for q in sorted({f.sequence_id for f in frames}):
                mine = [f for f in frames if f.sequence_id == q]
                self._drop(s, q, mine[0].timestamp, len(mine), "worker_error", "could not be encoded")
            return
        per = self.backend.frames_per_block
        if u.kind != "encode":
            kind = {"predict": "prediction", "rollout": "rollout_result", "task": "task_result"}[u.kind]
            data = {**r.info, "context_frames": len(u.blocks) * per}
            if u.horizon:
                data["horizon_frames"] = u.horizon * per
            if u.task:
                data["task"] = u.task
            return self._event(kind, s, u.sequence_id, u.timestamp, u, data=data, array=r.array, latency=latency)
        for i, b in enumerate(new):
            f = frames[i * per:(i + 1) * per]
            self.cache.add(s.sid, Block(b, u.generation, self.backend.revision, f[0].sequence_id, f[-1].sequence_id,
                                        f[0].timestamp, f[-1].timestamp, f[-1].metadata))
        again = self.backend.capabilities.temporal_cache
        self.cache.stats["hits"] += (len(u.blocks) - u.fresh) * again
        self.cache.stats["misses"] += u.fresh if again else len(u.blocks)
        s.output_cursor = u.sequence_id
        s.counts["frames"] += len(frames)
        self.stats["frames"] += len(frames)
        self.stats["late"] += now > u.deadline
        self.waits.append(now - u.created)
        self._event("latent_update", s, u.sequence_id, u.timestamp, latency=latency, array=r.array,
                    data={**r.info, "sequence_ids": [frames[0].sequence_id, frames[-1].sequence_id], "context_frames": len(u.blocks) * per})
        if not s.interrupted:
            old = [x for x in s.requests if x.automatic]
            self._cancel(s, old, "superseded")
            s.requests = [x for x in s.requests if not x.cancelled] + self._automatic(s)
            for x in s.requests:
                if x.automatic:
                    x.created = now

    def run(self) -> None:
        while True:
            with self.changed:
                while not self.stopped:
                    wait = self._hold_back()
                    if not wait and self._ready(time.monotonic()):
                        break
                    self.changed.wait(wait or None)
                if self.stopped:
                    return
            self.step()

    def stop(self) -> None:
        with self.changed:
            self.stopped = True
            self.changed.notify()

    def report(self) -> dict:
        with self.changed:
            waits = sorted(self.waits) or [0.0]
            return {**self.stats, "busy_seconds": round(self.busy, 3), "sessions": len(self.sessions),
                    "queued_frames": sum(len(s.queue) for s in self.sessions.values()),
                    "pending_requests": sum(len(s.requests) for s in self.sessions.values()),
                    "cache_hits": self.cache.stats["hits"], "cache_misses": self.cache.stats["misses"],
                    "cache_evictions": self.cache.stats["evictions"], "free_blocks": len(self.cache.free), "blocks": self.cache.num_blocks,
                    "encode_ms": {f"p{p}": round(waits[min(len(waits) - 1, len(waits) * p // 100)] * 1000, 1) for p in (50, 99)}}
