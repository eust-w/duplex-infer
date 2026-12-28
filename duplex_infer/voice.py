"""Serves a model that listens and speaks at once (see moshi.py) to many people.

Everybody sends sound all the time, and is due a frame of speech for every 80 ms of it. Whoever has
sent a whole frame joins the next batch, so batches grow by themselves when the GPU gets busier.

Sessions with the same prompt (a voice and a role, for models like PersonaPlex) share what the model computed for it.
"""
from __future__ import annotations

import asyncio
import glob
import io
import itertools
import json
import os
import tarfile
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np
import torch
from aiohttp import WSMsgType, web

from .mimi import FRAME, RATE
from .moshi import TOP_K, FrameGraphs, Moshi, MoshiConfig, Prompt, VoiceSample, find
from .ops import download
from .realtime import VoiceTalk
from .server import EngineClient, Front
from .wire import drain, dumps

BACKLOG = 600 * RATE  # samples that a session may send ahead
IDLE = 300  # seconds without any sound until a session is closed
SOUNDS = (".wav", ".flac", ".mp3", ".ogg")


@dataclass
class VoiceConfig:
    max_sessions: int = 32
    kv_memory_gb: float = 32.0
    num_blocks: int = 0  # overrides kv_memory_gb
    block_size: int = 16
    context: int | None = None  # frames that the model looks back, at most what it was trained for
    max_frames: int = 1 << 17  # the length of a conversation, 2.9 hours
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    cuda_graphs: bool = True
    voices: str | None = None  # a directory with recordings to speak like, next to those that come with the model


@dataclass
class Voice:
    """How to pick text and speech; no temperature means the most likely."""
    temperature: float = 0.8
    top_k: int = TOP_K
    text_temperature: float = 0.7
    text_top_k: int = 25
    seed: int | None = None
    voice: str | None = None  # by name
    instructions: str | None = None  # who to be

    def __post_init__(self):
        for name in ("voice", "instructions"):
            if not isinstance(getattr(self, name), (str, type(None))):
                raise ValueError(f"{name} has to be text")
        for name in ("temperature", "text_temperature"):
            setattr(self, name, float(getattr(self, name)))
            if not 0 <= getattr(self, name) <= 10:
                raise ValueError(f"{name} has to be between 0 and 10")
        for name in ("top_k", "text_top_k"):
            setattr(self, name, int(getattr(self, name)))
            if not 1 <= getattr(self, name) <= TOP_K:
                raise ValueError(f"{name} has to be between 1 and {TOP_K}")
        if self.seed is not None:
            self.seed = int(self.seed) % 2**63


@dataclass
class Frame:
    """What a session gets for a frame it sent. The first ones only bring the model up to speed: no sound yet."""
    sid: str
    sound: bytes | None = None  # 16-bit samples
    text: int | None = None
    error: str | None = None  # the session is over


@dataclass
class _Role:
    """A prompt in memory. Its blocks are its own; sessions read them."""
    prompt: Prompt
    users: int = 0


def load_voices(model: str, extra: str | None, delays) -> dict:
    """Name -> VoiceSample, or samples [V, FRAME] of a recording that has yet to be encoded."""
    voices = {}

    def published(file):
        return VoiceSample.published(torch.load(file, map_location="cpu", weights_only=True), delays)

    archive = os.path.join(model, "voices.tgz")
    if os.path.exists(archive):
        with tarfile.open(archive) as tar:
            for m in tar:
                if m.isfile() and m.name.endswith(".pt"):
                    voices[os.path.basename(m.name)[:-3]] = published(io.BytesIO(tar.extractfile(m).read()))
    for folder in (os.path.join(model, "voices"), extra):
        for file in sorted(glob.glob(os.path.join(folder, "*"))) if folder else ():
            name, kind = os.path.splitext(os.path.basename(file))
            if kind == ".pt":
                voices[name] = published(file)
            elif kind in SOUNDS:
                import sphn

                x = torch.from_numpy(sphn.read(file, sample_rate=RATE)[0][0]).float()
                x *= 10 ** (-24 / 20) / x.square().mean().sqrt().clamp(min=1e-4)  # about as loud as in training
                voices[name] = torch.nn.functional.pad(x, (0, -len(x) % FRAME)).clamp(-1, 1).view(-1, FRAME)
    return voices


@dataclass
class _Session:
    sid: str
    slot: int
    voice: Voice
    noise: torch.Generator | None
    sound: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int16))
    due: deque = field(default_factory=deque)  # when each whole frame in there was complete
    step: int = 0
    blocks: list = field(default_factory=list)
    dropped: int = 0  # blocks that the window has moved past
    start: int = 1  # the step at which the conversation begins
    prompt: _Role | None = None
    shared: int = 0  # how many of its first blocks belong to the prompt


class VoiceEngine:
    def __init__(self, moshi: Moshi, cfg: VoiceConfig, num_blocks: int):
        self.moshi, self.cfg = moshi, cfg
        self.graphs = FrameGraphs(moshi, cfg.max_sessions, cfg.cuda_graphs)
        self.free, self.slots = list(range(num_blocks - 1, 0, -1)), list(range(cfg.max_sessions, 0, -1))
        self.sessions: dict[str, _Session] = {}
        self.stats = {"frames": 0, "steps": 0, "busy_seconds": 0.0, "shortened": 0, "late": 0, "prompts": 0}
        self.waits: deque = deque(maxlen=2000)
        self.voices: dict[str, VoiceSample] = {}
        self.roles: OrderedDict[tuple, _Role] = OrderedDict()  # least recently used first
        # What prompts may take at most, so that two blocks are left for everybody.
        self.role_room = num_blocks - 1 - 2 * cfg.max_sessions

    @classmethod
    def load(cls, path: str, cfg: VoiceConfig) -> "VoiceEngine":
        c = MoshiConfig.read(path)
        per_block = 2 * cfg.block_size * c.dim * c.num_layers * torch.empty((), dtype=cfg.dtype).element_size()
        n = cfg.num_blocks or int(cfg.kv_memory_gb * 2**30 // per_block)
        if n < 2 * cfg.max_sessions + 1:
            raise ValueError(f"{n} blocks of KV are too few for {cfg.max_sessions} sessions")
        moshi = Moshi.load(path, num_blocks=n, block_size=cfg.block_size, sessions=cfg.max_sessions + 1, device=cfg.device,
                           dtype=cfg.dtype, context=cfg.context, max_frames=cfg.max_frames)
        if moshi.context < 2 * cfg.block_size:
            raise ValueError(f"the model has to look back {2 * cfg.block_size} frames at least")
        e = cls(moshi, cfg, n)
        for name, x in load_voices(path, cfg.voices, c.delays).items():
            e.voices[name] = x if isinstance(x, VoiceSample) else VoiceSample(moshi.listen(x, 0))
        return e

    def _role(self, voice: Voice, words: list[int]) -> _Role:
        """The prompt for this voice and these words, read now unless it is still in memory."""
        key = voice.voice, tuple(words)
        if key not in self.roles:
            if voice.voice and voice.voice not in self.voices:
                raise ValueError(f"unknown voice {voice.voice!r}; there are {sorted(self.voices)}")
            sample = self.voices.get(voice.voice)
            length = self.moshi.prompt_length(words, sample)
            need = -(-length // self.cfg.block_size)
            if (need + 2) * self.cfg.block_size > self.moshi.context:
                raise ValueError(f"the prompt takes {length} frames, too much of the {self.moshi.context} that the model looks back")
            for old in [k for k, r in self.roles.items() if not r.users]:
                if sum(len(r.prompt.blocks) for r in self.roles.values()) + need <= self.role_room and len(self.free) >= need:
                    break
                self.free += self.roles.pop(old).prompt.blocks
            if sum(len(r.prompt.blocks) for r in self.roles.values()) + need > self.role_room:
                raise ValueError("no memory left for another prompt")
            while len(self.free) < need:
                self._forget()
            blocks = [self.free.pop() for _ in range(need)]
            try:
                self.roles[key] = _Role(self.moshi.read(words, sample, blocks))
            except BaseException:
                self.free += blocks
                raise
            self.stats["prompts"] += 1
        self.roles.move_to_end(key)
        return self.roles[key]

    def _forget(self) -> None:
        """Whoever holds most forgets a bit."""
        s = max(self.sessions.values(), key=lambda s: len(s.blocks) - s.shared)
        self.free.append(s.blocks.pop(s.shared))
        s.dropped += 1
        self.stats["shortened"] += 1

    def open(self, sid: str, voice: Voice, words: list[int] = ()) -> str | None:
        """words: the tokens of the instructions. Returns why not, if there is a reason."""
        if not self.slots:
            return "all sessions are taken"
        role = None
        if words or voice.voice:
            try:
                role = self._role(voice, words)
            except ValueError as e:
                return str(e)
        noise = None
        if voice.seed is not None:
            noise = torch.Generator(self.moshi.device).manual_seed(voice.seed)
        s = self.sessions[sid] = _Session(sid, self.slots.pop(), voice, noise)
        if role:
            p, own = role.prompt, None
            role.users += 1
            s.prompt, s.start, s.step, s.shared = role, p.length, p.length, p.length // self.cfg.block_size
            s.blocks = p.blocks[:s.shared]
            if p.length % self.cfg.block_size:
                if not self.free:
                    self._make_free()
                own = self.free.pop()
                s.blocks.append(own)
            self.moshi.begin(p, s.slot, own, *self._choices([s]))

    def _make_free(self) -> None:
        """Memory for one more block: from prompts that nobody uses, or else from the longest conversation."""
        for key, r in self.roles.items():
            if not r.users:
                self.free += self.roles.pop(key).prompt.blocks
                return
        self._forget()

    def _choices(self, batch: list[_Session]):
        noise = torch.empty(len(batch), 1 + self.moshi.cfg.dep_q, TOP_K, device=self.moshi.device).exponential_()
        for i, s in enumerate(batch):
            if s.noise:
                noise[i].exponential_(generator=s.noise)
        return (torch.tensor([(s.voice.text_temperature, s.voice.temperature) for s in batch], dtype=torch.float32),
                torch.tensor([(s.voice.text_top_k, s.voice.top_k) for s in batch]),
                noise.clamp_(min=1e-30).log_().neg_())

    def hear(self, sid: str, sound: np.ndarray) -> str | None:
        s = self.sessions.get(sid)
        if s is None:
            return None
        if len(s.sound) + len(sound) > BACKLOG:
            self.close(sid)
            return "too much sound sent ahead"
        s.sound = np.concatenate((s.sound, sound))
        s.due.extend([time.monotonic()] * (len(s.sound) // FRAME - len(s.due)))

    def close(self, sid: str) -> None:
        s = self.sessions.pop(sid, None)
        if s:
            self.slots.append(s.slot)
            self.free += s.blocks[s.shared:]
            if s.prompt:
                s.prompt.users -= 1

    @property
    def has_work(self) -> bool:
        return any(s.due for s in self.sessions.values())

    def _make_room(self, s: _Session) -> None:
        """A place for the keys of the next frame. The window moves by whole blocks, so the model sees up to
        block_size - 1 frames less than its context. It never moves past a prompt."""
        size = self.cfg.block_size
        while s.step + 1 - s.dropped * size > self.moshi.context:
            self.free.append(s.blocks.pop(s.shared))
            s.dropped += 1
        if s.step // size - s.dropped < len(s.blocks):
            return
        if not self.free:
            self._make_free()
        s.blocks.append(self.free.pop())

    def step(self) -> list[Frame]:
        out, size, m = [], self.cfg.block_size, self.moshi
        batch = []
        for s in sorted((s for s in self.sessions.values() if s.due), key=lambda s: s.due[0]):
            if s.step >= self.cfg.max_frames:
                out.append(Frame(s.sid, error="the conversation has reached its maximal length"))
                self.close(s.sid)
            else:
                batch.append(s)
        if not batch:
            return out
        start = time.monotonic()
        for s in batch:
            self._make_room(s)
        n, sound = len(batch), torch.from_numpy(np.stack([s.sound[:FRAME] for s in batch])).float() / 32768
        speech, text = self.graphs.run(
            sound, torch.tensor([s.slot for s in batch]), torch.tensor([s.step for s in batch]),
            torch.tensor([s.start for s in batch]), torch.tensor([s.blocks[-1] * size + s.step % size for s in batch]),
            *self._choices(batch), torch.tensor([s.step + 1 - s.dropped * size for s in batch], dtype=torch.int32),
            torch.tensor([b for s in batch for b in s.blocks], dtype=torch.int32))
        speech, text = download([(speech.clamp(-1, 1) * 32767).round().short(), text])()
        now = time.monotonic()
        for i, s in enumerate(batch):
            known = s.step >= m.max_delay
            out.append(Frame(s.sid, speech[i].numpy().tobytes() if known else None, int(text[i]) if known else None))
            s.sound, s.step = s.sound[FRAME:], s.step + 1
            wait = now - s.due.popleft()
            self.waits.append(wait)
            self.stats["late"] += wait > FRAME / RATE
        self.stats["frames"] += n
        self.stats["steps"] += 1
        self.stats["busy_seconds"] += now - start
        return out

    def report(self) -> dict:
        waits = sorted(self.waits) or [0.0]
        return {**self.stats, "sessions": len(self.sessions), "free_slots": len(self.slots), "free_blocks": len(self.free),
                "prompts_kept": len(self.roles),                 "wait_ms": {f"p{p}": round(waits[min(len(waits) - 1, len(waits) * p // 100)] * 1000, 1) for p in (50, 99)}}


def voice_main(path: str, cfg: VoiceConfig, recv, send) -> None:
    """The engine process."""
    engine = VoiceEngine.load(path, cfg)
    engine.open("warmup", Voice())
    engine.hear("warmup", np.zeros(4 * FRAME, np.int16))
    while engine.has_work:
        engine.step()
    engine.close("warmup")
    engine.stats = dict.fromkeys(engine.stats, 0)
    engine.waits.clear()
    send.send(("ready", None))
    while True:
        while not engine.has_work or recv.poll():
            try:
                commands = recv.recv()
            except EOFError:
                return
            for kind, sid, *rest in commands:
                if kind == "stats":
                    send.send(("stats", sid, engine.report()))
                    continue
                problem = {"open": engine.open, "sound": engine.hear, "close": engine.close}[kind](sid, *rest)
                if problem:
                    send.send(("events", [Frame(sid, error=problem)]))
        send.send(("events", engine.step()))


class Pieces:
    """Text from the tokens of a SentencePiece vocabulary."""

    def __init__(self, file: str):
        import sentencepiece

        self.model = sentencepiece.SentencePieceProcessor(file)

    def role(self, instructions: str | None) -> list[int]:
        """As PersonaPlex was trained to read them."""
        text = (instructions or "").strip()
        return self.model.encode(f"<system> {text.removeprefix('<system>').removesuffix('<system>').strip()} <system>") if text else []

    def __call__(self, token: int | None) -> str:
        if token in (None, 0, 3):  # nothing said, mostly
            return ""
        return self.model.id_to_piece(token).replace("\u2581", " ")


class _Call:
    """A session in the engine, seen from a connection."""

    def __init__(self, server: "VoiceServer", put):
        self.server, self.put, self.sid, self.started = server, put, f"vx_{uuid.uuid4().hex}", False

    def start(self, voice: Voice) -> None:
        words = self.server.text.role(voice.instructions)
        self.started = True
        self.server.engine.start_session(self.sid, self.put, voice, words)

    def sound(self, samples) -> None:
        if len(samples):
            self.server.engine.send(("sound", self.sid, samples))


class VoiceServer(Front):
    page = "voice"

    def __init__(self, path: str, cfg: VoiceConfig, api_key: str | None = None):
        super().__init__(path, EngineClient(path, cfg, main=voice_main, daemon=True), api_key)
        self.max_sessions, self.count = cfg.max_sessions, 0
        self.text, self.lag = Pieces(find(path)[2]), max(MoshiConfig.read(path).delays)

    def routes(self) -> list:
        return [web.get("/v1/voice", self.voice), web.get("/v1/realtime", self.realtime), web.get("/api/chat", self.original)]

    async def prometheus(self, _):
        flat = await self.engine.stats()
        flat |= {f"wait_ms_{k}": v for k, v in flat.pop("wait_ms").items()}
        return web.Response(text="".join(f"duplex_voice_{k} {v}\n" for k, v in flat.items()))

    async def _talk(self, request, make):
        """Runs a session. make(call) returns what handles the messages that come in, returning answers to them; what
        turns a frame into messages; what turns an exception into messages; and the first messages."""
        if self.count >= self.max_sessions:  # before the handshake, where load balancers and clients can see it
            return web.json_response({"error": {"message": "all sessions are taken, try again later"}}, status=503, headers={"Retry-After": "5"})
        self.count += 1
        try:
            return await self._talk_now(request, make)
        finally:
            self.count -= 1

    async def _talk_now(self, request, make):
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=64 * 2**20, protocols=("realtime",))
        await ws.prepare(request)
        outbox: asyncio.Queue = asyncio.Queue()
        call = _Call(self, outbox.put_nowait)
        receive, write, refuse, first = make(call)

        def put(messages) -> None:
            for m in messages:
                outbox.put_nowait(m)

        async def writer():
            while True:
                for frame in await drain(outbox):
                    for m in write(frame) if isinstance(frame, Frame) else [frame]:
                        await (ws.send_bytes(m) if isinstance(m, bytes) else ws.send_str(dumps(m).decode()))
                    if isinstance(frame, Frame) and frame.error:
                        await ws.close(code=1008, message=frame.error.encode()[:120])
                        return

        put(first)
        writing = asyncio.create_task(writer())
        try:
            while True:
                try:
                    msg = await ws.receive(timeout=IDLE)
                except asyncio.TimeoutError:
                    await ws.close(code=1008, message=b"idle for too long")
                    break
                if msg.type not in (WSMsgType.TEXT, WSMsgType.BINARY):
                    break
                try:
                    put(receive(msg.data))
                except (ValueError, TypeError, KeyError, AttributeError) as e:
                    put(refuse(e, msg.data))
        finally:
            writing.cancel()
            if call.started:
                self.engine.close(call.sid)
        return ws

    async def voice(self, request):
        """Text: {"type": "session.create", ...Voice}. After that, binary messages of 16-bit samples of any length,
        both ways, and from here also {"type": "text", "text", "frame"} as the words are spoken."""
        rest, count = b"", itertools.count()

        def make(call):
            def receive(data):
                nonlocal rest
                if isinstance(data, bytes) and call.started:
                    data = rest + data
                    whole = len(data) // 2 * 2
                    rest = data[whole:]
                    call.sound(np.frombuffer(data[:whole], "<i2"))
                    return []
                if isinstance(data, bytes) or call.started or (m := json.loads(data)).pop("type", None) != "session.create":
                    raise ValueError("send session.create first, then 16-bit samples")
                call.start(Voice(**m))
                return [{"type": "session.created", "session_id": call.sid, "sample_rate": RATE, "frame_samples": FRAME, "lag_frames": self.lag}]

            return receive, write, lambda e, _: [{"type": "error", "message": str(e)}], []

        def write(frame):
            if frame.error:
                return [{"type": "error", "message": frame.error}]
            if frame.sound is None:
                return []
            i, text = next(count), self.text(frame.text)
            return [frame.sound] + ([{"type": "text", "text": text, "frame": i}] if text else [])

        return await self._talk(request, make)

    async def realtime(self, request):
        """See realtime.py."""
        def make(call):
            talk = VoiceTalk(call, Voice, self.text, self.model_name)
            return talk.receive, talk.write, talk.refuse, talk.begin()

        return await self._talk(request, make)

    async def original(self, request):
        """The protocol of the original server, for its clients: Opus both ways."""
        try:
            import sphn
        except ImportError:
            return web.json_response({"error": {"message": "pip install sphn for this protocol"}}, status=501)
        reader, writer = sphn.OpusStreamReader(RATE), sphn.OpusStreamWriter(RATE)

        def make(call):
            def receive(data):
                if isinstance(data, bytes) and data[:1] == b"\x01":
                    call.sound((np.clip(reader.append_bytes(data[1:]), -1, 1) * 32767).astype(np.int16))
                return []

            call.start(Voice())
            return receive, write, lambda *_: [], [b"\x00"]

        def write(frame):
            if frame.sound is None:
                return []
            data, text = writer.append_pcm(np.frombuffer(frame.sound, np.int16).astype(np.float32) / 32768), self.text(frame.text)
            return [b"\x01" + data] * bool(data) + [b"\x02" + text.encode()] * bool(text)

        return await self._talk(request, make)
