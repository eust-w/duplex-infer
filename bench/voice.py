"""Measures models that listen and speak at once. Usage:
  voice.py steps DIR [N...]            how long a frame takes for N sessions, with a new and with a full window
  voice.py load URL N [SECONDS AHEAD SPREAD]  N people talking in real time, after AHEAD seconds sent as fast as they are
                                       answered. With SPREAD 0 everybody's frames come at the same moment, not evenly
                                       spread. A URL that ends in /v1/realtime can be that of SGLang-Omni, too
  voice.py talk URL SECONDS OUT        two sessions talk to each other; writes what they said to OUT-0.npy, OUT-1.npy
  voice.py original DIR SOUND [N...]   the original implementation: how long a frame takes for N sessions in
                                       lockstep, and whether its greedy answer to SOUND is the same as ours"""
import asyncio
import base64
import sys
import time

import numpy as np

FRAME = 1920


def show(what, **kw):
    print("RESULT", what, " ".join(f"{k}={round(v, 1) if isinstance(v, float) else v}" for k, v in kw.items()), flush=True)


def ours(path, sessions, **kw):
    from duplex_infer.voice import VoiceConfig, VoiceEngine
    return VoiceEngine.load(path, VoiceConfig(max_sessions=sessions, **kw))


def steps(path, *counts):
    import torch

    from duplex_infer.voice import Voice

    counts = [int(n) for n in counts] or [1, 8, 16, 24, 32]
    e = ours(path, max(counts), kv_memory_gb=1.5 * max(counts))
    show("loaded", gib=torch.cuda.max_memory_allocated() / 2**30)
    size, context = e.cfg.block_size, e.moshi.context
    for kind in ("read", "shared"):  # a prompt of 100 frames, for the first session and for the next one
        took = []
        for i in range(8):
            torch.cuda.synchronize()
            start = time.perf_counter()
            e.open("x", Voice(), [1000 + (i if kind == "read" else 0)] * 88)
            torch.cuda.synchronize()
            took.append((time.perf_counter() - start) * 1000)
            e.close("x")
        show("prompt", kind=kind, p50_ms=sorted(took[1:])[3])
    rng = np.random.default_rng(0)
    for full in (False, True):
        for n in counts:
            for i in range(n):
                e.open(str(i), Voice())
                if full:  # the time does not depend on what the window contains
                    s = e.sessions[str(i)]
                    s.blocks, s.step = [e.free.pop() for _ in range(context // size)], context // size * size
                e.hear(str(i), rng.integers(-3000, 3000, 45 * FRAME).astype(np.int16))
            took = []
            while e.has_work:
                start = time.perf_counter()
                e.step()
                took.append((time.perf_counter() - start) * 1000)
            took = sorted(took[5:])
            show("steps", sessions=n, window="full" if full else "new", p50_ms=took[len(took) // 2], max_ms=took[-1])
            for i in range(n):
                e.close(str(i))


class Realtime:
    """What VoiceClient does, over /v1/realtime, with nothing that only one server has. ``lag`` is measured."""

    def __init__(self, url, lag=0):
        self.url, self.lag, self.sent, self.rest, self.ready = url, lag, 0, b"", []

    async def __aenter__(self):
        import aiohttp

        self.http = aiohttp.ClientSession()
        try:
            for attempt in range(60):  # a session that has just ended may still have its place
                try:
                    self.ws = await self.http.ws_connect(self.url, max_msg_size=0)
                    break
                except aiohttp.WSServerHandshakeError as e:
                    if e.status != 503 or attempt == 59:
                        raise
                    await asyncio.sleep(0.5)
            await self.until("session.created")
            await self.ws.send_json({"type": "session.update", "event_id": "start", "session": {"type": "realtime", "output_modalities": ["audio"]}})
            await self.until("session.updated")
        except BaseException:
            await self.http.close()
            raise
        return self

    async def __aexit__(self, *_):
        await self.ws.close()
        await self.http.close()

    async def event(self):
        m = await self.ws.receive()
        if m.type.name != "TEXT":
            raise ConnectionError(f"closed: {m.type.name} {m.data} {m.extra}")
        m = m.json()
        if m["type"] == "error":
            raise RuntimeError(str(m["error"]))
        return m

    async def until(self, kind):
        while (await self.event())["type"] != kind:
            pass

    async def hear(self, sound):
        for i in range(0, len(sound), 2 * FRAME):
            await self.ws.send_json({"type": "input_audio_buffer.append", "event_id": f"a{self.sent}", "sglang": {"seq": self.sent},
                                     "audio": base64.b64encode(sound[i:i + 2 * FRAME]).decode()})
            self.sent += 1

    async def recv(self):
        while not self.ready:
            m = await self.event()
            if m["type"] == "response.output_audio.delta":
                self.rest += base64.b64decode(m["delta"])
                while len(self.rest) >= 2 * FRAME:
                    self.ready.append(self.rest[:2 * FRAME])
                    self.rest = self.rest[2 * FRAME:]
        return self.ready.pop(0)

    @classmethod
    async def measure(cls, url, frames=12):
        """How many frames of sound a server has to hear before the first one that it says: they are sent one by one."""
        async with cls(url) as c:
            got, behind = 0, []
            for _ in range(frames):
                await c.hear(bytes(2 * FRAME))
                patience = 1
                while True:
                    try:
                        await asyncio.wait_for(c.recv(), patience)
                    except asyncio.TimeoutError:
                        break
                    got, patience = got + 1, 0.3
                behind.append(c.sent - got)
            if len(set(behind[-6:])) != 1:
                raise RuntimeError(f"the delay is not constant: {behind}")
            return behind[-1]


async def load(url, n, seconds=40, ahead=0, spread=1):
    from duplex_infer.client import VoiceClient

    lag = await Realtime.measure(url) if url.endswith("/v1/realtime") else None
    n, frames, ahead = int(n), int(float(seconds) * 12.5), int(float(ahead) * 12.5)
    waits, gaps, failed = [], [], []
    everybody, begin = asyncio.Barrier(n), 0

    async def person(i):
        nonlocal begin
        sound = np.random.default_rng(i).integers(-2000, 2000, (ahead + frames, FRAME)).astype("<i2")
        sent = {}
        async with VoiceClient(url) if lag is None else Realtime(url, lag) as c:
            room = asyncio.Semaphore(25)  # frames without an answer, while going ahead

            async def listen():
                got = 0
                while got < ahead + frames - c.lag:
                    m = await c.recv()
                    if isinstance(m, bytes):
                        at = got + c.lag
                        got += 1
                        room.release()
                        if at in sent:
                            waits.append(time.perf_counter() - sent[at])
                        if got == ahead - c.lag:
                            caught_up.set()
                    elif m["type"] == "error":
                        raise RuntimeError(m["message"])

            caught_up = asyncio.Event()
            listening = asyncio.create_task(listen())
            if ahead:
                for t in range(ahead):
                    while room.locked() and not listening.done():
                        await asyncio.sleep(0.002)
                    if listening.done():
                        break
                    await room.acquire()
                    await c.hear(sound[t].tobytes())
                await asyncio.wait({listening, asyncio.create_task(caught_up.wait())}, return_when=asyncio.FIRST_COMPLETED)
            await everybody.wait()
            begin = begin or time.perf_counter() + 0.02
            start = begin + 0.08 * i / n * float(spread)  # unless told otherwise, nobody's frames are in step with anyone's
            for t in range(frames):
                due = start + 0.08 * t
                await asyncio.sleep(max(0, due - time.perf_counter()))
                gaps.append(time.perf_counter() - due)
                sent[ahead + t] = time.perf_counter()
                await c.hear(sound[ahead + t].tobytes())
            await listening

    async def safe(i):
        try:
            await person(i)
        except Exception as e:  # noqa: BLE001
            failed.append(repr(e))
            await everybody.abort()

    start = time.perf_counter()
    await asyncio.gather(*(safe(i) for i in range(n)))
    if failed:
        print("FAILED", len(failed), failed[0])
    w, g = np.array(waits) * 1000, np.array(gaps) * 1000
    if len(w):
        show("load", sessions=n, ahead_s=ahead / 12.5, spread=float(spread), frames=len(w), p50_ms=np.percentile(w, 50), p99_ms=np.percentile(w, 99),
             max_ms=w.max(), late_percent=100 * float((w > 80).mean()), client_p99_ms=np.percentile(g, 99), took_s=time.perf_counter() - start)


async def talk(url, seconds, out):
    from duplex_infer.client import VoiceClient

    async with VoiceClient(url, seed=1) as a, VoiceClient(url, seed=2) as b:
        both, said, words = (a, b), ([], []), ([], [])
        for c in both:
            await c.hear(bytes(2 * FRAME * (c.lag + 1)))
        for _ in range(int(float(seconds) * 12.5)):
            for i, c in enumerate(both):
                while not isinstance(m := await c.recv(), bytes):
                    words[i].append((m.get("frame"), m.get("text", m)))
                said[i].append(m)
            await a.hear(said[1][-1])
            await b.hear(said[0][-1])
    for i in range(2):
        np.save(f"{out}-{i}.npy", np.frombuffer(b"".join(said[i]), "<i2"))
    turns = []
    for frame, i, text in sorted((f, i, t) for i in range(2) for f, t in words[i]):
        if not turns or turns[-1][1] != i:
            turns.append([frame, i, ""])
        turns[-1][2] += text
    for frame, i, text in turns:
        print(f"{frame / 12.5:6.1f}s {'AB'[i]}:{text}")


def original(path, sound, *counts):
    import torch
    from moshi.models import LMGen, loaders

    from duplex_infer.moshi import find
    from duplex_infer.voice import Voice

    frames = np.load(sound)
    frames = frames[:len(frames) // FRAME * FRAME].reshape(-1, FRAME)
    e = ours(path, 2, kv_memory_gb=6)
    e.open("a", Voice(temperature=0, text_temperature=0))
    e.hear("a", frames.flatten())
    mine = []
    while e.has_work:
        mine += [f.text for f in e.step()]
    e.graphs = e.moshi = None
    del e
    torch.cuda.empty_cache()
    model, codec, _ = find(path)
    mimi = loaders.get_mimi(codec, device="cuda")
    mimi.set_num_codebooks(8)
    lm = loaders.get_moshi_lm(model, device="cuda", dtype=torch.bfloat16)
    x = torch.from_numpy(frames.astype(np.float32) / 32768).cuda()
    for n in [int(k) for k in counts] or [1]:
        gen, took, theirs = LMGen(lm, use_sampling=n > 1), [], []
        with torch.no_grad(), mimi.streaming(n), gen.streaming(n):
            for i, f in enumerate(x if n == 1 else x[:60]):
                start = time.perf_counter()
                codes = mimi.encode(f.expand(n, 1, -1))
                if i == 0:
                    mimi.reset_streaming()
                tokens = gen.step(codes)
                if tokens is None:
                    theirs.append(None)
                    continue
                mimi.decode(tokens[:, 1:]).cpu()
                theirs.append(tokens[0, 0, 0].item())
                took.append((time.perf_counter() - start) * 1000)
        took = sorted(took[10:])
        show("original", sessions=n, p50_ms=took[len(took) // 2], p99_ms=took[len(took) * 99 // 100],
             gib=torch.cuda.max_memory_allocated() / 2**30)
        if n == 1:
            same = [a == b for a, b in zip(mine, theirs, strict=True)]
            show("greedy", frames=len(same), equal=sum(same), first_difference=same.index(False) if False in same else "none")
            from duplex_infer.voice import Pieces
            text = Pieces(find(path)[2])
            for name, ids in (("ours", mine), ("original", theirs)):
                print(name + ":", "".join(map(text, ids))[:600])


if __name__ == "__main__":
    kind, *args = sys.argv[1:]
    out = {"steps": steps, "load": load, "talk": talk, "original": original}[kind](*args)
    if out is not None:
        asyncio.run(out)
