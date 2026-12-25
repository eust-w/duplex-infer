"""Many conversations at once with a model that listens and speaks at the same time, next to one at a time
with the original implementation."""
import asyncio
import random

import aiohttp
import numpy as np
import pytest
import torch

from duplex_infer.mimi import FRAME

pytest.importorskip("moshi.models.loaders")
from test_moshi import folder, originals, speech, talk  # noqa: E402, F401

from duplex_infer import moshi  # noqa: E402
from duplex_infer.client import VoiceClient  # noqa: E402
from duplex_infer.moshi import VoiceSample  # noqa: E402
from duplex_infer.voice import Voice, VoiceConfig, VoiceEngine, VoiceServer  # noqa: E402

GREEDY = {"temperature": 0, "text_temperature": 0}


def samples(x):
    return (x.clamp(-1, 1) * 32767).round().short().numpy().flatten()


def engine(folder, **kw):  # noqa: F811
    kw = {"max_sessions": 3, "num_blocks": 40, "device": "cpu", "dtype": torch.float32, **kw}
    return VoiceEngine.load(folder, VoiceConfig(**kw))


def run(e, sounds, seed=0, **voice):
    """Sessions join and leave, more of them than there are places; each sends its sound in odd pieces."""
    rng, waiting, out, sent = random.Random(seed), list(enumerate(sounds)), {}, {}
    while waiting or sent:
        while waiting and e.slots:
            i, x = waiting.pop(0)
            assert e.open(str(i), Voice(**voice)) is None
            out[str(i)], sent[str(i)] = [], x
        for sid in list(sent):
            n = rng.choice([0, 700, 1920, 5000])
            e.hear(sid, sent[sid][:n])
            sent[sid] = sent[sid][n:]
        for f in e.step():
            assert not f.error
            out[f.sid].append(f)
        for sid in list(sent):
            if not len(sent[sid]) and not e.sessions[sid].due:
                e.close(sid)
                del sent[sid]
    return [out[str(i)] for i in range(len(sounds))]


def same(got, want):
    for t, (f, w) in enumerate(zip(got, want, strict=True)):
        assert (f.sound is None) == (w is None)
        if w:
            assert f.text == w[0], t
            assert np.abs(np.frombuffer(f.sound, np.int16) - samples(w[1]).astype(int)).max() <= 2, t


def test_sessions_match_the_original(originals, folder):  # noqa: F811
    """Beyond the 40 frames that the model looks back; blocks of 1 so that the window moves as in the original."""
    lengths = 70, 30, 25, 20, 3
    sounds = [samples(speech(n, 20 + i)) for i, n in enumerate(lengths)]
    want = [talk(*originals, torch.from_numpy(x).view(-1, FRAME).float() / 32768) for x in sounds]
    e = engine(folder, block_size=1, num_blocks=130)
    for got, w in zip(run(e, sounds, **GREEDY), want):
        same(got, w)
    assert e.stats["frames"] > 1.3 * e.stats["steps"]  # they did share batches
    assert len(e.free) == 129 and len(e.slots) == 3


def test_window_moves_and_memory_is_shared(folder):  # noqa: F811
    e = engine(folder, num_blocks=8)  # 7 to use; three whole windows would take 9
    seen = []
    step = e.graphs.run
    e.graphs.run = lambda *a: (seen.extend(a[-2].tolist()), step(*a))[1]
    run(e, [samples(speech(90, i)) for i in range(3)])
    assert max(seen) == 40 and e.stats["shortened"] > 0
    assert sorted(e.free) == list(range(1, 8))


def test_seeds(folder):  # noqa: F811
    # In float32, rounding depends on the size of the batch: about 1 in 50 seeds then picks another word.
    e, x = engine(folder, dtype=torch.float64), samples(speech(12, 0))
    def one(seed, others):
        e.open("a", Voice(seed=seed))
        for i in range(others):
            e.open(str(i), Voice())
            e.hear(str(i), x)
        e.hear("a", x)
        out = []
        while e.has_work:
            out += [f.text for f in e.step() if f.sid == "a"]
        for sid in list(e.sessions):
            e.close(sid)
        return out

    assert one(5, 0) == one(5, 2) != one(6, 0)


def talk_as(codec, model, x, words, voice):
    """The original with a prompt: one frame at a time, with its choices overruled as long as the prompt lasts."""
    from moshi.models import LMGen

    from duplex_infer.moshi import PAD, PAUSE, SILENCE, TONE

    V, P = len(voice), len(voice) + len(words) + 2 * PAUSE
    said = torch.tensor(SILENCE).repeat(P, 1)
    said[:V] = voice
    text = [PAD] * (V + PAUSE) + words + [PAD] * PAUSE
    at, out = 0, []

    def on_text(t):
        if at + 1 < P:
            t.fill_(text[at + 1])

    def on_audio(a):
        if at < P:
            a[0, 1:] = said[at, 1:]
        if at + 1 < P:
            a[0, 0] = said[at + 1, 0]

    gen = LMGen(model, use_sampling=False, on_text_hook=on_text, on_audio_hook=on_audio)
    with torch.no_grad(), codec.streaming(1), gen.streaming(1):
        for at in range(P):
            gen.step(torch.tensor(TONE)[None, :, None])
        for at, f in enumerate(x, P):  # noqa: B007
            tokens = gen.step(codec.encode(f[None, None]))
            out.append((tokens[0, 0, 0].item(), codec.decode(tokens[:, 1:])[0, 0]))
    return out


def test_prompts_match_the_original_and_are_shared(originals, folder):  # noqa: F811
    codec, _ = originals
    with torch.no_grad(), codec.streaming(1):
        voice = torch.cat([codec.encode(f[None, None])[0].T for f in speech(5, 77)])
    x, words = speech(12, 3), [9, 40, 17, 5]
    want = talk_as(*originals, x, words, voice)
    e = engine(folder, block_size=4)
    e.voices["her"] = VoiceSample(e.moshi.listen(speech(5, 77), 0))
    assert torch.equal(e.voices["her"].codes, voice)
    # As published: inputs of all frames but the last, and the tokens of the last steps, by step modulo 4.
    ids = torch.cat((torch.full((5, 1), 3), voice, torch.tensor(moshi.TONE).repeat(5, 1)), 1)
    at = torch.arange(5)[:, None]
    rows = torch.where(at <= e.moshi.delays, e.moshi.first, ids.gather(0, (at - e.moshi.delays).clamp(min=0)))
    ring = torch.full((17, 4), -1)
    for k, delay in enumerate(e.moshi.delays.tolist()):
        for f in range(2, 5):
            ring[k, (f + delay) % 4] = ids[f, k]
    e.voices["saved"] = VoiceSample.published({"embeddings": e.moshi._sum(rows[:4])[:, None, None], "cache": ring[None]}, e.moshi.delays.tolist())

    def go(name, **kw):
        assert e.open(name, Voice(**{**GREEDY, **kw}), words) is None
        e.hear(name, samples(x))

    go("a", voice="her")
    go("b", voice="saved")
    out = {"a": [], "b": [], "c": []}
    for _ in range(3):
        for f in e.step():
            out[f.sid].append(f)
    go("c", voice="her")  # while others talk; costs no second reading
    assert e.stats["prompts"] == 2 and e.sessions["a"].blocks[0] == e.sessions["c"].blocks[0]
    while e.has_work:
        for f in e.step():
            out[f.sid].append(f)
    for got in out.values():
        same(got, want)
    for sid in out:
        e.close(sid)
    assert len(e.free) + sum(len(r.prompt.blocks) for r in e.roles.values()) == 39
    assert "unknown voice" in e.open("d", Voice(voice="him"))
    assert "too much" in e.open("d", Voice(), [5] * 24)
    assert len(e.slots) == 3 and not e.sessions


def test_prompts_stay_when_the_window_moves(folder):  # noqa: F811
    e = engine(folder, block_size=4, num_blocks=26)  # 25 to use, where three windows would take 33
    x = samples(speech(60, 1))
    for i in range(3):
        assert e.open(str(i), Voice(), [5, 6, 7, 8 + i % 2]) is None  # two prompts of 16 frames, in 4 blocks each
        e.hear(str(i), x)
    roles = [s.prompt.prompt.blocks for s in e.sessions.values()]
    before = e.moshi.model.pools[0][:, sum(roles, [])].clone()
    while e.has_work:
        e.step()
        for s, blocks in zip(e.sessions.values(), roles):
            assert s.blocks[:4] == blocks and len(s.blocks) <= 10
        used = [b for s in e.sessions.values() for b in s.blocks[4:]] + roles[0] + roles[1] + e.free
        assert sorted(used) == list(range(1, 26))
    assert torch.equal(before, e.moshi.model.pools[0][:, sum(roles, [])])
    assert e.stats["shortened"] > 0
    assert "no memory left" in e.open("x", Voice(), [1] * 5) or not e.slots
    for i in range(3):
        e.close(str(i))
    for i in range(12):  # prompts that nobody uses make room for others
        assert e.open("x", Voice(), [i] * 8) is None
        e.close("x")
    assert sum(len(r.prompt.blocks) for r in e.roles.values()) <= e.role_room


def test_limits(folder):  # noqa: F811
    e = engine(folder, max_sessions=1, max_frames=5)
    assert e.open("a", Voice()) is None
    assert "taken" in e.open("b", Voice())
    e.hear("a", samples(speech(6, 0)))
    out = []
    while e.has_work:
        out += e.step()
    assert "length" in out[-1].error and not e.sessions
    assert e.open("c", Voice()) is None
    assert "ahead" in e.hear("c", np.zeros(601 * 24000, np.int16))
    for bad in ({"temperature": "x"}, {"temperature": float("nan")}, {"top_k": 0}, {"text_top_k": 1000}):
        with pytest.raises(ValueError):
            Voice(**bad)


def test_server(folder, originals):  # noqa: F811
    from aiohttp.test_utils import TestServer

    sound = samples(speech(10, 40))
    want = talk(*originals, torch.from_numpy(sound).view(-1, FRAME).float() / 32768)[1:]

    async def go():
        cfg = VoiceConfig(max_sessions=2, num_blocks=80, block_size=4, device="cpu", dtype=torch.float32)
        async with TestServer(VoiceServer(folder, cfg).app()) as server:
            url = f"ws://127.0.0.1:{server.port}/v1/voice"

            async def client():
                got, data = [], sound.tobytes()
                async with VoiceClient(url, **GREEDY) as c:
                    await c.hear(data[:1001])  # half a sample
                    await c.hear(data[1001:])
                    while len(got) < len(want):
                        m = await asyncio.wait_for(c.recv(), 30)
                        if isinstance(m, bytes):
                            got.append(np.frombuffer(m, np.int16))
                        else:
                            assert m["type"] == "text" and m["frame"] == len(got) - 1
                return got

            for got in await asyncio.gather(client(), client()):
                for a, (_, b) in zip(got, want):
                    assert np.abs(a - samples(b).astype(int)).max() <= 2
            with pytest.raises(RuntimeError, match="top_k"):
                async with VoiceClient(url, top_k=0):
                    pass
            async with VoiceClient(url, instructions="a") as c:  # a prompt, then speech from the first frame on
                await c.hear(sound.tobytes()[:2 * FRAME])
                while not isinstance(await asyncio.wait_for(c.recv(), 30), bytes):
                    pass
                async with VoiceClient(url):
                    with pytest.raises(aiohttp.WSServerHandshakeError) as full:
                        async with VoiceClient(url):
                            pass
                    assert full.value.status == 503
            async with aiohttp.ClientSession() as http:
                async with http.get(f"http://127.0.0.1:{server.port}/metrics") as r:
                    assert "duplex_voice_frames 21" in await r.text()
                await original_protocol(http, server.port)

    asyncio.run(go())


async def original_protocol(http, port):
    sphn = pytest.importorskip("sphn")
    writer, reader = sphn.OpusStreamWriter(24000), sphn.OpusStreamReader(24000)
    async with http.ws_connect(f"ws://127.0.0.1:{port}/api/chat") as ws:
        assert await ws.receive_bytes() == b"\x00"
        for f in speech(12, 1).numpy():
            data = writer.append_pcm(f)
            if data:
                await ws.send_bytes(b"\x01" + data)
        heard = 0
        while heard < 5 * FRAME:
            m = await asyncio.wait_for(ws.receive_bytes(), 30)
            heard += len(reader.append_bytes(m[1:])) if m[:1] == b"\x01" else 0
