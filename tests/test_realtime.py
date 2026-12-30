"""/v1/realtime with OpenAI's own client; every event has to fit the types it comes with."""
import asyncio
import base64

import pytest
import torch
from aiohttp.test_utils import TestServer

openai = pytest.importorskip("openai")
pytest.importorskip("websockets")
from openai.types.realtime.realtime_server_event import RealtimeServerEvent  # noqa: E402
from pydantic import TypeAdapter  # noqa: E402

from duplex_infer.engine import EngineConfig  # noqa: E402
from duplex_infer.server import Server  # noqa: E402

EVENTS = TypeAdapter(RealtimeServerEvent)


class Client:
    def __init__(self, server, model="m", key="k"):
        self.manager = openai.AsyncOpenAI(api_key=key, base_url=f"http://127.0.0.1:{server.port}/v1").realtime.connect(model=model)
        self.seen = []

    async def __aenter__(self):
        self.c = await self.manager.__aenter__()
        return self

    async def __aexit__(self, *a):
        await self.manager.__aexit__(*a)

    async def next(self):
        raw = await asyncio.wait_for(self.c.recv_bytes(), 30)
        e = EVENTS.validate_json(raw)
        assert e.type != "error" or e.error.message
        self.seen.append(e)
        return e

    async def until(self, kind):
        while (e := await self.next()).type != kind:
            assert e.type != "error", e
        return e

    async def say(self, text, **kw):
        await self.c.conversation.item.create(item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}], **kw})


@pytest.fixture
def chat(model_dir):
    def run(go):
        async def main():
            cfg = EngineConfig(max_len=1024, num_blocks=200, device="cpu", dtype=torch.float32)
            server = Server(model_dir, cfg, api_key="k")
            async with TestServer(server.app()) as s:
                await go(s, server)
        asyncio.run(main())
    return run


def test_text_conversation(chat):
    async def go(s, server):
        async with Client(s) as c:
            assert (await c.next()).type == "session.created"
            await c.c.session.update(session={"type": "realtime", "instructions": "hello", "output_modalities": ["text"], "max_output_tokens": 12,
                                              "tracing": "auto"}, event_id="mine")
            session = (await c.until("session.updated")).session
            assert session.instructions == "hello" and session.max_output_tokens == 12
            await c.say("how are", id="item_1")
            added = await c.until("conversation.item.done")
            assert added.item.id == "item_1" and added.previous_item_id is None
            await c.say("you")
            await c.c.response.create(response={"metadata": {"a": "b"}})
            done = (await c.until("response.done")).response
            kinds = [e.type for e in c.seen if e.type != "response.output_text.delta"][-11:]
            assert kinds == ["conversation.item.added", "conversation.item.done", "response.created", "response.output_item.added",
                             "conversation.item.added", "response.content_part.added", "response.output_text.done",
                             "response.content_part.done", "conversation.item.done", "response.output_item.done", "response.done"]
            text = "".join(e.delta for e in c.seen if e.type == "response.output_text.delta")
            assert done.output[0].content[0].text == text and done.metadata == {"a": "b"}
            if done.status == "incomplete":
                assert done.status_details.reason == "max_output_tokens" and done.usage.output_tokens == 12
            await c.say("hello")
            assert (await c.until("conversation.item.done")).previous_item_id == done.output[0].id
            await c.c.response.create(response={"max_output_tokens": 3})
            assert (await c.until("response.done")).response.usage.output_tokens <= 3
    chat(go)


def test_cancel_and_text_that_arrives_meanwhile(chat):
    async def go(s, server):
        server.fmt.stops = ()  # or the answer may be over before it is cancelled
        async with Client(s) as c:
            await c.c.session.update(session={"type": "realtime", "max_output_tokens": 800})
            await c.say("hello")
            await c.c.response.create()
            first = await c.until("response.output_text.delta")
            await c.say("how")  # does not stop the answer
            await c.until("conversation.item.done")
            await c.c.response.cancel()
            done = (await c.until("response.done")).response
            assert done.id == first.response_id and done.status == "cancelled" and done.status_details.reason == "client_cancelled"
            await c.c.response.create(response={"max_output_tokens": 2})  # answers what came meanwhile
            assert (await c.until("response.done")).response.id != done.id
    chat(go)


def test_requests_that_cannot_be_met(chat):
    async def go(s, server):
        server.fmt.stops = ()  # or the answer may be over before a second one is asked for
        async with Client(s) as c:
            await c.until("session.created")

            async def refused(m, code):
                await c.c.send({**m, "event_id": "e7"})
                e = await c.next()
                assert e.type == "error" and e.error.code == code and e.error.event_id == "e7", (m, e)

            await refused({"type": "response.create"}, "invalid_value")
            await refused({"type": "response.cancel"}, "response_cancel_not_active")
            await refused({"type": "input_audio_buffer.append", "audio": ""}, "not_supported")
            await refused({"type": "session.update", "session": {"type": "realtime", "tools": [{"type": "function", "name": "f"}]}}, "not_supported")
            await refused({"type": "session.update", "session": {"output_modalities": ["audio"]}}, "not_supported")
            await refused({"type": "session.update", "session": {"max_output_tokens": 0}}, "invalid_value")
            await refused({"type": "session.update"}, "invalid_value")
            await refused({"type": "what"}, "not_supported")
            await refused({"type": "conversation.item.create", "item": {"type": "message", "role": "assistant", "content": []}}, "not_supported")
            await c.c.send({"type": "conversation.item.create", "item": {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "hello"}]}})
            await c.say("hello")
            await c.c.session.update(session={"type": "realtime", "max_output_tokens": "inf"})
            assert (await c.until("session.updated")).session.instructions == "hello"
            await refused({"type": "session.update", "session": {"instructions": "other"}}, "not_supported")
            await c.c.response.create()
            await c.until("response.output_text.delta")
            await c.c.send({"type": "response.create", "event_id": "e7"})
            while (e := await c.next()).type != "error":
                assert e.type.startswith("response.output_text")
            assert e.error.code == "conversation_already_has_active_response"
        with pytest.raises(Exception, match="401"):
            async with Client(s, key="wrong"):
                pass
        import aiohttp
        async with aiohttp.ClientSession() as http:  # a browser
            async with http.ws_connect(f"ws://127.0.0.1:{s.port}/v1/realtime", protocols=("realtime", "openai-insecure-api-key.k")) as ws:
                assert ws.protocol == "realtime" and (await ws.receive_json())["type"] == "session.created"
                await ws.send_str("[]")
                await ws.send_bytes(b"\xff\x00")
                assert [(await ws.receive_json())["type"] for _ in range(2)] == ["error"] * 2
    chat(go)


def test_voice():
    pytest.importorskip("moshi.models.loaders")
    import pathlib
    import tempfile

    import numpy as np
    import test_moshi
    from test_voice import samples

    from duplex_infer.mimi import FRAME
    from duplex_infer.voice import VoiceConfig, VoiceServer

    originals = test_moshi.original_codec(), test_moshi.original_model()
    sound = samples(test_moshi.speech(8, 40))
    want = test_moshi.talk(*originals, torch.from_numpy(sound).view(-1, FRAME).float() / 32768)[1:]

    async def go(d):
        path = test_moshi.publish(originals, pathlib.Path(d))
        cfg = VoiceConfig(max_sessions=1, num_blocks=80, block_size=4, device="cpu", dtype=torch.float32)
        async with TestServer(VoiceServer(path, cfg, api_key="k").app()) as s:
            async with Client(s) as c:
                await c.until("session.created")
                await c.c.session.update(session={"type": "realtime", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                                                                                         "turn_detection": {"type": "server_vad"}}},
                                                  "sglang": {"sampling": {"temperature": 0, "audio_temperature": 0}}})
                session = (await c.until("session.updated")).session
                assert session.audio.input.turn_detection is None  # as there are no turns
                data, got, text = sound.tobytes(), [], []
                for i in range(0, len(data), 5001):
                    await c.c.input_audio_buffer.append(audio=base64.b64encode(data[i:i + 5001]).decode())
                while len(got) < len(want):
                    e = await c.next()
                    if e.type == "response.output_audio.delta":
                        got.append(np.frombuffer(base64.b64decode(e.delta), "<i2"))
                    elif e.type == "response.output_audio_transcript.delta":
                        text.append(e.delta)
                    else:
                        assert e.type != "error", e
                for a, (_, b) in zip(got, want):
                    assert np.abs(a - samples(b).astype(int)).max() <= 2
                assert text and [e.type for e in c.seen][2:6] == ["response.created", "response.output_item.added", "conversation.item.added",
                                                                  "response.content_part.added"]
                for m in ({"type": "response.create"}, {"type": "session.update", "session": {"instructions": "x"}},
                          {"type": "session.update", "session": {"audio": {"output": {"format": {"type": "audio/pcmu"}}}}},
                          {"type": "input_audio_buffer.append", "audio": "?"}):
                    await c.c.send(m)
                    assert (await c.next()).type == "error", m
                with pytest.raises(Exception, match="503"):
                    async with Client(s):
                        pass
            async with Client(s) as c:
                await c.c.session.update(session={"type": "realtime", "audio": {"output": {"voice": "marin"}}})
                await c.c.input_audio_buffer.append(audio=base64.b64encode(data).decode())
                while (e := await c.next()).type != "error":
                    pass
                assert "marin" in e.error.message

    with tempfile.TemporaryDirectory() as d:
        asyncio.run(go(d))
