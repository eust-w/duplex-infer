"""The protocol for streams, over real sockets, with a worker process that has no model."""
import asyncio
import base64
import json
import os
import signal
import subprocess
import sys

import aiohttp
import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from duplex_infer import stream_server
from duplex_infer.stream import StreamConfig
from duplex_infer.stream_server import StreamServer, array, pack, unpack


def serve(test, api_key=None, **cfg):
    async def main():
        server = StreamServer("DeterministicTestBackend", StreamConfig(**{"max_sessions": 4, "max_window": 16, "device": "cpu", **cfg}), api_key)
        async with TestServer(server.app()) as ts, aiohttp.ClientSession(ts.make_url("/")) as http:
            await asyncio.wait_for(test(http, server), 60)

    asyncio.run(main())


async def create(http, **options):
    async with http.post("/v1/sessions", json=options) as r:
        assert r.status == 201, await r.text()
        return (await r.json())["session_id"]


def frame(i, value=None, n=2, **rest):
    x = np.full((n, 16, 16, 3), i if value is None else value, np.uint8)
    return pack({"type": "observation", "sequence_id": i, "timestamp": i * 1000, **rest}, x)


async def read(ws, kind=None):
    """The next event, of this type."""
    while True:
        m = await ws.receive(timeout=20)
        assert m.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY), m
        h, data = unpack(m.data) if m.type == aiohttp.WSMsgType.BINARY else (json.loads(m.data), None)
        if kind in (None, h["type"]):
            return h, None if data is None else array(h, data)


def test_a_session_from_beginning_to_end():
    async def test(http, server):
        async with http.get("/readyz") as r:
            info = await r.json()
            assert info["capabilities"]["latent_prediction"] and info["frames_per_block"] == 2 and info["model"] == "DeterministicTestBackend"
        sid = await create(http, horizon_frames=2)
        base = f"/v1/sessions/{sid}"
        async with http.ws_connect(base + "/stream") as ws:
            await ws.send_bytes(frame(1, 10))
            h, x = await read(ws)
            assert h["type"] == "latent_update" and x.shape == (1, 8) and x[0, 0] == 10
            assert {"session_id", "generation", "sequence_id", "timestamp", "model", "backend", "latency"} <= set(h)
            h, x = await read(ws)
            assert h["type"] == "prediction" and h["horizon_frames"] == 2 and x[0, 0] == 11

            text = {"type": "observation", "sequence_id": 2, "timestamp": 2000, "shape": [2, 16, 16, 3], "data": base64.b64encode(bytes([20]) * 1536).decode()}
            await ws.send_json(text)
            assert (await read(ws, "latent_update"))[1][0, 0] == 25
            await read(ws, "prediction")

            async with http.post(base + "/predict", json={"actions": [[[1], [2]]], "output": "full"}) as r:
                m = await r.json()
                assert m["type"] == "rollout_result" and m["shape"] == [1, 2, 4, 8]
                assert np.frombuffer(base64.b64decode(m["data"]), m["dtype"]).reshape(m["shape"])[0, :, 0, 0].tolist() == [26, 28]
            await ws.send_json({"type": "predict", "request_id": "mine", "task": "brightness"})
            h, _ = await read(ws)
            assert (h["type"], h["request_id"], h["brightness"]) == ("task_result", "mine", 25.0)

            async with http.post(base + "/interrupt") as r:
                assert (await r.json())["state"] == "interrupted"
            async with http.post(base + "/predict", json={"horizon_frames": 2}) as r:
                assert r.status == 400 and "interrupted" in (await r.json())["error"]["message"]
            await ws.send_bytes(frame(3))
            assert (await read(ws))[0]["type"] == "latent_update"
            await ws.send_json({"type": "resume"})
            assert (await read(ws))[0]["type"] == "resumed"
            await ws.send_bytes(frame(4))
            assert [(await read(ws))[0]["type"] for _ in range(2)] == ["latent_update", "prediction"]

            async with http.post(base + "/reset") as r:
                assert (await r.json())["generation"] == 1
            assert (await read(ws))[0]["type"] == "session_reset"
            await ws.send_bytes(frame(1, 7))
            h, x = await read(ws)
            assert h["generation"] == 1 and x[0, 0] == 7
            async with http.get(base) as r:
                d = await r.json()
                assert d["output_cursor"] == 1 and d["connected"] and d["context_frames"] == 2
            async with http.delete(base) as r:
                assert r.status == 200
            await read(ws, "session_closed")
            assert (await ws.receive(timeout=5)).type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)
        async with http.get(base) as r:
            assert r.status == 404
        assert not server.sessions and not server.engine.handlers

    serve(test)


def test_input_does_not_wait_for_output():
    """A client that sends all the time and reads nothing for a while: its frames are encoded, and it learns what it missed."""
    async def test(http, server):
        sid = await create(http, output="full", queue_frames=512)
        async with http.ws_connect(f"/v1/sessions/{sid}/stream") as ws:
            for i in range(200):
                await ws.send_bytes(frame(i))
            while (await server.engine.stats())["frames"] < 400:
                await asyncio.sleep(0.01)
            for i in range(200):
                assert (await read(ws, "latent_update"))[0]["sequence_id"] == i

    serve(test)


def test_a_slow_reader_costs_bounded_memory(monkeypatch):
    monkeypatch.setattr(stream_server, "OUTBOX", 20)

    async def test(http, server):
        sid = await create(http, queue_frames=512)
        async with http.ws_connect(f"/v1/sessions/{sid}/stream") as ws:
            await ws.send_bytes(frame(0))
            await read(ws)
        for _ in range(100):  # the connection is gone, the session is not
            if not server.sessions[sid].connected:
                break
            await asyncio.sleep(0.01)
        for i in range(1, 101):
            server.engine.send(("observe", stream_server.Observation(sid, i, i, "video", np.zeros((2, 16, 16, 3), np.uint8))))
        while (await server.engine.stats())["frames"] < 202:
            await asyncio.sleep(0.01)
        assert len(server.sessions[sid].outbox) == 20
        async with http.ws_connect(f"/v1/sessions/{sid}/stream") as ws:
            h, _ = await read(ws)
            assert h["type"] == "backpressure" and h["lost_events"] == 80
            assert [(await read(ws))[0]["sequence_id"] for _ in range(20)] == list(range(81, 101))

    serve(test)


def test_blocking_slows_the_sender_down():
    async def test(http, server):
        sid = await create(http, policy="block", queue_frames=2)
        async with http.ws_connect(f"/v1/sessions/{sid}/stream") as ws:
            for i in range(50):
                await ws.send_bytes(frame(i))
            seen = []
            while len(seen) < 50:
                h, _ = await read(ws)
                assert h["type"] in ("latent_update", "backpressure")
                if h["type"] == "latent_update":
                    seen.append(h["sequence_id"])
            assert seen == list(range(50))

    serve(test)


def test_mistakes_are_explained():
    async def test(http, server):
        for bad in ({"window_frames": 0}, {"nonsense": 1}, [1]):
            async with http.post("/v1/sessions", json=bad) as r:
                assert r.status == 400 and (await r.json())["error"]["message"]
        sid = await create(http)
        base = f"/v1/sessions/{sid}"
        for path, body, status in (("/predict", {"horizon_frames": 2}, 400), ("/predict", {"what": 1}, 400), ("/predict", {"task": "x"}, 400)):
            async with http.post(base + path, json=body) as r:
                assert r.status == status, path
        async with http.post("/v1/sessions/st_nobody/reset") as r:
            assert r.status == 404
        async with http.ws_connect(base + "/stream") as ws:
            async with http.get(base + "/stream", headers={"Connection": "Upgrade", "Upgrade": "websocket"}) as r:
                assert r.status == 409
            for bad in ("{", "[]", '{"type": "dance"}', "{}", b"\x01", b"\xff\xff\xff\xff{}", pack({"type": "observation"}), '{"type": "predict", "x": 1}',
                        pack({"type": "observation", "sequence_id": 1, "timestamp": 1, "shape": [2, 16, 16, 3]}),
                        pack({"type": "observation", "sequence_id": -1, "timestamp": 1}, np.zeros((2, 16, 16, 3), np.uint8)),
                        pack({"type": "observation", "sequence_id": 1, "timestamp": "now"}, np.zeros((2, 16, 16, 3), np.uint8))):
                await (ws.send_bytes(bad) if isinstance(bad, bytes) else ws.send_str(bad))
                h, _ = await read(ws)
                assert h["type"] == "error" and h["error"]["code"] == "invalid_request" and h["error"]["message"], bad
            await ws.send_bytes(frame(5))
            assert (await read(ws))[0]["type"] == "latent_update"
            await ws.send_bytes(frame(5))
            h, _ = await read(ws)
            assert h["type"] == "observation_dropped" and h["error"]["code"] == "duplicate_sequence"
        more = [await create(http) for _ in range(3)]
        async with http.post("/v1/sessions", json={}) as r:
            assert r.status == 503 and r.headers["Retry-After"]
        async with http.delete(f"/v1/sessions/{more[0]}") as r:
            assert r.status == 200
        await create(http)

    serve(test)


def test_forgotten_sessions_are_closed(monkeypatch):
    monkeypatch.setattr(stream_server, "IDLE", 0.2)

    async def test(http, server):
        sid = await create(http)
        await asyncio.sleep(0.5)
        async with http.get(f"/v1/sessions/{sid}") as r:
            assert r.status == 404
        assert (await server.engine.stats())["sessions"] == 0

    serve(test)


def test_keys_and_probes():
    async def test(http, server):
        for path in ("/healthz", "/readyz", "/health"):
            async with http.get(path) as r:
                assert r.status == 200
        async with http.post("/v1/sessions", json={}) as r:
            assert r.status == 401
        async with http.post("/v1/sessions", json={}, headers={"Authorization": "Bearer k"}) as r:
            assert r.status == 201
        async with http.get("/metrics", headers={"Authorization": "Bearer k"}) as r:
            text = await r.text()
            assert "duplex_stream_cache_hits 0" in text and "duplex_stream_sessions 1" in text

    serve(test, api_key="k")


def test_when_the_worker_dies_everybody_hears_of_it(monkeypatch):
    monkeypatch.setattr(stream_server.os, "_exit", lambda code: None)

    async def test(http, server):
        sid = await create(http)
        async with http.ws_connect(f"/v1/sessions/{sid}/stream") as ws:
            os.kill(server.engine.proc.pid, signal.SIGKILL)
            h, _ = await read(ws)
            assert h["type"] == "worker_error" and h["error"]["code"] == "worker_died"
            async with http.get("/readyz") as r:
                assert r.status == 503
            async with http.post("/v1/sessions", json={}) as r:
                assert r.status == 503

    serve(test)


def test_no_weights_means_no_server(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "vjepa2"}))
    r = subprocess.run([sys.executable, "-m", "duplex_infer.server", str(tmp_path), "--device", "cpu", "--port", "0"], capture_output=True, text=True, timeout=60)
    assert r.returncode and "no .safetensors files" in r.stderr


@pytest.mark.parametrize("data", [b"", b"\x05\0\0\0{}", b"\x02\0\0\0[]"])
def test_unpack(data):
    with pytest.raises(ValueError):
        unpack(data)
    h, x = unpack(pack({"a": 1}, np.arange(6, dtype=np.float16).reshape(2, 3)))
    assert h["a"] == 1 and np.array_equal(array(h, x), np.arange(6).reshape(2, 3))
