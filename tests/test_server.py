import asyncio
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import aiohttp
import pytest

from duplex_infer.client import DuplexClient


@pytest.fixture(scope="module")
def port(model_dir):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "duplex_infer.server", model_dir, "--device", "cpu",
                             "--dtype", "float32", "--kv-memory-gb", "0.01", "--max-len", "1024",
                             "--port", str(port)])
    try:
        for _ in range(300):
            assert proc.poll() is None, "server exited"
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        yield port
    finally:
        proc.terminate()
        proc.wait(10)


async def until(c, kind):
    while True:
        m = await asyncio.wait_for(c.recv(), 20)
        assert m["type"] != "error", m
        if m["type"] == kind:
            return m


def test_barge_in_over_websocket(port):
    async def go():
        async with DuplexClient(f"ws://127.0.0.1:{port}/v1/duplex", temperature=0, max_tokens=900) as c:
            await c.append("hello")
            await c.commit()
            first = await until(c, "response.delta")
            await c.append("how are you")
            done = await until(c, "response.done")
            assert done["reason"] == "interrupted" and done["response_id"] == first["response_id"]
            await c.commit()
            assert (await until(c, "response.delta"))["response_id"] != first["response_id"]
    asyncio.run(go())


def test_bad_messages_do_not_kill_the_session(port):
    async def go():
        async with DuplexClient(f"ws://127.0.0.1:{port}/v1/duplex", max_tokens=3) as c:
            await c._ws.send_str("not json")
            await c._ws.send_str("[]")
            await c.commit()
            assert [(await c.recv())["type"] for _ in range(3)] == ["error"] * 3
            await c.append("hello")
            await c.commit()
            await until(c, "response.done")
    asyncio.run(go())


def test_chat_completions(port):
    async def go():
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 6, "temperature": 0,
                "ignore_eos": True}
        async with aiohttp.ClientSession() as h:
            async with h.post(url, json=body) as r:
                whole = await r.json()
            async with h.post(url, json={**body, "stream": True}) as r:
                lines = [x[6:] for x in (await r.text()).splitlines() if x.startswith("data: ")]
            async with h.post(url, json={"messages": [{"role": "x", "content": ""}]}) as r:
                assert r.status == 400
            async with h.get(f"http://127.0.0.1:{port}/stats") as r:
                stats = await r.json()
            async with h.post(url.replace("chat/", ""), json={"prompt": [1, 5, 6], "max_tokens": 2,
                                                             "ignore_eos": True}) as r:
                assert (await r.json())["usage"] == {
                    "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}}
        assert whole["usage"]["completion_tokens"] == 6 and lines[-1] == "[DONE]"
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in map(json.loads, lines[:-1]) if c["choices"])
        assert text == whole["choices"][0]["message"]["content"]
        assert stats["sessions"] == 0
    asyncio.run(go())


def post(port, path, body, key=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_openai_options(port):
    base = {"prompt": [1, 5, 6], "temperature": 0, "ignore_eos": True, "max_tokens": 12, "priority": 3}
    _, plain = post(port, "/v1/completions", base)
    text = plain["choices"][0]["text"]
    stop = text[3:5]
    _, cut = post(port, "/v1/completions", {**base, "stop": stop})
    assert cut["choices"][0]["text"] == text[:text.index(stop)] and cut["choices"][0]["finish_reason"] == "stop"
    _, many = post(port, "/v1/completions", {**base, "n": 3, "temperature": 1, "seed": 1, "logprobs": 2})
    assert len({c["text"] for c in many["choices"]}) > 1 and many["usage"]["completion_tokens"] == 36
    assert all(len(c["logprobs"]["tokens"]) == 12 for c in many["choices"])
    code, chat = post(port, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hello"}], "temperature": 1, "seed": 0, "max_tokens": 60,
        "regex": "(yes|no)"})
    assert code == 200 and chat["choices"][0]["message"]["content"] in ("yes", "no")


def test_echo(port):
    base = {"prompt": [1, 5, 6, 7], "temperature": 0, "ignore_eos": True, "logprobs": 2}
    _, more = post(port, "/v1/completions", {**base, "echo": True, "max_tokens": 3})
    _, only = post(port, "/v1/completions", {**base, "echo": True, "max_tokens": 0})
    _, plain = post(port, "/v1/completions", {**base, "max_tokens": 3})
    a, b, c = (x["choices"][0] for x in (more, only, plain))
    assert a["text"] == b["text"] + c["text"] and only["usage"]["completion_tokens"] == 0 and b["finish_reason"] == "length"
    assert len(b["logprobs"]["tokens"]) == 4 and b["logprobs"]["token_logprobs"][0] is None and len(b["logprobs"]["top_logprobs"][3]) == 2
    assert len(a["logprobs"]["tokens"]) == 7 and a["logprobs"]["tokens"][4:] == c["logprobs"]["tokens"]
    assert abs(a["logprobs"]["token_logprobs"][1] - b["logprobs"]["token_logprobs"][1]) < 1e-4


@pytest.mark.parametrize("bad", [{"prompt": []}, {"prompt": "x", "max_tokens": 0}, {"prompt": [10**9]}, {"prompt": "x", "top_p": 7},
                                 {"prompt": "x", "stop": [""]}, {"prompt": "x", "n": 0.5},
                                 {"prompt": "x", "regex": "(["}, {"prompt": "x", "priority": "high"}, {"prompt": [1] * 5000}, {}, []])
def test_bad_requests_get_400(port, bad):
    code, body = post(port, "/v1/completions", bad)
    assert code == 400 and body["error"]["message"]


def test_metrics(port):
    post(port, "/v1/completions", {"prompt": "hello", "max_tokens": 3, "ignore_eos": True})
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()
    assert 'duplex_time_to_first_token_seconds_count{api="completions"}' in text
    assert "duplex_sessions 0" in text and "duplex_decode_tokens_total" in text


def test_api_key(model_dir):
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_infer.engine import EngineConfig
    from duplex_infer.server import Server
    import torch

    async def go():
        cfg = EngineConfig(max_len=256, num_blocks=50, device="cpu", dtype=torch.float32)
        async with TestClient(TestServer(Server(model_dir, cfg, api_key="k").app())) as c:
            assert (await c.get("/health")).status == 200
            assert (await c.get("/v1/models")).status == 401
            assert (await c.get("/v1/duplex")).status == 401
            assert (await c.get("/v1/models", headers={"Authorization": "Bearer k"})).status == 200
    asyncio.run(go())


def test_the_device_is_found(model_dir, monkeypatch):
    """Nobody has to name it."""
    import sys

    from duplex_infer import server

    seen = []
    monkeypatch.setattr(sys, "argv", ["duplex-infer", model_dir, "--shared-kv", "a:1,b:2", "--host-kv-gb", "1"])
    monkeypatch.setattr(server, "Server", lambda path, cfg, *_, **__: seen.append(cfg) or (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        server.main()
    assert seen[0].device in ("cuda", "mps", "cpu") and seen[0].disk_kv == "tcp://a:1,b:2" and seen[0].waves == 3


def test_page_works_in_browsers(port):
    """They only connect if the server picks one of the protocols they offer, which is how they send a key."""
    async def go():
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{port}/") as r:
                page = await r.text()
                assert r.content_type == "text/html" and 'KIND = "chat"' in page and "{{" not in page
            async with http.ws_connect(f"http://127.0.0.1:{port}/v1/duplex", protocols=("realtime", "openai-insecure-api-key.x")) as ws:
                assert ws.protocol == "realtime"
    asyncio.run(go())


def test_models_are_found_by_name(tmp_path, monkeypatch):
    import huggingface_hub

    from duplex_infer.server import locate

    asked = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda name, **kw: asked.append(name) or "/cache/x")
    assert locate("Qwen/Qwen3-8B") == "/cache/x" and asked == ["Qwen/Qwen3-8B"]
    (tmp_path / "org" / "model").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert locate("org/model") == "org/model"  # a directory comes first
    for wrong in ("./missing", "/models/missing", "../a/b", "missing"):
        with pytest.raises(SystemExit):
            locate(wrong)
    assert len(asked) == 1
