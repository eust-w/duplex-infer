"""The server in Rust against this one: the same requests, and the same responses."""
import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager

import pytest
from test_rust import program, pytestmark  # noqa: F401
from test_server import (  # noqa: F401  run here against the one in Rust
    post, test_bad_messages_do_not_kill_the_session, test_bad_requests_get_400, test_barge_in_over_websocket, test_chat_completions, test_metrics,
    test_page_works_in_browsers)

from duplex_infer.client import DuplexClient

PYTHON = """
import sys, torch
from aiohttp import web
from duplex_infer import EngineConfig
from duplex_infer.server import Server
if __name__ == "__main__":
    web.run_app(Server(sys.argv[1], EngineConfig(device="cpu", dtype=torch.float64, max_len=1024, kv_memory_gb=0.04)).app(), host="127.0.0.1", port=int(sys.argv[2]))
"""


@contextmanager
def running(command):
    """command: what starts a server on a given port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(command(str(port)))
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


def rust(program, d, *options):  # noqa: F811
    return lambda port: [program, d, "--device", "cpu", "--kv-memory-gb", "0.04", "--max-len", "1024", "--port", port, *options]


@pytest.fixture(scope="module")
def port(program, model_dir):  # noqa: F811
    with running(rust(program, model_dir)) as port:
        yield port


@pytest.fixture(scope="module")
def other(model_dir, tmp_path_factory):
    script = tmp_path_factory.mktemp("python") / "serve.py"
    script.write_text(PYTHON)
    os.environ["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("PYTHONPATH", "")])
    with running(lambda port: [sys.executable, str(script), model_dir, port]) as port:
        yield port


def request(rng, chat):
    """What somebody may ask for. Not top_k, see server/PORTING.md."""
    texts = ["hello", "how are you today?", "天气 🤖", "hello world, how", " the weather"]
    if chat:
        body = {"messages": [{"role": "system", "content": "be brief"}] * (rng.random() < 0.3)}
        for i in range(rng.choice((1, 1, 3))):
            text = rng.choice(texts)
            body["messages"].append({"role": ("user", "assistant")[i % 2], "content": rng.choice((text, [{"type": "text", "text": text}]))})
        body |= rng.choice(({}, {"thinking": False}, {"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": rng.random() < 0.5}}))
        body |= rng.choice(({}, {}, {"separate_reasoning": False}, {"logprobs": True, "top_logprobs": 3}, {"logprobs": True}))
    else:
        body = {"prompt": rng.choice((rng.choice(texts), [rng.randrange(200) for _ in range(rng.randrange(1, 90))]))}
        body |= rng.choice(({}, {"logprobs": rng.randrange(4)}, {"echo": True}))
    body |= {rng.choice(("max_tokens", "max_tokens", "max_completion_tokens")): rng.choice((1, 5, 30)), "ignore_eos": rng.random() < 0.7}
    body |= rng.choice(({"temperature": 0}, {"seed": rng.randrange(1, 99)}, {"temperature": 1.2, "top_p": 0.9, "seed": 7, "n": 3}, {"temperature": "0"}))
    if rng.random() < 0.2:
        body |= {"presence_penalty": 0.5, "frequency_penalty": 0.1, "repetition_penalty": 1.2}
    if rng.random() < 0.3:
        body["stop"] = rng.choice(("e", ["a", "zz"], ["hel", "\n"], []))
    return body


def near(a, b, where):
    """The same, but for numbers that were rounded in other places."""
    if isinstance(a, float) and isinstance(b, float):
        assert a == pytest.approx(b, abs=1e-4), where
    elif isinstance(a, dict) and isinstance(b, dict):
        assert list(a) == list(b), where
        for k in a:
            near(a[k], b[k], where)
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), where
        for x, y in zip(a, b):
            near(x, y, where)
    else:
        assert a == b, where


def streamed(port, path, body):
    """Every answer put together from its parts, and how the stream ended."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps({**body, "stream": True}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.headers["Content-Type"] == "text/event-stream"
        lines = [x[6:] for x in r.read().decode().split("\n") if x]
    assert lines[-1] == "[DONE]"
    answers, chunks = {}, [json.loads(x) for x in lines[:-1]]
    for c in (c for chunk in chunks for c in chunk["choices"]):
        a = answers.setdefault(c["index"], {"parts": {}, "logprobs": [], "finish": None})
        for k, v in c.get("delta", {"text": c.get("text")}).items():
            a["parts"][k] = a["parts"].get(k, "") + v
        a["logprobs"] += [c["logprobs"]] if c["logprobs"] else []
        a["finish"] = c["finish_reason"] or a["finish"]
    return [answers[i] for i in sorted(answers)], {k: chunks[-1][k] for k in ("object", "choices", "usage", "model")}


@pytest.mark.parametrize("path", ["/v1/completions", "/v1/chat/completions"])
def test_the_same_responses(port, other, path):
    rng = random.Random(1)
    for _ in range(250):
        body = request(rng, "chat" in path)
        (code, ours), (expected, theirs) = post(port, path, body), post(other, path, body)
        assert code == expected == 200, (body, ours, theirs)
        for x in (ours, theirs):
            del x["id"], x["created"]
            del x["usage"]["prompt_tokens_details"]  # depends on what was asked before, and when that ended
        near(ours, theirs, body)
        ours, theirs = streamed(port, path, body), streamed(other, path, body)
        for _, end in (ours, theirs):
            del end["usage"]["prompt_tokens_details"]
        near(list(ours), list(theirs), body)


@pytest.mark.parametrize("path,body", [
    ("/v1/completions", {"prompt": "x", "regex": "(yes|no)"}),
    ("/v1/completions", {"prompt": "x", "echo": True, "logprobs": 1}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "json_object"}}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "f"}}]}),
])
def test_says_what_it_cannot_do_yet(port, path, body):
    code, said = post(port, path, body)
    assert code == 400 and "not supported yet" in said["error"]["message"]


def test_the_same_conversation(port, other):
    async def go(port):
        out = []
        async with DuplexClient(f"ws://127.0.0.1:{port}/v1/duplex", temperature=0, max_tokens=12, instructions="hello") as c:
            for texts in (["hel", "lo wor", "ld"], ["how are"], ["天气"]):
                for text in texts:
                    await c.append(text)
                await c.commit()
                answer = ""
                while True:
                    m = await asyncio.wait_for(c.recv(), 20)
                    m.pop("session_id", None)
                    if m["type"] == "response.delta":  # as many as there were writes
                        answer += m["text"]
                        continue
                    out.append(m)
                    if m["type"] == "response.done":
                        break
                out.append(answer)
        return out

    assert asyncio.run(go(port)) == asyncio.run(go(other))


def test_api_key(program, model_dir):  # noqa: F811
    def ask(path, **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers)) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    with running(rust(program, model_dir, "--api-key", "secret")) as port:
        assert ask("/health") == ask("/") == 200 and ask("/stats") == ask("/v1/models", Authorization="Bearer secreT") == 401
        assert ask("/v1/models", Authorization="Bearer secret") == ask("/v1/models", **{"x-api-key": "secret"}) == 200
        assert ask("/v1/models", **{"Sec-WebSocket-Protocol": "realtime, openai-insecure-api-key.secret"}) == 200


def test_who_leaves_makes_room(port):
    """Somebody who hangs up in the middle of an answer no longer takes any time."""
    body = json.dumps({"prompt": "hello", "max_tokens": 900, "ignore_eos": True, "n": 4}).encode()
    for stream in (b"false", b"true"):
        with socket.create_connection(("127.0.0.1", port)) as s:
            sent = body[:-1] + b', "stream": ' + stream + b"}"
            s.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(sent) + sent)
            for _ in range(100):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/stats") as r:
                    if json.load(r)["sessions"] == 4:
                        break
                time.sleep(0.01)
            else:
                raise AssertionError("it never began")
        for _ in range(100):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/stats") as r:
                if not json.load(r)["sessions"]:
                    break
            time.sleep(0.02)
        else:
            raise AssertionError("it goes on")
