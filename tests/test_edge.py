"""The engine for phones and boards in edge/, against transformers, and through its C interface."""
import asyncio
import ctypes
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

EDGE = pathlib.Path(__file__).parent.parent / "edge"
if not shutil.which("cargo"):
    pytest.skip("needs Rust", allow_module_level=True)


@pytest.fixture(scope="module")
def built():
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=EDGE, check=True)
    return EDGE / "target" / "release"


def pack(built, src, out):
    subprocess.run([built / "duplex-edge", "pack", src, out, "--bits", "8"], check=True, capture_output=True)
    return out


SIZE = dict(vocab_size=300, hidden_size=96, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4, max_position_embeddings=512)
LLAMA3 = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 64, "rope_theta": 10000.0}


@pytest.mark.parametrize("name, more", [
    ("Qwen2", dict(num_key_value_heads=2)), ("Qwen2", dict(num_key_value_heads=4, tie_word_embeddings=True)),
    ("Qwen3", dict(num_key_value_heads=2, head_dim=32)), ("Mistral", dict(num_key_value_heads=2, sliding_window=None)),
    ("Llama", dict(num_key_value_heads=1)), ("Llama", dict(num_key_value_heads=2, rope_parameters=LLAMA3))])
def test_same_as_transformers(built, tmp_path, name, more):
    import transformers

    torch.manual_seed(1)
    model = getattr(transformers, f"{name}ForCausalLM")(getattr(transformers, f"{name}Config")(**SIZE, **more)).eval()
    model.save_pretrained(tmp_path)
    ids = torch.randint(0, 300, (1, 150))
    with torch.no_grad():
        want = model(ids).logits[0].numpy()
    out = subprocess.run([built / "duplex-edge", "logits", pack(built, tmp_path, tmp_path / "m.dxe"), ",".join(map(str, ids[0].tolist()))],
                         check=True, capture_output=True).stdout
    got = np.frombuffer(out, "<f4").reshape(want.shape)
    off = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
    assert off.max() < 0.05  # what rounding to 8 bits costs; a wrong angle or a missing norm gives far more


def test_c_interface(built, tmp_path, model_dir):
    lib = ctypes.CDLL(str(built / {"darwin": "libduplex_edge.dylib", "win32": "duplex_edge.dll"}.get(sys.platform, "libduplex_edge.so")))
    lib.dx_open.restype = ctypes.c_void_p
    for f in (lib.dx_hear, lib.dx_commit, lib.dx_interrupt, lib.dx_played, lib.dx_close):
        f.argtypes, f.restype = [ctypes.c_void_p, *{"dx_hear": [ctypes.c_char_p], "dx_interrupt": [ctypes.c_int], "dx_played": [ctypes.c_int]}.get(f.__name__, [])], None
    lib.dx_next.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

    def begin(path):
        why = ctypes.create_string_buffer(200)
        return lib.dx_open(str(path).encode(), b"be brief", 2, 1024, 0, why, ctypes.c_size_t(200)), why.value.decode()

    assert begin(tmp_path / "none") == (None, begin(tmp_path / "none")[1]) and "none" in begin(tmp_path / "none")[1]
    (tmp_path / "bad").write_bytes(b"DXEDGE01" + (1 << 62).to_bytes(8, "little"))
    assert "cut short" in begin(tmp_path / "bad")[1]

    whole = pack(built, model_dir, tmp_path / "m.dxe")
    (tmp_path / "half").write_bytes(whole.read_bytes()[:-5000])
    assert "cut short" in begin(tmp_path / "half")[1]
    s, why = begin(whole)
    assert s, why
    text, count = ctypes.create_string_buffer(4), ctypes.c_int()  # so small that some texts come in pieces

    def following():
        kind = lib.dx_next(s, text, len(text), ctypes.byref(count), 20000)
        return kind, text.value.decode()  # which fails on half a character

    for _ in range(5):
        lib.dx_hear(s, "hello 你好 ".encode())
        lib.dx_hear(s, b"how are you")
        lib.dx_commit(s)
        while count.value < 3 or following()[0] == 0:
            kind, _ = following()
            assert kind in (1, 2, 3)
            if kind != 1:
                break
        lib.dx_interrupt(s, 2)
        while following()[0] == 1:
            pass
        count.value = 0
    assert lib.dx_next(s, text, len(text), None, 0) == 0
    lib.dx_close(s)


@pytest.fixture
def port(built, tmp_path, model_dir):
    started = subprocess.Popen([built / "duplex-edge", "serve", pack(built, model_dir, tmp_path / "m.dxe"), "--port", "0", "--threads", "2"],
                               stdout=subprocess.PIPE, text=True)
    yield started.stdout.readline().split(":")[2].split("/")[0]
    assert started.poll() is None  # whatever clients did
    started.kill()
    started.wait()


def test_speaks_the_protocol_of_the_server(port):
    asyncio.run(protocol(port))


async def protocol(port):
    import aiohttp

    from duplex_infer.client import DuplexClient

    url = f"ws://127.0.0.1:{port}/v1/duplex"

    async def until(c, kind):
        seen = []
        while not seen or seen[-1]["type"] != kind:
            seen.append(await asyncio.wait_for(c.recv(), 20))
            assert seen[-1]["type"] != "error" or kind == "error", seen[-1]
        return seen

    for _ in range(3):  # one after another
        async with DuplexClient(url, instructions="be brief", max_tokens=400, temperature=0.7) as c:
            with pytest.raises(aiohttp.WSServerHandshakeError) as busy:
                async with DuplexClient(url):
                    pass
            assert busy.value.status == 503
            await c.append("hello ")
            await c.update("hello world 你好")
            await c.commit()
            first = await until(c, "response.delta")
            assert first[0] == {"type": "response.created", "response_id": "resp_1"} and first[1]["tokens"] == 1
            await c.played("resp_1", 1)
            await c.append("wait")
            done = (await until(c, "response.done"))[-1]
            assert done["reason"] in ("interrupted", "stop")  # random models may end on their own
            await c._send("nonsense")
            assert "nonsense" in (await until(c, "error"))[-1]["message"]
            await c.commit()
            assert (await until(c, "response.created"))[-1]["response_id"] == "resp_2"
            await c.cancel()
            assert (await until(c, "response.done"))[-1]["reason"] in ("cancelled", "stop")
    async with aiohttp.ClientSession() as http:
        async with http.get(f"http://127.0.0.1:{port}/health") as r:
            assert r.status == 200
        with pytest.raises(aiohttp.WSServerHandshakeError) as foreign:
            await http.ws_connect(url, origin="https://example.com")
        assert foreign.value.status == 403
        async with http.ws_connect(url) as ws:  # bad beginnings do no harm
            for bad in ("{", "[]", '{"type": "input.commit"}', '{"type": "session.create", "policy": "inject"}'):
                await ws.send_str(bad)
                assert (await ws.receive_json(timeout=10))["type"] == "error"
            await ws.send_bytes(b"x")
            assert (await ws.receive(timeout=10)).type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR)
    async with DuplexClient(url):
        pass


def test_refuses_what_it_cannot_run(built, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v3"}))
    r = subprocess.run([built / "duplex-edge", "pack", tmp_path, tmp_path / "x"], capture_output=True, text=True)
    assert r.returncode == 1 and "deepseek_v3" in r.stderr
