"""Images: against transformers, and through what engines do to logs."""
import base64
import io
import json
import random
import tempfile

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen3VLConfig, Qwen3VLForConditionalGeneration

import asyncio
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import aiohttp
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams
from duplex_infer.vision import Eyes, Gallery, View, fit, places
from test_engine import KW, V, check_pool, drain

PAD, START, END = V, V + 1, V + 2
IDS = dict(image_token_id=PAD, vision_start_token_id=START, vision_end_token_id=END, video_token_id=V + 3)
TEXT = {**KW, "vocab_size": V + 4, "num_hidden_layers": 4}
SEEING = {
    "qwen2.5-vl": lambda H=48, parts=None: Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(
        text_config={**TEXT, "hidden_size": H, "rope_parameters": {"rope_type": "default", "rope_theta": 1e6, "mrope_section": parts or [2, 2, 2]}},
        vision_config=dict(depth=3, hidden_size=32, intermediate_size=48, num_heads=4, patch_size=4, window_size=16, out_hidden_size=H,
                           fullatt_block_indexes=[1], spatial_merge_size=2), **IDS)),
    "qwen3-vl": lambda H=48, parts=None: Qwen3VLForConditionalGeneration(Qwen3VLConfig(
        text_config={**TEXT, "hidden_size": H, "head_dim": 2 * sum(parts or (4, 2, 2)), "rope_parameters": {"rope_type": "default", "rope_theta": 1e6, "mrope_section": parts or [4, 2, 2]}},
        vision_config=dict(depth=3, hidden_size=32, intermediate_size=48, num_heads=4, patch_size=4, out_hidden_size=H, num_position_embeddings=36,
                           deepstack_visual_indexes=[0, 1], spatial_merge_size=2), **IDS)),
}
_saved: dict = {}


def checkpoint(family, wide=False):
    """wide: with heads of the size that kernels for GPUs need."""
    if (family, wide) not in _saved:
        torch.manual_seed(1)
        hf = SEEING[family](*(4 * 64, [12, 10, 10]) if wide else ()).double().eval()
        for p in hf.parameters():
            if not p.data.any():
                p.data.normal_(0, 0.05)
        d = tempfile.mkdtemp()
        hf.save_pretrained(d)
        with open(f"{d}/preprocessor_config.json", "w") as f:
            json.dump({"min_pixels": 256, "max_pixels": 64 * 64 * 4, "patch_size": 4, "image_mean": [0.4, 0.5, 0.6], "image_std": [0.2, 0.3, 0.25]}, f)
        _saved[family, wide] = hf, d
    return _saved[family, wide]


def make(family, **cfg):
    hf, d = checkpoint(family)
    kw = dict(max_len=512, num_blocks=200, block_size=8, device="cpu", dtype=torch.float64, image_tokens=300)
    return hf, Engine.load(d, EngineConfig(**{**kw, **cfg})), Eyes(d, 300)


def image(seed, width, height):
    # Smooth, or else scaling would leave nothing of it.
    small = np.random.default_rng(seed).integers(0, 256, (4, 4, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((width, height), Image.Resampling.BICUBIC)


def png(im) -> bytes:
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


def url(im) -> str:
    return "data:image/png;base64," + base64.b64encode(png(im)).decode()


def reference(hf, log, n, probability=False):
    """What transformers answers, with its own preprocessing. log: tokens and images. probability: that of the first token instead."""
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

    processor = Qwen2VLImageProcessorPil(patch_size=4, merge_size=2, temporal_patch_size=2, min_pixels=256, max_pixels=64 * 64 * 4,
                                         image_mean=[0.4, 0.5, 0.6], image_std=[0.2, 0.3, 0.25])
    ids, images = [], [x for x in log if not isinstance(x, int)]
    seen = processor(images=images, return_tensors="pt") if images else {}
    grids = iter(seen["image_grid_thw"].tolist() if images else ())
    for x in log:
        if isinstance(x, int):
            ids.append(x)
        else:
            _, h, w = next(grids)
            ids += [START] + [PAD] * (h * w // 4) + [END]
    out = []
    with torch.no_grad():
        for _ in range(n):
            t = torch.tensor([ids + out])
            more = dict(pixel_values=seen["pixel_values"].double(), image_grid_thw=seen["image_grid_thw"], mm_token_type_ids=(t == PAD).int()) if images else {}
            logits = hf(input_ids=t, use_cache=False, **more).logits[0, -1]
            if probability:
                return float(logits.log_softmax(-1).max())
            out.append(int(logits.argmax()))
    return out


def write(eyes, log):
    """The same for our engine: tokens, and pictures."""
    ids, pictures = [], []
    for x in log:
        if isinstance(x, int):
            ids.append(x)
        else:
            pictures += eyes.look(png(x)).pictures
            ids += [START, *pictures[-1].tokens, END]
    return ids, pictures


def words(rng, n):
    return [rng.randrange(V) for _ in range(n)]


def ask(e, eyes, sid, log, n=8, **more):
    ids, pictures = write(eyes, log)
    e.edit(sid, Edit(append=ids, pictures=pictures, generate=SamplingParams(max_tokens=n), **more))


@pytest.mark.parametrize("options", [{}, {"tensor_parallel": 2}, {"prefill_gpu": 1, "local_prefill": 16}, {"speculative": 3}], ids=str)
@pytest.mark.parametrize("family", SEEING)
def test_matches_transformers(family, options):
    hf, e, eyes = make(family, prefill_budget=24, **options)
    try:
        rng = random.Random(0)
        one, two, wide = image(1, 60, 44), image(2, 32, 90), image(3, 130, 30)
        logs = {"none": words(rng, 20), "one": [*words(rng, 5), one, *words(rng, 9)], "two": [one, *words(rng, 4), two, *words(rng, 3)],
                "next": [*words(rng, 7), wide, two, *words(rng, 2)], "only": [wide, 5]}
        for sid, log in logs.items():
            e.open(sid)
            ask(e, eyes, sid, log)
        got = drain(e)
        for sid, log in logs.items():
            assert got[sid] == reference(hf, log, 8), sid
        # Go on, with another picture and one that is known.
        ask(e, eyes, "two", [7, wide, 8, one, 9])
        assert drain(e)["two"] == reference(hf, [*logs["two"], *got["two"], 7, wide, 8, one, 9], 8)
        for sid in logs:
            e.close(sid)
        check_pool(e)
    finally:
        e.shut_down()


@pytest.mark.parametrize("family", SEEING)
def test_edits_and_memory(family):
    hf, e, eyes = make(family, num_blocks=40, image_tokens=260)  # little of both: sessions and pictures get evicted
    rng = random.Random(1)
    pics = [image(i, 40 + 13 * i, 70 - 6 * i) for i in range(5)]
    logs = {i: [*words(rng, 3), pics[i], *words(rng, 6), pics[(i + 2) % 5]] for i in range(5)}
    for i, log in logs.items():
        e.open(str(i))
        ask(e, eyes, str(i), log)
    got = drain(e)
    for i, log in logs.items():
        assert got[str(i)] == reference(hf, log, 8)
    assert e.stats["encoded_images"] >= 5
    # Take the second picture back and show another one.
    ids, _ = write(eyes, logs[0])
    first, _ = write(eyes, logs[0][:-1])
    with pytest.raises(ValueError, match="in two"):
        e.edit("0", Edit(keep=len(first) + 3))
    ask(e, eyes, "0", [pics[4], 3], keep=len(first))
    assert drain(e)["0"] == reference(hf, [*logs[0][:-1], pics[4], 3], 8)
    with pytest.raises(ValueError, match="not there"):
        e.edit("1", Edit(append=[ids[-2]]))
    with pytest.raises(ValueError, match="not there"):
        e.edit("1", Edit(append=write(eyes, [image(9, 40, 40)])[0]))
    for i in logs:
        e.close(str(i))
    check_pool(e)


def test_prefixes_are_shared_by_content():
    hf, e, eyes = make("qwen3-vl")
    log = [*range(20), image(1, 60, 60), *range(20)]
    e.open("a")
    ask(e, eyes, "a", log)
    drain(e)
    before = e.stats["prefill_tokens"]
    e.open("b")
    ask(e, eyes, "b", log)
    drain(e)
    assert e.stats["prefill_tokens"] - before <= 8 and e.stats["encoded_images"] == 1
    other = [*range(20), image(2, 60, 60), *range(20)]
    e.open("c")
    ask(e, eyes, "c", other)
    assert drain(e)["c"] == reference(hf, other, 8)


def test_probabilities_and_penalties():
    _, e, eyes = make("qwen2.5-vl")
    ids, pictures = write(eyes, [1, 2, image(1, 50, 50), 3, 4])
    e.open("a")
    e.edit("a", Edit(append=ids, pictures=pictures, generate=SamplingParams(max_tokens=4, repetition_penalty=1.3, presence_penalty=0.5, logprobs=1, prompt_logprobs=1)))
    events = []
    while e.has_work:
        events += e.step()
    assert len(events) == 4 and len(events[0].prompt) == len(ids) - 1


@pytest.mark.parametrize("family", SEEING)
def test_images_matter(family):
    """The greedy answers of a random model could be the same whatever it is shown; probabilities are not."""
    hf, e, eyes = make(family, prefill_budget=16)
    found = []
    for i, im in enumerate((image(1, 60, 44), image(2, 60, 44), image(1, 44, 60))):
        log = [1, 2, im, 3, 4]
        ids, pictures = write(eyes, log)
        e.open(str(i))
        e.edit(str(i), Edit(append=ids, pictures=pictures, generate=SamplingParams(max_tokens=1, logprobs=0)))
        events = []
        while e.has_work:
            events += e.step()
        found.append(events[0].logprob)
        assert found[-1] == pytest.approx(reference(hf, log, 1, True), abs=2e-6)  # they come in single precision
    assert min(abs(a - b) for a, b in zip(found, found[1:] + found[:1])) > 1e-4


def test_places():
    pic = Eyes(checkpoint("qwen3-vl")[1], 300).look(png(image(0, 48, 24))).pictures[0]
    r, c = pic.rows, pic.columns
    assert (r, c) == (3, 6)
    v = [View(2, pic, max(r, c) - len(pic))]
    whole = places(v, 0, 25)
    assert whole[0] == [0, 1] + [2] * 18 + [8, 9, 10, 11, 12]
    assert whole[1][2:20] == [2] * 6 + [3] * 6 + [4] * 6 and whole[2][2:8] == [2, 3, 4, 5, 6, 7]
    for a in range(25):
        for end in range(a, 26):
            assert places(v, a, end) == tuple(x[a:end] for x in places(v, 0, 25 if end <= 25 else end))


def test_gallery():
    eyes = Eyes(checkpoint("qwen3-vl")[1], 300)
    a, b, c = (eyes.look(png(image(i, 48, 24))).pictures[0] for i in range(3))
    g = Gallery(40)
    assert [p for p, _ in g.hang([a, b])] == [a, b] and g.hang([a]) == []
    assert [p for p, _ in g.hang([c])] == [c] and set(g.places) == {a.digest, c.digest}
    assert len({i for at in g.places.values() for i in at}) == 36


def test_sizes_and_bad_images():
    assert fit(100, 100, 32, 65536, 1 << 24) == (256, 256) and fit(1000, 2000, 32, 65536, 1 << 19) == (512, 1024)
    eyes = Eyes(checkpoint("qwen3-vl")[1], 10)
    assert len(eyes.look(png(image(0, 900, 700))).pictures[0]) <= 10
    for bad in (b"", b"no image", png(image(0, 2000, 4)), png(image(0, 30, 30))[:60]):
        with pytest.raises(ValueError):
            eyes.look(bad)
    see_through = Image.new("RGBA", (32, 32), (255, 0, 0, 0))
    assert eyes.look(png(see_through)).pictures[0].pixels.min() == 255


# ---- the protocols ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def served(tmp_path_factory):
    d = tmp_path_factory.mktemp("seeing")
    special = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tk.train_from_iterator(["what is in this image?"] * 4, trainers.BpeTrainer(vocab_size=300, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk.save(str(d / "tokenizer.json"))
    at = {name: tk.token_to_id(f"<|{name}|>") for name in ("image_pad", "video_pad", "vision_start", "vision_end")}
    torch.manual_seed(0)
    c = SEEING["qwen3-vl"]().config.to_dict()
    c["text_config"].update(vocab_size=tk.get_vocab_size())
    c.update(image_token_id=at["image_pad"], video_token_id=at["video_pad"], vision_start_token_id=at["vision_start"], vision_end_token_id=at["vision_end"])
    hf = Qwen3VLForConditionalGeneration(Qwen3VLConfig(**c))
    hf.save_pretrained(d)
    (d / "preprocessor_config.json").write_text(json.dumps({"min_pixels": 256, "max_pixels": 64 * 64, "patch_size": 4}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "duplex_infer.server", str(d), "--device", "cpu", "--dtype", "float32", "--waves", "2", "--kv-memory-gb", "0.01",
                             "--max-len", "1024", "--port", str(port)])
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


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


ASK = "what is in this image?"
COLD = {"temperature": 0, "ignore_eos": True}


def chat(port, link, **more):
    content = [{"type": "image_url", "image_url": {"url": link}}, {"type": "text", "text": ASK}]
    return post(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": content}], "max_tokens": 12, **COLD, **more})


def test_every_protocol_sees_the_same(served):
    link = url(image(1, 50, 60))
    status, res = chat(served, link)
    assert status == 200, res
    said, usage = res["choices"][0]["message"]["content"], res["usage"]
    assert said and usage["prompt_tokens"] > 40 + len(ASK) // 10
    assert chat(served, url(image(2, 50, 60)), logprobs=True)[1]["choices"][0]["logprobs"] != chat(served, link, logprobs=True)[1]["choices"][0]["logprobs"]

    source = {"type": "base64", "media_type": "image/png", "data": link.split(",")[1]}
    asked = {"messages": [{"role": "user", "content": [{"type": "image", "source": source}, {"type": "text", "text": ASK}]}], "max_tokens": 12}
    status, res = post(served, "/v1/messages", {**asked, **COLD})
    assert status == 200 and res["content"][0]["text"] == said
    assert res["usage"]["cache_read_input_tokens"] > 16
    assert post(served, "/v1/messages/count_tokens", asked)[1]["input_tokens"] == usage["prompt_tokens"]

    content = [{"type": "input_image", "image_url": link}, {"type": "input_text", "text": ASK}]
    status, res = post(served, "/v1/responses", {"input": [{"role": "user", "content": content}], "max_output_tokens": 12, **COLD})
    assert status == 200 and res["output"][0]["content"][0]["text"] == said
    status, more = post(served, "/v1/responses", {"input": "and?", "previous_response_id": res["id"], "max_output_tokens": 4, **COLD})
    assert status == 200 and more["usage"]["input_tokens"] > usage["prompt_tokens"] + 12

    text = f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{ASK}<|im_end|>\n<|im_start|>assistant\n"
    status, res = post(served, "/generate", {"text": text, "image_data": link.split(",")[1], "sampling_params": {"max_new_tokens": 12, **COLD},
                                             "return_logprob": True, "logprob_start_len": 0})
    assert status == 200 and res["text"] == said and res["meta_info"]["prompt_tokens"] == usage["prompt_tokens"]
    status, res = post(served, "/tokenize", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": link}}]}]})
    assert status == 200 and max(res["tokens"]) < 400 and len(res["tokens"]) > 40


def test_images_in_live_sessions(served):
    link, other = url(image(1, 50, 60)), url(image(2, 40, 40))
    said = chat(served, link)[1]["choices"][0]["message"]["content"]

    async def until(ws, *kinds):
        text = ""
        while True:
            m = await asyncio.wait_for(ws.receive_json(), 20)
            assert m["type"] != "error", m
            text += m.get("delta", m.get("text", "")) if isinstance(m.get("delta", m.get("text", "")), str) and "delta" in m["type"] else ""
            if m["type"] in kinds:
                return text, m

    async def go():
        async with aiohttp.ClientSession() as http:
            async with http.ws_connect(f"http://127.0.0.1:{served}/v1/duplex") as ws:
                await ws.send_json({"type": "session.create", "temperature": 0, "max_tokens": 900})
                await ws.send_json({"type": "input.append", "images": [link], "text": "what is"})
                await ws.send_json({"type": "input.append", "text": " in this image?"})
                await ws.send_json({"type": "input.commit"})
                await until(ws, "response.delta")
                await ws.send_json({"type": "input.append", "images": [other]})  # barges in
                text, done = await until(ws, "response.done")
                assert done["reason"] == "interrupted"
                await ws.send_json({"type": "input.commit"})
                await until(ws, "response.delta")
            async with http.ws_connect(f"http://127.0.0.1:{served}/v1/realtime") as ws:
                await ws.send_json({"type": "session.update", "session": {"max_output_tokens": 12, "sglang": {"sampling": {"temperature": 0}}}})
                await ws.send_json({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
                    {"type": "input_image", "image_url": link}, {"type": "input_text", "text": ASK}]}})
                await ws.send_json({"type": "response.create"})
                text, _ = await until(ws, "response.done")
                assert text and said.startswith(text[:4])

    asyncio.run(go())


def test_bad_images_are_refused(served):
    for link in ("http://127.0.0.1:1/x.png", "https://example.com/x.png", "file:///etc/passwd", "data:image/png;base64,AAAA", "data:image/png,x", 5):
        status, res = chat(served, link)
        assert status == 400, link
    assert "--image-domain" in chat(served, "https://example.com/x.png")[1]["error"]["message"]
    body = {"messages": [{"role": "user", "content": "\ue000" + "0" * 32 + "\ue001"}], "max_tokens": 2, "pictures": {"\ue000" + "0" * 32 + "\ue001": 1}}
    assert post(served, "/v1/chat/completions", body)[0] == 200  # a mark of nothing is only text
