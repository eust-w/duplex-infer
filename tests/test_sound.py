"""Recordings: against transformers, with its own preprocessing, and through the protocols."""
import base64
import io
import json
import random
import shutil
import tempfile

import av
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (Qwen2_5OmniThinkerConfig, Qwen2_5OmniThinkerForConditionalGeneration, Qwen2AudioConfig, Qwen2AudioForConditionalGeneration,
                          Qwen3OmniMoeThinkerConfig, Qwen3OmniMoeThinkerForConditionalGeneration, WhisperFeatureExtractor)

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams, sound
from duplex_infer.vision import MARKS, Eyes
from test_engine import KW, V, check_pool, drain
from test_vision import image, png

SPECIAL = ["<|audio_bos|>", "<|AUDIO|>", "<|audio_eos|>", "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", "<|vision_bos|>", "<|IMAGE|>", "<|vision_eos|>",
           "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|VIDEO|>", "<|video_pad|>", "Audio", "1:", "2:"]
AT = {name: V + i for i, name in enumerate(SPECIAL)}
TEXT = {**KW, "vocab_size": V + 20, "num_hidden_layers": 3}
ROPE = {"rope_type": "default", "rope_theta": 1e4}
EAR = dict(num_mel_bins=16, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=48, d_model=32)
LOOK = dict(depth=3, hidden_size=32, intermediate_size=48, num_heads=4, patch_size=4, out_hidden_size=48, spatial_merge_size=2)
IDS = dict(audio_token_id=AT["<|audio_pad|>"], image_token_id=AT["<|image_pad|>"], video_token_id=AT["<|video_pad|>"], audio_start_token_id=AT["<|audio_start|>"],
           vision_start_token_id=AT["<|vision_start|>"], vision_end_token_id=AT["<|vision_end|>"], audio_end_token_id=AT["<|audio_end|>"])
FAMILIES = {
    "qwen2-audio": lambda: Qwen2AudioForConditionalGeneration(Qwen2AudioConfig(
        audio_config=dict(EAR, max_source_positions=1500), text_config=dict(TEXT, model_type="qwen2", rope_parameters=ROPE), audio_token_index=AT["<|AUDIO|>"])),
    "qwen2.5-omni": lambda: Qwen2_5OmniThinkerForConditionalGeneration(Qwen2_5OmniThinkerConfig(
        audio_config=dict(EAR, n_window=20, output_dim=48), vision_config=dict(LOOK, window_size=16, fullatt_block_indexes=[1]),
        text_config=dict(TEXT, rope_parameters=dict(ROPE, mrope_section=[2, 2, 2])), audio_token_index=AT["<|AUDIO|>"], image_token_index=AT["<|IMAGE|>"],
        video_token_index=AT["<|VIDEO|>"], audio_start_token_id=AT["<|audio_bos|>"], audio_end_token_id=AT["<|audio_eos|>"],
        vision_start_token_id=AT["<|vision_bos|>"], vision_end_token_id=AT["<|vision_eos|>"])),
    "qwen3-omni": lambda: Qwen3OmniMoeThinkerForConditionalGeneration(Qwen3OmniMoeThinkerConfig(
        audio_config=dict(EAR, n_window=50, n_window_infer=200, output_dim=48, downsample_hidden_size=8),
        vision_config=dict(LOOK, num_position_embeddings=36, deepstack_visual_indexes=[0, 1]),
        text_config=dict(TEXT, head_dim=16, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=24, rope_parameters=dict(ROPE, mrope_section=[4, 2, 2])), **IDS)),
}
_saved: dict = {}


def checkpoint(family):
    if family not in _saved:
        torch.manual_seed(1)
        hf = FAMILIES[family]()
        if "3" in family:
            hf.config._experts_implementation = hf.config.text_config._experts_implementation = "eager"
        hf = hf.double().eval()
        for name, p in hf.named_parameters():
            if not p.data.any() or p.data.std() < 1e-3:
                p.data.normal_(0, 0.05)
        d = tempfile.mkdtemp()
        hf.save_pretrained(d)
        with open(f"{d}/preprocessor_config.json", "w") as f:
            json.dump({"min_pixels": 256, "max_pixels": 4096, "image_mean": [0.4, 0.5, 0.6], "image_std": [0.2, 0.3, 0.25]}, f)
        tk = Tokenizer(models.WordLevel({**{f"w{i}": i for i in range(V)}, **AT}, unk_token="w3"))
        tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tk.add_special_tokens([s for s in SPECIAL if s[0] == "<"])
        tk.save(f"{d}/tokenizer.json")
        _saved[family] = hf, d, tk
    return _saved[family]


def make(family, **cfg):
    hf, d, tk = checkpoint(family)
    kw = dict(max_len=1024, num_blocks=300, block_size=8, device="cpu", dtype=torch.float64, image_tokens=600)
    return hf, Engine.load(d, EngineConfig(**{**kw, **cfg})), Eyes.of(d, 600), tk


def tone(seed, seconds, rate=16000) -> np.ndarray:
    rng, t = np.random.default_rng(seed), np.arange(int(seconds * rate)) / rate
    x = sum(a * np.sin(2 * np.pi * f * t + 5 * np.sin(b * t)) for a, f, b in zip(rng.uniform(0.02, 0.2, 5), rng.uniform(80, 3000, 5), rng.uniform(0.5, 6, 5)))
    return (x * 32767 / 1.1).astype(np.int16)


def wav(x, rate=16000) -> bytes:
    return sound.wav(x.tobytes(), rate)


def write(eyes, tk, log):
    ids, pictures, n = [], [], 0
    for x in log:
        if isinstance(x, int):
            ids.append(x)
            continue
        seen = eyes.hear(wav(x)) if isinstance(x, np.ndarray) else eyes.look(png(x))
        n += isinstance(x, np.ndarray)
        pictures += seen.pictures
        known = {p.mark: p for p in seen.pictures}
        for part in MARKS.split(seen.text.replace(sound.COUNT, str(n))):
            ids += known[part].tokens if part in known else tk.encode(part).ids
    return ids, pictures


def reference(family, hf, tk, log, n):
    old, images = family == "qwen2-audio", [x for x in log if not isinstance(x, (int, np.ndarray))]
    heard = [x / np.float32(32768) for x in log if isinstance(x, np.ndarray)]
    more, ids, i, j = {}, [], 0, 0
    if heard:
        listen = WhisperFeatureExtractor(feature_size=16)
        f = listen(heard, sampling_rate=16000, return_attention_mask=True, padding="max_length" if old else True, truncation=False, return_tensors="pt")
        more = {"input_features": f["input_features"].double(), "feature_attention_mask": f["attention_mask"]}
        lens = f["attention_mask"].sum(-1).tolist()
    if images:
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        seen = Qwen2VLImageProcessorPil(patch_size=4, merge_size=2, temporal_patch_size=2, min_pixels=256, max_pixels=4096, image_mean=[0.4, 0.5, 0.6], image_std=[0.2, 0.3, 0.25])(
            images=images, return_tensors="pt")
        more |= {"pixel_values": seen["pixel_values"].double(), "image_grid_thw": seen["image_grid_thw"]}
    for x in log:
        if isinstance(x, int):
            ids.append(x)
        elif isinstance(x, np.ndarray):
            m = lens[i]
            i += 1
            if family == "qwen3-omni":
                from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import _get_feat_extract_output_lengths
                text = "<|audio_start|>" + "<|audio_pad|>" * int(_get_feat_extract_output_lengths(torch.tensor(m))) + "<|audio_end|>"
            else:
                text = f"Audio {i}: " * old + "<|audio_bos|>" + "<|AUDIO|>" * (((m - 1) // 2 + 1 - 2) // 2 + 1) + "<|audio_eos|>"
            ids += tk.encode(text).ids
        else:
            a, pad, b = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>") if "3" in family else ("<|vision_bos|>", "<|IMAGE|>", "<|vision_eos|>")
            ids += tk.encode(a + pad * int(seen["image_grid_thw"][j].prod() // 4) + b).ids
            j += 1
    out = []
    with torch.no_grad():
        for _ in range(n):
            t = torch.tensor([ids + out])
            out.append(int(hf(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, **more).logits[0, -1].argmax()))
    return out


@pytest.mark.parametrize("options", [{}, {"tensor_parallel": 2}, {"prefill_gpu": 1, "local_prefill": 16}, {"speculative": 3}], ids=str)
@pytest.mark.parametrize("family", FAMILIES)
def test_matches_transformers(family, options):
    hf, e, eyes, tk = make(family, prefill_budget=40, **options)
    try:
        rng = random.Random(0)
        a, b, c = tone(1, 1.13), tone(2, 0.4), tone(3, 3.07)
        logs = {"none": [rng.randrange(V) for _ in range(20)], "one": [5, 6, a, 7, 8, 9], "short": [b, 4], "long": [1, c, 2]}
        if family == "qwen2-audio":
            logs["two"] = [b, 5, 6, a, 7]
        else:
            logs["both"] = [5, image(1, 60, 44), 6, a, 7, image(2, 32, 90), 8]
        for sid, log in logs.items():
            ids, pictures = write(eyes, tk, log)
            e.open(sid)
            e.edit(sid, Edit(append=ids, pictures=pictures, generate=SamplingParams(max_tokens=8)))
        got = drain(e)
        for sid, log in logs.items():
            assert got[sid] == reference(family, hf, tk, log, 8), sid
        for sid in logs:
            e.close(sid)
        check_pool(e)
    finally:
        e.shut_down()


def test_spectrograms_and_files():
    x = tone(4, 2.345)
    theirs = WhisperFeatureExtractor(feature_size=128)(x / np.float32(32768), sampling_rate=16000, padding=True, return_tensors="np")["input_features"][0]
    ours = sound.spectrogram(sound.decode(wav(x)), 128).numpy()
    assert ours.shape == theirs.shape and np.abs(ours - theirs).max() < 1e-3
    # Other rates, channels and formats give nearly the same.
    y = tone(4, 2.345, 44100)
    both = sound.wav(np.stack((y, y), 1).tobytes(), 44100)
    import wave
    with io.BytesIO() as out:
        with wave.open(out, "wb") as f:
            f.setnchannels(2), f.setsampwidth(2), f.setframerate(44100)
            f.writeframes(np.stack((y, y), 1).tobytes())
        both = out.getvalue()
    out = io.BytesIO()
    with av.open(out, "w", format="flac") as box:
        stream = box.add_stream("flac", rate=44100, layout="mono")
        frame = av.AudioFrame.from_ndarray(y[None], format="s16", layout="mono")
        frame.sample_rate = 44100
        box.mux(stream.encode(frame))
        box.mux(stream.encode())
    for data in (both, out.getvalue()):
        z = sound.decode(data)
        assert abs(len(z) - len(x)) <= 1 and np.abs(z[200:len(x) - 200] - x[200:-200] / 32768).max() < 5e-3
    for bad in (b"", b"no sound", wav(x)[:30], png(image(0, 40, 40))):
        with pytest.raises(ValueError):
            sound.decode(bad)


@pytest.mark.parametrize("family", ["qwen2-audio", "qwen2.5-omni", "qwen3-omni"])
def test_limits(family):
    eyes = make(family)[2]
    with pytest.raises(ValueError):
        eyes.hear(wav(tone(1, 0.01)))
    if family == "qwen2-audio":
        assert eyes.look is None and len(eyes.hear(wav(tone(1, 30))).pictures[0]) == 750
        with pytest.raises(ValueError):
            eyes.hear(wav(tone(1, 30.1)))


def test_live_chat():
    """A client of the Realtime protocol speaks to a model that answers in text."""
    from duplex_infer.realtime import SOUND, ChatTalk

    talk = ChatTalk.__new__(ChatTalk)
    talk.buffer, talk.hears = [], True
    pcm = tone(1, 0.5, 24000).tobytes()
    for i in range(0, len(pcm), 5000):
        assert talk.receive(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[i:i + 5000]).decode()})) == []
    [(kind, url)] = talk.media('{"type": "input_audio_buffer.commit"}'.replace(": ", ":")) or talk.media(json.dumps({"type": "input_audio_buffer.commit"}))
    assert kind == "audio" and url == SOUND + base64.b64encode(pcm).decode()
    import asyncio
    seen = asyncio.run(make("qwen2.5-omni")[2].open(url, "audio"))
    assert len(seen.pictures[0]) == sound.steps("pieces", 50, 40)


def test_every_protocol_hears_and_watches(tmp_path):
    """The same recording and film, over HTTP, in a duplex session and in the Realtime protocol."""
    import asyncio

    from aiohttp.test_utils import TestClient, TestServer
    from test_sights import video

    from duplex_infer.server import Server

    folder = str(tmp_path / "model")
    shutil.copytree(checkpoint("qwen2.5-omni")[1], folder)
    with open(f"{folder}/tokenizer.json") as f:
        tk = f.read()
    with open(f"{folder}/tokenizer.json", "w") as f:  # words that chats are made of
        f.write(tk.replace('"w10"', '"<|im_start|>"').replace('"w11"', '"<|im_end|>"'))
    said = wav(tone(3, 1.0))
    sound64, film = base64.b64encode(said).decode(), "data:video/mp4;base64," + base64.b64encode(video(1, 32, 32, 16)).decode()
    cold = {"temperature": 0, "ignore_eos": True}

    async def go():
        cfg = EngineConfig(max_len=1024, num_blocks=300, block_size=8, device="cpu", dtype=torch.float32, image_tokens=600)
        async with TestClient(TestServer(Server(folder, cfg).app())) as c:
            async def ask(*parts):
                async with c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [*parts, {"type": "text", "text": "w1 w2"}]}],
                                                                "max_tokens": 8, "logprobs": True, **cold}) as r:
                    res = await r.json()
                    assert r.status == 200, res
                    return res["usage"]["prompt_tokens"], [x["logprob"] for x in res["choices"][0]["logprobs"]["content"]]

            heard = {"type": "input_audio", "input_audio": {"data": sound64, "format": "wav"}}
            seen = {"type": "video_url", "video_url": {"url": film}}
            n, plain = await ask()
            a, hearing = await ask(heard)
            assert a >= n + 25 and hearing != plain
            assert await ask({"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + sound64}}) == (a, hearing)
            v, watching = await ask(seen)
            assert v > n + 10 and watching != plain
            both, together = await ask(heard, seen)
            assert both == a + v - n and together not in (hearing, watching)
            async with c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]}) as r:
                assert r.status == 400

            async def until(ws, *kinds):
                while True:
                    m = await asyncio.wait_for(ws.receive_json(), 20)
                    assert m["type"] != "error", m
                    if m["type"] in kinds:
                        return m

            async with c.ws_connect("/v1/duplex") as ws:
                await ws.send_json({"type": "session.create", "temperature": 0, "max_tokens": 6})
                await ws.send_json({"type": "input.append", "audios": ["data:audio/wav;base64," + sound64], "videos": [film], "text": "w1 w2"})
                await ws.send_json({"type": "input.commit"})
                await until(ws, "response.done")
            async with c.ws_connect("/v1/realtime") as ws:
                await ws.send_json({"type": "session.update", "session": {"max_output_tokens": 6}})
                pcm = tone(3, 1.0, 24000).tobytes()
                for i in range(0, len(pcm), 9600):
                    await ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[i:i + 9600]).decode()})
                await ws.send_json({"type": "input_audio_buffer.commit"})
                await until(ws, "input_audio_buffer.committed")
                await ws.send_json({"type": "response.create"})
                usage = (done := await until(ws, "response.done"))["response"]["usage"]
                assert usage.get("input_tokens", 0) > 25, done

    asyncio.run(go())
