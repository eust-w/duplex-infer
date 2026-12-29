"""Images for models other than Qwen-VL, and videos: against transformers, with its own preprocessing."""
import io
import json
import os
import random
import tempfile

import av
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (AutoModelForImageTextToText, CLIPVisionConfig, Gemma3Config, InternVLConfig, LlavaConfig, Mistral3Config,
                          PixtralVisionConfig, Qwen3_5Config, Qwen3_5MoeConfig, Qwen3VLMoeConfig)
from transformers.models.clip.image_processing_pil_clip import CLIPImageProcessorPil
from transformers.models.gemma3.image_processing_pil_gemma3 import Gemma3ImageProcessorPil
from transformers.models.got_ocr2.image_processing_pil_got_ocr2 import GotOcr2ImageProcessorPil
from transformers.models.pixtral.image_processing_pil_pixtral import PixtralImageProcessorPil
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams
from duplex_infer.vision import MARKS, Eyes
from test_engine import KW, V, check_pool, drain
from test_vision import SEEING, image, png

SPECIAL = ["[IMG]", "[IMG_BREAK]", "[IMG_END]", "<img>", "</img>", "<IMG_CONTEXT>", "<start_of_image>", "<end_of_image>", "<image_soft_token>", "<image>",
           "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"]
AT = {name: V + i for i, name in enumerate(SPECIAL)}
TEXT = {**KW, "vocab_size": V + 16, "num_hidden_layers": 4}
FLAT = {"rope_type": "default", "rope_theta": 1e4}
SMALL = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4, patch_size=4)
MEAN, STD = [0.4, 0.5, 0.6], [0.2, 0.3, 0.25]
QWEN = dict(image_token_id=AT["<|image_pad|>"], video_token_id=AT["<|video_pad|>"], vision_start_token_id=AT["<|vision_start|>"], vision_end_token_id=AT["<|vision_end|>"])
MIXED = dict(head_dim=16, linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=8, linear_value_head_dim=8,
             layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
             rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]})
LOOK = dict(depth=3, hidden_size=32, intermediate_size=48, num_heads=4, patch_size=4, out_hidden_size=48, num_position_embeddings=36, spatial_merge_size=2)
FAMILIES = {
    "internvl": lambda: InternVLConfig(vision_config=dict(SMALL, image_size=[16, 16], patch_size=[4, 4], layer_scale_init_value=0.5),
                                       text_config=dict(TEXT, model_type="qwen2", rope_parameters=FLAT), image_token_id=AT["<IMG_CONTEXT>"], image_seq_length=4),
    "internvl-rms": lambda: InternVLConfig(vision_config=dict(SMALL, image_size=[16, 16], patch_size=[4, 4], use_qk_norm=True, norm_type="rms_norm", attention_bias=True),
                                           text_config=dict(TEXT, model_type="qwen3", head_dim=16, rope_parameters=FLAT), image_token_id=AT["<IMG_CONTEXT>"], image_seq_length=4),
    "mistral3": lambda: Mistral3Config(vision_config=PixtralVisionConfig(**SMALL, image_size=48).to_dict(), text_config=dict(TEXT, model_type="mistral", head_dim=16, sliding_window=None, rope_parameters=FLAT),
                                       image_token_index=AT["[IMG]"], spatial_merge_size=2),
    "pixtral": lambda: LlavaConfig(vision_config=PixtralVisionConfig(**SMALL, image_size=32).to_dict(), text_config=dict(TEXT, model_type="mistral", head_dim=16, sliding_window=None, rope_parameters=FLAT),
                                   image_token_index=AT["[IMG]"], vision_feature_layer=-1, vision_feature_select_strategy="full"),
    "llava": lambda: LlavaConfig(vision_config=CLIPVisionConfig(**SMALL, image_size=24).to_dict(), text_config=dict(TEXT, model_type="llama", rope_parameters=FLAT),
                                 image_token_index=AT["<image>"], image_seq_length=36),
    "gemma3": lambda: Gemma3Config(vision_config=dict(SMALL, model_type="siglip_vision_model", image_size=32), mm_tokens_per_image=16, image_token_index=AT["<image_soft_token>"],
                                   boi_token_index=AT["<start_of_image>"], eoi_token_index=AT["<end_of_image>"],
                                   text_config=dict(TEXT, model_type="gemma3_text", head_dim=16, sliding_window=20, query_pre_attn_scalar=24, pad_token_id=0, eos_token_id=1, bos_token_id=2,
                                                    layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
                                                    rope_parameters={"sliding_attention": FLAT, "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1e6}})),
    "qwen3.5": lambda: Qwen3_5Config(text_config=dict(TEXT, **MIXED), vision_config=LOOK, **QWEN),
    "qwen3.5-moe": lambda: Qwen3_5MoeConfig(text_config=dict(TEXT, **MIXED, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=24, shared_expert_intermediate_size=24), vision_config=LOOK, **QWEN),
    "qwen3-vl-moe": lambda: Qwen3VLMoeConfig(text_config=dict(TEXT, head_dim=16, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=20, mlp_only_layers=[1],
                                                              rope_parameters=dict(FLAT, mrope_section=[4, 2, 2])), vision_config=dict(LOOK, deepstack_visual_indexes=[0, 1]), **QWEN),
}
PROCESSORS = {
    "internvl": lambda: GotOcr2ImageProcessorPil(size={"height": 16, "width": 16}, crop_to_patches=True, max_patches=4, image_mean=MEAN, image_std=STD),
    "mistral3": lambda: PixtralImageProcessorPil(patch_size={"height": 8, "width": 8}, size={"longest_edge": 48}, image_mean=MEAN, image_std=STD),
    "pixtral": lambda: PixtralImageProcessorPil(patch_size={"height": 4, "width": 4}, size={"longest_edge": 32}, image_mean=MEAN, image_std=STD),
    "llava": lambda: CLIPImageProcessorPil(size={"shortest_edge": 24}, crop_size={"height": 24, "width": 24}, image_mean=MEAN, image_std=STD),
    "gemma3": lambda: Gemma3ImageProcessorPil(size={"height": 32, "width": 32}, image_mean=MEAN, image_std=STD),
    "qwen3.5": lambda: Qwen2VLImageProcessorPil(patch_size=4, merge_size=2, temporal_patch_size=2, min_pixels=256, max_pixels=4096, image_mean=MEAN, image_std=STD),
}
OPTIONS = {"internvl": {"max_patches": 4}, "mistral3": {"size": {"longest_edge": 48}}, "pixtral": {"size": {"longest_edge": 32}}, "gemma3": {"size": {"height": 32, "width": 32}},
           "llava": {}, "qwen3.5": {"min_pixels": 256, "max_pixels": 4096}}
_saved: dict = {}


def base(family):
    return "qwen3.5" if family.startswith("qwen") else family.removesuffix("-rms")


def widen(config):
    """With heads of the size that kernels for GPUs need."""
    c = config.to_dict()
    text, look = c["text_config"], c["vision_config"]
    text |= {"hidden_size": 256, "head_dim": 64}
    if "mrope_section" in (text.get("rope_parameters") or {}):
        text["rope_parameters"]["mrope_section"] = [4 * n for n in text["rope_parameters"]["mrope_section"]]
    if "out_hidden_size" in look:
        look["out_hidden_size"] = 256
    return type(config)(**c)


def checkpoint(family, wide=False):
    if (family, wide) not in _saved:
        torch.manual_seed(1)
        d = tempfile.mkdtemp()
        if family in FAMILIES:
            hf = AutoModelForImageTextToText.from_config((widen if wide else lambda c: c)(FAMILIES[family]()), **({"experts_implementation": "eager"} if "moe" in family else {})).double().eval()
            options = {"image_mean": MEAN, "image_std": STD, **OPTIONS[base(family)]}
        else:
            hf = SEEING[family](*(4 * 64, [12, 10, 10]) if wide else ()).double().eval()
            options = {"min_pixels": 256, "max_pixels": 4096, "image_mean": MEAN, "image_std": STD}
        for p in hf.parameters():
            if not p.data.any() or p.data.std() < 1e-3:
                p.data.normal_(0, 0.05)
        hf.save_pretrained(d)
        with open(f"{d}/preprocessor_config.json", "w") as f:
            json.dump(options, f)
        tk = Tokenizer(models.WordLevel({**{f"w{i}": i for i in range(V)}, "[UNK]": 3, **AT}, unk_token="[UNK]"))
        tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tk.add_special_tokens(SPECIAL)
        tk.save(f"{d}/tokenizer.json")
        _saved[family, wide] = hf, d, tk
    return _saved[family, wide]


def make(family, **cfg):
    hf, d, tk = checkpoint(family)
    kw = dict(max_len=512, num_blocks=200, block_size=8, device="cpu", dtype=torch.float64, image_tokens=300)
    if family.startswith("qwen3.5"):
        kw["num_states"] = 60
    return hf, Engine.load(d, EngineConfig(**{**kw, **cfg})), Eyes.of(d, 300), tk


def write(eyes, tk, log):
    """Text and images as tokens and pictures."""
    ids, pictures = [], []
    for x in log:
        if isinstance(x, int):
            ids.append(x)
            continue
        seen = x if hasattr(x, "pictures") else eyes.look(png(x))
        pictures += seen.pictures
        known = {p.mark: p for p in seen.pictures}
        for part in MARKS.split(seen.text):
            ids += known[part].tokens if part in known else tk.encode(part).ids
    return ids, pictures


def reference(family, hf, tk, log, n):
    """What transformers answers."""
    kind, images, ids, more = base(family), [x for x in log if not isinstance(x, int)], [], {}
    if images:
        seen = dict(PROCESSORS[kind]()(images=images, return_tensors="pt"))
        more["pixel_values"] = seen["pixel_values"].double()
        for name in ("image_sizes", "image_grid_thw"):
            if name in seen:
                more[name] = torch.as_tensor(seen[name])
    i = 0
    for x in log:
        if isinstance(x, int):
            ids.append(x)
            continue
        if kind == "internvl":
            text = f"<img>{'<IMG_CONTEXT>' * 4 * int(seen['num_patches'][i])}</img>"
        elif kind in ("mistral3", "pixtral"):
            h, w = (int(y) // (8 if kind == "mistral3" else 4) for y in seen["image_sizes"][i])
            text = "[IMG_BREAK]".join(["[IMG]" * w] * h) + "[IMG_END]"
        elif kind == "llava":
            text = "<image>" * 36
        elif kind == "gemma3":
            text = "<start_of_image>" + "<image_soft_token>" * 16 + "<end_of_image>"
        else:
            text = "<|vision_start|>" + "<|image_pad|>" * int(seen["image_grid_thw"][i].prod() // 4) + "<|vision_end|>"
        ids += tk.encode(text).ids
        i += 1
    out = []
    with torch.no_grad():
        for _ in range(n):
            t = torch.tensor([ids + out])
            if kind == "gemma3":
                more["token_type_ids"] = (t == AT["<image_soft_token>"]).long()
            if kind == "qwen3.5" and images:
                more["mm_token_type_ids"] = (t == AT["<|image_pad|>"]).int()
            out.append(int(hf(input_ids=t, use_cache=False, **more).logits[0, -1].argmax()))
    return out


def test_merged_experts(monkeypatch):
    """Checkpoints hold the experts' matrices together, one way around or the other."""
    from safetensors.torch import save_file

    from duplex_infer.model import Checkpoint

    d, gate_up, down = tempfile.mkdtemp(), torch.randn(3, 10, 8), torch.randn(3, 8, 5)
    for turned in (False, True):
        root = "model.language_model.layers.0.mlp.experts."
        save_file({root + n: (t.mT if turned else t).contiguous() for n, t in (("gate_up_proj", gate_up), ("down_proj", down))}, f"{d}/{turned}.safetensors")
        c = Checkpoint(f"{d}/{turned}.safetensors")
        seen, pread = {}, os.pread
        with monkeypatch.context() as m:
            m.setattr(os, "pread", lambda fd, n, at: seen.setdefault(at, pread(fd, n, at)))
            c.soon({f"model.layers.0.mlp.experts.1.{part}_proj.weight": 0 for part in ("gate", "up", "down")}, 1, 2)
        assert set(seen.values()) == {(t[1].mT if turned else t[1]).contiguous().numpy().tobytes() for t in (gate_up, down)}  # expert 1, once
        for e in range(3):
            for part, want in (("gate", gate_up[e, :5]), ("up", gate_up[e, 5:]), ("down", down[e])):
                name = f"model.layers.0.mlp.experts.{e}.{part}_proj.weight"
                assert torch.equal(c.get(name), want) and c.about(name) == (tuple(want.shape), torch.float32)


def words(rng, n):
    return [rng.randrange(V) for _ in range(n)]


def ask(e, eyes, tk, sid, log, n=8, **more):
    ids, pictures = write(eyes, tk, log)
    e.edit(sid, Edit(append=ids, pictures=pictures, generate=SamplingParams(max_tokens=n), **more))


@pytest.mark.parametrize("options", [{}, {"tensor_parallel": 2}, {"prefill_gpu": 1, "local_prefill": 16}, {"speculative": 3}], ids=str)
@pytest.mark.parametrize("family", FAMILIES)
def test_matches_transformers(family, options):
    if family.startswith("qwen3.5") and ("prefill_gpu" in options or "speculative" in options):
        pytest.skip("models with states do without")
    hf, e, eyes, tk = make(family, prefill_budget=24, **options)
    try:
        rng = random.Random(0)
        one, two, wide = image(1, 60, 44), image(2, 32, 90), image(3, 130, 30)
        logs = {"none": words(rng, 20), "one": [*words(rng, 5), one, *words(rng, 9)], "two": [one, *words(rng, 4), two, *words(rng, 3)],
                "next": [*words(rng, 7), wide, 3, two, *words(rng, 2)], "only": [wide, 5], "end": [*words(rng, 40), one]}
        for sid, log in logs.items():
            e.open(sid)
            ask(e, eyes, tk, sid, log)
        got = drain(e)
        for sid, log in logs.items():
            assert got[sid] == reference(family, hf, tk, log, 8), sid
        ask(e, eyes, tk, "two", [7, wide, 8, one, 9])
        assert drain(e)["two"] == reference(family, hf, tk, [*logs["two"], *got["two"], 7, wide, 8, one, 9], 8)
        for sid in logs:
            e.close(sid)
        check_pool(e)
    finally:
        e.shut_down()


@pytest.mark.parametrize("family", FAMILIES)
def test_edits(family):
    """Pictures come and go while answers are cut off, with little memory for either."""
    hf, e, eyes, tk = make(family, num_blocks=60, image_tokens=160)
    rng, logs = random.Random(1), {}
    pics = [image(i, 40 + 13 * i, 70 - 6 * i) for i in range(5)]
    for sid in "abc":
        e.open(sid)
        logs[sid] = [[words(rng, 6), None]]
    for turn in range(3):
        for sid, log in logs.items():
            log.append([[rng.choice(pics), *words(rng, 1 + rng.randrange(12))], None])
            flat = [x for said, answer in log for x in (*said, *(answer or ()))]
            ask(e, eyes, tk, sid, log[-1][0] if turn else flat, n=6)
        got = drain(e)
        for sid, log in logs.items():
            flat = [x for said, answer in log for x in (*said, *(answer or ()))]
            assert got[sid] == reference(family, hf, tk, flat, 6), (turn, sid)
            log[-1][1] = got[sid]
    for sid in logs:
        e.close(sid)
    check_pool(e)


def test_every_probability_of_long_inputs():
    """Pictures that no step may cut make steps longer than was meant. Whoever comes next waits for its turn."""
    _, e, eyes, tk = make("gemma3")
    e.SCORED = 3
    said = [[1, image(i, 60, 60), 2, 3, image(i + 4, 60, 60), 5] for i in range(4)]
    want = {}
    for i, log in enumerate(said):
        ids, pictures = write(eyes, tk, log)
        want[str(i)] = len(ids)
        e.open(str(i))
        e.edit(str(i), Edit(append=ids, pictures=pictures, generate=SamplingParams(max_tokens=1, prompt_logprobs=1)))
    got = {}
    while e.has_work:
        batch = e._schedule
        e._schedule = lambda: [(s, n) for s, n in batch() if n > 0 or pytest.fail(f"{n} tokens")]
        got |= {ev.sid: ev for ev in e.step()}
        e._schedule = batch
    assert {sid: len(ev.prompt) + 1 for sid, ev in got.items()} == want


# ---- videos ----------------------------------------------------------------------------------

def video(seed, width, height, n, rate=8) -> bytes:
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as box:
        stream = box.add_stream("mpeg4", rate=rate)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.asarray(image(seed * 100 + i // 3, width, height)), format="rgb24")
            box.mux(stream.encode(frame))
        box.mux(stream.encode())
    return out.getvalue()


@pytest.mark.parametrize("family", ["qwen2.5-vl", "qwen3-vl", "qwen3.5"])
def test_videos_match_transformers(family):
    hf, e, eyes, tk = make(family, prefill_budget=24)
    pad, start, end, film = (QWEN[k] if family in FAMILIES else V + i for i, k in enumerate(("image_token_id", "vision_start_token_id", "vision_end_token_id", "video_token_id")))
    seen = eyes.watch(video(1, 64, 48, 30))
    timed = family == "qwen2.5-vl"
    assert len(seen.pictures) == (1 if timed else 4)
    p, sizes = 4, []
    ids, plain, patches = [5, 6], [5, 6], []
    known = {x.mark: x for x in seen.pictures}
    for part in MARKS.split(seen.text):
        if part in known:
            x = known[part]
            ids += x.tokens
            plain += [film] * len(x)
            t, _, h, w, _ = x.pixels.shape
            sizes.append((t, h // p, w // p))
            y = (torch.tensor(x.pixels).double() / 255 - torch.tensor(MEAN)) / torch.tensor(STD)
            y = y.view(t, 2, h // 8, 2, p, w // 8, 2, p, 3).permute(0, 2, 5, 3, 6, 8, 1, 4, 7)
            patches.append(y.reshape(-1, 3 * 2 * p * p))
        else:  # the marks around it, and times, which are words here
            some = [{"<|vision_start|>": start, "<|vision_end|>": end}.get(w, 9) for w in part.replace("<|", " <|").replace("|>", "|> ").split()]
            ids += some
            plain += some
    ids, plain = ids + [7, 8], plain + [7, 8]
    e.open("a")
    e.edit("a", Edit(append=ids, pictures=seen.pictures, generate=SamplingParams(max_tokens=8)))
    got, out = drain(e)["a"], []
    grid = torch.tensor(sizes if timed else [(len(sizes), *sizes[0][1:])])
    more = dict(pixel_values_videos=torch.cat(patches), video_grid_thw=grid)
    if timed:
        more["second_per_grid_ts"] = torch.tensor([30 / 8 / (2 * len(seen.pictures[0].times)) * 2])
    with torch.no_grad():
        for _ in range(8):
            t = torch.tensor([plain + out])
            out.append(int(hf(input_ids=t, use_cache=False, mm_token_type_ids=(t == film).int() * 2, **more).logits[0, -1].argmax()))
    assert got == out


def test_films():
    """Which frames are taken, their times, and that bad files are refused."""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    eyes = Eyes.of(checkpoint("qwen3-vl")[1], 4000)
    assert eyes.frames(30, 8) == np.linspace(0, 29, 7).round().astype(int).tolist()
    seen = eyes.watch(video(2, 200, 120, 40))
    assert [x.split(" ")[0] for x in seen.text.split("<") if "seconds" in x] == [f"{(a + b) / 2 / 8:.1f}" for a, b in zip(*[iter(eyes.frames(40, 8))] * 2)]
    n, h, w = 10, *seen.pictures[0].pixels.shape[2:4]
    assert (h, w) == smart_resize(n, 120, 200, 2, 8, min_pixels=4096, max_pixels=24576 * 1024)
    for bad in (b"", b"no video", video(2, 64, 64, 9)[:200], png(image(0, 40, 40))[:50]):
        with pytest.raises(ValueError):
            eyes.watch(bad)
    tiles = make("internvl")[2].watch(video(1, 64, 48, 30))
    assert tiles.text.startswith("Frame1: <img>") and len(tiles.pictures) == 7
    with pytest.raises(ValueError):
        import asyncio
        asyncio.run(make("gemma3")[2].open("data:video/mp4;base64,", "video"))


def test_only_images_that_need_it_are_made_smaller():
    """Pixtral takes a long image as it is, even if a square one of that length were too much."""
    d = checkpoint("pixtral")[1]
    long, square = png(image(0, 64, 16)), png(image(0, 64, 64))
    small, large = Eyes.of(d, 50), Eyes.of(d, 4096)
    size = lambda eyes, x: len(eyes.look(x).pictures[0].tokens)
    assert size(small, long) == size(large, long) == 18
    assert size(large, square) == 72 and 30 < size(small, square) <= 50
