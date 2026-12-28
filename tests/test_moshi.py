"""Moshi and its codec next to the original implementation (pip install moshi), with small random models."""
import os
import random

os.environ.setdefault("NO_TORCH_COMPILE", "1")  # for the original, which is faster without for so little

import pytest
import torch
from safetensors.torch import save_file

from duplex_infer.mimi import FRAME, Mimi
from duplex_infer.moshi import TOP_K, FrameGraphs, Moshi, MoshiConfig

loaders = pytest.importorskip("moshi.models.loaders")
from moshi.models import LMGen, LMModel  # noqa: E402

SMALL = {"dim": 256, "num_heads": 4, "num_layers": 3, "text_card": 300, "context": 40,
         "depformer_dim": 64, "depformer_dim_feedforward": 264, "depformer_num_heads": 4, "depformer_num_layers": 2}


def original_codec():
    torch.manual_seed(0)
    c = loaders._mimi_config
    codec = loaders.get_mimi(None, {**c, "transformer": {**c["transformer"], "num_layers": 2}, "seanet": {**c["seanet"], "n_filters": 4}})
    with torch.no_grad():
        for name, x in codec.state_dict().items():
            if name.endswith("embedding_sum"):
                x.normal_()
            elif name.endswith("scale"):
                x.fill_(0.5)
    return codec.eval()


def original_model():
    torch.manual_seed(1)
    return LMModel(device="cpu", dtype=torch.float32, **{**loaders._lm_kwargs, **SMALL}).eval()


def as_published(model):
    """The original code splits some tensors when it loads them."""
    out = {}
    for name, x in model.state_dict().items():
        stem, _, rest = name.partition("_projs.")
        if rest:
            out.setdefault(stem + ("_proj_weight" if stem.endswith("in") else "_proj.weight"), []).append(x)
        else:
            out[name] = x
    return {k: (torch.cat(v) if isinstance(v, list) else v).contiguous().clone() for k, v in out.items()}


@pytest.fixture(scope="module")
def originals():
    return original_codec(), original_model()


@pytest.fixture(scope="module")
def folder(originals, tmp_path_factory):
    return publish(originals, tmp_path_factory.mktemp("moshi"))


def publish(originals, d) -> str:
    """As published, but for the config, which the first releases lack."""
    import json

    codec, model = originals
    save_file(as_published(model), d / "model.safetensors")
    save_file(as_published(codec), d / "tokenizer-small.safetensors")
    keys = [k for k in MoshiConfig.__dataclass_fields__ if k in loaders._lm_kwargs or k in SMALL]
    (d / "config.json").write_text(json.dumps({k: {**loaders._lm_kwargs, **SMALL}[k] for k in keys}))
    (d / "tokenizer_spm.model").write_bytes(vocabulary(d))
    return str(d)


def vocabulary(d) -> bytes:
    import io

    import sentencepiece

    out, rng = io.BytesIO(), random.Random(0)
    text = [" ".join("".join(rng.choices("abcdefghij", k=rng.randrange(2, 8))) for _ in range(9)) for _ in range(500)]
    sentencepiece.SentencePieceTrainer.train(sentence_iterator=iter(text), model_writer=out, vocab_size=300, minloglevel=2)
    return out.getvalue()


def speech(frames, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(frames * FRAME) / 24000
    return (torch.sin(t * 900 * (1 + torch.rand(1, generator=g))) * 0.3 + torch.randn(len(t), generator=g) * 0.05).view(frames, FRAME)


def test_codec_matches_the_original(originals):
    codec, frames = originals[0], 140  # more than the 125 that the transformers see
    ours = Mimi(as_published(codec), 5, 8, "cpu")
    sound = [speech(frames, i) for i in range(3)]
    want = []
    for x in sound:
        with torch.no_grad(), codec.streaming(1):
            codes = torch.cat([codec.encode(f[None, None]) for f in x], -1)
            want.append((codes[0].T, torch.cat([codec.decode(codes[..., i:i + 1])[0, 0] for i in range(frames)])))
    # Sessions start one after the other, and sit out some calls.
    rng, done, codes, out = random.Random(0), [0] * 3, [[] for _ in sound], [[] for _ in sound]
    while min(done) < frames:
        now = [i for i in range(3) if done[i] < frames and rng.random() < 0.7]
        if not now:
            continue
        slots, age = torch.tensor([i + 1 for i in now]), torch.tensor([done[i] for i in now])
        got = ours.encode(torch.stack([sound[i][done[i]] for i in now]), slots, age)
        heard = ours.decode(got, slots, age)
        for j, i in enumerate(now):
            codes[i].append(got[j])
            out[i].append(heard[j])
            done[i] += 1
    for i, (c, x) in enumerate(want):
        assert torch.equal(torch.stack(codes[i]), c)
        assert (torch.cat(out[i]) - x).abs().max() < 1e-4 * x.abs().max()


def talk(codec, model, x):
    """What the original server does with the sound that comes in: greedy text and speech of each frame."""
    gen, out = LMGen(model, use_sampling=False), []
    with torch.no_grad(), codec.streaming(1), gen.streaming(1):
        for i, f in enumerate(x):
            codes = codec.encode(f[None, None])
            if i == 0:
                codec.reset_streaming()
            tokens = gen.step(codes)
            out.append(None if tokens is None else (tokens[0, 0, 0].item(), codec.decode(tokens[:, 1:])[0, 0]))
    return out


def test_model_matches_the_original(originals, folder):
    codec, model = originals
    frames, bs = 39, 16
    sound = [speech(frames, 10 + i) for i in range(3)]
    want = [talk(codec, model, x) for x in sound]
    ours = Moshi.load(folder, num_blocks=16, block_size=bs, sessions=4, device="cpu", dtype=torch.float32)
    run = FrameGraphs(ours, 4).run
    for t in range(frames):
        rows = [i for i in range(3) if t - 2 * i >= 0] or [0]
        at = torch.tensor([t - 2 * i for i in rows])
        blocks = [[1 + 4 * i + j for j in range(at[k] // bs + 1)] for k, i in enumerate(rows)]
        kv_slots = torch.tensor([b[-1] * bs + int(s) % bs for b, s in zip(blocks, at)])
        n = len(rows)
        pcm, text = run(torch.stack([sound[i][s] for i, s in zip(rows, at)]), torch.tensor(rows) + 1, at, torch.ones(n, dtype=torch.long), kv_slots,
                        torch.zeros(n, 2), torch.full((n, 2), 25), torch.zeros(n, 9, TOP_K), at.int() + 1,
                        torch.tensor(sum(blocks, []), dtype=torch.int32))
        for k, (i, s) in enumerate(zip(rows, at)):
            if want[i][s] is None:
                assert s < ours.max_delay
                continue
            assert text[k] == want[i][s][0], (i, s)
            assert (pcm[k] - want[i][s][1]).abs().max() < 1e-3 * want[i][s][1].abs().max().clamp(min=1e-3), (i, s)


def test_sampling_matches_the_probabilities():
    from duplex_infer.moshi import pick

    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0, -5.0]]).repeat(40000, 1)
    noise = -torch.empty(40000, TOP_K).exponential_().log()
    ids = pick(logits, torch.full((40000,), 0.8), torch.full((40000,), 3), noise)
    want = torch.tensor([2.0, 1.0, 0.0]).div(0.8).softmax(0)
    assert (torch.bincount(ids, minlength=5)[:3] / 40000 - want).abs().max() < 0.01
    assert ids.max() < 3
