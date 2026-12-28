"""V-JEPA 2 against the implementation in transformers, and V-JEPA 2-AC against the original source.

That one is not on PyPI: point DUPLEX_VJEPA2_SOURCE at a checkout of github.com/facebookresearch/vjepa2 to compare with it.
DUPLEX_VJEPA2 may name a directory with real weights."""
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from duplex_infer import vjepa
from duplex_infer.stream import Observation, Scheduler, StreamConfig
from duplex_infer.vjepa import AC_FILE, Jepa, JepaBackend, JepaConfig, between, move

SOURCE, REAL = os.environ.get("DUPLEX_VJEPA2_SOURCE"), os.environ.get("DUPLEX_VJEPA2")


def near(a, b, tol=2e-5):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    assert a.shape == b.shape and torch.isfinite(a).all()
    assert (a - b).norm() <= tol * b.norm(), float((a - b).norm() / b.norm())


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import VJEPA2Config, VJEPA2ForVideoClassification

    d = tmp_path_factory.mktemp("vjepa")
    torch.manual_seed(0)
    m = VJEPA2ForVideoClassification(VJEPA2Config(
        crop_size=48, frames_per_clip=16, hidden_size=64, num_attention_heads=2, num_hidden_layers=3, num_pooler_layers=2, pred_hidden_size=48,
        pred_num_attention_heads=2, pred_num_hidden_layers=2, id2label={i: f"label {i}" for i in range(12)}))
    torch.nn.init.normal_(m.vjepa2.predictor.embeddings.mask_tokens)
    m.save_pretrained(d)
    return str(d), m.eval()


def clip(n, seed=0, size=(48, 48)):
    return np.random.default_rng(seed).integers(0, 256, (n, *size, 3), np.uint8)


def pixels(m, frames):
    return ((m.prepare(torch.from_numpy(frames)).float() / 255 - m.mean) / m.std)[None]


def watch(path, frames, options=None, cfg=None, metadata=None):
    events = []
    cfg = StreamConfig(**{"max_sessions": 2, "num_blocks": 40, "max_window": 16, "device": "cpu", "dtype": torch.float32, **(cfg or {})})
    s = Scheduler(JepaBackend(path, cfg), cfg, events.extend)
    s.backend.warm_up()
    s.open("a", {"output": "full", **(options or {})})
    show(s, frames, metadata=metadata)
    return s, events


def show(s, frames, sid="a", metadata=None):
    per = s.sessions[sid].options.chunk_frames
    for i in range(0, len(frames), per):
        s.observe(Observation(sid, i, i, "video", frames[i:i + per], (metadata or {}).get(i, {})))
        while s.step():
            pass


def of(events, kind):
    return [e for e in events if e.type == kind]


@torch.no_grad()
def test_networks_match_transformers(tiny):
    path, ref = tiny
    m = Jepa.load(path)
    x = pixels(m, clip(8))
    out = ref.vjepa2(x, skip_predictor=True).last_hidden_state
    z = m.encode(m.prepare(torch.from_numpy(clip(8)))[None])
    near(z.flatten(1, 2), out)
    N, P = out.shape[1], 9
    for horizon in (1, 3):
        want = ref.vjepa2.predictor(out, [torch.arange(N)[None]], [torch.arange(N, N + horizon * P)[None]]).last_hidden_state
        near(m.predict(z, horizon).flatten(1, 2), want)
    near(m.classify(z), ref(x).logits)


@pytest.mark.parametrize("size", [(270, 480), (320, 240), (48, 48), (55, 98)])
def test_pictures_are_prepared_as_by_transformers(tiny, size):
    pytest.importorskip("torchvision")
    from transformers.models.vjepa2.video_processing_vjepa2 import VJEPA2VideoProcessor

    x = torch.from_numpy(clip(2, size=size))
    m = Jepa.load(tiny[0])
    want = VJEPA2VideoProcessor(crop_size=48)(x.permute(0, 3, 1, 2), return_tensors="pt")["pixel_values_videos"]
    assert ((want - pixels(m, x.numpy())).abs() * m.std * 255).max() < 1.01  # rounding, in the resizing


@torch.no_grad()
def test_an_exact_stream_is_what_the_original_makes_of_each_window(tiny):
    path, ref = tiny
    frames = clip(24)
    s, events = watch(path, frames, {"window_frames": 8, "horizon_frames": 4, "chunk_frames": 4, "task": "classify"})
    updates, predictions, tasks = of(events, "latent_update"), of(events, "prediction"), of(events, "task_result")
    assert len(updates) == len(predictions) == len(tasks) == 6
    for i, (u, p, t) in enumerate(zip(updates, predictions, tasks)):
        end = 4 * (i + 1)
        x = pixels(s.backend.jepa, frames[max(0, end - 8):end])
        out = ref.vjepa2(x, skip_predictor=True).last_hidden_state
        near(u.array.reshape(-1, 64), out[0, -18:])
        N = out.shape[1]
        near(p.array.reshape(-1, 64), ref.vjepa2.predictor(out, [torch.arange(N)[None]], [torch.arange(N, N + 18)[None]]).last_hidden_state[0])
        best = ref(x).logits[0].softmax(-1).max(0)
        assert t.data["labels"][0] == {"label": f"label {int(best.indices)}", "p": pytest.approx(float(best.values), abs=2e-5)}


@torch.no_grad()
@pytest.mark.parametrize("chunk", [2, 4])
def test_a_cached_stream_looks_back_but_never_ahead(tiny, chunk):
    path, _ = tiny
    frames = clip(28)
    s, events = watch(path, frames, {"window_frames": 8, "chunk_frames": chunk}, {"streaming": "cached"})
    m = s.backend.jepa
    q = m.prepare(torch.from_numpy(frames)).view(1, -1, 3, 48, 48)
    W, n = 4, chunk // 2
    first, whole = 0, n  # the clip that positions count from, and how many tubelets of it were encoded together
    for i, u in enumerate(of(events, "latent_update")):
        end = (i + 1) * n
        if end - first > W:
            whole = max(W // 2, n)
            first = end - whole
        total = end - first
        sees = torch.zeros(total, total, dtype=torch.bool)
        sees[:whole, :whole] = True
        for t in range(whole, total, n):
            sees[t:t + n, :t + n] = True
        mask = sees.repeat_interleave(9, 0).repeat_interleave(9, 1)
        want = m.encode(q[:, 2 * first:2 * end], attend=lambda i, q, k, v: F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask).transpose(1, 2))
        near(u.array, want[0, -n:])
        assert u.data["context_frames"] == 2 * total
    assert s.report()["cache_hits"] > 0


@pytest.mark.parametrize("streaming", ["exact", "cached"])
def test_a_reset_leaves_nothing_behind(tiny, streaming):
    a, b = clip(12, 1), clip(12, 2)
    s, events = watch(tiny[0], a, {"window_frames": 8, "horizon_frames": 2}, {"streaming": streaming})
    s.reset("a")
    events.clear()
    show(s, b)
    _, fresh = watch(tiny[0], b, {"window_frames": 8, "horizon_frames": 2}, {"streaming": streaming})
    assert len(events) == len(fresh) > 0
    for x, y in zip(events, fresh):
        assert x.type == y.type and np.array_equal(x.array, y.array)


@pytest.mark.parametrize("streaming", ["exact", "cached"])
def test_sharing_a_batch_changes_nothing(tiny, streaming):
    a, b = clip(12, 1), clip(12, 2)
    s, events = watch(tiny[0], a[:4], {"window_frames": 8}, {"streaming": streaming})
    s.open("b", {"output": "full", "window_frames": 8})
    for i in range(4, 12, 2):
        s.observe(Observation("a", i, i, "video", a[i:i + 2]))
        s.observe(Observation("b", i, i, "video", b[i - 4:i - 2]))
        while s.step():
            pass
    for sid, frames in (("a", a), ("b", b[:8])):
        _, alone = watch(tiny[0], frames, {"window_frames": 8}, {"streaming": streaming})
        got = [e for e in of(events, "latent_update") if e.sid == sid]
        assert len(got) == len(of(alone, "latent_update"))
        for x, y in zip(got, of(alone, "latent_update")):
            near(x.array, y.array)


def test_checkpoints_that_do_not_fit(tiny, tmp_path):
    from safetensors.torch import load_file, save_file

    config = json.load(open(os.path.join(tiny[0], "config.json")))
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert vjepa.find(str(tmp_path)) and vjepa.find(tiny[0]) and not vjepa.find(str(tmp_path / "nothing"))
    with pytest.raises(FileNotFoundError, match="safetensors"):  # never a random model instead
        Jepa.load(str(tmp_path))
    tensors = load_file(os.path.join(tiny[0], "model.safetensors"))
    save_file({k: v for k, v in tensors.items() if "layer.1.mlp.fc1.bias" not in k}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing"):
        Jepa.load(str(tmp_path))
    save_file(tensors, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(config | {"hidden_size": 32}))
    with pytest.raises(ValueError, match="does not fit"):
        Jepa.load(str(tmp_path))
    with pytest.raises(ValueError, match="exact or cached"):
        JepaBackend(tiny[0], StreamConfig(streaming="fast", device="cpu", dtype=torch.float32, num_blocks=80))


# --- V-JEPA 2-AC ---

SMALL_AC = JepaConfig(dim=64, heads=2, layers=2, hidden=128, pred_dim=64, pred_heads=2, pred_layers=2, pred_hidden=256, crop=48, actions=True)


def original_names(c: JepaConfig) -> dict:
    """Random weights as they are in the original file."""
    g = torch.Generator().manual_seed(1)

    def pair(name, *shape):
        return {name + ".weight": torch.randn(shape, generator=g) * (0.1 if len(shape) > 1 else 1), name + ".bias": torch.randn(shape[0], generator=g) * 0.1}

    def blocks(prefix, n, d, hidden):
        out = {}
        for i in range(n):
            p = f"{prefix}{i}."
            out |= pair(p + "norm1", d) | pair(p + "attn.qkv", 3 * d, d) | pair(p + "attn.proj", d, d) | pair(p + "norm2", d)
            out |= pair(p + "mlp.fc1", hidden, d) | pair(p + "mlp.fc2", d, hidden)
        return out

    encoder = pair("patch_embed.proj", c.dim, 3, 2, 16, 16) | blocks("blocks.", c.layers, c.dim, c.hidden) | pair("norm", c.dim)
    predictor = (pair("predictor_embed", c.pred_dim, c.dim) | pair("action_encoder", c.pred_dim, 7) | pair("state_encoder", c.pred_dim, 7)
                 | pair("extrinsics_encoder", c.pred_dim, 6) | blocks("predictor_blocks.", c.pred_layers, c.pred_dim, c.pred_hidden)
                 | pair("predictor_norm", c.pred_dim) | pair("predictor_proj", c.dim, c.pred_dim))
    return {"encoder": {"module.backbone." + k: v for k, v in encoder.items()}, "predictor": {"module." + k: v for k, v in predictor.items()}}


@pytest.fixture(scope="module")
def robot(tmp_path_factory):
    d = tmp_path_factory.mktemp("ac")
    raw = original_names(SMALL_AC)
    torch.save(raw, d / AC_FILE)
    return str(d), raw


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(JepaConfig, "read", classmethod(lambda cls, path: SMALL_AC))


def poses(n, seed=0):
    x = np.random.default_rng(seed).uniform(-0.5, 0.5, (n, 7)).astype(np.float32)
    x[:, 6] = np.abs(x[:, 6])
    return x


def everything_again(m, z, actions, states):
    """As the original does it: the whole sequence for each new frame, with a mask."""
    T, P = z.shape[1], m.patches + 2
    for t in range(T - 1, actions.shape[1]):
        n = t + 1
        x = torch.cat((F.linear(actions[:, :n], *m.action)[:, :, None], F.linear(states[:, :n], *m.state)[:, :, None], F.linear(z[:, :n], *m.pred_in)), 2)
        mask = torch.ones(n, n).tril().bool().repeat_interleave(P, 0).repeat_interleave(P, 1)
        x = m.predictor(x.flatten(1, 2), m.turn(m.predictor.head_dim, 0, n, 2), lambda i, q, k, v: F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask).transpose(1, 2))
        x = F.linear(F.layer_norm(x[:, -P + 2:], x.shape[-1:], *m.pred_norm, 1e-6), *m.pred_out)
        z = torch.cat((z, F.layer_norm(x, x.shape[-1:])[:, None]), 1)
    return z[:, T:]


@torch.no_grad()
@pytest.mark.parametrize("known", [1, 3])
def test_imagined_frames_do_not_depend_on_the_cache(robot, small, known):
    m = Jepa.load(robot[0])
    z = F.layer_norm(torch.randn(2, known, 9, 64), (64,))
    a, s = torch.randn(2, known + 2, 7), torch.randn(2, known + 2, 7)
    near(m.imagine(z, a, s), everything_again(m, z, a, s))


@torch.no_grad()
@pytest.mark.skipif(not SOURCE, reason="DUPLEX_VJEPA2_SOURCE is not set: V-JEPA 2-AC was not compared with the original")
def test_the_robot_model_matches_the_original(robot, small):
    sys.path.insert(0, SOURCE)
    from src.models.ac_predictor import vit_ac_predictor
    from src.models.vision_transformer import VisionTransformer

    c, (path, raw) = SMALL_AC, robot
    norm = lambda d: torch.nn.LayerNorm(d, eps=1e-6)  # noqa: E731
    encoder = VisionTransformer(img_size=(48, 48), patch_size=16, num_frames=16, tubelet_size=2, embed_dim=c.dim, depth=c.layers, num_heads=c.heads,
                                mlp_ratio=2, qkv_bias=True, norm_layer=norm, use_rope=True, uniform_power=False, use_silu=False)
    encoder.load_state_dict({k.removeprefix("module.backbone."): v for k, v in raw["encoder"].items()})
    predictor = vit_ac_predictor(img_size=(48, 48), patch_size=16, num_frames=16, tubelet_size=2, embed_dim=c.dim, predictor_embed_dim=c.pred_dim,
                                 depth=c.pred_layers, num_heads=c.pred_heads)
    predictor.load_state_dict({k.removeprefix("module."): v for k, v in raw["predictor"].items()})
    m = Jepa.load(path)
    x = pixels(m, clip(3)).permute(1, 2, 0, 3, 4).repeat(1, 1, 2, 1, 1)
    z = m.encode(m.prepare(torch.from_numpy(clip(3)))[:, None].expand(-1, 2, -1, -1, -1))[:, 0]
    near(z, encoder.eval()(x))
    z = F.layer_norm(z, (64,))[None]
    a, s = torch.randn(1, 5, 7), torch.randn(1, 5, 7)
    want = z
    for n in (3, 4, 5):
        out = predictor.eval()(want.flatten(1, 2), a[:, :n], s[:, :n])[:, -9:]
        want = torch.cat((want, F.layer_norm(out, (64,))[:, None]), 1)
    near(m.imagine(z, a, s), want[:, 3:])


def test_poses():
    scipy = pytest.importorskip("scipy.spatial.transform").Rotation
    a, b = poses(20, 1), poses(20, 2)
    step = between(a, b)
    near(move(a, step), b, 1e-5)
    want = scipy.from_euler("xyz", b[:, 3:6]) * scipy.from_euler("xyz", a[:, 3:6]).inv()
    near(step[:, 3:6], want.as_euler("xyz").astype(np.float32), 1e-5)


@torch.no_grad()
@pytest.mark.parametrize("known", [1, 2])
def test_rollouts_through_the_scheduler(robot, small, known):
    frames, where = clip(5), poses(5)
    s, events = watch(robot[0], frames, {"chunk_frames": 1}, metadata={i: {"state": where[i].tolist()} for i in range(5)})
    m = s.backend.jepa
    z = m.encode(m.prepare(torch.from_numpy(frames))[:, None].expand(-1, 2, -1, -1, -1))[:, 0]
    z = F.layer_norm(z, (64,))
    near(np.concatenate([e.array for e in of(events, "latent_update")]), z)
    for candidates in (3, 70):  # the second in several parts
        actions = np.random.default_rng(3).normal(0, 0.1, (candidates, 2, 7)).astype(np.float32)
        s.predict("a", "few", actions=actions.tolist(), context_frames=known, goal_sequence_id=1, output="pooled")
        s.predict("a", "one", actions=actions[0].tolist(), context_frames=known, output="full")
        while s.step():
            pass
    results = {(e.data["request_id"], len(e.array)): e for e in of(events, "rollout_result")}
    past = between(where[4 - known + 1:4], where[4 - known + 2:5])
    a = np.concatenate((np.broadcast_to(past, (70, known - 1, 7)), actions), 1)
    st = np.concatenate((np.broadcast_to(where[5 - known:], (70, known, 7)), move(np.broadcast_to(where[4:], (70, 1, 7)), actions[:, :1])), 1)
    want = everything_again(m, z[None, -known:].expand(70, -1, -1, -1), torch.from_numpy(a), torch.from_numpy(st.astype(np.float32)))
    near(results["few", 70].array, want.mean(2), 1e-4)
    assert results["few", 3].array.shape == (3, 2, 64)
    near(np.array(results["few", 70].data["goal_distance"], np.float32), (want - z[1]).abs().mean((2, 3)), 1e-4)
    near(results["one", 1].array[0], want[0], 1e-4)


def test_rollouts_that_make_no_sense(robot, small):
    s, events = watch(robot[0], clip(2), {"chunk_frames": 1})
    for bad in ([[1, 2]], [], [[0] * 6], "left", [[float("nan")] * 7], [[[0] * 7] * 17]):
        with pytest.raises(ValueError):
            s.predict("a", actions=bad)
    with pytest.raises(ValueError, match="does not predict without"):
        s.predict("a", horizon_frames=1)
    s.predict("a", "lost", actions=[[0] * 7])
    s.step()
    assert "pose of the robot" in of(events, "worker_error")[0].error["message"]


@pytest.mark.skipif(not REAL, reason="DUPLEX_VJEPA2 is not set: no comparison with real weights")
@torch.no_grad()
def test_real_weights_match_transformers():
    from transformers import AutoModel

    m, ref = Jepa.load(REAL), AutoModel.from_pretrained(REAL, dtype=torch.float32).eval()
    g = torch.arange(256)
    frames = np.stack([np.stack(((g[:, None] + 4 * t).expand(256, 256) % 256, (g[None] - 3 * t).expand(256, 256) % 256,
                                 (g[:, None] ^ g[None]) % 256), -1) for t in range(8)]).astype(np.uint8)
    out = ref(pixels(m, frames), skip_predictor=True).last_hidden_state
    z = m.encode(m.prepare(torch.from_numpy(frames))[None])
    near(z.flatten(1, 2), out, 1e-3)
    N = out.shape[1]
    near(m.predict(z, 2).flatten(1, 2), ref.predictor(out, [torch.arange(N)[None]], [torch.arange(N, N + 512)[None]]).last_hidden_state, 1e-3)
