"""V-JEPA 2: a video encoder, a predictor of what comes next in its latent space, a classifier, and V-JEPA 2-AC, whose
predictor is conditioned on the actions of a robot.

The encoder looks at a clip as a whole: a new frame changes the latents of the old ones. For a stream there are three ways:
  exact   encode the whole window again for each chunk. The same latents as the original for that clip.
  cached  encode only the new frames, which look back at the keys and values of earlier ones. Those never see later
          frames, so this is an approximation. When the window is full, its newer half is encoded again as a whole.
          That keeps errors from piling up, and positions within what the model was trained for: they are not merely
          relative, because of a slip in the original rotary embedding that the weights depend on.
  frame   V-JEPA 2-AC encodes each frame on its own, so nothing is ever encoded twice, and this is exact.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .ops import download, upload
from .stream import Backend, Capabilities, Result, StreamConfig, WorkUnit

AC_FILE = "vjepa2-ac-vitg.pt"
EPS = 1e-6
SMALL = 8  # rollouts with so many candidates at most share batches
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@dataclass
class JepaConfig:
    dim: int = 1408
    heads: int = 22
    layers: int = 40
    hidden: int = 6144
    pred_dim: int = 1024
    pred_heads: int = 16
    pred_layers: int = 24
    pred_hidden: int = 4096
    patch: int = 16
    crop: int = 256
    tubelet: int = 2
    clip: int = 64  # frames that the model was trained with
    pooler_layers: int = 0  # of the classifier
    labels: tuple = ()
    actions: bool = False

    @property
    def grid(self) -> int:
        return self.crop // self.patch

    @classmethod
    def read(cls, path: str) -> "JepaConfig":
        if os.path.exists(os.path.join(path, AC_FILE)):
            return cls(actions=True)
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
        kind = (c.get("architectures") or ["VJEPA2Model"])[0]
        if kind not in ("VJEPA2Model", "VJEPA2ForVideoClassification"):
            raise ValueError(f"unknown kind of V-JEPA 2 model: {kind}")
        if c.get("hidden_act", "gelu") != "gelu" or not c.get("qkv_bias", True):
            raise ValueError("only V-JEPA 2 models with GELU and biases are supported")
        names = c.get("id2label", {}) if kind != "VJEPA2Model" else {}
        dim, pred = c.get("hidden_size", 1024), c.get("pred_hidden_size", 384)
        return cls(dim, c.get("num_attention_heads", 16), c.get("num_hidden_layers", 24), int(dim * c.get("mlp_ratio", 4)),
                   pred, c.get("pred_num_attention_heads", 12), c.get("pred_num_hidden_layers", 12), int(pred * c.get("pred_mlp_ratio", 4)),
                   c.get("patch_size", 16), c.get("crop_size", 256), c.get("tubelet_size", 2), c.get("frames_per_clip", 64),
                   c.get("num_pooler_layers", 3) if names else 0, tuple(names[k] for k in sorted(names, key=int)))


def find(path: str) -> bool:
    """Whether there is a V-JEPA 2 model in this directory."""
    if os.path.exists(os.path.join(path, AC_FILE)):
        return True
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            return json.load(f).get("model_type") == "vjepa2"
    except (OSError, ValueError):
        return False


def fingerprint(path: str) -> str:
    """Tells checkpoints apart without reading gigabytes."""
    files = [f for f in sorted(os.listdir(path)) if f.endswith((".safetensors", ".pt"))]
    h = hashlib.sha256()
    for file in files:
        with open(os.path.join(path, file), "rb") as f:
            size = f.seek(0, 2)
            for at in range(0, size, max(1, size // 16)):
                f.seek(at)
                h.update(f.read(1 << 16))
        h.update(f"{file} {size}".encode())
    return h.hexdigest()[:12]


def weights(path: str, cfg: JepaConfig):
    """name -> tensor, with the names of the Hugging Face release."""
    if not cfg.actions:
        from .model import Checkpoint

        return Checkpoint(path).get
    raw = torch.load(os.path.join(path, AC_FILE), map_location="cpu", weights_only=True, mmap=True)
    out = {}
    for part, blocks in (("encoder", "blocks."), ("predictor", "predictor_blocks.")):
        for name, x in raw[part].items():
            name = name.removeprefix("module.").removeprefix("backbone.")
            if name.startswith(blocks):
                i, name = name.removeprefix(blocks).split(".", 1)
                prefix = f"{part}.layer.{i}."
                if name.startswith("attn.qkv."):
                    for n, piece in zip(("query", "key", "value"), x.chunk(3)):
                        out[f"{prefix}attention.{n}.{name[9:]}"] = piece
                else:
                    out[prefix + name.replace("attn.", "attention.")] = x
            else:
                for old, new in (("patch_embed.", "embeddings.patch_embeddings."), ("predictor_embed.", "embeddings.predictor_embeddings."),
                                 ("predictor_norm.", "layernorm."), ("predictor_proj.", "proj."), ("norm.", "layernorm.")):
                    if name.startswith(old):
                        name = new + name.removeprefix(old)
                        break
                out[f"{part}.{name}"] = x
    return out.get


def rotation(t, h, w, head_dim: int, device, dtype):
    """cos and sin [N, 1, head_dim] for tokens at these places. A third of the dimensions turns with each axis."""
    d = 2 * (head_dim // 3 // 2)
    freq = 10000.0 ** -(torch.arange(d // 2, dtype=torch.float64) / (d / 2))
    # The original gives the two halves of a pair different angles. Doing it right would not fit the weights.
    angles = [(p.cpu().double()[:, None] * freq).repeat(1, 2) for p in (t, h, w)]
    angles = F.pad(torch.cat(angles, -1), (0, head_dim - 3 * d))[:, None]
    sign = torch.tensor([-1.0, 1.0]).repeat(head_dim // 2)
    return angles.cos().to(device, dtype), (angles.sin() * sign).to(device, dtype)


def rotate(x, turn):
    """x [..., N, heads, head_dim]"""
    cos, sin = turn
    return torch.addcmul(x * cos, x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2), sin)


def attention(q, k, v):
    """All [B, N, heads, head_dim]. Everything sees everything."""
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


class Layers:
    """A stack of transformer layers."""

    def __init__(self, take, prefix: str, n: int, dim: int, heads: int, hidden: int, names=None):
        self.heads, self.head_dim = heads, dim // heads
        a, q, k, v, proj, n1, n2 = names or ("attention", "query", "key", "value", "proj", "norm1", "norm2")
        self.layers = []
        for i in range(n):
            p = f"{prefix}{i}."
            def pair(name, *shape):
                return take(f"{p}{name}.weight", *shape), take(f"{p}{name}.bias", shape[0])
            qkv = [torch.cat(x) for x in zip(*(pair(f"{a}.{x}", dim, dim) for x in (q, k, v)))]
            self.layers.append((pair(n1, dim), qkv, pair(f"{a}.{proj}", dim, dim), pair(n2, dim),
                                pair("mlp.fc1", hidden, dim), pair("mlp.fc2", dim, hidden)))

    def __call__(self, x, turn=None, attend=lambda i, q, k, v: attention(q, k, v)):
        """x [B, N, dim]"""
        size = x.shape[-1:]
        for i, (n1, qkv, proj, n2, fc1, fc2) in enumerate(self.layers):
            q, k, v = F.linear(F.layer_norm(x, size, *n1, EPS), *qkv).unflatten(-1, (3, self.heads, self.head_dim)).unbind(-3)
            if turn:
                q, k = rotate(q, turn), rotate(k, turn)
            x = x + F.linear(attend(i, q, k, v).flatten(-2), *proj)
            x = x + F.linear(F.gelu(F.linear(F.layer_norm(x, size, *n2, EPS), *fc1)), *fc2)
        return x


def _euler_to_matrix(e: np.ndarray) -> np.ndarray:
    """Turns about the fixed axes x, y, z in that order, [..., 3] -> [..., 3, 3]."""
    (a, b, c), (sa, sb, sc) = np.moveaxis(np.cos(e), -1, 0), np.moveaxis(np.sin(e), -1, 0)
    return np.stack((np.stack((c * b, c * sb * sa - sc * a, c * sb * a + sc * sa), -1),
                     np.stack((sc * b, sc * sb * sa + c * a, sc * sb * a - c * sa), -1),
                     np.stack((-sb, b * sa, b * a), -1)), -2)


def _matrix_to_euler(m: np.ndarray) -> np.ndarray:
    return np.stack((np.arctan2(m[..., 2, 1], m[..., 2, 2]), np.arcsin(np.clip(-m[..., 2, 0], -1, 1)),
                     np.arctan2(m[..., 1, 0], m[..., 0, 0])), -1)


def move(pose: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Where a robot is after an action. Poses are x, y, z, three Euler angles, and how closed the gripper is."""
    turned = _matrix_to_euler(_euler_to_matrix(action[..., 3:6]) @ _euler_to_matrix(pose[..., 3:6]))
    return np.concatenate((pose[..., :3] + action[..., :3], turned, np.clip(pose[..., 6:] + action[..., 6:], 0, 1)), -1)


def between(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The action that leads from one pose to another."""
    turn = _matrix_to_euler(_euler_to_matrix(end[..., 3:6]) @ np.swapaxes(_euler_to_matrix(start[..., 3:6]), -1, -2))
    return np.concatenate((end[..., :3] - start[..., :3], turn, end[..., 6:] - start[..., 6:]), -1)


class Jepa:
    """The networks. Latents are [B, tubelets, patches, dim]."""

    def __init__(self, cfg: JepaConfig, get, device="cpu", dtype=torch.float32):
        self.cfg, self.device, self.dtype = cfg, torch.device(device), dtype
        self.patches = cfg.grid**2

        def take(name, *shape):
            x = get(root + name)
            if x is None:
                raise ValueError(f"the checkpoint does not fit its configuration: {root + name} is missing")
            if tuple(x.shape) != shape:
                raise ValueError(f"the checkpoint does not fit its configuration: {root + name} is {tuple(x.shape)}, not {shape}")
            return x.to(self.device, dtype)

        def pair(name, *shape):
            return take(name + ".weight", *shape), take(name + ".bias", shape[0])

        c, root = cfg, "vjepa2." if cfg.labels else ""
        self.embed = pair("encoder.embeddings.patch_embeddings.proj", c.dim, 3, c.tubelet, c.patch, c.patch)
        self.encoder = Layers(take, "encoder.layer.", c.layers, c.dim, c.heads, c.hidden)
        self.norm = pair("encoder.layernorm", c.dim)
        self.pred_in = pair("predictor.embeddings.predictor_embeddings", c.pred_dim, c.dim)
        self.predictor = Layers(take, "predictor.layer.", c.pred_layers, c.pred_dim, c.pred_heads, c.pred_hidden)
        self.pred_norm, self.pred_out = pair("predictor.layernorm", c.pred_dim), pair("predictor.proj", c.dim, c.pred_dim)
        if c.actions:
            self.action, self.state = (pair(f"predictor.{x}_encoder", c.pred_dim, 7) for x in ("action", "state"))
        else:
            tokens = get(root + "predictor.embeddings.mask_tokens")
            if tokens is None or tokens.shape[1:] != (1, 1, c.pred_dim):
                raise ValueError("the checkpoint does not fit its configuration: the mask tokens of the predictor")
            self.unknown = tokens[1 % len(tokens), 0, 0].to(self.device, dtype)  # as the original uses them
        if c.labels:
            root, own = "", ("self_attn", "q_proj", "k_proj", "v_proj", "out_proj", "layer_norm1", "layer_norm2")
            self.pooler = Layers(take, "pooler.self_attention_layers.", c.pooler_layers, c.dim, c.heads, 4 * c.dim, own)
            p = "pooler.cross_attention_layer."
            self.query = take("pooler.query_tokens", 1, 1, c.dim)
            self.cross = [pair(p + x, *s) for x, s in (
                ("layer_norm1", (c.dim,)), ("cross_attn.q_proj", (c.dim, c.dim)), ("cross_attn.k_proj", (c.dim, c.dim)),
                ("cross_attn.v_proj", (c.dim, c.dim)), ("layer_norm2", (c.dim,)), ("mlp.fc1", (4 * c.dim, c.dim)), ("mlp.fc2", (c.dim, 4 * c.dim)))]
            self.classifier = pair("classifier", len(c.labels), c.dim)
        self.mean, self.std = (torch.tensor(x, device=self.device).view(3, 1, 1) for x in (MEAN, STD))
        self.turns: dict = {}

    @classmethod
    def load(cls, path: str, device="cpu", dtype=torch.float32) -> "Jepa":
        cfg = JepaConfig.read(path)
        return cls(cfg, weights(path, cfg), device, dtype)

    def turn(self, head_dim: int, first: int, tubelets: int, extra: int = 0):
        """The rotation for whole tubelets, each led by `extra` tokens that have a time but no place."""
        key = head_dim, first, tubelets, extra
        if key not in self.turns:
            if len(self.turns) > 256:
                self.turns.clear()
            g = torch.arange(self.cfg.grid, device=self.device)
            h, w = (F.pad(x, (extra, 0)).repeat(tubelets) for x in (g.repeat_interleave(len(g)), g.repeat(len(g))))
            t = torch.arange(first, first + tubelets, device=self.device).repeat_interleave(self.patches + extra)
            self.turns[key] = rotation(t, h, w, head_dim, self.device, self.dtype)
        return self.turns[key]

    def prepare(self, frames):
        """[B, H, W, 3] as sent -> [B, 3, crop, crop], both 8-bit."""
        c = self.cfg.crop
        x = frames.permute(0, 3, 1, 2)
        H, W = x.shape[-2:]
        if self.cfg.actions:  # the middle square, and not smoothed, as in the planner that comes with the model
            s = min(H, W)
            x = x[..., (H - s) // 2:(H - s) // 2 + s, (W - s) // 2:(W - s) // 2 + s]
            if s != c:
                x = F.interpolate(x.float(), (c, c), mode="bilinear").round_().clamp_(0, 255).byte()
            return x.contiguous()
        short = int(c * 256 / 224)
        size = (short, int(short * W / H)) if H <= W else (int(short * H / W), short)
        if size != (H, W):
            x = F.interpolate(x.float(), size, mode="bilinear", antialias=True).round_().clamp_(0, 255).byte()
        top, left = ((s - c) // 2 for s in x.shape[-2:])
        return x[..., top:top + c, left:left + c].contiguous()

    def tokens(self, pixels):
        """8-bit pixels [B, frames, 3, crop, crop] -> [B, tokens, dim]"""
        x = ((pixels.float() / 255 - self.mean) / self.std).to(self.dtype).transpose(1, 2)
        size = self.cfg.tubelet, self.cfg.patch, self.cfg.patch
        return F.conv3d(x, *self.embed, stride=size).flatten(2).transpose(1, 2)

    def encode(self, pixels, first: int = 0, attend=lambda i, q, k, v: attention(q, k, v)):
        """Latents of clips, whose first tubelet has this position."""
        x = self.tokens(pixels)
        n = x.shape[1] // self.patches
        x = self.encoder(x, self.turn(self.encoder.head_dim, first, n), attend)
        return F.layer_norm(x, x.shape[-1:], *self.norm, EPS).unflatten(1, (n, self.patches))

    def predict(self, latents, horizon: int):
        """The latents of the next tubelets."""
        B, T = latents.shape[:2]
        x = F.linear(latents.flatten(1, 2), *self.pred_in)
        x = torch.cat((x, self.unknown.expand(B, horizon * self.patches, -1)), 1)
        x = self.predictor(x, self.turn(self.predictor.head_dim, 0, T + horizon))[:, T * self.patches:]
        return F.linear(F.layer_norm(x, x.shape[-1:], *self.pred_norm, EPS), *self.pred_out).unflatten(1, (horizon, self.patches))

    def imagine(self, latents, actions, states):
        """V-JEPA 2-AC: the frames that follow these actions. latents [N, T, patches, dim], normalized; actions
        [N, T - 1 + horizon, 7], of which the first T - 1 were taken between the frames given; states [N, same, 7].
        Frames never look at later ones, so each is computed once and remembered."""
        N, T, steps = *latents.shape[:2], actions.shape[1]
        P, p, dim = self.patches + 2, self.predictor, latents.shape[-1:]
        shape = (len(p.layers), 2, N, steps * P, p.heads, p.head_dim)
        cache = torch.empty(shape, device=self.device, dtype=self.dtype) if steps > 1 else None
        a, s = (F.linear(x.to(self.device, self.dtype), *w)[:, :, None] for x, w in ((actions, self.action), (states, self.state)))
        out = []
        for t in range(steps):
            z = latents[:, t] if t < T else out[-1]
            x = torch.cat((a[:, t], s[:, t], F.linear(z, *self.pred_in)), 1)

            def attend(i, q, k, v):
                if cache is None:
                    return attention(q, k, v)
                cache[i, 0, :, t * P:(t + 1) * P], cache[i, 1, :, t * P:(t + 1) * P] = k, v
                return attention(q, *cache[i, :, :, :(t + 1) * P])

            x = p(x, self.turn(p.head_dim, t, 1, 2), attend)
            if t >= T - 1:
                x = F.linear(F.layer_norm(x[:, 2:], x.shape[-1:], *self.pred_norm, EPS), *self.pred_out)
                out.append(F.layer_norm(x, dim))
        return torch.stack(out, 1)

    def classify(self, latents):
        """Logits [B, labels]"""
        x = self.pooler(latents.flatten(1, 2))
        n1, q, k, v, n2, fc1, fc2 = self.cross
        x, heads = F.layer_norm(x, x.shape[-1:], *n1, EPS), (self.cfg.heads, -1)
        ask = self.query.expand(len(x), -1, -1)
        y = ask + attention(*(F.linear(z, *w).unflatten(-1, heads) for z, w in ((ask, q), (x, k), (x, v)))).flatten(-2)
        y = y + F.linear(F.gelu(F.linear(F.layer_norm(y, y.shape[-1:], *n2, EPS), *fc1)), *fc2)
        return F.linear(y[:, 0], *self.classifier)


class JepaBackend(Backend):
    """V-JEPA 2 for the scheduler. What a session remembers is one tubelet per block (one frame for V-JEPA 2-AC): its
    pixels, its latents, and with streaming="cached" its keys and values."""

    name = "vjepa2"

    def __init__(self, path: str, cfg: StreamConfig):
        self.model, self.revision = os.path.basename(os.path.normpath(path)), fingerprint(path)
        c = JepaConfig.read(path)
        self.mode = "frame" if c.actions else cfg.streaming
        if self.mode not in ("frame", "exact", "cached"):
            raise ValueError(f"streaming has to be exact or cached, not {cfg.streaming!r}")
        self.jepa = m = Jepa.load(path, cfg.device, cfg.dtype)
        self.frames_per_block = 1 if c.actions else c.tubelet
        self.max_window = max(1, min(cfg.max_window, cfg.max_window if c.actions else c.clip) // self.frames_per_block)
        self.batch_tokens = cfg.batch_tokens
        self.capabilities = Capabilities(
            streaming=True, temporal_cache=self.mode != "exact", latent_prediction=not c.actions, action_conditioned_rollout=c.actions,
            image_input=True, video_input=True, variable_horizon=True, tasks=("classify",) * bool(c.labels))
        P, D, item = m.patches, c.dim, torch.empty((), dtype=cfg.dtype).element_size()
        pixel_bytes = 0 if c.actions else c.tubelet * 3 * c.crop**2
        kv_bytes = 2 * c.layers * P * D * item if self.mode == "cached" else 0
        self.block_bytes = P * D * item + pixel_bytes + kv_bytes
        self.num_blocks = n = cfg.num_blocks or int(cfg.memory_gb * 2**30 // self.block_bytes)
        self.latents = torch.zeros(n, P, D, device=m.device, dtype=cfg.dtype)
        self.pixels = None if c.actions else torch.zeros(n, c.tubelet, 3, c.crop, c.crop, device=m.device, dtype=torch.uint8)
        self.position = [0] * n  # in its clip, for what is cached
        self.kv = [torch.zeros(2, n, P, c.heads, c.dim // c.heads, device=m.device, dtype=cfg.dtype)
                   for _ in range(c.layers if kv_bytes else 0)]
        self.paged = None
        if self.kv and m.device.type == "cuda":
            import flashinfer

            self.paged = flashinfer.BatchPrefillWithPagedKVCacheWrapper(torch.zeros(128 << 20, dtype=torch.uint8, device=m.device))

    def plan(self, held: list[int], fresh: int, window: int):
        total = min(window, len(held) + fresh)
        if self.mode == "frame":
            return ("frame", fresh), total
        if self.mode == "exact":
            return ("whole", total), total
        if held and self.position[held[-1]] + fresh < window:
            return ("step", fresh), total
        if held:  # start over with the newer half
            total = min(total, max(window // 2, fresh))
        return ("whole", total), total

    def limit(self, key) -> int:
        what, n, *rest = key
        if what == "rollout":
            return self._rows(rest[0]) // SMALL if rest[2] else 1
        tokens = (n + (rest[0] if what == "predict" else 0)) * self.jepa.patches
        return max(1, self.batch_tokens // tokens)

    @torch.inference_mode()
    def encode(self, units: list[WorkUnit]) -> list[Result]:
        m, n, per = self.jepa, units[0].fresh, self.frames_per_block
        raw = upload(np.stack([f for u in units for f in u.frames]), m.device)
        pixels = m.prepare(raw).unflatten(0, (len(units) * n, per))
        new = upload([u.blocks[-n:] for u in units], m.device)
        what = units[0].key[0]
        if what == "frame":  # a still is a clip of two equal frames to this model
            out = m.encode(pixels.expand(-1, m.cfg.tubelet, -1, -1, -1))
            out = F.layer_norm(out, out.shape[-1:]).unflatten(0, (len(units), n)).squeeze(2)
            self.latents[new] = out
            return self.deliver(units, out)
        self.pixels[new.flatten()] = pixels
        if what == "whole":
            blocks = upload([u.blocks for u in units], m.device)

            def attend(i, q, k, v):
                if self.kv:
                    self.kv[i][0, blocks] = k.unflatten(1, (blocks.shape[1], -1))
                    self.kv[i][1, blocks] = v.unflatten(1, (blocks.shape[1], -1))
                return attention(q, k, v)

            out = m.encode(self.pixels[blocks].flatten(1, 2), attend=attend)
            self.latents[blocks] = out
            for u in units:
                for p, b in enumerate(u.blocks):
                    self.position[b] = p
            return self.deliver(units, out[:, -n:])
        for u in units:
            first = self.position[u.blocks[-n - 1]] + 1
            for i, b in enumerate(u.blocks[-n:]):
                self.position[b] = first + i
        turns = [m.turn(m.encoder.head_dim, self.position[u.blocks[-n]], n) for u in units]
        turn = tuple(torch.stack(x) for x in zip(*turns))
        out = m.encoder(m.tokens(pixels.unflatten(0, (len(units), n)).flatten(1, 2)), turn, self._looking_back(units, new))
        out = F.layer_norm(out, out.shape[-1:], *m.norm, EPS).unflatten(1, (n, m.patches))
        self.latents[new] = out
        return self.deliver(units, out)

    def _looking_back(self, units, new):
        """New tokens see each other and everything their session remembers."""
        n, P = new.shape[1], self.jepa.patches
        if self.paged:
            def ints(x):
                return torch.tensor(x, dtype=torch.int32)

            ends = np.cumsum([0] + [len(u.blocks) for u in units])
            heads, size = self.jepa.encoder.heads, self.jepa.encoder.head_dim
            self.paged.plan(ints([i * n * P for i in range(len(units) + 1)]).pin_memory(), ints(ends).pin_memory(),
                            upload([b for u in units for b in u.blocks], self.jepa.device, torch.int32),
                            ints([P] * len(units)).pin_memory(), heads, heads, size, P, causal=False,
                            q_data_type=self.jepa.dtype, kv_data_type=self.jepa.dtype)

        def attend(i, q, k, v):
            self.kv[i][0, new], self.kv[i][1, new] = k.unflatten(1, (n, P)), v.unflatten(1, (n, P))
            if self.paged:
                return self.paged.run(q.flatten(0, 1), tuple(self.kv[i])).view(q.shape)
            rows = []
            for u, x in zip(units, q):
                keys, values = self.kv[i][:, u.blocks].flatten(1, 2)
                rows.append(attention(x[None], keys[None], values[None]))
            return torch.cat(rows)

        return attend

    def request_key(self, unit: WorkUnit):
        if unit.kind == "predict":
            return "predict", len(unit.blocks), unit.horizon
        if unit.kind == "task":
            return "task", len(unit.blocks), unit.task
        unit.info["poses"] = self.poses(unit)
        return "rollout", len(unit.blocks), unit.horizon, unit.goal is not None, len(unit.actions) <= SMALL

    @staticmethod
    def _rows(steps: int) -> int:
        """Candidates that are imagined at once: more would keep the stream waiting."""
        return max(SMALL, 64 // steps)

    def check(self, unit: WorkUnit) -> None:
        if unit.kind == "predict" and unit.horizon > max(1, self.jepa.cfg.clip // self.jepa.cfg.tubelet // 2):
            raise ValueError(f"the horizon may be at most {self.jepa.cfg.clip // 2} frames")
        if unit.kind == "rollout":
            a = unit.actions = np.asarray(unit.actions, dtype=np.float32)
            if a.ndim == 2:
                a = unit.actions = a[None]
            if a.ndim != 3 or a.shape[2] != 7 or not a.size or not np.isfinite(a).all():
                raise ValueError("actions have to be numbers [candidates, steps, 7] or [steps, 7]")
            if a.shape[0] > 1024 or a.shape[1] > 16:
                raise ValueError("a rollout has at most 1024 candidates and 16 steps")
            if unit.output == "full" and a.shape[0] * a.shape[1] > 64:
                raise ValueError('at most 64 imagined frames can be had in full; use "pooled" or "none", with goal_sequence_id')
            unit.horizon = a.shape[1]

    def poses(self, unit: WorkUnit) -> np.ndarray:
        states = [x.get("state") for x in unit.metadata]
        try:
            states = np.asarray(states, dtype=np.float32)
        except (TypeError, ValueError):
            states = np.zeros(0)
        if states.shape != (len(unit.blocks), 7) or not np.isfinite(states).all():
            raise ValueError('a rollout needs the pose of the robot, 7 numbers, as "state" in the metadata of its observations')
        return states

    @torch.inference_mode()
    def request(self, units: list[WorkUnit]) -> list[Result]:
        m, kind = self.jepa, units[0].kind
        if kind == "rollout":
            return self._rollout(units)
        latents = self.latents[upload([u.blocks for u in units], m.device)]
        if kind == "predict":
            return self.deliver(units, m.predict(latents, units[0].horizon))
        p, i = m.classify(latents).float().softmax(-1).topk(min(5, len(m.cfg.labels)))
        p, i = download([p, i])()
        return [Result(info={"labels": [{"label": m.cfg.labels[j], "p": round(float(x), 5)} for x, j in zip(*row)]}) for row in zip(p, i)]

    def _rollout(self, units):
        m, T, first = self.jepa, len(units[0].blocks), units[0]
        rows = self._rows(first.horizon)
        done = first.info.setdefault("done", [])  # what earlier runs of a large rollout came up with
        at = rows * len(done)
        actions, states, sizes = [], [], []
        for u in units:
            known, a = u.info["poses"], u.actions[at:at + rows]
            N = len(a)
            s = np.broadcast_to(known, (N, T, 7))
            for t in range(a.shape[1] - 1):
                s = np.concatenate((s, move(s[:, -1:], a[:, t:t + 1])), 1)
            actions.append(np.concatenate((np.broadcast_to(between(known[:-1], known[1:]), (N, T - 1, 7)), a), 1))
            states.append(s)
            sizes.append(N)
        actions, states = (torch.from_numpy(np.concatenate(x).astype(np.float32)) for x in (actions, states))
        who = upload(np.repeat(np.arange(len(units)), sizes), m.device)
        x = m.imagine(self.latents[upload([u.blocks for u in units], m.device)][who], actions, states)
        # Only what is asked for leaves the GPU: imagined frames take longer to send than to compute.
        far = [None] * len(units)
        if first.goal is not None:
            goals = self.latents[upload([u.goal for u in units], m.device)][who]
            far = (x.float() - goals[:, None].float()).abs().mean((2, 3)).cpu().split(sizes)
        results = []
        for u, mine, d in zip(units, x.split(sizes), far):
            r = self.deliver([u], mine[None])[0]
            if d is not None:
                r.info["goal_distance"] = [[round(float(v), 6) for v in row] for row in d]
            results.append(r)
        if len(first.actions) <= rows:
            return results
        done += results
        if at + rows < len(first.actions):
            return [Result(more=True)]
        return [Result(None if first.output == "none" else np.concatenate([r.array for r in done]),
                       {"goal_distance": [row for r in done for row in r.info["goal_distance"]]} if first.goal is not None else {})]

    def deliver(self, units, x) -> list[Result]:
        """x [units, ..., patches, dim] as each session wants it."""
        half = torch.float32 if self.jepa.dtype == torch.float32 else torch.float16
        full = [i for i, u in enumerate(units) if u.output == "full"]
        mean = x.float().mean(-2)
        parts = download([mean, x[full].to(half)] if full else [mean])()
        return [Result(None if u.output == "none" else parts[1][full.index(i)].numpy() if u.output == "full" else parts[0][i].numpy())
                for i, u in enumerate(units)]

    def warm_up(self) -> None:
        size = self.jepa.cfg.crop
        frame = np.zeros((size, size, 3), np.uint8)
        n = min(2, self.num_blocks - 1, self.max_window)
        for i in range(n):
            key, total = self.plan(list(range(i)), 1, self.max_window)
            self.encode([WorkUnit("encode", "", 0, blocks=list(range(i + 1))[-total:], fresh=1, frames=[frame] * self.frames_per_block, key=key)])
        if self.capabilities.latent_prediction:
            self.request([WorkUnit("predict", "", 0, blocks=list(range(n)), horizon=1)])

