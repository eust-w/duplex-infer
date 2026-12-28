"""EAGLE-3 draft models: one more decoder layer that guesses several tokens ahead.

It reads the next token together with what three layers of the main model made of the current one.
To look further it feeds on its own output. Its keys live in the same blocks as the main model's, of
a pool of its own, so whatever happens to a session's other keys happens to them.
"""
from __future__ import annotations

import copy
import functools
import glob
import json
import os

import torch
import torch.nn.functional as F


def _weights(path: str) -> dict:
    files = glob.glob(os.path.join(path, "*.safetensors"))
    if files:
        from safetensors.torch import load_file

        found = [load_file(f) for f in files]
    else:
        found = [torch.load(f, map_location="cpu", weights_only=True) for f in glob.glob(os.path.join(path, "pytorch_model*.bin"))]
    if not found:
        raise FileNotFoundError(f"no weights in {path}")
    return {k.removeprefix("model.").replace("midlayer.", "layers.0."): v for w in found for k, v in w.items()}


def read_draft_config(path: str, main):
    """The draft model's options, and its layer as a model of its own; main: the config of the main one."""
    with open(os.path.join(path, "config.json")) as f:
        raw = json.load(f)
    raw = {**raw, **raw.get("transformer_layer_config", {})}
    special = [k for k in ("norm_before_fc", "fc_norm", "use_aux_norm", "bias") if raw.get(k)]
    if special or raw.get("num_hidden_layers", 1) != 1:
        raise ValueError(f"unsupported kind of EAGLE-3 model: {special or 'several layers'}")
    if raw["hidden_size"] != main.hidden_size:
        raise ValueError("the draft model has to have the hidden size of the main model")
    same = ("vocab_size", "intermediate_size", "rms_norm_eps", "max_position_embeddings")
    own = {k: v for k, v in raw.items() if v is not None}
    return raw, type(main).from_hf({**{k: main.raw[k] for k in same}, **own, "num_hidden_layers": 1, "model_type": "llama"})


class Eagle:
    def __init__(self, path: str, main, put, matrix, get, num_blocks: int, max_len: int):
        """put, matrix, get: how main loads weights, split over GPUs."""
        c, cfg = read_draft_config(path, main.cfg)
        if cfg.num_heads % main.world or cfg.num_kv_heads % main.world:
            raise ValueError(f"cannot split the draft model's heads over {main.world} GPUs")
        # Its attention may differ from the main model's, so it has a cache of its own, with the same blocks.
        model = self.model = copy.copy(main)
        model.cfg, model.heads, model.adapters = cfg, cfg.num_heads // main.world, None
        model.make_cache(1, num_blocks, max_len)
        chosen = c.get("eagle_aux_hidden_state_layer_ids") or (c.get("eagle_config") or {}).get("eagle_aux_hidden_state_layer_ids")
        n = main.cfg.num_layers
        self.taps = tuple(i + 1 for i in chosen) if chosen else (2, n // 2, n - 3)  # read what enters these
        weights = _weights(path)
        w = self.w = model._layer(0, "layers.0.", functools.partial(get, weights=weights), put, matrix)
        for name in ("layers.0.hidden_norm", "norm", "fc"):
            w[name] = put(weights[name + ".weight"])
        w["fc"] = w["fc"].T.contiguous()
        own = weights.get("embed_tokens.weight")
        self.embed = main.embed if own is None else put(own)
        head = weights.get("lm_head.weight")
        self.head = (put(head) if head is not None else self.embed).T
        offsets = weights.get("d2t")  # from the draft's smaller vocabulary to the main one
        self.offsets = None if offsets is None else offsets.to(model.device)
        self.norm_residual, self.norm_output = c.get("norm_before_residual", False), c.get("norm_output", False)

    def step(self, h, following, pos, slots, last, attend):
        """Guesses the token after ``following`` for the rows ending at ``last``. h: features of the
        main model, or this layer's own output. Returns the guesses and that output, at ``last``."""
        m, w, eps = self.model, self.w, self.model.cfg.rms_eps
        x = h @ w["fc"] if h.shape[1] != w["fc"].shape[1] else h
        n = m.ops.norm(x, w["layers.0.hidden_norm"], eps)
        if self.norm_residual:
            x = n.clone()
        h = torch.cat((m.ops.norm(F.embedding(following, self.embed), w["norm1"], eps), n), 1)
        h, x = m._decoder(h, x, w, m.kv[-1], w["norm"], pos, slots, attend, None)
        h, x = h[last], x[last]
        guess = (h @ self.head).argmax(-1)
        if self.offsets is not None:
            guess = guess + self.offsets[guess]
        return guess, h if self.norm_output else x


class Pace:
    """Chooses how far to guess. A right guess saves a step, but every guess costs work, which a busy GPU
    has no room for. So this measures how often guesses are right and how long steps take."""

    TRIES, AGAIN = 4, 128  # steps to judge a depth by, and how often to take another look next to the best

    def __init__(self, most: int):
        self.most, self.count, self.best = most, 0, most
        self.right = [0.5] * most  # how often the n-th guess is right if those before it were
        self.times = {}  # {number of sessions, roughly: {depth: [steps seen, seconds]}}

    def _times(self, sessions: int) -> dict:
        n = max(1, sessions)
        return self.times.setdefault((n.bit_length(), n >> max(0, n.bit_length() - 2)), {})

    def _speed(self, times: dict, depth: int) -> float:
        gain = chance = 1.0
        for p in self.right[:depth]:
            chance *= p
            gain += chance
        return gain / times[depth][1]

    def depth(self, sessions: int) -> int:
        times = self._times(sessions)
        if times:
            self.best = max(times, key=lambda d: self._speed(times, d))
        best = self.best
        near = [d for d in (best, best - 1, best + 1) if 0 <= d <= self.most]
        for d in near:
            if times.get(d, (0,))[0] < self.TRIES:
                return d
        self.count += 1
        # Several steps, as going from no guesses to some takes one that counts as neither.
        return near[1 + self.count // self.AGAIN % (len(near) - 1)] if self.count % self.AGAIN < self.TRIES else best

    def took(self, sessions: int, depth: int, seconds: float) -> None:
        seen = self._times(sessions).setdefault(depth, [0, seconds])
        seen[0] += 1
        seen[1] = min(seconds, seen[1] + (seconds - seen[1]) / 8)  # other work only ever makes it longer

    def guessed(self, place: int, right: bool) -> None:
        self.right[place] += (right - self.right[place]) / 256
