"""Moshi, a model that listens and speaks at once: every 80 ms it takes a frame of what the user
says and produces a frame of its own speech, along with the text of it. There are no turns.

A frame is 17 tokens: text, 8 of the model's own voice, 8 of the user's. Their embeddings add up to
one input of the large transformer, which is a Llama and runs on the same code as the others here. A small
transformer then goes through the 8 tokens of the frame to be spoken, with other weights for each.
Codec, both transformers and sampling run as one CUDA graph.

PersonaPlex is a Moshi that takes a prompt: frames of a voice to speak with, then words that say who to be.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .mimi import FRAME, Mimi
from .model import Checkpoint, Model, ModelConfig, forget_workspaces

TOP_K = 250  # the most that can be asked for
PAD = 3  # the text of a frame without a new word
# What PersonaPlex was trained to hear during its prompt (a tone), and to say while it reads the words (nothing).
TONE = (430, 1268, 381, 1611, 1095, 1495, 56, 472)
SILENCE = (948, 243, 1178, 546, 1736, 1030, 1978, 2008)
PAUSE = 6  # frames after the voice, and again after the words


@dataclass
class MoshiConfig:
    dim: int = 4096
    num_heads: int = 32
    num_layers: int = 32
    hidden_scale: float = 4.125
    text_card: int = 32000
    card: int = 2048
    n_q: int = 16
    dep_q: int = 8
    context: int = 3000
    max_period: float = 10000
    delays: tuple = (0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1)
    depformer_num_heads: int = 16

    # What the published models have, and all that is implemented.
    FIXED = {"causal": True, "gating": "silu", "norm": "rms_norm_f32", "positional_embedding": "rope", "layer_scale": None,
             "depformer_gating": "silu", "depformer_pos_emb": "none", "depformer_multi_linear": True, "depformer_layer_scale": None,
             "depformer_weights_per_step": True, "depformer_weights_per_step_schedule": None, "depformer_low_rank_embeddings": None,
             "conditioners": None, "fuser": None, "cross_attention": False, "norm_emb": False, "bias_proj": False,
             "demux_second_stream": False, "demux_second_text_stream": False, "kv_repeat": 1, "quantize": False, "lora": False,
             "depformer_norm": None}

    @classmethod
    def read(cls, path: str) -> "MoshiConfig":
        file, c = os.path.join(path, "config.json"), {}
        if os.path.exists(file):  # the first releases came without
            with open(file) as f:
                c = json.load(f)
        for key, value in cls.FIXED.items():
            if (c.get(key, value) or None) != (value or None):
                raise ValueError(f"Moshi models with {key}={c[key]!r} are not supported")
        c = {k: tuple(v) if isinstance(v, list) else v for k, v in c.items() if k in cls.__dataclass_fields__}
        cfg = cls(**c)
        if cfg.n_q != 2 * cfg.dep_q or len(cfg.delays) != 1 + cfg.n_q:
            raise ValueError(f"expected as many tokens to hear as to speak, not {cfg.n_q - cfg.dep_q} and {cfg.dep_q}")
        return cfg

    def backbone(self, max_position: int) -> ModelConfig:
        return ModelConfig.from_hf({
            "model_type": "llama", "vocab_size": self.text_card, "hidden_size": self.dim,
            "intermediate_size": 2 * int(self.hidden_scale * self.dim) // 3, "num_hidden_layers": self.num_layers,
            "num_attention_heads": self.num_heads, "rms_norm_eps": 1e-8, "rope_theta": float(self.max_period),
            "max_position_embeddings": max_position})


def find(path: str) -> tuple[str, str, str] | None:
    """The files with the model, the codec and the vocabulary; None if this is no Moshi model."""
    found = [sorted(glob.glob(os.path.join(path, x))) for x in ("model*.safetensors", "tokenizer-*.safetensors", "tokenizer*.model")]
    return tuple(x[0] for x in found) if all(found) else None


class _AsLlama:
    """Reads the large transformer's weights by the names and in the layout of a Llama."""

    def __init__(self, weights, cfg: MoshiConfig):
        self.weights, self.heads, self.size = weights, cfg.num_heads, cfg.dim // cfg.num_heads

    def get(self, name: str):
        get = self.weights.get
        whole = {"model.embed_tokens.weight": "text_emb.weight", "model.norm.weight": "out_norm.alpha", "lm_head.weight": "text_linear.weight"}
        if name in whole:
            t = get(whole[name])
            return t.flatten() if "norm" in name else t
        if not name.startswith("model.layers."):
            return None
        i, part = name.removeprefix("model.layers.").split(".", 1)
        p = f"transformer.layers.{i}."
        if part in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"):
            which = "qkv".index(part[10])
            t = get(p + "self_attn.in_proj_weight").chunk(3)[which]
            if which < 2:  # rotates neighbouring dimensions, where Llama pairs the two halves
                t = t.unflatten(0, (self.heads, self.size // 2, 2)).transpose(1, 2).flatten(0, 2)
            return t
        if part in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
            return get(p + "gating.linear_in.weight").chunk(2)["up" in part]
        if part in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            return get(p + ("norm1" if "input" in part else "norm2") + ".alpha").flatten()
        return get(p + {"self_attn.o_proj.weight": "self_attn.out_proj.weight", "mlp.down_proj.weight": "gating.linear_out.weight"}[part]) \
            if part in ("self_attn.o_proj.weight", "mlp.down_proj.weight") else None


@dataclass
class VoiceSample:
    """A voice to speak with: the tokens [V, 8] of a recording. Published voices are inputs of the large
    transformer [V - 1, H] instead, and only the tokens that later frames depend on are known."""
    codes: torch.Tensor
    inputs: torch.Tensor | None = None

    @classmethod
    def published(cls, saved: dict, delays) -> "VoiceSample":
        inputs, ring = saved["embeddings"].flatten(1), saved["cache"].long().view(17, -1)
        V, size = len(inputs) + 1, ring.shape[1]
        codes = torch.zeros(V, 8, dtype=torch.long)
        for k, delay in enumerate(delays[1:9]):
            for v in range(V - 1 - delay, V):
                codes[v, k] = ring[1 + k, (v + delay) % size]
        return cls(codes, inputs)


@dataclass
class Prompt:
    """A prompt that has been read, for any number of sessions to start from."""
    length: int
    blocks: list[int]
    logits: torch.Tensor  # after its last frame
    hidden: torch.Tensor
    given: torch.Tensor  # [16] the tokens of its last frame, which the next one has to repeat where they are delayed


class Moshi:
    """Rows of the state belong to sessions; row 0 and KV block 0 serve to fill up batches."""

    def __init__(self, cfg: MoshiConfig, weights, codec_weights, num_blocks: int, block_size: int, sessions: int,
                 device="cuda", dtype=torch.bfloat16, context: int | None = None, max_frames: int = 1 << 17):
        self.cfg, self.device, self.dtype = cfg, torch.device(device), dtype
        self.context = min(context or cfg.context, cfg.context)
        self.block_size, self.max_frames = block_size, max_frames
        self.model = Model(cfg.backbone(max_frames), _AsLlama(weights, cfg), num_blocks, block_size, device, dtype, max_frames)
        self.model.ops.max_blocks = -(-self.context // block_size) + 1  # it only ever sees that many
        self.mimi = Mimi(codec_weights, sessions, cfg.dep_q, device)

        def put(t):
            return t.to(self.device, dtype).contiguous()

        def get(name):
            t = weights.get(name)
            if t is None:
                raise KeyError(f"checkpoint has no tensor {name}")
            return t

        self.embed = put(torch.cat([get(f"emb.{i}.weight") for i in range(cfg.n_q)]))  # one table for all
        n = 0
        while weights.get(f"depformer.layers.{n}.norm1.alpha") is not None:
            n += 1
        # PersonaPlex was trained to predict the user as well; that part is of no use here.
        steps, trained = range(cfg.dep_q), 0
        while weights.get(f"linears.{trained}.weight") is not None:
            trained += 1
        self.enter = [put(get(f"depformer_in.{t}.weight").T) for t in steps]
        self.leave = [put(get(f"linears.{t}.weight").T) for t in steps]
        self.previous = [put(get("depformer_text_emb.weight" if t == 0 else f"depformer_emb.{t - 1}.weight")) for t in steps]
        self.small = []
        for i in range(n):
            p = f"depformer.layers.{i}."
            self.small.append({
                "norm1": put(get(p + "norm1.alpha").flatten()), "norm2": put(get(p + "norm2.alpha").flatten()),
                "in": [put(x.T) for x in get(p + "self_attn.in_proj_weight").chunk(trained)[:cfg.dep_q]],
                "out": [put(x.T) for x in get(p + "self_attn.out_proj.weight").chunk(trained)[:cfg.dep_q]],
                "up": [put(get(f"{p}gating.{t}.linear_in.weight").T) for t in steps],
                "down": [put(get(f"{p}gating.{t}.linear_out.weight").T) for t in steps]})

        def ints(x):
            return torch.tensor(x, device=self.device)

        self.max_delay = max(cfg.delays)
        self.delays = ints(cfg.delays)
        self.first = ints([cfg.text_card] + [cfg.card] * cfg.n_q)  # what a stream starts with
        self.offsets = torch.arange(cfg.n_q, device=self.device) * (cfg.card + 1)
        self.streams = torch.arange(1 + cfg.n_q, device=self.device)
        # The tokens of each session's last steps, a ring, as some streams lag behind others.
        self.tokens = torch.zeros(sessions, 1 + cfg.n_q, self.max_delay + 2, dtype=torch.long, device=self.device)

    @classmethod
    def load(cls, path: str, **kw) -> "Moshi":
        files = find(path)
        if not files:
            raise FileNotFoundError(f"no Moshi model in {path}")
        return cls(MoshiConfig.read(path), Checkpoint(files[0]), Checkpoint(files[1]), **kw)

    @torch.inference_mode()
    def frame(self, pcm, slots, step, start, kv_slots, heat, top_k, noise, attend):
        """One frame for each of B sessions. pcm [B, FRAME]; slots, step: row of the state and number of
        frames before this one; start: at which step the conversation began, 1 if without a prompt; kv_slots: where in the pool the new keys go; heat, top_k [B, 2]: for text
        and speech, no heat being greedy; noise [B, 1 + dep_q, TOP_K] of a Gumbel distribution.
        Returns speech [B, FRAME] and text [B], from ``max_delay`` steps ago; before that they mean nothing."""
        n, size, rows = self.cfg.dep_q, self.tokens.shape[2], slots[:, None]
        # The codec starts over with the conversation, which Moshi takes to begin after the first frame.
        codes = self.mimi.encode(pcm, slots, (step - start).clamp(min=0))
        at = step[:, None]
        self.tokens[rows, self.streams[1 + n:], (at + self.delays[1 + n:]) % size] = codes
        ids = torch.where(at <= self.delays, self.first, self.tokens[rows, self.streams, at % size])
        logits, h = self.model.forward(self._sum(ids), step.int(), kv_slots, None, attend)
        text = pick(logits, heat[:, 0], top_k[:, 0], noise[:, 0])
        said = self._speak(h, text, heat[:, 1], top_k[:, 1], noise[:, 1:])
        self.tokens[rows, self.streams[:1 + n], (at + 1) % size] = torch.cat((text[:, None], said), 1)
        out = self.tokens[rows, self.streams[:1 + n], (at + 1 - self.max_delay + self.delays[:1 + n]) % size]
        return self.mimi.decode(out[:, 1:], slots, (step - start.clamp(min=self.max_delay)).clamp(min=0)), out[:, 0]

    def _sum(self, ids):
        return F.embedding(ids[:, 1:] + self.offsets, self.embed).sum(1) + F.embedding(ids[:, 0], self.model.embed)

    @torch.inference_mode()
    def listen(self, pcm, slot: int):
        """The tokens [V, 8] of a recording [V, FRAME], by way of an unused row of the state."""
        slots = torch.tensor([slot], device=self.device)
        return torch.cat([self.mimi.encode(x[None].to(self.device), slots, torch.tensor([t], device=self.device))
                          for t, x in enumerate(pcm)])

    @staticmethod
    def prompt_length(words: list[int], voice: VoiceSample | None) -> int:
        return (len(voice.codes) if voice else 0) + len(words) + 2 * PAUSE

    @torch.inference_mode()
    def read(self, words: list[int], voice: VoiceSample | None, blocks: list[int]) -> Prompt:
        """Reads a prompt into these blocks: the voice, a pause, the words at one per frame, another pause."""
        if self.max_delay != 1 or self.cfg.dep_q != 8:
            raise ValueError("this model does not take prompts")
        D, V, P = self.device, len(voice.codes) if voice else 0, self.prompt_length(words, voice)
        frames = torch.tensor([PAD, *SILENCE, *TONE], device=D).repeat(P, 1)
        if voice:
            frames[:V, 1:9] = voice.codes.to(D)
        frames[V + PAUSE:P - PAUSE, 0] = torch.tensor(words, dtype=torch.long, device=D)
        at = torch.arange(P, device=D)[:, None]
        ids = torch.where(at <= self.delays, self.first, frames.gather(0, (at - self.delays).clamp(min=0)))
        x = self._sum(ids)
        if voice and voice.inputs is not None:
            x[:V - 1] = voice.inputs.to(x)
        used, bs = torch.tensor(blocks, dtype=torch.int32), self.block_size
        slots = (used[:, None] * bs + torch.arange(bs)).flatten()[:P].long().to(D)
        n = torch.tensor([P], dtype=torch.int32)
        logits, h = self.model.forward(x, at[:, 0].int(), slots, torch.tensor([P - 1], device=D), self.model.ops.plan(n, n, used))
        return Prompt(P, blocks, logits.clone(), h[-1:].clone(), frames[-1, 1:].clone())

    @torch.inference_mode()
    def begin(self, p: Prompt, slot: int, block: int | None, heat, top_k, noise) -> None:
        """Lets a session go on from a prompt. block: for its own copy of the last one, unless that is full."""
        if block is not None:
            for pool in self.model.pools:
                pool[:, block] = pool[:, p.blocks[-1]]
        heat, top_k, noise, late = heat.to(self.device), top_k.to(self.device), noise.to(self.device), self.delays[1:] > 0
        text = pick(p.logits, heat[:, 0], top_k[:, 0], noise[:, 0])
        n = self.cfg.dep_q
        said = self._speak(p.hidden, text, heat[:, 1], top_k[:, 1], noise[:, 1:], torch.where(late, p.given, -1)[None, :n])
        now = p.length % self.tokens.shape[2]
        self.tokens[slot, :1 + n, now] = torch.cat((text, said[0]))
        self.tokens[slot, 1 + n:, now] = p.given[n:]

    def _speak(self, h, token, heat, top_k, noise, given=None):
        """The tokens of a frame of speech, one after the other. given: those already certain, -1 for others."""
        B, ops, heads, out = len(h), self.model.ops, self.cfg.depformer_num_heads, []
        kv = [h.new_empty(2, B, heads, self.cfg.dep_q, len(self.small[0]["norm1"]) // heads) for _ in self.small]
        for t in range(self.cfg.dep_q):
            x = torch.addmm(F.embedding(token, self.previous[t]), h, self.enter[t])
            a = ops.norm(x, self.small[0]["norm1"], 1e-8)
            for i, w in enumerate(self.small):
                q, k, v = (a @ w["in"][t]).view(B, 3, heads, -1).unbind(1)
                kv[i][0, :, :, t], kv[i][1, :, :, t] = k, v
                a = F.scaled_dot_product_attention(q[:, :, None], *kv[i][:, :, :, :t + 1]).flatten(1) @ w["out"][t]
                a, x = ops.add_norm(a, x, w["norm2"], 1e-8)
                a = ops.glu(a @ w["up"][t]) @ w["down"][t]
                if i + 1 < len(self.small):
                    a, x = ops.add_norm(a, x, self.small[i + 1]["norm1"], 1e-8)
            token = pick((x + a) @ self.leave[t], heat, top_k, noise[:, t])
            if given is not None:
                token = torch.where(given[:, t] < 0, token, given[:, t])
            out.append(token)
        return torch.stack(out, 1)


def pick(logits, heat, top_k, noise):
    """Samples from the best top_k; the largest of logits / heat + Gumbel noise is such a sample."""
    best, ids = logits.float().topk(min(TOP_K, logits.shape[1]), 1)
    rank = torch.arange(best.shape[1], device=best.device)
    score = (best + heat[:, None] * noise[:, :best.shape[1]]).masked_fill(rank >= top_k[:, None], float("-inf"))
    return ids.gather(1, score.argmax(1, True))[:, 0]


class FrameGraphs:
    """CUDA graphs of a whole frame for some numbers of sessions. Without CUDA graphs, runs it directly."""

    def __init__(self, moshi: Moshi, max_batch: int, enabled: bool = True):
        self.moshi, self.graphs, self.pool = moshi, {}, None
        self.sizes = sorted({min(max_batch, n << i) for i in range(12) for n in (2, 3)} | {1})
        if enabled and moshi.model.ops.graphs:
            for B in reversed(self.sizes):
                self.graphs[B] = self._capture(B)
            forget_workspaces()

    @torch.inference_mode()
    def _capture(self, B: int):
        m, D = self.moshi, self.moshi.device

        def ints(*shape, kind=torch.long):
            return torch.zeros(shape, dtype=kind, device=D)

        plan = m.model.ops.recorder(B, B)
        one = torch.ones(B, dtype=torch.int32)
        attend = plan(one, one, torch.zeros(B, dtype=torch.int32))
        args = (ints(B, FRAME, kind=torch.float32), ints(B), ints(B), ints(B), ints(B), ints(B, 2, kind=torch.float32), ints(B, 2),
                ints(B, 1 + m.cfg.dep_q, TOP_K, kind=torch.float32))
        for _ in range(2):  # let lazily initialised kernels settle before recording
            m.frame(*args, attend)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = m.frame(*args, attend)
        self.pool = self.pool or g.pool()
        return g, plan, args, out

    @torch.inference_mode()
    def run(self, pcm, slots, step, start, kv_slots, heat, top_k, noise, kv_len, blocks):
        """All on the host but the noise. blocks: those of each row, which hold its kv_len last frames."""
        from .ops import upload

        b, D = len(slots), self.moshi.device
        given, lens = (pcm, slots, step, start, kv_slots, heat, top_k), torch.ones(b, dtype=torch.int32)
        B = min((x for x in self.graphs if x >= b), default=None)
        if B is None:
            return self.moshi.frame(*(upload(x, D) for x in given), noise, self.moshi.model.ops.plan(lens, kv_len, blocks))
        g, plan, args, out = self.graphs[B]
        plan(torch.ones(B, dtype=torch.int32), F.pad(kv_len, (0, B - b), value=1), F.pad(blocks, (0, B - b)))
        for buf, x in zip(args, given):
            full = torch.zeros(buf.shape, dtype=buf.dtype)
            full[:b] = x
            buf.copy_(full.pin_memory(), non_blocking=True)
        args[-1][:b].copy_(noise)
        g.replay()
        return tuple(x[:b] for x in out)
