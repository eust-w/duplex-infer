"""Decoder-only transformers over a paged KV pool.

Families: Qwen2, Qwen3, Llama, Mistral, Phi-3, GLM-4, Gemma 3, MiMo (grouped-query attention) and
DeepSeek-V2/V3 (multi-head latent attention + mixture of experts). With ``world > 1`` each rank holds a slice of the heads and of
the MLP width; see parallel.py.
"""
from __future__ import annotations

import functools
import gc
import glob
import itertools
import json
import math
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import experts as placing
from . import sights
from . import sound as hearing
from . import vision as seeing
from .eagle import Eagle
from .ops import make_ops, upload
from .quant import Fp8, Int4, Int4Experts, Int4Matrix, mxfp4
from .recurrent import States
from .refresh import Arena, Asked, settle, tensors


FAMILIES = ("qwen2", "qwen3", "qwen3_moe", "llama", "mistral", "phi3", "glm4", "glm4_moe", "gemma3", "mimo", "deepseek_v2", "deepseek_v3", "minimax_m2", "gpt_oss", "qwen2_moe", "qwen3_next", "qwen3_5", "qwen3_5_moe")
# What configurations of Gemma 3 leave out.
GEMMA = {"vocab_size": 262208, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256, "rms_norm_eps": 1e-6, "sliding_window": 4096,
         "max_position_embeddings": 131072, "tie_word_embeddings": True, "query_pre_attn_scalar": 256}


# What config files of models with several parts leave out about the one for text.
_USUAL = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "rms_norm_eps": 1e-6}
OMITTED = {"llama": {**_USUAL, "intermediate_size": 11008, "max_position_embeddings": 2048}, "qwen2": {**_USUAL, "intermediate_size": 22016, "max_position_embeddings": 32768},
           "mistral": {**_USUAL, "intermediate_size": 14336, "num_key_value_heads": 8, "max_position_embeddings": 131072}}


@dataclass
class ModelConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_eps: float
    rope_theta: float
    rope: dict
    max_position: int
    tie_embeddings: bool
    raw: dict  # the original config, for family-specific fields
    vision: dict | None = None  # the image encoder's
    sound: dict | None = None  # that of the encoder for sound, see sound.py
    labels: tuple[str, ...] = ()  # names of what a model that classifies tells apart; a reward model has one

    @classmethod
    def from_hf(cls, c: dict) -> "ModelConfig":
        outer = c = seeing.unfold(c)
        kind = c["model_type"]
        if inner := c.get("text_config") or c.get("llm_config"):  # of a model that takes images as well
            kind = inner.get("model_type", kind)
            c = {**{k: c[k] for k in ("tie_word_embeddings", "quantization_config", "vision_config", "architectures", "id2label") if k in c}, **OMITTED.get(kind, {}), **inner}
        kind, sound = kind.removesuffix("_text"), hearing.settings(outer)
        vision = c.get("vision_config") if outer["model_type"] in seeing.QWEN else sights.settings(outer) if sights.kind(outer) and "vision_config" in outer else None
        if vision is None and "mrope_section" in (c.get("rope_parameters") or c.get("rope_scaling") or {}):  # text alone has one position
            c = {**c, **{k: {x: y for x, y in c[k].items() if x != "mrope_section"} for k in ("rope_parameters", "rope_scaling") if c.get(k)}}
        if vision or sound:  # what the inner part says about this is not heeded
            c = {**c, "tie_word_embeddings": outer.get("tie_word_embeddings", False)}
        if outer["model_type"].startswith(("qwen3_5_moe", "qwen3_vl_moe", "qwen3_omni_moe")):  # which do not say so
            c = {**c, "norm_topk_prob": True}
        kind = {"qwen2_5_vl": "qwen2", "qwen3_vl": "qwen3", "qwen3_vl_moe": "qwen3_moe", "qwen2_5_omni": "qwen2", "qwen3_omni_moe": "qwen3_moe", "kimi_k2": "deepseek_v3"}.get(kind, kind)  # otherwise the same
        if kind not in FAMILIES:
            raise ValueError(f"unsupported model_type {kind!r}")
        rope = dict(c.get("rope_parameters") or c.get("rope_scaling") or {})
        if kind == "gemma3":
            c = {**GEMMA, **{k: v for k, v in c.items() if v is not None}}
            if c.get("attn_logit_softcapping") or c.get("final_logit_softcapping") or c.get("use_bidirectional_attention"):
                raise ValueError("this variant of Gemma 3 is not supported")
            apart = "full_attention" in rope  # newer files have one for each kind of layer
            near = rope["sliding_attention"] if apart else {"rope_theta": c.get("rope_local_base_freq", 10000.0)}
            rope = {"rope_theta": c.get("rope_theta") or 1e6, **(rope["full_attention"] if apart else rope)}
            every = c.get("sliding_window_pattern") or 6
            c["near"] = [k == "sliding_attention" for k in c.get("layer_types") or ()] or [(i + 1) % every > 0 for i in range(c["num_hidden_layers"])]
            c["near_theta"], c["use_sliding_window"], c["rope_theta"] = near["rope_theta"], False, rope["rope_theta"]
        elif kind in ("mistral", "phi3") and c.get("sliding_window") and c["sliding_window"] < c["max_position_embeddings"]:
            c = {**c, "near": [True] * c["num_hidden_layers"], "near_theta": None}
        elif kind == "gpt_oss":
            c = {"head_dim": 64, "rms_norm_eps": 1e-5, "sliding_window": 128, "rope_theta": rope.get("rope_theta", 150000.0), **c}
            c["near"] = [k == "sliding_attention" for k in c.get("layer_types") or ()] or [i % 2 == 0 for i in range(c["num_hidden_layers"])]
            c["near_theta"] = None
            rope = rope or {"rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0, "truncate": False,
                            "original_max_position_embeddings": 4096}
        elif kind == "minimax_m2":
            c = {**c, "head_dim": c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]}
            if c.get("rotary_dim"):
                c["partial_rotary_factor"] = c["rotary_dim"] / c["head_dim"]
        rope["rope_type"] = rope.get("rope_type", rope.get("type", "default"))
        if rope["rope_type"] == "mrope":  # Qwen2.5-VL's name for positions in three directions
            rope["rope_type"] = "default"
        if rope["rope_type"] == "dynamic":  # changes nothing up to max_position_embeddings, and nothing is longer here
            rope = {k: v for k, v in rope.items() if k not in ("type", "factor")} | {"rope_type": "default"}
        if rope["rope_type"] not in ("default", "yarn", "llama3", "linear"):
            raise ValueError(f"unsupported rope scaling: {rope}")
        if c.get("use_sliding_window"):
            raise ValueError("sliding window attention is not supported")
        if kind == "qwen3_moe":  # under the names that DeepSeek uses
            c = {**c, "n_routed_experts": c.get("num_experts") or c.get("num_local_experts") or 0, "n_shared_experts": 0, "routed_scaling_factor": 1.0}
        if kind in ("qwen2_moe", "qwen3_next", "qwen3_5_moe"):  # with an expert that always has a say, and how much of one
            width = c["shared_expert_intermediate_size"]
            c = {**c, "n_routed_experts": c.get("num_experts") or 0, "n_shared_experts": 1, "shared_width": width, "routed_scaling_factor": 1.0}
        if kind in ("qwen3_next", "qwen3_5", "qwen3_5_moe"):
            types, every = c.get("layer_types"), c.get("full_attention_interval") or 4
            c["recurrent"] = [k == "linear_attention" for k in types] if types else [(i + 1) % every > 0 for i in range(c["num_hidden_layers"])]
        if kind in ("minimax_m2", "gpt_oss"):
            c = {**c, "n_routed_experts": c["num_local_experts"], "n_shared_experts": 0, "moe_intermediate_size": c["intermediate_size"],
                 "first_k_dense_replace": 0, "routed_scaling_factor": 1.0, "norm_topk_prob": True, "n_group": 1, "topk_group": 1}
        mla, labels = kind.startswith("deepseek"), ()
        if (c.get("architectures") or [""])[0].endswith("ForSequenceClassification"):
            names = c.get("id2label") or {str(i): f"LABEL_{i}" for i in range(c.get("num_labels") or 2)}
            labels = tuple(names[k] for k in sorted(names, key=int))
        return cls(
            model_type=kind,
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c.get("intermediate_size") or c["moe_intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=1 if mla else c.get("num_key_value_heads", c["num_attention_heads"]),
            head_dim=c["qk_rope_head_dim"] if mla
            else c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            rms_eps=c["rms_norm_eps"],
            rope_theta=c.get("rope_theta") or rope.get("rope_theta", 10000.0),
            rope=rope,
            max_position=c["max_position_embeddings"],
            tie_embeddings=c.get("tie_word_embeddings", False) or bool(labels),  # these come without a head
            raw=c,
            vision=vision, sound=sound,
            labels=labels,
        )

    @property
    def rotated(self) -> int:
        """How many of a head's dimensions depend on the position."""
        r = self.raw
        return int(self.head_dim * (self.rope.get("partial_rotary_factor") or r.get("partial_rotary_factor") or 1.0))

    @property
    def interleaved(self) -> bool:
        """Whether rotation pairs neighbouring dimensions, rather than those half a head apart."""
        return self.mla or self.model_type == "glm4"

    @property
    def sees(self) -> bool:
        """Whether there can be pictures in a log, or recordings, which are treated as such."""
        return bool(self.vision or self.sound)

    @property
    def directions(self) -> bool:
        """Whether the positions of tokens of images differ by direction."""
        return bool(self.vision) and "kind" not in self.vision

    @property
    def together(self) -> bool:
        """Whether the tokens of an image all see each other."""
        return bool(self.vision) and self.vision.get("kind") == "siglip"

    @property
    def axes(self) -> list[int]:
        """For models that see images: which of time, height and width each pair of a head's dimensions depends on."""
        t, h, w = self.rope.get("mrope_section") or (11, 11, 10)
        if self.model_type == "qwen2":
            return [0] * t + [1] * h + [2] * w
        out = [0] * (self.rotated // 2)
        for axis, n in ((1, h), (2, w)):
            out[axis:3 * n:3] = [axis] * len(out[axis:3 * n:3])
        return out

    def near(self, layer: int) -> bool:
        """Whether a layer sees only the last raw["sliding_window"] tokens."""
        return bool(self.raw.get("near")) and layer < self.num_layers and self.raw["near"][layer]

    def recurrent(self, layer: int) -> bool:
        """Whether a layer keeps a state instead of keys, see recurrent.py."""
        return bool(self.raw.get("recurrent")) and layer < self.num_layers and self.raw["recurrent"][layer]

    @property
    def states(self) -> bool:
        return any(self.raw.get("recurrent") or ())

    @property
    def normed_keys(self) -> bool:
        return self.model_type in ("qwen3", "qwen3_moe", "qwen3_next", "qwen3_5", "qwen3_5_moe", "gemma3", "minimax_m2") or self.model_type == "glm4_moe" and bool(self.raw.get("use_qk_norm"))

    @property
    def mla(self) -> bool:
        return self.model_type.startswith("deepseek")

    @property
    def mtp(self) -> bool:
        """Whether checkpoints have a layer that predicts the token after next."""
        return self.model_type in ("mimo", "deepseek_v3") and bool(self.raw.get("num_nextn_predict_layers"))

    def is_moe(self, layer: int) -> bool:
        r = self.raw
        if self.model_type in ("qwen3_moe", "qwen2_moe", "qwen3_next", "qwen3_5_moe"):
            return r["n_routed_experts"] > 0 and layer not in (r.get("mlp_only_layers") or ()) and (layer + 1) % r.get("decoder_sparse_step", 1) == 0
        return (self.mla or self.model_type in ("glm4_moe", "minimax_m2", "gpt_oss")) and layer >= r["first_k_dense_replace"]

    def kv_shapes(self, world: int = 1) -> tuple[tuple[int, int], tuple[int, int]]:
        """Per-token cache shapes (heads, dim): keys and values, or for MLA the latent vector and
        the rotary part of the key."""
        if self.mla:
            return (1, self.raw["kv_lora_rank"]), (1, self.head_dim)
        shape = (max(1, self.num_kv_heads // world), self.head_dim)
        return shape, shape


def _mscale(factor: float, m: float = 1.0) -> float:
    return 0.1 * m * math.log(factor) + 1.0 if factor > 1 else 1.0


def rope_frequencies(c: ModelConfig) -> tuple[torch.Tensor, float]:
    """Inverse frequencies and the multiplier applied to cos/sin."""
    r, dim = c.rope, c.rotated
    inv = 1.0 / c.rope_theta ** (torch.arange(0, dim, 2).float() / dim)
    if r["rope_type"] == "default":
        return inv, 1.0
    if r["rope_type"] == "linear":
        return inv / r["factor"], 1.0
    factor, orig = r["factor"], r["original_max_position_embeddings"]
    if r["rope_type"] == "llama3":
        wave = 2 * math.pi / inv
        lo, hi = r["low_freq_factor"], r["high_freq_factor"]
        blend = ((orig / wave - lo) / (hi - lo)).clamp(0, 1)
        return inv * (blend + (1 - blend) / factor), 1.0

    def dim_for(rotations):
        return dim * math.log(orig / (rotations * 2 * math.pi)) / (2 * math.log(c.rope_theta))

    lo, hi = dim_for(r.get("beta_fast") or 32), dim_for(r.get("beta_slow") or 1)
    if r.get("truncate", True):
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, dim - 1)
    ramp = ((torch.arange(dim // 2).float() - lo) / max(hi - lo, 0.001)).clamp(0, 1)
    scale = r.get("attention_factor")
    if scale is None:
        if r.get("mscale") and r.get("mscale_all_dim"):
            scale = _mscale(factor, r["mscale"]) / _mscale(factor, r["mscale_all_dim"])
        else:
            scale = _mscale(factor) * r.get("attn_factor", 1.0)  # attn_factor: DeepSeek-R1-0528-Qwen3
    return inv * (1 - ramp) + inv / factor * ramp, scale


class Model:
    def __init__(self, cfg: ModelConfig, weights: dict, num_blocks: int, block_size: int,
                 device, dtype, max_len: int, rank: int = 0, world: int = 1,
                 quantize: bool = False, adapters=None, mtp: bool = False,
                 keep_unpacked: bool = False, expert_parallel: bool = False,
                 draft_model: str | None = None, spare_experts: int | None = None, group=None, sleep: bool = False,
                 image_tokens: int = 0, path: str | None = None, num_states: int = 0):
        self.cfg, self.block_size, self.world = cfg, block_size, world
        self.push = None  # a faster way to sum over them, see push.py
        self.group = group  # of ranks to communicate with; None is torch's default group
        self.device, self.dtype = torch.device(device), dtype
        if cfg.num_heads % world or (not cfg.mla and cfg.num_kv_heads % world and world % cfg.num_kv_heads):
            raise ValueError(f"cannot split {cfg.num_heads}/{cfg.num_kv_heads} heads over {world} GPUs")
        self.heads = cfg.num_heads // world
        stored = cfg.raw.get("quantization_config") or {}
        kind = stored.get("quant_method")
        if kind not in (None, "fp8", "awq", "gptq", "mxfp4") or kind in ("awq", "gptq") and stored.get("bits") != 4:
            raise ValueError(f"{stored.get('bits')}-bit {kind} weights are not supported")
        self.expert_parallel = expert_parallel and world > 1
        self.spare_experts, self.placements = spare_experts if self.expert_parallel else None, {}
        if self.spare_experts is not None and cfg.raw["n_routed_experts"] % world:
            raise ValueError(f"cannot balance {cfg.raw['n_routed_experts']} experts over {world} GPUs")
        moe = cfg.is_moe(cfg.num_layers - 1)
        # Nearly all weights of a mixture of experts are in the experts; only those are kept small.
        self.fp8_experts, quantize = moe and (quantize or kind == "fp8"), quantize and not moe
        self.rank, self.adapters = rank, adapters
        self.masks = adapters.masks(self.device, dtype) if adapters else None

        if cfg.sees and not cfg.tie_embeddings and weights.get("lm_head.weight") is None:  # their config files do not always say
            self.cfg = cfg = replace(cfg, tie_embeddings=True)
        self.stored, self.quantize, self.keep_unpacked = stored, quantize, keep_unpacked
        self.sources: dict = {}  # part of the model -> what it was read from, see refresh.Asked
        self.arrived: dict = {}  # tensors for parts that are not complete yet, and the parts that need them
        self.arenas = {"weights": [], "kv_cache": []} if sleep else None
        self.embed, self.final_norm = self._part("embed", weights), self._part("final_norm", weights)
        self.final = None  # the last hidden states of the rows that logits were computed for last
        self.gain = float(torch.tensor(cfg.hidden_size ** 0.5, dtype=dtype)) if cfg.model_type == "gemma3" else None  # of embeddings
        self.head = self.embed.T if cfg.tie_embeddings and world == 1 else self._part("head", weights)
        self.layers = [self._part(i, weights) for i in range(cfg.num_layers)]
        self.mtp = self._part("mtp", weights) if mtp else None
        self.score = self._part("score", weights) if cfg.labels else None
        self.eagle, self.encoder, self.ear, self.seen = None, None, None, None
        if cfg.sees:
            self.vision = self._part("vision", weights)
        if cfg.sound:
            self.ear = hearing.Ear(cfg, self.device, dtype)
        if cfg.vision:
            self.encoder = (seeing.Encoder if cfg.directions else sights.Tower)(cfg, self.device, dtype, path)
        self.make_cache(cfg.num_layers - sum(cfg.recurrent(i) for i in range(cfg.num_layers)) + mtp, num_blocks, max_len)
        self.states = self.turn = None
        if cfg.states:
            self.states = States(cfg, num_states, world, self.device, dtype)
            # Each layer has its keys, or its number among those with a state.
            whole, n = iter(self.kv), itertools.count()
            self.kv = [next(n) if cfg.recurrent(i) else next(whole) for i in range(cfg.num_layers)]
        if cfg.sees:  # what the encoders made of pictures; read as if it followed the embeddings of the vocabulary
            self.seen = self._pool((image_tokens, seeing.features(cfg)))
        if cfg.directions:
            self.ops.axes = torch.tensor(cfg.axes, device=self.device).repeat(2)
        if draft_model:
            get, put, matrix, _ = self._tools(weights)
            self.eagle = Eagle(draft_model, self, put, matrix, get, num_blocks, max_len)
        if sleep:
            eagle = [self.eagle.w, self.eagle.embed, self.eagle.head, self.eagle.offsets] if draft_model else []
            self.arenas["weights"] = settle([[self.embed, self.final_norm, self.head], *self.layers, self.mtp, self.score, eagle, self.vision if cfg.sees else []], self.device)

    def _tools(self, weights):
        """What reads tensors from weights and turns them into this rank's share, in the form it is used in."""
        cfg, rank, world, stored = self.cfg, self.rank, self.world, self.stored
        kind, quantize, keep_unpacked = stored.get("quant_method"), self.quantize, self.keep_unpacked

        def get(name, split=None, optional=False, weights=weights):
            t = weights.get(name)
            if t is None and kind in ("awq", "gptq") and name.endswith(".weight"):
                parts = [weights.get(name[:-6] + x) for x in ("qweight", "qzeros", "scales")]
                if parts[0] is None:
                    pass
                elif kind == "awq":
                    t = Int4.from_awq(*parts)
                else:
                    order, group = weights.get(name[:-6] + "g_idx"), len(parts[0]) * 8 // len(parts[2])
                    if order is not None and not torch.equal(order, torch.arange(len(order), dtype=order.dtype) // group):
                        raise ValueError("GPTQ weights with reordered groups (desc_act) are not supported")
                    # The first version of the format stores zero points minus one.
                    t = Int4.from_gptq(*parts, 0 if stored.get("checkpoint_format") == "gptq_v2" else 1)
                if t is not None and name.endswith("kv_b_proj.weight"):  # used in parts
                    t = t.dense()
            if t is None:
                if optional:
                    return None
                raise KeyError(f"checkpoint has no tensor {name}")
            if getattr(t, "dtype", None) == torch.float8_e4m3fn:
                t = Fp8.from_checkpoint(t, weights.get(name + "_scale_inv"))
                if not self.fp8_experts or ".mlp.experts." not in name:
                    t = t.to(self.device).dense()
            return t if split is None or world == 1 else t.chunk(world, split)[rank]

        get.part = rank, world
        get.soon = functools.partial(weights.soon, rank=rank, world=world) if isinstance(weights, Asked) else None

        def put(*parts, dtype=self.dtype):
            dtype = dtype or parts[0].dtype
            if self.device.type == "mps" and dtype == torch.float64:
                dtype = torch.float32
            return (torch.cat(parts) if len(parts) > 1 else parts[0]).to(self.device, dtype).contiguous()

        def matrix(*parts):
            """Projections that share an input become one, which saves kernel launches. Stored as
            [in, out], the layout with the faster matrix product."""
            if isinstance(parts[0], Int4):
                return Int4Matrix(Int4.cat(parts), self.device, self.dtype, keep_unpacked)
            return put(*parts).T.contiguous()

        def layer_matrix(*parts):
            if quantize and not isinstance(parts[0], Int4):
                parts = [Int4.quantize(x.to(self.device)) for x in parts]
            return matrix(*parts)

        return get, put, matrix, layer_matrix

    def _part(self, key, weights):
        """Reads a part of the model: a layer, given by its number, or what comes before and after them."""
        cfg, weights = self.cfg, Asked(weights)
        get, put, matrix, layer_matrix = self._tools(weights)
        if key == "embed":
            out = put(get("model.embed_tokens.weight"))
        elif key == "final_norm":
            out = self._norm(get, put, "model.norm.weight")
        elif key == "mtp":
            out = self._mtp(get, put, matrix)
        elif key == "score":
            out = put(get("score.weight"))
        elif key == "vision":
            out = (seeing if cfg.directions else sights).load(cfg, get, put) if cfg.vision else {}
            if cfg.sound:
                out["sound"] = hearing.load(cfg, get, put)
        elif key != "head":
            out = self._layer(key, f"model.layers.{key}.", get, put, layer_matrix)
        elif self.world > 1:  # each rank scores a slice of the vocabulary; slices are padded to equal size
            head = get("model.embed_tokens.weight" if cfg.tie_embeddings else "lm_head.weight", 0)
            out = matrix(F.pad(head, (0, 0, 0, -(-cfg.vocab_size // self.world) - len(head))))
        else:
            out = matrix(get("lm_head.weight"))
        self.sources[key] = weights.names
        return out

    def _at(self, key):
        return self.layers[key] if isinstance(key, int) else getattr(self, key)

    @torch.no_grad()
    def reload(self, weights, parts=None) -> None:
        """Writes other weights over those of the given parts, or of all."""
        for key in parts or list(self.sources):
            for old, new in zip(tensors(self._at(key)), tensors(self._part(key, weights)), strict=True):
                old.copy_(new)

    @torch.no_grad()
    def copy_parts(self, other: "Model", parts) -> None:
        """Takes parts over from the same rank's model on another GPU."""
        for key in parts:
            for old, new in zip(tensors(self._at(key)), tensors(other._at(key)), strict=True):
                old.copy_(new)

    def feed(self, name: str, tensor) -> list:
        """Takes one new tensor. Those that make up a part are used once all are there, since they are merged and
        converted together. Returns the parts that were completed."""
        done = []
        users = [key for key, names in self.sources.items() if name in names]
        if users:
            self.arrived[name] = tensor, set(users)
        for key in users:
            names = list(self.sources[key])
            if all(n in self.arrived for n in names):
                self.reload({n: self.arrived[n][0] for n in names}, [key])
                done.append(key)
                for n in names:
                    self.arrived[n][1].discard(key)
                    if not self.arrived[n][1]:
                        del self.arrived[n]
        return done

    def make_cache(self, layers: int, num_blocks: int, max_len: int) -> None:
        """Allocates the KV pools and sets up what reads them."""
        cfg, block_size, dtype = self.cfg, self.block_size, self.dtype
        ks, vs = cfg.kv_shapes(self.world)
        self.pools = [self._pool((layers, num_blocks, block_size, *s)) for s in (ks, vs)]
        self.kv = list(zip(*self.pools))  # per layer
        inv, scale = rope_frequencies(cfg)
        ang = torch.outer(torch.arange(max_len).float(), inv)
        attn_scale = None
        if cfg.mla:
            attn_scale = (cfg.raw["qk_nope_head_dim"] + cfg.head_dim) ** -0.5
            if cfg.rope["rope_type"] != "default" and cfg.rope.get("mscale_all_dim"):
                attn_scale *= _mscale(cfg.rope["factor"], cfg.rope["mscale_all_dim"]) ** 2
        elif cfg.raw.get("query_pre_attn_scalar"):
            attn_scale = cfg.raw["query_pre_attn_scalar"] ** -0.5
        self.ops = make_ops(self.heads, ks[0], (ks[1], vs[1]), cfg.mla, attn_scale, block_size,
                            -(-max_len // block_size), ang.cos() * scale, ang.sin() * scale, dtype, self.device)
        self.ops.interleaved = cfg.interleaved
        self.ops.among = self.world if self.expert_parallel else 1
        if cfg.model_type == "gemma3":
            self.ops.gelu = True
        if cfg.model_type == "gpt_oss":
            self.ops.clamped = cfg.raw.get("swiglu_alpha") or 1.702, cfg.raw.get("swiglu_limit") or 7.0
        if cfg.raw.get("near"):
            theta = cfg.raw["near_theta"]
            if theta is not None:
                inv, scale = 1.0 / theta ** (torch.arange(0, cfg.rotated, 2).float() / cfg.rotated), 1.0
            ang = torch.outer(torch.arange(max_len).float(), inv)
            self.ops.look_near(cfg.raw["sliding_window"], ang.cos() * scale, ang.sin() * scale)

    def _pool(self, shape) -> torch.Tensor:
        if self.arenas is None:
            return torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.arenas["kv_cache"].append(arena := Arena(math.prod(shape) * self.dtype.itemsize, self.device))
        return arena.tensor(0, shape, torch.empty(shape, device="meta").stride(), self.dtype).zero_()

    def _mtp(self, get, put, matrix) -> dict:
        """The layer that predicts the token after next, from a hidden state and the next token."""
        c = self.cfg
        if c.model_type == "mimo":
            p, names = "model.mtp_layers.0.", ("token_layernorm", "hidden_layernorm", "final_layernorm", "input_proj")
        else:
            p, names = f"model.layers.{c.num_layers}.", ("enorm", "hnorm", "shared_head.norm", "eh_proj")
        w = self._layer(c.num_layers, p, get, put, matrix)
        for key, name in zip(("token_norm", "hidden_norm", "out_norm"), names):
            w[key] = put(get(f"{p}{name}.weight"))
        join = get(f"{p}{names[3]}.weight")
        if c.model_type == "mimo":  # has the hidden state first
            join = torch.cat(join.chunk(2, 1)[::-1], 1)
        w["join"] = matrix(join)
        return w

    def _norm(self, get, put, name):
        """The weights of a norm; Gemma stores how far they are from 1."""
        t = get(name)
        return put(t.to(torch.promote_types(t.dtype, torch.float32)) + 1 if self.cfg.model_type in ("gemma3", "qwen3_next", "qwen3_5", "qwen3_5_moe") else t)

    def _layer(self, i, p, get, put, matrix) -> dict:
        c = self.cfg
        a, m = p + "self_attn.", p + "mlp."
        # Gemma and GLM-4 also have norms after attention and MLP; what comes before the MLP goes by different names.
        before, after = {"gemma3": ("pre_feedforward", ("post_attention", "post_feedforward")),
                         "glm4": ("post_attention", ("post_self_attn", "post_mlp"))}.get(c.model_type, ("post_attention", ()))
        norm = functools.partial(self._norm, get, put)
        w = {"norm1": norm(p + "input_layernorm.weight"),
             "norm2": norm(f"{p}{before}_layernorm.weight"),
             **({} if c.recurrent(i) else {"o": matrix(get(a + "o_proj.weight", 1))})}
        for key, name in zip(("after1", "after2"), after):
            w[key] = norm(f"{p}{name}_layernorm.weight")

        def mine(t):  # this rank's share of what get could not split, being several in one
            return t if self.world == 1 else t.chunk(self.world, 0)[self.rank]

        def keys(name, optional=False):  # with more GPUs than heads of keys, several have the same one
            if self.world <= c.num_kv_heads:
                return get(name, 0, optional)
            t = get(name, optional=optional)
            return None if t is None else t.chunk(c.num_kv_heads, 0)[self.rank * c.num_kv_heads // self.world]

        if c.recurrent(i):
            w |= States.load(c, p + "linear_attn.", get, put, matrix)
        elif c.mla:
            r = c.raw
            if r.get("q_lora_rank"):
                w["qa"], w["qn"] = matrix(get(a + "q_a_proj.weight")), put(get(a + "q_a_layernorm.weight"))
                w["q"] = matrix(get(a + "q_b_proj.weight", 0))
            else:
                w["q"] = matrix(get(a + "q_proj.weight", 0))
            w["kva"] = matrix(get(a + "kv_a_proj_with_mqa.weight"))
            w["kvn"] = put(get(a + "kv_a_layernorm.weight"))
            up = get(a + "kv_b_proj.weight", 0).view(
                self.heads, r["qk_nope_head_dim"] + r["v_head_dim"], r["kv_lora_rank"])
            w["kb"], w["vb"] = put(up[:, :r["qk_nope_head_dim"]]), put(up[:, r["qk_nope_head_dim"]:])
        else:
            if c.model_type == "phi3":
                sizes = [n * c.head_dim for n in (c.num_heads, c.num_kv_heads, c.num_kv_heads)]
                w["qkv"] = matrix(*(mine(t) for t in get(a + "qkv_proj.weight").split(sizes)))
            elif c.states:  # queries, each with the gates for what it finds
                q, gate = get(a + "q_proj.weight", 0).unflatten(0, (self.heads, 2, c.head_dim)).unbind(1)
                w["qkv"] = matrix(q.flatten(0, 1), *(keys(f"{a}{x}_proj.weight") for x in "kv"), gate.flatten(0, 1))
            else:
                w["qkv"] = matrix(get(a + "q_proj.weight", 0), *(keys(f"{a}{x}_proj.weight") for x in "kv"))
            bias = [get(a + "q_proj.bias", 0, optional=True), *(keys(f"{a}{x}_proj.bias", True) for x in "kv")]
            w["qkv_bias"] = put(*bias) if bias[0] is not None else None
            if c.normed_keys and i < c.num_layers:
                if c.model_type == "minimax_m2":  # over all heads at once
                    w["qn"], w["kn"] = put(get(a + "q_norm.weight", 0)), put(keys(a + "k_norm.weight"))
                else:
                    w["qn"], w["kn"] = norm(a + "q_norm.weight"), norm(a + "k_norm.weight")
            if c.model_type == "gpt_oss":
                w["sinks"] = put(get(a + "sinks", 0), dtype=torch.promote_types(self.dtype, torch.float32))
                if (bias := get(a + "o_proj.bias", optional=True)) is not None:
                    w["o_bias"] = put(bias)
        if c.near(i):
            w["near"] = True
        if not c.is_moe(i):
            if c.model_type in ("phi3", "glm4"):
                w["gate_up"] = matrix(*(mine(t) for t in get(m + "gate_up_proj.weight").chunk(2)))
            else:
                w["gate_up"] = matrix(get(m + "gate_proj.weight", 0), get(m + "up_proj.weight", 0))
            w["down"] = matrix(get(m + "down_proj.weight", 1))
            return w | self._factors(i)
        w["router"] = put(get(m + "gate.weight"), dtype=torch.float32)
        if c.model_type in ("deepseek_v3", "glm4_moe", "minimax_m2"):
            bias = get(m + "gate.e_score_correction_bias", optional=c.model_type == "minimax_m2")
            w["router_bias"] = put(torch.zeros(c.raw["n_routed_experts"]) if bias is None else bias, dtype=torch.float32)
        if c.model_type == "gpt_oss":
            w["choice_bias"] = put(get(m + "gate.bias"), dtype=torch.float32)
            return w | self._packed_experts(m + "experts.", get, matrix) | self._factors(i)
        if c.raw["n_shared_experts"]:
            s = m + "shared_experts."
            w["gate_up"] = matrix(get(s + "gate_proj.weight", 0), get(s + "up_proj.weight", 0))
            w["down"] = matrix(get(s + "down_proj.weight", 1))
            if (gate := get(m + "shared_expert_gate.weight", optional=True)) is not None:
                w["say"] = put(gate).T.contiguous()
        n, sides, part = range(c.raw["n_routed_experts"]), (0, 1), (self.rank, self.world)
        if self.expert_parallel:  # some experts, whole, rather than a part of each
            n, sides, part = n[self.rank::self.world], (None, None), (0, 1)
            if self.spare_experts is not None:
                placement = self.placements[i] = placing.spread(c.raw["n_routed_experts"], self.world, self.spare_experts)
                n = placement[self.rank]
                w["experts_at"] = placing.table(placement, self.rank, c.raw["n_routed_experts"]).to(self.device)
                w["experts_load"] = torch.zeros(c.raw["n_routed_experts"], device=self.device)
        get.soon({f"{m}experts.{e}.{x}_proj.weight": side for e in n for x, side in (("gate", sides[0]), ("up", sides[0]), ("down", sides[1]))})
        gate_up = ([get(f"{m}experts.{e}.{x}_proj.weight", sides[0]) for x in ("gate", "up")] for e in n)
        down = ([get(f"{m}experts.{e}.down_proj.weight", sides[1])] for e in n)
        for name, experts in (("experts_gate_up", gate_up), ("experts_down", down)):
            experts = iter(experts)
            first = next(experts)
            kind_of_expert, experts = type(first[0]), itertools.chain([first], experts)
            if self.fp8_experts:
                w[name] = Fp8.stack([[self._fp8(x) for x in parts] for parts in experts], self.device)
            elif kind_of_expert is Int4:
                w[name] = Int4Experts(experts, self.device)
            else:
                w[name] = torch.stack([matrix(*parts) for parts in experts])
        if self.adapters:
            pairs = [self.adapters.experts(i, n, x, *part) for x in ("gate_up", "down")]
            if any(pairs):
                if not all(pairs):
                    raise ValueError("adapters that change experts have to change gate, up and down projections")
                w["experts_lora"] = [[put(x) for x in pair] for pair in pairs]
        return w | self._factors(i)

    def _packed_experts(self, p, get, matrix) -> dict:
        """The experts of gpt-oss: each kind of matrix in one tensor for all, with biases, and gate and up taking turns."""
        rank, world, D = self.rank, self.world, self.device
        if self.spare_experts is not None:
            raise ValueError("the experts of this family cannot be moved between GPUs")

        def read(name):
            """[experts, in, out]"""
            blocks = get(name + "_blocks", optional=True)
            return get(name).to(D, self.dtype) if blocks is None else mxfp4(blocks.to(D), get(name + "_scales").to(D), self.dtype)

        gate_up, down = read(p + "gate_up_proj"), read(p + "down_proj")
        bias, down_bias = (get(p + part + "_proj_bias").to(D, self.dtype) for part in ("gate_up", "down"))
        gate, up, bias = gate_up[..., ::2], gate_up[..., 1::2], (bias[:, ::2], bias[:, 1::2])
        if self.expert_parallel:
            gate, up, down, down_bias = (x[rank::world] for x in (gate, up, down, down_bias))
            bias = [x[rank::world] for x in bias]
        elif world > 1:
            gate, up, bias = gate.chunk(world, 2)[rank], up.chunk(world, 2)[rank], [x.chunk(world, 1)[rank] for x in bias]
            down = down.chunk(world, 1)[rank]
            down_bias = down_bias * (rank == 0)  # to be added once
        w = {"experts_bias": tuple(x.to(self.dtype).contiguous() for x in (torch.cat(bias, 1), down_bias))}
        for name, parts in (("experts_gate_up", (gate, up)), ("experts_down", (down,))):
            if self.fp8_experts:
                w[name] = Fp8.stack([[self._fp8(x[e].T) for x in parts] for e in range(len(down))], D)
            else:
                w[name] = torch.cat(parts, 2).to(self.dtype).contiguous()
        return w

    def _fp8(self, x) -> Fp8:
        if isinstance(x, Fp8):
            return x
        return Fp8.quantize((x.dense() if isinstance(x, Int4) else x).to(self.device))

    def _factors(self, i: int) -> dict:
        """The LoRA factors of a layer's matrices, but for experts."""
        c, r, out = self.cfg, self.cfg.raw, {}
        if not self.adapters or i >= c.num_layers:
            return out
        whose = {"qkv": "qkv", "o": "o"}
        if c.mla:
            whose = {"o": "o", "kva": "kva", "kvb": "kvb", **({"q": "qb", "qa": "qa"} if r.get("q_lora_rank") else {"q": "q"})}
        if not c.is_moe(i):
            whose |= {"gate_up": "gate_up", "down": "down"}
        elif r["n_shared_experts"]:
            whose |= {"gate_up": "shared_gate_up", "down": "shared_down"}
        for name, theirs in whose.items():
            pair = self.adapters.pair(i, theirs, self.rank, self.world)
            if pair and name == "kvb":
                up = pair[1].T.unflatten(0, (self.heads, -1))
                pair = pair[0], *up.split([r["qk_nope_head_dim"], r["v_head_dim"]], 1)
            if pair:
                out[name + "_lora"] = tuple(x.contiguous().to(self.device, self.dtype) for x in pair)
        return out

    @torch.no_grad()
    def attach(self, slot: int, weights: dict) -> None:
        """Puts an adapter there, or nothing if it has no weights."""
        self.adapters.weights[slot] = weights
        for i, w in enumerate(self.layers):
            for name, new in self._factors(i).items():
                for old, x in zip(w[name], new, strict=True):
                    old.copy_(x)

    @staticmethod
    def kv_bytes_per_block(cfg: ModelConfig, block_size: int, dtype, world: int = 1, extra: ModelConfig | None = None) -> int:
        """extra: the model that a further layer, for drafting, is shaped like."""
        shapes = [cfg] * sum(not cfg.recurrent(i) for i in range(cfg.num_layers)) + [extra] * (extra is not None)
        per_token = sum(s[0] * s[1] for c in shapes for s in c.kv_shapes(world))
        return block_size * per_token * torch.empty((), dtype=dtype).element_size()

    @torch.inference_mode()
    def forward(self, tokens, pos, slots, last, attend, *extra):
        """tokens/pos/slots: [M], see ops.py for the layout, or [M, H] what stands for the tokens; slots are the flat pool positions the
        new keys are written to; extra, per token: the position in time, height and width if the model sees images,
        and the LoRA choice if any are loaded. Returns logits for
        the tokens at ``last`` (all, if None), and of all tokens what a layer that drafts needs.

        Stale keys left behind by a rollback sit beyond every reader's kv_len, so nobody sees them.
        """
        mask, deep = self.masks[extra[-1]] if self.masks is not None and len(extra) % 3 else None, ()
        if self.seen is not None:
            if self.cfg.directions:
                pos = self.ops.place(*extra[:3])
            at = tokens - self.cfg.vocab_size
            shown = (at >= 0)[:, None]
            x, *deep = (torch.where(shown, part, 0) for part in F.embedding(at.clamp(min=0), self.seen).split(self.cfg.hidden_size, 1))
            words = F.embedding(tokens.clamp(max=self.cfg.vocab_size - 1), self.embed)
            x = torch.where(shown, x, words * self.gain if self.gain else words)
        else:
            x = tokens if tokens.is_floating_point() else F.embedding(tokens, self.embed)
            x = x * self.gain if self.gain else x
        h = self.ops.norm(x, self.layers[0]["norm1"], self.cfg.rms_eps)
        norms = [w["norm1"] for w in self.layers[1:]] + [self.final_norm]
        taps, seen = self.eagle.taps if self.eagle else (), []
        for i, (w, kv, following) in enumerate(zip(self.layers, self.kv, norms)):
            if i in taps:
                seen.append(x.clone())  # x is updated in place
            h, x = self._decoder(h, x, w, kv, following, pos, slots, attend, mask)
            if i < len(deep):
                x = x + deep[i]
                h = self.ops.norm(x, following, self.cfg.rms_eps)
        self.final = h if last is None else h[last]
        if seen:
            return self._logits(self.final), torch.cat(seen, 1)
        # MiMo's MTP layer was trained on hidden states from before the last norm, DeepSeek's after it.
        return self._logits(self.final), x if self.cfg.model_type == "mimo" else h

    @torch.inference_mode()
    def draft(self, h, tokens, following, pos, slots, last, attend):
        """Predicts the token after ``following``, the one after each row, for a batch that was just
        computed, with hidden states h. The layer's own keys go where those of the token whose
        hidden state it reads are, so whatever happens to the others happens to them."""
        w, norm, eps = self.mtp, self.ops.norm, self.cfg.rms_eps
        if last is not None:
            following = tokens.roll(-1).index_copy(0, last.long(), following)
        e = norm(F.embedding(following, self.embed), w["token_norm"], eps)
        x = torch.cat((e, norm(h, w["hidden_norm"], eps)), 1) @ w["join"]
        h, _ = self._decoder(norm(x, w["norm1"], eps), x, w, self.kv[-1], w["out_norm"], pos, slots, attend, None)
        return self._logits(h if last is None else h[last]).argmax(-1).int()

    def _decoder(self, h, x, w, kv, following, pos, slots, attend, mask):
        """One layer. h is the residual stream x after the layer's first norm; returns it after ``following``."""
        ops, eps = self.ops, self.cfg.rms_eps
        attention = self._mla if self.cfg.mla else self._gqa
        if "mix" in w:
            def attention(h, w, kv, *_):
                return self.states.run(h, w, kv, self.turn, eps)
        h = self._reduce(self._times(attention(h, w, kv, pos, slots, attend, mask).flatten(1), w, "o", mask))
        if "o_bias" in w:
            h = h + w["o_bias"]
        if "after1" in w:
            h = ops.norm(h, w["after1"], eps)
        h, x = ops.add_norm(h, x, w["norm2"], eps)
        out = self._times(ops.glu(self._times(h, w, "gate_up", mask)), w, "down", mask) if "down" in w else 0
        if "say" in w:
            out = out * (h @ w["say"]).sigmoid()
        if "router" in w:
            gain, idx = self._route(h, w)
            if "experts_at" in w:
                # Rows added to fill a graph live in block 0; they say nothing about the load.
                w["experts_load"].index_add_(0, idx.flatten(), (slots >= self.block_size).float().repeat_interleave(idx.shape[1]))
                turn = torch.arange(len(idx), device=idx.device)[:, None] % placing.CLASSES
                idx = w["experts_at"].flatten()[turn * len(w["experts_load"]) + idx]
            elif self.expert_parallel:
                idx = torch.where(idx % self.world == self.rank, idx // self.world, len(w["experts_down"]))
            lora = (*w["experts_lora"], mask) if mask is not None and "experts_lora" in w else None
            out = out + ops.experts(h, gain, idx, w["experts_gate_up"], w["experts_down"], lora, w.get("experts_bias"))
        out = self._reduce(out)
        if "after2" in w:
            out = ops.norm(out, w["after2"], eps)
        return ops.add_norm(out, x, following, eps)

    @torch.inference_mode()
    def balance(self, i: int) -> None:
        """Rearranges the experts of a layer; does nothing for one without."""
        if i in self.placements:
            w = self.layers[i] if i < len(self.layers) else self.mtp
            self.placements[i] = placing.balance(w, self.placements[i], self.rank)

    def _logits(self, h):
        logits = h @ self.head
        if self.world == 1:
            return logits
        slices = [torch.empty_like(logits) for _ in range(self.world)]
        dist.all_gather(slices, logits, self.group)
        return torch.cat(slices, 1)[:, :self.cfg.vocab_size]

    @staticmethod
    def _times(h, w, name, mask):
        out = h @ w[name]
        if mask is not None and name + "_lora" in w:
            down, up = w[name + "_lora"]
            out = out + (h @ down * mask.repeat(1, down.shape[1] // mask.shape[1])) @ up
        return out

    def _reduce(self, x):
        if self.push and self.push.takes(x):
            self.push(x)
        elif self.world > 1:
            dist.all_reduce(x, group=self.group)
        return x

    def _store(self, kv, slots, *new):
        self.ops.store([pool.view(-1, *pool.shape[2:]) for pool in kv], slots, new)

    def _gqa(self, h, w, kv, pos, slots, attend, mask):
        K, D, eps = kv[0].shape[2], self.cfg.head_dim, self.cfg.rms_eps
        if w["qkv_bias"] is not None and mask is None and isinstance(w["qkv"], Int4Matrix):
            qkv = w["qkv"].plus(h, w["qkv_bias"])
        elif w["qkv_bias"] is None or mask is not None:
            qkv = self._times(h, w, "qkv", mask)
            qkv = qkv if w["qkv_bias"] is None else qkv + w["qkv_bias"]
        else:
            qkv = torch.addmm(w["qkv_bias"], h, w["qkv"])
        sizes = [self.heads * D, K * D, K * D]
        q, k, v, *gate = qkv.split(sizes + [self.heads * D] * (qkv.shape[1] > sum(sizes)), -1)
        q, k, v = (x.unflatten(1, (-1, D)) for x in (q, k, v))
        if "kn" in w and self.cfg.model_type == "minimax_m2":
            q, k = (x.unflatten(1, (-1, D)) for x in self._norm_whole(q.flatten(1), k.flatten(1), w))
        elif "kn" in w:
            q, k = self.ops.norm(q, w["qn"], eps), self.ops.norm(k, w["kn"], eps)
        near = "near" in w
        q, k = self.ops.rope(q, k, pos, near)
        self._store(kv, slots, k, v)
        if "sinks" in w:
            return attend(q, *kv, near, w["sinks"])
        out = attend(q, *kv, near) if near else attend(q, *kv)
        return out.flatten(1) * gate[0].sigmoid() if gate else out

    def _norm_whole(self, q, k, w):
        """Norms over all heads, of which this rank has some."""
        eps, parts = self.cfg.rms_eps, ((q, w["qn"]), (k, w["kn"]))
        if self.world == 1:
            return [self.ops.norm(x, weight, eps) for x, weight in parts]
        full = torch.promote_types(self.dtype, torch.float32)
        squares = torch.stack([x.to(full).pow(2).sum(-1) for x, _ in parts], 1)
        dist.all_reduce(squares, group=self.group)
        return [(x.to(full) * torch.rsqrt(s[:, None] / (len(weight) * self.world) + eps)).to(self.dtype) * weight
                for (x, weight), s in zip(parts, squares.unbind(1))]

    def _mla(self, h, w, kv, pos, slots, attend, mask):
        """Latent attention with the key/value up-projections absorbed into query and output,
        which turns it into multi-query attention over the cached latent vectors."""
        r, rope_dim = self.cfg.raw, self.cfg.head_dim
        if "qa" in w:
            q = self._times(self.ops.norm(self._times(h, w, "qa", mask), w["qn"], 1e-6), w, "q", mask)
        else:
            q = self._times(h, w, "q", mask)
        q, q_rope = q.unflatten(1, (self.heads, -1)).split([r["qk_nope_head_dim"], rope_dim], -1)
        latent, k_rope = self._times(h, w, "kva", mask)[:, None].split([r["kv_lora_rank"], rope_dim], -1)
        latent = self.ops.norm(latent, w["kvn"], 1e-6)
        q_rope, k_rope = self.ops.rope(q_rope, k_rope, pos)
        self._store(kv, slots, latent, k_rope)
        def per_head(x, m):
            return torch.bmm(x.transpose(0, 1), m).transpose(0, 1)

        adapted = mask is not None and "kvb_lora" in w
        if adapted:
            down, up_k, up_v = w["kvb_lora"]
            extra = (per_head(q, up_k) * mask[:, None]) @ down.T
        q = per_head(q, w["kb"])
        out = attend(((q + extra if adapted else q).contiguous(), q_rope), *kv)
        value = per_head(out, w["vb"].mT)
        return value + per_head(out @ down * mask[:, None], up_v.mT) if adapted else value

    SHARED = 1536  # tokens from which on it pays to share the choice of experts

    def _route(self, x, w):
        """Expert weights and indices, [N,k] each. Every rank needs all, but in large steps each works out a part."""
        n, each = len(x), -(-len(x) // self.world)
        if self.world == 1 or n < self.SHARED:
            return self._choose(x, w)
        mine = x[self.rank * each:(self.rank + 1) * each]
        gain, idx = self._choose(F.pad(mine, (0, 0, 0, each - len(mine))), w)
        both = torch.cat((gain, idx.to(gain.dtype)), 1)  # float32 is exact for such small numbers
        parts = [torch.empty_like(both) for _ in range(self.world)]
        dist.all_gather(parts, both, self.group)
        gain, idx = torch.cat(parts)[:n].chunk(2, 1)
        return gain, idx.long()

    def _choose(self, x, w):
        c = self.cfg.raw
        logits = F.linear(x.float(), w["router"], w.get("choice_bias"))
        v3 = "router_bias" in w
        norm = bool((v3 or self.cfg.model_type in ("qwen3_moe", "gpt_oss", "qwen2_moe", "qwen3_next", "qwen3_5_moe")) and c.get("norm_topk_prob"))
        if not v3 and c.get("topk_method") != "group_limited_greedy":
            return self.ops.choose(logits, c["num_experts_per_tok"], norm, c["routed_scaling_factor"])
        scores = logits.sigmoid() if v3 else logits.softmax(-1)
        choice = scores + w["router_bias"] if v3 else scores
        if v3 or c.get("topk_method") == "group_limited_greedy":
            groups = choice.view(len(x), c["n_group"], -1)
            rating = groups.topk(2, -1)[0].sum(-1) if v3 else groups.amax(-1)
            keep = torch.zeros_like(rating).scatter_(1, rating.topk(c["topk_group"], -1, sorted=False)[1], 1).bool()
            choice = groups.masked_fill(~keep[:, :, None], float("-inf")).view(len(x), -1)
        idx = choice.topk(c["num_experts_per_tok"], -1, sorted=False)[1]
        gain = scores.gather(1, idx)
        if norm:
            gain = gain / (gain.sum(-1, keepdim=True) + 1e-20)
        return gain * c["routed_scaling_factor"], idx


def forget_workspaces() -> None:
    """To be called once graphs are captured. torch keeps cuBLAS' workspace for each stream, and captures all graphs
    on the same one, so the next engine's would use what lies in the memory of these, and break when that is gone."""
    torch._C._cuda_clearCublasWorkspaces()


class StepGraphs:
    """CUDA graphs of the forward pass, for fixed numbers of rows R and tokens M.

    Replaying a captured graph costs one launch instead of a dozen per layer, which is what
    limits the speed of small steps: decoding, and decoding while a few new words are read. All are
    captured up front, so no request waits for one. Steps too large for any run without.
    Rows and tokens added to fill a graph read and write block 0, which is reserved.
    """

    # Room for this many tokens beyond one per row, in steps that also prefill.
    MIXED = (64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 1024, 1280)

    def __init__(self, model: Model, max_batch: int, max_len: int, ahead: int = 0):
        self.model, self.pool = model, None
        self.features = None  # what an EAGLE-3 layer needs of the last batch
        sizes = {(R, R) for i in range(8) for R in (min(max_batch, 1 << i), min(max_batch, 3 << i))}
        if not model.states:  # which treat rows of one token unlike others
            sizes |= {(R, R + n) for n in self.MIXED
                      for R in (16, 64, 96, max_batch + 32, 2 * max_batch) if R + n <= max_len}
        moe = model.cfg.is_moe(model.cfg.num_layers - 1)
        # Largest first: the others then fit in the memory it needed.
        if model.eagle:
            sizes |= {(n * max_batch // 2, n * max_batch // 2) for n in (3, 4, 6, 8)}  # guesses take rows
        sizes = sorted((s for s in sizes if not moe or s[1] <= model.ops.moe_graph_limit), key=lambda s: s[::-1], reverse=True)
        if model.eagle:  # one buffer for all graphs, which could not share memory if each kept its own
            self.features = torch.empty(sizes[0][1], len(model.eagle.taps) * model.cfg.hidden_size,
                                        device=model.device, dtype=model.dtype)
        gc.collect()
        gc.freeze()  # torch collects garbage before every capture; make that cheap
        group = model.group
        if model.world > 1:
            # Graphs need a communicator of their own: see NCCL_GRAPH_MIXING_SUPPORT in parallel.py.
            self._communicate(new_group(dist.get_process_group_ranks(group) if group else None))
        self.graphs = {s: self._capture(*s) for s in sizes}
        # The EAGLE-3 layer first reads what the last batch computed, up to 1 + ahead tokens to a row,
        # and then looks further one token at a time. One row more than sessions: see _pick.
        rows = sorted({min(max_batch, n << i) + 1 for i in range(8) for n in (1, 3)}, reverse=True) if model.eagle and model.eagle.model.ops.graphs else ()
        self.drafts = {R: self._capture_draft(R, R * (1 + ahead), ahead) for R in rows}
        self._communicate(group)
        self.model.final = None  # belongs to a graph
        forget_workspaces()

    def _communicate(self, group) -> None:
        for m in (self.model, self.model.eagle and self.model.eagle.model):
            if m:
                m.group = group

    @torch.inference_mode()
    def _capture(self, R: int, M: int):
        def ints(n, kind=torch.int32):
            return torch.zeros(n, dtype=kind, device=self.model.device)

        plan = self.model.ops.recorder(R, M)
        nothing = [torch.zeros(0, dtype=torch.int32)] * 5
        attend = plan(*_pad((R, M), self.model.block_size, *nothing)[3:])
        args = ints(M), ints(M), ints(M, torch.int64), ints(R)
        extra = tuple(ints(M) for _ in range(3 * self.model.cfg.directions + bool(self.model.adapters)))
        last, turn = args[3] if M > R else None, None
        if self.model.states:
            turn = self.model.turn = self.model.states.turn(torch.ones(R, dtype=torch.int32), torch.full((2, R), self.model.states.trash))
            args += turn.source, turn.target
        for _ in range(2):  # let lazily initialised kernels settle before recording
            self.model.forward(*args[:3], last, attend, *extra)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out, hidden = self.model.forward(*args[:3], last, attend, *extra)
            if self.features is not None:
                self.features[:M].copy_(hidden)
        self.pool = self.pool or g.pool()
        g.turn = turn  # whose tensors it reads each time
        draft = None
        if self.model.mtp:  # replayed right after the other, whose hidden states it reads
            following, draft = ints(R), torch.cuda.CUDAGraph()
            for _ in range(2):
                self.model.draft(hidden, args[0], following, *args[1:3], last, attend)
            torch.cuda.synchronize()
            with torch.cuda.graph(draft, pool=self.pool):
                guess = self.model.draft(hidden, args[0], following, *args[1:3], last, attend)
            draft = draft, following, guess
        return g, plan, args + extra, out, draft  # with states: args[4:6] are the cells

    @torch.inference_mode()
    def _capture_draft(self, R: int, M: int, depth: int):
        """Returns (graph, plan, inputs, guess) of every pass; each continues with what the one before made."""
        def ints(n, kind=torch.int64):
            return torch.zeros(n, dtype=kind, device=self.model.device)

        passes, eagle, guess, h = [], self.model.eagle, None, None
        nothing = [torch.zeros(0, dtype=torch.int32)] * 5
        every = torch.arange(R, device=self.model.device)
        for i in range(depth):
            size = (R, R) if i else (R, M)
            plan = eagle.model.ops.recorder(*size)
            attend = plan(*_pad(size, self.model.block_size, *nothing)[3:])
            args = ints(size[1], torch.int32), ints(size[1])
            if i:
                call = functools.partial(eagle.step, h, guess, *args, every, attend)
            else:
                args = ints(M), *args, ints(R), ints(M)
                call = functools.partial(lambda following, pos, slots, ends, source, attend: eagle.step(
                    self.features[source], following, pos, slots, ends, attend), *args, attend)
            for _ in range(2):
                call()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                guess, h = call()
            g.replay()  # the next pass is tried with these guesses, which have to be tokens
            passes.append((g, plan, (*args, every), guess))  # the graph reads that one too: keep it
        return passes

    def load(self, passes):
        """Loads the EAGLE-3 layer's passes. Returns what to replay: a graph, the following tokens it
        reads if it is the first, and the guesses it makes; None if the graphs are too small."""
        (source, following, pos, slots, lens, blocks), *later = passes
        r, m = len(lens), len(following)
        R = min((R for R, (first, *_) in self.drafts.items() if R > r and len(first[2][0]) - R >= m - r), default=None)
        if R is None or len(passes) > len(self.drafts[R]):
            return None
        out = []
        for i, (g, plan, args, guess) in enumerate(self.drafts[R][:len(passes)]):
            if i:
                pos, slots, blocks = later[i - 1]
                following, lens = pos, torch.ones(len(pos), dtype=torch.int32)
            size = R, len(args[0])
            following, pos, slots, lens, kv_len, blocks = _pad(size, self.model.block_size, following, pos, slots, lens, blocks)
            plan(lens, kv_len, blocks)
            inputs = (pos, slots) if i else (following, pos, slots, lens.cumsum(0) - 1, F.pad(source, (0, size[1] - m)))
            for buf, src in zip(args, inputs):
                buf.copy_(src.pin_memory(), non_blocking=True)
            out.append((g, args[0], guess))
        return out

    def _pick(self, r: int, m: int) -> tuple[int, int] | None:
        if r == m:
            return min((s for s in self.graphs if s[0] == s[1] and s[0] >= r), default=None)
        # Each padding row takes at least one token, and the last one all that are left over.
        fits = [s for s in self.graphs if s[0] > r and s[1] - s[0] >= m - r and s[1] > s[0]]
        return min(fits, key=lambda s: s[::-1], default=None)

    def prepare(self, tokens, pos, slots, lens, blocks, *extra, carry, cells=None):
        """Loads a batch. Returns the graph to replay, its output, which the next replay
        overwrites, and what drafting needs; None if no graph is large enough."""
        r = len(lens)
        size = self._pick(r, len(tokens))
        if size is None:
            return None
        g, plan, args, out, draft = self.graphs[size]
        tokens, pos, slots, lens, kv_len, blocks = _pad(size, self.model.block_size, tokens, pos, slots, lens, blocks)
        plan(lens, kv_len, blocks)
        extra = [F.pad(x, (0, size[1] - len(x))) for x in extra]
        cells = F.pad(cells, (0, size[0] - r), value=self.model.states.trash).long() if cells is not None else ()
        for buf, src in zip(args, (tokens, pos, slots, lens.cumsum(0).int() - 1, *cells, *extra)):
            buf.copy_(src.pin_memory(), non_blocking=True)
        if carry is not None:
            args[0].copy_(_fill(args[0], carry))
        return g, out[:r], draft


def _pad(size, block_size, tokens, pos, slots, lens, blocks):
    """Adds rows living in block 0. Returns the arguments with kv_len inserted before blocks."""
    R, M = size
    kv_len = pos[lens.cumsum(0) - 1] + 1
    rows, extra = R - len(lens), M - len(tokens)
    if rows:
        long = extra - rows + 1
        added = torch.tensor([1] * (rows - 1) + [long], dtype=torch.int32)
        lens, kv_len = torch.cat((lens, added)), torch.cat((kv_len, added))
        pos = torch.cat((pos, torch.zeros(rows - 1, dtype=pos.dtype), torch.arange(long, dtype=pos.dtype)))
        tokens, slots = F.pad(tokens, (0, extra)), F.pad(slots, (0, extra))
        blocks = F.pad(blocks, (0, rows - 1 + -(-long // block_size)))
    return tokens, pos, slots, lens, kv_len, blocks


def _fill(tokens, carry):
    """Tokens still being sampled when the batch was built are given as -1 - index into carry."""
    return torch.where(tokens < 0, carry[(-1 - tokens).clamp(min=0)].to(tokens.dtype), tokens)


def new_group(ranks=None):
    """A communicator of these ranks, which all have to call this; the others need not."""
    return dist.new_group(ranks, use_local_synchronization=ranks is not None)


class Runner:
    """One rank's model plus its CUDA graphs. Takes CPU tensors, returns device logits."""

    SWAP = 32  # blocks at a time, to need little memory on the GPU
    PIXELS = 4 << 20  # to encode at a time, likewise

    def __init__(self, model: Model, max_batch: int, cuda_graphs: bool, ahead: int = 0, host_bytes: int = 0):
        self.model = model
        pools = model.pools + (model.eagle.model.pools if model.eagle else [])
        self.host_slots = host_bytes // sum(p[:, 0].nbytes for p in pools)
        self.host = [(p, torch.empty(self.host_slots, len(p), *p.shape[2:], dtype=p.dtype, pin_memory=p.is_cuda))
                     for p in pools] if self.host_slots else []
        self.shelf = model.shelf = None  # where blocks go from there, see disk.py
        self.graphs = StepGraphs(model, max_batch, len(model.ops.table), ahead) if cuda_graphs and model.ops.graphs else None
        self.uploaded = torch.cuda.Event() if model.device.type == "cuda" else None
        self.computed = None  # what draft() needs of the last batch
        self.features = None  # and what speculate() does

    @torch.inference_mode()
    def run(self, inputs, carry=None, more=None):
        """inputs: tokens, pos, slots, lens, blocks; int32 but for the int64 slots; then what else forward()
        takes per token. Returns one row
        of logits per sequence, after its last token, usually before the GPU has computed them.
        more: places of further tokens to return logits for. If given, even if empty, model.final has
        the hidden states of all these rows, which graphs do not keep."""
        if self.uploaded:
            # FlashInfer stages its plans in one host buffer per wrapper. The previous batch may
            # still be running, but it has to be done reading that buffer.
            self.uploaded.synchronize()
        tokens, pos, slots, lens, blocks, *extra = inputs
        whole = extra.pop() if self.model.cfg.together else ()  # see ops.plan
        cells = extra.pop() if self.model.states else None  # [2, rows], see recurrent.py
        ends = lens.cumsum(0) - 1
        ready = self.graphs.prepare(tokens, pos, slots, lens, blocks, *extra, carry=carry, cells=cells) if self.graphs and more is None and not len(whole) else None
        if not ready:
            attend = self.model.ops.plan(lens, pos[ends] + 1, blocks, **({"whole": whole} if len(whole) else {}))
            if cells is not None:
                self.model.turn = self.model.states.turn(lens, cells)
            tokens, pos, slots, ends, *extra = (
                upload(x, self.model.device) for x in (tokens, pos, slots, ends, *extra))
            if carry is not None:
                tokens = _fill(tokens, carry)
        if self.uploaded:
            self.uploaded.record()
        if ready:
            ready[0].replay()
            self.computed, self.features = ready[2], self.graphs.features
            return ready[1]
        rows = ends if more is None or not len(more) else torch.cat((ends, upload(more, ends.device).to(ends.dtype)))
        logits, hidden = self.model.forward(tokens, pos, slots, rows, attend, *extra)
        self.computed, self.features = (hidden, tokens, pos, slots, ends, attend), hidden
        return logits

    @torch.inference_mode()
    def see(self, pictures) -> None:
        """Encodes pictures, given as (pixels, places), and puts the results there. Those of one size are done together, and all if the
        encoder can."""
        m, groups, sizes = self.model, [], {}
        for pixels, at in pictures:
            encoder = m.ear if pixels.ndim == 2 else m.encoder
            packs = getattr(encoder, "packs", False)
            key = (packs, pixels.ndim if packs else pixels.shape)
            if key not in sizes or sizes[key][1] + pixels.size > self.PIXELS * 3:
                sizes[key] = [[], 0]
                groups.append((encoder, packs, sizes[key][0]))
            sizes[key][0].append((pixels, at))
            sizes[key][1] += pixels.size
        for encoder, packs, some in groups:
            pixels, at = zip(*some)
            if packs:  # one copy to the GPU for all
                flat = upload(np.concatenate([x.reshape(-1) for x in pixels]), m.device).split([x.size for x in pixels])
                out = encoder(m.vision, [x.view(y.shape) for x, y in zip(flat, pixels)], m.embed)
            else:
                out = encoder(m.vision, upload(np.stack(pixels), m.device), m.embed).flatten(0, 1)
            m.seen.index_copy_(0, upload([p for places in at for p in places], m.device), F.pad(out, (0, m.seen.shape[1] - out.shape[-1])))

    def fetch(self, ticket: int, pairs) -> None:
        """Starts to read blocks from disk into host memory, given as (slot, name)."""
        self.shelf.read(ticket, pairs)

    @torch.inference_mode()
    def swap(self, saves, loads, names=()) -> None:
        """Copies blocks to and from host memory, given as pairs (block, slot). Returns at once: the
        copies take their turn among the steps queued on the GPU. names: under which to keep the saved
        ones on disk as well, or None."""
        if self.shelf:
            self.shelf.settle(slot for _, slot in saves)
        queue = self.model.device.type == "cuda"  # others may take such copies out of turn
        for pairs, back in ((saves, False), (loads, True)):
            for i in range(0, len(pairs), self.SWAP):
                blocks, slots = zip(*pairs[i:i + self.SWAP])
                at = upload(blocks, self.model.device)
                starts = [j for j in range(len(slots)) if not j or slots[j] != slots[j - 1] + 1]
                runs = [(a, b, slots[a]) for a, b in zip(starts, starts[1:] + [len(slots)])]  # copied in one go
                for pool, host in self.host:
                    if back:
                        part = torch.empty((len(slots), *host.shape[1:]), dtype=pool.dtype, device=pool.device)
                        for a, b, to in runs:
                            part[a:b].copy_(host[to:to + b - a], non_blocking=queue)
                        pool.index_copy_(1, at, part.transpose(0, 1))
                    else:
                        part = pool.index_select(1, at).transpose(0, 1).contiguous()
                        for a, b, to in runs:
                            host[to:to + b - a].copy_(part[a:b], non_blocking=queue)
        if self.shelf:
            self.shelf.mark()
            self.shelf.write((slot, name) for (_, slot), name in zip(saves, names))

    @torch.inference_mode()
    def draft(self, following):
        """Given the token after each row of the batch that ran last, predicts the one after that."""
        if len(self.computed) > 3:
            hidden, tokens, *layout = self.computed
            return self.model.draft(hidden, tokens, following, *layout)
        graph, buffer, guess = self.computed
        buffer[:len(following)].copy_(following)
        graph.replay()
        return guess[:len(following)]


    @torch.inference_mode()
    def speculate(self, passes, rows: int):
        """Has the EAGLE-3 layer catch up with the batch that ran last, then look ahead. The first pass
        is (source, following, pos, slots, lens, blocks), with source the tokens' places in that batch;
        its first ``rows`` rows and those of every later pass, (pos, slots, blocks) with one token to
        a row, continue with their guess. Returns the guesses, [rows, passes]; there may be fewer rows
        in later passes, for which the rest is meaningless."""
        if self.graphs and (loaded := self.graphs.load(passes)):
            for g, *_ in loaded:
                g.replay()
            return torch.stack([guess[:rows] for *_, guess in loaded], 1)
        eagle, D = self.model.eagle, self.model.device
        ops = eagle.model.ops
        (source, following, pos, slots, lens, blocks), *later = passes
        ends = lens.cumsum(0) - 1
        attend = ops.plan(lens, pos[ends] + 1, blocks)
        ends = upload(ends, D)
        guess, h = eagle.step(self.features[upload(source, D)], upload(following, D), upload(pos, D), upload(slots, D), ends, attend)
        out = guess.new_zeros(rows, len(passes))
        out[:, 0] = guess[:rows]
        for i, (pos, slots, blocks) in enumerate(later, 1):
            n = len(pos)
            attend = ops.plan(torch.ones(n, dtype=torch.int32), pos + 1, blocks, i)
            every = torch.arange(n, device=D)
            guess, h = eagle.step(h[:n], guess[:n], upload(pos, D), upload(slots, D), every, attend)
            out[:n, i] = guess
        return out


    @torch.inference_mode()
    def follow(self, source, following, pos, slots, lens, blocks) -> None:
        """Prepares the EAGLE-3 layer to read the batch about to run right after it, without guessing
        further. Like all plans it has to be uploaded before the batch, see run()."""
        if self.uploaded:
            self.uploaded.synchronize()
        self.following = self.graphs and self.graphs.load([(source, following, pos, slots, lens, blocks)])
        if not self.following:
            D, ends = self.model.device, lens.cumsum(0) - 1
            attend = self.model.eagle.model.ops.plan(lens, pos[ends] + 1, blocks, 1)
            self.following = [upload(x, D) for x in (source, following, pos, slots, ends)] + [attend]

    @torch.inference_mode()
    def followed(self, ids) -> None:
        """Runs that, once the last tokens are known; they are given as -1 - index into ids."""
        if len(self.following) == 1:
            (g, following, _), = self.following
            following.copy_(_fill(following, ids))
            g.replay()
        else:
            source, following, *rest = self.following
            self.model.eagle.step(self.features[source], _fill(following, ids), *rest)


def read_config(path: str) -> ModelConfig:
    with open(os.path.join(path, "config.json")) as f:
        return ModelConfig.from_hf(json.load(f))


def canonical(name: str) -> str:
    """Models that see images have their parts under other names, which differ even between versions of one program."""
    name = name.removeprefix("thinker.")  # the part of Qwen's Omni models that answers in text
    for theirs, ours in (("model.audio_tower.", "audio_tower."), ("language_model.model.model.", "model."), ("model.language_model.", "model."), ("language_model.model.", "model."), ("language_model.lm_head.", "lm_head."), ("model.vision_tower.", "vision_tower."), ("model.multi_modal_projector.", "multi_modal_projector."),
                         ("model.visual.", "visual.")):
        if name.startswith(theirs):
            name = ours + name[len(theirs):]
            break
    if ".block_sparse_moe." in name:  # MiniMax
        name = re.sub(r"\.w([123])\.", lambda m: {"1": ".gate_proj.", "2": ".down_proj.", "3": ".up_proj."}[m[1]], name.replace(".block_sparse_moe.", ".mlp."))
    if ".mlp.shared_expert." in name:  # Qwen, which has just one
        name = name.replace(".mlp.shared_expert.", ".mlp.shared_experts.")
    return name.replace(".mlp.e_score", ".mlp.gate.e_score").replace(".mlp.router.", ".mlp.gate.")


def experts_in(name: str, shape) -> list | None:
    """Of a tensor with a matrix of every expert, as newer models have: the names of these, and for each which expert it is,
    and which of its rows. None if it is not such a tensor."""
    root, _, leaf = name.rpartition(".")
    if not root.endswith(".mlp.experts") or leaf not in ("gate_up_proj", "down_proj"):
        return None
    if leaf == "down_proj":
        return [(f"{root}.{e}.down_proj.weight", e, slice(None)) for e in range(shape[0])]
    half = shape[1] // 2
    return [(f"{root}.{e}.{part}_proj.weight", e, rows) for e in range(shape[0]) for part, rows in (("gate", slice(half)), ("up", slice(half, None)))]


PIECE, READERS = 4 << 20, 4  # bytes in a read ahead, and how many a process has under way


def places(path: str) -> dict:
    """Of the tensors in a .safetensors file: the first byte, the one after the last, and the number of rows."""
    with open(path, "rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        about = json.loads(f.read(size))
    return {name: (*(8 + size + at for at in x["data_offsets"]), (x["shape"] or [1])[0]) for name, x in about.items() if name != "__metadata__"}


class Checkpoint:
    """Reads tensors when asked for them, so that host memory never holds the whole model."""

    def __init__(self, path: str):
        from safetensors import safe_open

        files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        self.files = {}  # tensor name -> open file, and its name there
        self.paths, self.places = {}, {}  # id of an open file -> its path; path -> where each tensor is in it
        for file in files:
            f = safe_open(file, framework="pt")
            self.paths[id(f)] = file
            self.files.update({canonical(name): (f, name) for name in f.keys()})
        self.parts = {}  # name -> open file, the tensor's name there, the expert, its rows, and whether these are columns
        for name in [n for n in self.files if n.endswith(".mlp.experts.gate_up_proj") and n + "_bias" not in self.files]:  # gpt-oss reads them whole
            both = name, name.replace("gate_up_proj", "down_proj")
            shapes = [self.files[n][0].get_slice(self.files[n][1]).get_shape() for n in both]
            turned = shapes[0][2] == 2 * shapes[1][1] and shapes[0][1] == shapes[1][2]
            for n, (count, a, b) in zip(both, shapes):
                f, there = self.files.pop(n)
                self.parts.update({ours: (f, there, e, rows, turned) for ours, e, rows in experts_in(n, (count, b, a) if turned else (count, a, b))})
        if "embed_tokens.weight" in self.files:  # saved without its head, as models for embeddings are
            self.files = {name if name.startswith("lm_head.") else f"model.{name}": at for name, at in self.files.items()}

    def get(self, name: str):
        if name in self.parts:
            f, there, e, rows, turned = self.parts[name]
            part = f.get_slice(there)
            return part[e, :, rows].T.contiguous() if turned else part[e, rows]
        f, name = self.files.get(name, (None, name))
        return None if f is None else f.get_tensor(name)

    def soon(self, names: dict, rank: int = 0, world: int = 1) -> None:
        """Brings tensors that get will be asked for into the system's cache, with several reads at once. get itself reads
        page by page, which takes minutes for thousands of small parts on storage behind a network.
        names: tensor -> the dimension it will be split in, or None. Of rows only this rank's are read."""
        spans = []
        for name, side in (names | {name + "_scale_inv": None for name in names}).items():
            f, there, *part = self.parts.get(name) or self.files.get(name) or (None, name)
            if f is None:
                continue  # stored in some other form; get reads that without help
            path = self.paths[id(f)]
            if path not in self.places:
                self.places[path] = places(path)
            start, end, rows = self.places[path][there]
            if part:  # a matrix of every expert
                size = (end - start) // rows
                start += part[0] * size
                end = start + size
            elif side == 0:
                size = (end - start) // rows * -(-rows // world)
                start, end = min(end, start + rank * size), min(end, start + (rank + 1) * size)
            spans += [(path, at, min(PIECE, end - at)) for at in range(start, end, PIECE)]
        spans = list(dict.fromkeys(spans))
        first = len(spans) * rank // world  # where ranks need the same, each begins with something else
        files = {path: open(path, "rb", buffering=0) for path in {s[0] for s in spans}}
        try:
            with ThreadPoolExecutor(READERS) as pool:
                for _ in pool.map(lambda s: len(os.pread(files[s[0]].fileno(), s[2], s[1])), spans[first:] + spans[:first]):
                    pass
        finally:
            for file in files.values():
                file.close()

    def about(self, name: str):
        """(shape, dtype) without reading it."""
        if name in self.parts:
            t = self.get(name)
            return tuple(t.shape), t.dtype
        f, name = self.files.get(name, (None, name))
        if f is None:
            return None
        part = f.get_slice(name)
        return tuple(part.get_shape()), part[:0].dtype


class RandomWeights(dict):
    """Weights with the right shapes and meaningless values, for performance work."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.noise = torch.randn(1 << 20, generator=torch.Generator().manual_seed(0)) * 0.02

    def get(self, name, default=None):
        shape = shape_of(self.cfg, name)
        if shape is None:
            return default
        n = math.prod(shape)
        t = self.noise.repeat(-(-n // len(self.noise)))[:n].view(shape)
        return t if len(shape) > 1 or name.endswith(".bias") else torch.ones(shape)


def shape_of(c: ModelConfig, name: str) -> tuple | None:
    """The shape of a tensor of a model, by the names that DeepSeek's have."""
    r = c.raw
    H, D, K = c.hidden_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim
    if c.mla:
        q = c.num_heads * (r["qk_nope_head_dim"] + c.head_dim)
        up = c.num_heads * (r["qk_nope_head_dim"] + r["v_head_dim"])
        attn = {"q_proj.weight": (q, H), "q_a_proj.weight": (r["q_lora_rank"], H),
                "q_a_layernorm.weight": (r["q_lora_rank"],), "q_b_proj.weight": (q, r["q_lora_rank"]),
                "kv_a_proj_with_mqa.weight": (r["kv_lora_rank"] + c.head_dim, H),
                "kv_a_layernorm.weight": (r["kv_lora_rank"],), "kv_b_proj.weight": (up, r["kv_lora_rank"]),
                "o_proj.weight": (H, c.num_heads * r["v_head_dim"])}
    else:
        attn = {"q_proj.weight": (D, H), "k_proj.weight": (K, H), "v_proj.weight": (K, H),
                "o_proj.weight": (H, D), "q_norm.weight": (c.head_dim,), "k_norm.weight": (c.head_dim,)}
        if c.states:
            attn["q_proj.weight"] = (2 * D, H)
        if c.model_type in ("qwen2", "qwen2_moe", "mimo") or r.get("attention_bias") and c.model_type.startswith("glm4"):
            attn |= {"q_proj.bias": (D,), "k_proj.bias": (K,), "v_proj.bias": (K,)}
        if c.model_type == "minimax_m2":
            attn |= {"q_norm.weight": (D,), "k_norm.weight": (K,)}
        if c.model_type == "gpt_oss":
            attn |= {"sinks": (c.num_heads,), "q_proj.bias": (D,), "k_proj.bias": (K,), "v_proj.bias": (K,), "o_proj.bias": (H,)}
        attn["qkv_proj.weight"] = (D + 2 * K, H)
    if "linear_attn." in name:
        keys, values = r["linear_num_key_heads"], r["linear_num_value_heads"]
        k, v = keys * r["linear_key_head_dim"], values * r["linear_value_head_dim"]
        return {"in_proj_qkvz.weight": (2 * k + 2 * v, H), "in_proj_ba.weight": (2 * values, H), "in_proj_qkv.weight": None if c.model_type == "qwen3_next" else (2 * k + v, H),
                "in_proj_z.weight": (v, H), "in_proj_b.weight": (values, H), "in_proj_a.weight": (values, H), "conv1d.weight": (2 * k + v, 1, r["linear_conv_kernel_dim"]),
                "A_log": (values,), "dt_bias": (values,), "norm.weight": (r["linear_value_head_dim"],), "out_proj.weight": (H, v)}[name.split("linear_attn.")[1]]
    if name.endswith("shared_expert_gate.weight"):
        return (1, H) if "shared_width" in r else None
    if name == "score.weight":
        return (len(c.labels), H)
    leaf = name.split("self_attn.")
    if len(leaf) == 2:
        return attn.get(leaf[1])
    if "embed_tokens" in name or "lm_head" in name:
        return (c.vocab_size, H)
    if "norm" in name:
        return (H,)
    if "mlp.gate." in name:
        return (r["n_routed_experts"], H) if name.endswith("weight") else (r["n_routed_experts"],)
    if name.endswith(("eh_proj.weight", "input_proj.weight")):
        return (H, 2 * H)
    width = c.intermediate_size
    if c.model_type == "gpt_oss":
        E = r["n_routed_experts"]
        return {"gate_up_proj": (E, H, 2 * width), "down_proj": (E, width, H), "gate_up_proj_bias": (E, 2 * width),
                "down_proj_bias": (E, H)}.get(name.rsplit(".", 1)[1])
    if "shared_experts" in name:
        width = r.get("shared_width") or r["moe_intermediate_size"] * r["n_shared_experts"]
    elif re.search(r"experts\.\d", name):
        width = r["moe_intermediate_size"]
    if "gate_up_proj" in name:
        width *= 2
    return (H, width) if "down_proj" in name else (width, H)
