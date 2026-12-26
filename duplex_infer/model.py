"""Decoder-only transformers over a paged KV pool.

Families: Qwen2, Qwen3, Llama, MiMo (grouped-query attention) and DeepSeek-V2/V3 (multi-head latent
attention + mixture of experts). With ``world > 1`` each rank holds a slice of the heads and of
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
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import experts as placing
from .eagle import Eagle
from .ops import make_ops, upload
from .quant import Fp8, Int4, Int4Experts, Int4Matrix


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

    @classmethod
    def from_hf(cls, c: dict) -> "ModelConfig":
        kind = c["model_type"]
        if kind not in ("qwen2", "qwen3", "qwen3_moe", "llama", "mimo", "deepseek_v2", "deepseek_v3"):
            raise ValueError(f"unsupported model_type {kind!r}")
        rope = dict(c.get("rope_parameters") or c.get("rope_scaling") or {})
        rope["rope_type"] = rope.get("rope_type", rope.get("type", "default"))
        if rope["rope_type"] not in ("default", "yarn", "llama3"):
            raise ValueError(f"unsupported rope scaling: {rope}")
        if c.get("use_sliding_window"):
            raise ValueError("sliding window attention is not supported")
        if kind == "qwen3_moe":  # under the names that DeepSeek uses
            c = {**c, "n_routed_experts": c.get("num_experts") or c.get("num_local_experts") or 0, "n_shared_experts": 0, "routed_scaling_factor": 1.0}
        mla = kind.startswith("deepseek")
        return cls(
            model_type=kind,
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=1 if mla else c.get("num_key_value_heads", c["num_attention_heads"]),
            head_dim=c["qk_rope_head_dim"] if mla
            else c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            rms_eps=c["rms_norm_eps"],
            rope_theta=c.get("rope_theta") or rope.get("rope_theta", 10000.0),
            rope=rope,
            max_position=c["max_position_embeddings"],
            tie_embeddings=c.get("tie_word_embeddings", False),
            raw=c,
        )

    @property
    def mla(self) -> bool:
        return self.model_type.startswith("deepseek")

    @property
    def mtp(self) -> bool:
        """Whether checkpoints have a layer that predicts the token after next."""
        return self.model_type in ("mimo", "deepseek_v3") and bool(self.raw.get("num_nextn_predict_layers"))

    def is_moe(self, layer: int) -> bool:
        r = self.raw
        if self.model_type == "qwen3_moe":
            return r["n_routed_experts"] > 0 and layer not in (r.get("mlp_only_layers") or ()) and (layer + 1) % r.get("decoder_sparse_step", 1) == 0
        return self.mla and layer >= r["first_k_dense_replace"]

    def kv_shapes(self, world: int = 1) -> tuple[tuple[int, int], tuple[int, int]]:
        """Per-token cache shapes (heads, dim): keys and values, or for MLA the latent vector and
        the rotary part of the key."""
        if self.mla:
            return (1, self.raw["kv_lora_rank"]), (1, self.head_dim)
        shape = (self.num_kv_heads // world, self.head_dim)
        return shape, shape


def _mscale(factor: float, m: float = 1.0) -> float:
    return 0.1 * m * math.log(factor) + 1.0 if factor > 1 else 1.0


def rope_frequencies(c: ModelConfig) -> tuple[torch.Tensor, float]:
    """Inverse frequencies and the multiplier applied to cos/sin."""
    r, dim = c.rope, c.head_dim
    inv = 1.0 / c.rope_theta ** (torch.arange(0, dim, 2).float() / dim)
    if r["rope_type"] == "default":
        return inv, 1.0
    factor, orig = r["factor"], r["original_max_position_embeddings"]
    if r["rope_type"] == "llama3":
        wave = 2 * math.pi / inv
        lo, hi = r["low_freq_factor"], r["high_freq_factor"]
        blend = ((orig / wave - lo) / (hi - lo)).clamp(0, 1)
        return inv * (blend + (1 - blend) / factor), 1.0

    def dim_for(rotations):
        return dim * math.log(orig / (rotations * 2 * math.pi)) / (2 * math.log(c.rope_theta))

    lo = max(math.floor(dim_for(r.get("beta_fast") or 32)), 0)
    hi = min(math.ceil(dim_for(r.get("beta_slow") or 1)), dim - 1)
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
                 draft_model: str | None = None, spare_experts: int | None = None, group=None):
        self.cfg, self.block_size, self.world = cfg, block_size, world
        self.push = None  # a faster way to sum over them, see push.py
        self.group = group  # of ranks to communicate with; None is torch's default group
        self.device, self.dtype = torch.device(device), dtype
        if cfg.num_heads % world or (not cfg.mla and cfg.num_kv_heads % world):
            raise ValueError(f"cannot split {cfg.num_heads}/{cfg.num_kv_heads} heads over {world} GPUs")
        self.heads = cfg.num_heads // world
        stored = cfg.raw.get("quantization_config") or {}
        kind = stored.get("quant_method")
        if kind not in (None, "fp8", "awq", "gptq") or kind in ("awq", "gptq") and stored.get("bits") != 4:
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

        def put(*parts, dtype=dtype):
            return (torch.cat(parts) if len(parts) > 1 else parts[0]).to(self.device, dtype).contiguous()

        def matrix(*parts):
            """Projections that share an input become one, which saves kernel launches. Stored as
            [in, out], the layout with the faster matrix product."""
            if isinstance(parts[0], Int4):
                return Int4Matrix(Int4.cat(parts), self.device, dtype, keep_unpacked)
            return put(*parts).T.contiguous()

        def layer_matrix(*parts):
            if quantize and not isinstance(parts[0], Int4):
                parts = [Int4.quantize(x.to(self.device)) for x in parts]
            return matrix(*parts)

        self.embed = put(get("model.embed_tokens.weight"))
        self.final_norm = put(get("model.norm.weight"))
        if world > 1:  # each rank scores a slice of the vocabulary; slices are padded to equal size
            head = get("model.embed_tokens.weight" if cfg.tie_embeddings else "lm_head.weight", 0)
            self.head = matrix(F.pad(head, (0, 0, 0, -(-cfg.vocab_size // world) - len(head))))
        else:
            self.head = self.embed.T if cfg.tie_embeddings else matrix(get("lm_head.weight"))
        self.layers = [self._layer(i, f"model.layers.{i}.", get, put, layer_matrix) for i in range(cfg.num_layers)]
        self.mtp = self._mtp(get, put, matrix) if mtp else None
        self.eagle = None
        self.make_cache(cfg.num_layers + mtp, num_blocks, max_len)
        if draft_model:
            self.eagle = Eagle(draft_model, self, put, matrix, get, num_blocks, max_len)

    def make_cache(self, layers: int, num_blocks: int, max_len: int) -> None:
        """Allocates the KV pools and sets up what reads them."""
        cfg, block_size, dtype = self.cfg, self.block_size, self.dtype
        ks, vs = cfg.kv_shapes(self.world)
        self.pools = [torch.zeros((layers, num_blocks, block_size, *s), device=self.device, dtype=dtype) for s in (ks, vs)]
        self.kv = list(zip(*self.pools))  # per layer
        inv, scale = rope_frequencies(cfg)
        ang = torch.outer(torch.arange(max_len).float(), inv)
        attn_scale = None
        if cfg.mla:
            attn_scale = (cfg.raw["qk_nope_head_dim"] + cfg.head_dim) ** -0.5
            if cfg.rope["rope_type"] != "default" and cfg.rope.get("mscale_all_dim"):
                attn_scale *= _mscale(cfg.rope["factor"], cfg.rope["mscale_all_dim"]) ** 2
        self.ops = make_ops(self.heads, ks[0], (ks[1], vs[1]), cfg.mla, attn_scale, block_size,
                            -(-max_len // block_size), ang.cos() * scale, ang.sin() * scale, dtype, self.device)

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

    def _layer(self, i, p, get, put, matrix) -> dict:
        c = self.cfg
        a, m = p + "self_attn.", p + "mlp."
        w = {"norm1": put(get(p + "input_layernorm.weight")),
             "norm2": put(get(p + "post_attention_layernorm.weight")),
             "o": matrix(get(a + "o_proj.weight", 1))}
        if c.mla:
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
            pair = self.adapters and self.adapters.pair(i, "kvb", self.rank, self.world)
            if pair:
                down, up = put(pair[0]), put(pair[1].T.contiguous()).unflatten(0, (self.heads, -1))
                w["kvb_lora"] = down, *(x.contiguous() for x in up.split([r["qk_nope_head_dim"], r["v_head_dim"]], 1))
        else:
            w["qkv"] = matrix(*(get(f"{a}{x}_proj.weight", 0) for x in "qkv"))
            bias = [get(f"{a}{x}_proj.bias", 0, optional=True) for x in "qkv"]
            w["qkv_bias"] = put(*bias) if bias[0] is not None else None
            if c.model_type in ("qwen3", "qwen3_moe") and i < c.num_layers:
                w["qn"], w["kn"] = put(get(a + "q_norm.weight")), put(get(a + "k_norm.weight"))
        if not c.is_moe(i):
            w["gate_up"] = matrix(get(m + "gate_proj.weight", 0), get(m + "up_proj.weight", 0))
            w["down"] = matrix(get(m + "down_proj.weight", 1))
            return self._adapt(w, i, put, gate_up="gate_up", down="down")
        w["router"] = put(get(m + "gate.weight"), dtype=torch.float32)
        if c.model_type == "deepseek_v3":
            w["router_bias"] = put(get(m + "gate.e_score_correction_bias"), dtype=torch.float32)
        shared = {}
        if c.raw["n_shared_experts"]:
            s = m + "shared_experts."
            w["gate_up"] = matrix(get(s + "gate_proj.weight", 0), get(s + "up_proj.weight", 0))
            w["down"] = matrix(get(s + "down_proj.weight", 1))
            shared = {"gate_up": "shared_gate_up", "down": "shared_down"}
        n, sides, part = range(c.raw["n_routed_experts"]), (0, 1), (self.rank, self.world)
        if self.expert_parallel:  # some experts, whole, rather than a part of each
            n, sides, part = n[self.rank::self.world], (None, None), (0, 1)
            if self.spare_experts is not None:
                placement = self.placements[i] = placing.spread(c.raw["n_routed_experts"], self.world, self.spare_experts)
                n = placement[self.rank]
                w["experts_at"] = placing.table(placement, self.rank, c.raw["n_routed_experts"]).to(self.device)
                w["experts_load"] = torch.zeros(c.raw["n_routed_experts"], device=self.device)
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
        return self._adapt(w, i, put, **shared)

    def _fp8(self, x) -> Fp8:
        if isinstance(x, Fp8):
            return x
        return Fp8.quantize((x.dense() if isinstance(x, Int4) else x).to(self.device))

    def _adapt(self, w, i, put, **mlp) -> dict:
        """Adds the LoRA factors of the layer's matrices."""
        attention = {"q": "qb" if "qa" in w else "q", "qa": "qa", "kva": "kva"} if self.cfg.mla else {"qkv": "qkv"}
        for name, theirs in ({**attention, "o": "o", **mlp} if self.adapters else {}).items():
            pair = self.adapters.pair(i, theirs, self.rank, self.world)
            if pair:
                w[name + "_lora"] = put(pair[0]), put(pair[1])
        return w

    @staticmethod
    def kv_bytes_per_block(cfg: ModelConfig, block_size: int, dtype, world: int = 1, extra: ModelConfig | None = None) -> int:
        """extra: the model that a further layer, for drafting, is shaped like."""
        shapes = [cfg] * cfg.num_layers + [extra] * (extra is not None)
        per_token = sum(s[0] * s[1] for c in shapes for s in c.kv_shapes(world))
        return block_size * per_token * torch.empty((), dtype=dtype).element_size()

    @torch.inference_mode()
    def forward(self, tokens, pos, slots, last, attend, adapter=None):
        """tokens/pos/slots: [M], see ops.py for the layout, or [M, H] what stands for the tokens; slots are the flat pool positions the
        new keys are written to; adapter: LoRA choice per token, if any are loaded. Returns logits for
        the tokens at ``last`` (all, if None), and of all tokens what a layer that drafts needs.

        Stale keys left behind by a rollback sit beyond every reader's kv_len, so nobody sees them.
        """
        mask = None if adapter is None else self.masks[adapter]
        x = tokens if tokens.is_floating_point() else F.embedding(tokens, self.embed)
        h = self.ops.norm(x, self.layers[0]["norm1"], self.cfg.rms_eps)
        norms = [w["norm1"] for w in self.layers[1:]] + [self.final_norm]
        taps, seen = self.eagle.taps if self.eagle else (), []
        for i, (w, kv, following) in enumerate(zip(self.layers, self.kv, norms)):
            if i in taps:
                seen.append(x.clone())  # x is updated in place
            h, x = self._decoder(h, x, w, kv, following, pos, slots, attend, mask)
        if seen:
            return self._logits(h if last is None else h[last]), torch.cat(seen, 1)
        # MiMo's MTP layer was trained on hidden states from before the last norm, DeepSeek's after it.
        return self._logits(h if last is None else h[last]), x if self.cfg.model_type == "mimo" else h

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
        h = self._reduce(self._times(attention(h, w, kv, pos, slots, attend, mask).flatten(1), w, "o", mask))
        h, x = ops.add_norm(h, x, w["norm2"], eps)
        out = self._times(ops.glu(self._times(h, w, "gate_up", mask)), w, "down", mask) if "down" in w else 0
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
            out = out + ops.experts(h, gain, idx, w["experts_gate_up"], w["experts_down"], lora)
        return ops.add_norm(self._reduce(out), x, following, eps)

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

    @staticmethod
    def _store(kv, slots, *new):
        for pool, x in zip(kv, new):
            pool.view(-1, *pool.shape[2:]).index_copy_(0, slots, x)

    def _gqa(self, h, w, kv, pos, slots, attend, mask):
        K, D, eps = kv[0].shape[2], self.cfg.head_dim, self.cfg.rms_eps
        if w["qkv_bias"] is None or mask is not None or isinstance(w["qkv"], Int4Matrix):
            qkv = self._times(h, w, "qkv", mask)
            qkv = qkv if w["qkv_bias"] is None else qkv + w["qkv_bias"]
        else:
            qkv = torch.addmm(w["qkv_bias"], h, w["qkv"])
        q, k, v = (x.unflatten(1, (-1, D)) for x in qkv.split([self.heads * D, K * D, K * D], -1))
        if "kn" in w:
            q, k = self.ops.norm(q, w["qn"], eps), self.ops.norm(k, w["kn"], eps)
        q, k = self.ops.rope(q, k, pos)
        self._store(kv, slots, k, v)
        return attend(q, *kv)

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

    def _route(self, x, w):
        """Expert weights and indices, [N,k] each."""
        c = self.cfg.raw
        logits = F.linear(x.float(), w["router"])
        v3 = "router_bias" in w
        norm = bool((v3 or self.cfg.model_type == "qwen3_moe") and c.get("norm_topk_prob"))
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
        adapter = (ints(M),) if self.model.adapters else ()
        last = args[3] if M > R else None
        for _ in range(2):  # let lazily initialised kernels settle before recording
            self.model.forward(*args[:3], last, attend, *adapter)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out, hidden = self.model.forward(*args[:3], last, attend, *adapter)
            if self.features is not None:
                self.features[:M].copy_(hidden)
        self.pool = self.pool or g.pool()
        draft = None
        if self.model.mtp:  # replayed right after the other, whose hidden states it reads
            following, draft = ints(R), torch.cuda.CUDAGraph()
            for _ in range(2):
                self.model.draft(hidden, args[0], following, *args[1:3], last, attend)
            torch.cuda.synchronize()
            with torch.cuda.graph(draft, pool=self.pool):
                guess = self.model.draft(hidden, args[0], following, *args[1:3], last, attend)
            draft = draft, following, guess
        return g, plan, args + adapter, out, draft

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

    def prepare(self, tokens, pos, slots, lens, blocks, *adapter, carry):
        """Loads a batch. Returns the graph to replay, its output, which the next replay
        overwrites, and what drafting needs; None if no graph is large enough."""
        r = len(lens)
        size = self._pick(r, len(tokens))
        if size is None:
            return None
        g, plan, args, out, draft = self.graphs[size]
        tokens, pos, slots, lens, kv_len, blocks = _pad(size, self.model.block_size, tokens, pos, slots, lens, blocks)
        plan(lens, kv_len, blocks)
        adapter = [F.pad(x, (0, size[1] - len(x))) for x in adapter]
        for buf, src in zip(args, (tokens, pos, slots, lens.cumsum(0).int() - 1, *adapter)):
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

    def __init__(self, model: Model, max_batch: int, cuda_graphs: bool, ahead: int = 0, host_bytes: int = 0):
        self.model = model
        pools = model.pools + (model.eagle.model.pools if model.eagle else [])
        self.host_slots = host_bytes // sum(p[:, 0].nbytes for p in pools)
        self.host = [(p, torch.empty(self.host_slots, len(p), *p.shape[2:], dtype=p.dtype, pin_memory=p.is_cuda))
                     for p in pools] if self.host_slots else []
        self.graphs = StepGraphs(model, max_batch, len(model.ops.table), ahead) if cuda_graphs and model.ops.graphs else None
        self.uploaded = torch.cuda.Event() if model.device.type == "cuda" else None
        self.computed = None  # what draft() needs of the last batch
        self.features = None  # and what speculate() does

    @torch.inference_mode()
    def run(self, inputs, carry=None):
        """inputs: tokens, pos, slots, lens, blocks; int32 but for the int64 slots; with
        LoRA also the adapter of each token. Returns one row
        of logits per sequence, after its last token, usually before the GPU has computed them."""
        if self.uploaded:
            # FlashInfer stages its plans in one host buffer per wrapper. The previous batch may
            # still be running, but it has to be done reading that buffer.
            self.uploaded.synchronize()
        tokens, pos, slots, lens, blocks, *adapter = inputs
        ends = lens.cumsum(0) - 1
        ready = self.graphs.prepare(*inputs, carry=carry) if self.graphs else None
        if not ready:
            attend = self.model.ops.plan(lens, pos[ends] + 1, blocks)
            tokens, pos, slots, ends, *adapter = (
                upload(x, self.model.device) for x in (tokens, pos, slots, ends, *adapter))
            if carry is not None:
                tokens = _fill(tokens, carry)
        if self.uploaded:
            self.uploaded.record()
        if ready:
            ready[0].replay()
            self.computed, self.features = ready[2], self.graphs.features
            return ready[1]
        logits, hidden = self.model.forward(tokens, pos, slots, ends, attend, *adapter)
        self.computed, self.features = (hidden, tokens, pos, slots, ends, attend), hidden
        return logits

    @torch.inference_mode()
    def swap(self, saves, loads) -> None:
        """Copies blocks to and from host memory, given as pairs (block, slot). Returns at once: the
        copies take their turn among the steps queued on the GPU."""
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
                            part[a:b].copy_(host[to:to + b - a], non_blocking=True)
                        pool.index_copy_(1, at, part.transpose(0, 1))
                    else:
                        part = pool.index_select(1, at).transpose(0, 1).contiguous()
                        for a, b, to in runs:
                            host[to:to + b - a].copy_(part[a:b], non_blocking=True)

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


class Checkpoint:
    """Reads tensors when asked for them, so that host memory never holds the whole model."""

    def __init__(self, path: str):
        from safetensors import safe_open

        files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        self.files = {}  # tensor name -> open file
        for file in files:
            f = safe_open(file, framework="pt")
            self.files.update(dict.fromkeys(f.keys(), f))

    def get(self, name: str):
        f = self.files.get(name)
        return None if f is None else f.get_tensor(name)


class RandomWeights(dict):
    """Weights with the right shapes and meaningless values, for performance work."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.noise = torch.randn(1 << 20, generator=torch.Generator().manual_seed(0)) * 0.02

    def get(self, name, default=None):
        shape = self._shape(name)
        if shape is None:
            return default
        n = math.prod(shape)
        t = self.noise.repeat(-(-n // len(self.noise)))[:n].view(shape)
        return t if len(shape) == 2 else torch.ones(shape)

    def _shape(self, name):
        c, r = self.cfg, self.cfg.raw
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
            if c.model_type in ("qwen2", "mimo"):
                attn |= {"q_proj.bias": (D,), "k_proj.bias": (K,), "v_proj.bias": (K,)}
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
        if "shared_experts" in name:
            width = r["moe_intermediate_size"] * r["n_shared_experts"]
        elif re.search(r"experts\.\d", name):
            width = r["moe_intermediate_size"]
        return (H, width) if "down_proj" in name else (width, H)
