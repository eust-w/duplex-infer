"""LoRA adapters (PEFT layout), chosen per session.

Every token goes through all adapters, and a mask keeps only its own session's: the shapes never
depend on who uses what, so CUDA graphs work and one batch can mix adapters freely. For the same
reason room for adapters that are loaded later is set aside at the start, and is zero until then.
"""
from __future__ import annotations

import json
import math
import os
import re
from hashlib import blake2b

import torch

# The model's merged matrices: projections by the names adapters use, and which side is split over GPUs.
MATRICES = {
    "qkv": (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), "out"),
    "o": (("self_attn.o_proj",), "in"),
    "gate_up": (("mlp.gate_proj", "mlp.up_proj"), "out"),
    "down": (("mlp.down_proj",), "in"),
    "shared_gate_up": (("mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"), "out"),
    "shared_down": (("mlp.shared_experts.down_proj",), "in"),
}
MLA = {
    "q": (("self_attn.q_proj",), "out"),
    "qa": (("self_attn.q_a_proj",), None),
    "qb": (("self_attn.q_b_proj",), "out"),
    "kva": (("self_attn.kv_a_proj_with_mqa",), None),
    "kvb": (("self_attn.kv_b_proj",), "out"),
    **{k: MATRICES[k] for k in ("o", "gate_up", "down", "shared_gate_up", "shared_down")},
}
MERGED = {"self_attn.qkv_proj": MATRICES["qkv"][0], "mlp.gate_up_proj": MATRICES["gate_up"][0]}
EXPERT = re.compile(r"mlp\.experts\.\d+\.(gate|up|down)_proj")


def fingerprint(path: str) -> bytes:
    """Of an adapter's contents."""
    h = blake2b(digest_size=16)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        with open(os.path.join(path, name), "rb") as f:
            while data := f.read(1 << 24):
                h.update(data)
    return h.digest()


class Adapters:
    def __init__(self, paths: dict[str, str], cfg, shape, slots: int = 0, rank: int = 0):
        """cfg: the model's. shape: gives that of a tensor of the model, by name. slots: how many more can be loaded
        later, up to this rank."""
        self.cfg, self.shape, self.slots = cfg, shape, slots
        self.matrices = MLA if cfg.mla else MATRICES
        self.rank, self.weights = max(rank, 1) if slots else 1, []
        for name, path in paths.items():
            weights, r = self.read(name, path, cfg.is_moe(cfg.num_layers - 1))
            self.weights.append(weights)
            self.rank = max(self.rank, r)
        self.weights += [{}] * slots

    def read(self, name: str, path: str, experts: bool) -> tuple[dict, int]:
        """experts: allow changes to these, which only works from the start."""
        from safetensors.torch import load_file

        allowed = {name for names, _ in self.matrices.values() for name in names}
        with open(os.path.join(path, "adapter_config.json")) as f:
            c = json.load(f)
        if c.get("rank_pattern") or c.get("alpha_pattern") or c.get("use_dora") or c.get("modules_to_save"):
            raise ValueError(f"adapter {name}: DoRA, per-module ranks and replaced modules are not supported")
        scale = c["lora_alpha"] / (math.sqrt(c["r"]) if c.get("use_rslora") else c["r"])
        out = {}
        for key, t in load_file(os.path.join(path, "adapter_model.safetensors")).items():
            m = re.search(r"layers\.(\d+)\.([\w.]+)\.lora_([AB])\.(?:default\.)?weight$", key)
            layer, module, side = (int(m[1]), m[2], m[3]) if m else (0, "", "")
            t = t.float() * (scale if side == "B" else 1)
            parts = MERGED.get(module, (module,))  # some models have projections in one that others have apart
            sizes = [self.shape(f"model.layers.{layer}.{p}.weight") for p in parts] if module else []
            if not m or layer >= self.cfg.num_layers or not all(p in allowed or experts and EXPERT.fullmatch(p) for p in parts):
                raise ValueError(f"adapter {name} changes {key}, which is not supported")
            if t.shape[side == "A"] != (sizes[0][1] if side == "A" else sum(s[0] for s in sizes)) or t.shape[side == "B"] != c["r"]:
                raise ValueError(f"adapter {name} was made for another model: {key} is {tuple(t.shape)}")
            for p, x in zip(parts, [t] * len(parts) if side == "A" else t.split([s[0] for s in sizes])):
                out[layer, p, side] = x
        if odd := [k for k in out if (*k[:2], "AB"[k[2] == "A"]) not in out]:
            raise ValueError(f"adapter {name} has only half of layer {odd[0][0]}'s {odd[0][1]}")
        return out, c["r"]

    def later(self, name: str, path: str) -> dict:
        """The same for one that is loaded into a slot."""
        weights, r = self.read(name, path, False)
        if r > self.rank:
            raise ValueError(f"adapter {name} has rank {r}, and there is room for {self.rank}; see --max-lora-rank")
        return weights

    def pair(self, layer: int, matrix: str, rank: int, world: int):
        """(down [in, columns], up [columns, out]) for one of the model's merged matrices. Columns go
        by projection, then adapter. None if no adapter touches the matrix."""
        return self._pair(layer, *self.matrices[matrix], rank, world)

    def experts(self, layer: int, experts, matrix: str, rank: int, world: int):
        """The same for the matrix of every expert: [experts, in, columns], [experts, columns, out]."""
        names, split = MATRICES[matrix]
        names = [[n.replace("mlp.", f"mlp.experts.{e}.") for n in names] for e in experts]
        pairs = [self._pair(layer, n, split, rank, world) for n in names]
        some = next((p for p in pairs if p), None)
        if not some:
            return None
        none = [torch.zeros_like(x) for x in some]
        return [torch.stack(x) for x in zip(*(p or none for p in pairs))]

    def _pair(self, layer, names, split, rank, world):
        found = [[(w.get((layer, n, "A")), w.get((layer, n, "B"))) for w in self.weights] for n in names]
        if not any(x[0] is not None for row in found for x in row) and (not self.slots or EXPERT.fullmatch(names[0])):
            return None
        shapes = [self.shape(f"model.layers.{layer}.{n}.weight") for n in names]
        inputs = shapes[0][1]
        downs, ups = [], []
        for (outputs, _), row in zip(shapes, found):
            block = []
            for a, b in row:
                down, up = torch.zeros(self.rank, inputs), torch.zeros(outputs, self.rank)
                if a is not None:
                    down[:len(a)], up[:, :b.shape[1]] = a, b
                downs.append(down)
                block.append(up)
            block = torch.cat(block, 1)
            ups.append(block.chunk(world, 0)[rank] if split == "out" else block)
        down = torch.cat(downs)
        if split == "in":
            down = down.chunk(world, 1)[rank]
        return down.T, torch.block_diag(*ups).T

    def masks(self, device, dtype):
        """[adapters + 1, adapters * rank]: the columns each choice uses. Choice 0 is the base model."""
        n = len(self.weights)
        return torch.eye(n + 1, device=device, dtype=dtype)[:, 1:].repeat_interleave(self.rank, 1)
