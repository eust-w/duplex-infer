"""LoRA adapters (PEFT layout), chosen per session.

All adapters stay loaded. Every token goes through all of them, and a mask keeps only its own
session's: the shapes never depend on who uses what, so CUDA graphs work and one batch can mix
adapters freely.
"""
from __future__ import annotations

import json
import math
import os
import re

import torch

# The model's merged matrices: projections by the names adapters use, and which side is split over GPUs.
MATRICES = {
    "qkv": (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), "out"),
    "o": (("self_attn.o_proj",), "in"),
    "gate_up": (("mlp.gate_proj", "mlp.up_proj"), "out"),
    "down": (("mlp.down_proj",), "in"),
}
MLA = {
    "q": (("self_attn.q_proj",), "out"),
    "qa": (("self_attn.q_a_proj",), None),
    "qb": (("self_attn.q_b_proj",), "out"),
    "kva": (("self_attn.kv_a_proj_with_mqa",), None),
    "kvb": (("self_attn.kv_b_proj",), "out"),
    "o": MATRICES["o"], "gate_up": MATRICES["gate_up"], "down": MATRICES["down"],
    "shared_gate_up": (("mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"), "out"),
    "shared_down": (("mlp.shared_experts.down_proj",), "in"),
}
EXPERT = re.compile(r"mlp\.experts\.\d+\.(gate|up|down)_proj")


class Adapters:
    def __init__(self, paths: dict[str, str], mla: bool = False, moe: bool = False):
        from safetensors.torch import load_file

        self.matrices = MLA if mla else MATRICES
        allowed = {name for names, _ in self.matrices.values() for name in names}
        self.names, self.weights, self.rank = list(paths), [], 1
        for name, path in paths.items():
            with open(os.path.join(path, "adapter_config.json")) as f:
                c = json.load(f)
            if c.get("rank_pattern") or c.get("alpha_pattern") or c.get("use_dora") or c.get("modules_to_save"):
                raise ValueError(f"adapter {name}: DoRA, per-module ranks and replaced modules are not supported")
            scale = c["lora_alpha"] / (math.sqrt(c["r"]) if c.get("use_rslora") else c["r"])
            weights = {}
            for key, t in load_file(os.path.join(path, "adapter_model.safetensors")).items():
                m = re.search(r"layers\.(\d+)\.([\w.]+)\.lora_([AB])\.(?:default\.)?weight$", key)
                if not m or not (m[2] in allowed or moe and EXPERT.fullmatch(m[2])):
                    raise ValueError(f"adapter {name} changes {key}, which is not supported")
                weights[int(m[1]), m[2], m[3]] = t.float() * (scale if m[3] == "B" else 1)
            self.weights.append(weights)
            self.rank = max(self.rank, c["r"])

    def pair(self, layer: int, matrix: str, rank: int, world: int):
        """(down [in, columns], up [columns, out]) for one of the model's merged matrices. Columns go
        by projection, then adapter. None if no adapter touches the matrix."""
        return self._pair(layer, *self.matrices[matrix], matrix, rank, world)

    def experts(self, layer: int, experts, matrix: str, rank: int, world: int):
        """The same for the matrix of every expert: [experts, in, columns], [experts, columns, out]."""
        names, split = MATRICES[matrix]
        names = [[n.replace("mlp.", f"mlp.experts.{e}.") for n in names] for e in experts]
        pairs = [self._pair(layer, n, split, f"expert {matrix}", rank, world) for n in names]
        some = next((p for p in pairs if p), None)
        if not some:
            return None
        none = [torch.zeros_like(x) for x in some]
        return [torch.stack(x) for x in zip(*(p or none for p in pairs))]

    def _pair(self, layer, names, split, matrix, rank, world):
        found = [[(w.get((layer, n, "A")), w.get((layer, n, "B"))) for w in self.weights] for n in names]
        known = [x for row in found for x in row if x[0] is not None]
        if not known:
            return None
        inputs = known[0][0].shape[1]
        downs, ups = [], []
        for name, row in zip(names, found):
            outputs = next((b.shape[0] for _, b in row if b is not None), None)
            if outputs is None:
                raise ValueError(f"adapters that change {matrix} have to include {name}")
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
        n = len(self.names)
        return torch.eye(n + 1, device=device, dtype=dtype)[:, 1:].repeat_interleave(self.rank, 1)
