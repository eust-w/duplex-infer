"""Layers that keep a state of fixed size rather than keys and values: the gated delta rule of Qwen3-Next.

Such a state holds everything a session has said so far and cannot be taken back to an earlier token. So states live in
*cells*, each with those of all layers at one point of one log. A step reads a session's state from one cell and writes the
next to another, or to the same if nobody else needs it. Keeping a state for later is thus no more than not writing to its
cell again; which are kept is up to engine.py. Cell 0 is what every log starts with, and the last takes what fills up graphs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .ops import upload

try:
    from . import delta
except ImportError:  # no Triton
    delta = None

CHUNK = 64  # tokens at a time while reading


class Turn:
    """Which rows a batch has, and the cells they read from and write to."""

    def __init__(self, lens: torch.Tensor, cells: torch.Tensor, device):
        """lens: tokens in each row; cells: [2, rows]."""
        self.single = bool((lens == 1).all())
        source, target = cells.long().unbind(0)
        if self.single:
            self.source, self.target = upload(source, device), upload(target, device)
            return
        starts, one = lens.cumsum(0) - lens, lens == 1
        self.ones = Turn(lens[one], cells[:, one], device) if one.any() else None
        self.at = upload(starts[one], device)
        lens, starts = lens[~one], starts[~one]
        self.source, self.target = upload(source[~one], device), upload(target[~one], device)
        width = -(-int(lens.max()) // CHUNK) * CHUNK
        place = torch.arange(width)[None] + starts[:, None]
        valid = torch.arange(width)[None] < lens[:, None]
        self.valid, self.place = upload(valid, device), upload(torch.where(valid, place, 0), device)
        self.rows = upload(valid.flatten().nonzero()[:, 0], device)  # of all places, those with a token
        self.tokens = upload(place[valid], device)
        self.ends = upload(lens, device)


class States:
    """The cells, and the arithmetic of the layers that use them."""

    def __init__(self, cfg, cells: int, world: int, device, dtype):
        shapes, self.exact = self.shapes(cfg, world), torch.promote_types(dtype, torch.float32)
        layers = sum(cfg.recurrent(i) for i in range(cfg.num_layers))
        self.trash = cells
        self.memory = torch.zeros(layers, cells + 1, *shapes[0], device=device, dtype=self.exact)  # what the delta rule updates
        self.recent = torch.zeros(layers, cells + 1, *shapes[1], device=device, dtype=dtype)  # what the convolution looks back on

    @staticmethod
    def shapes(cfg, world: int = 1) -> tuple[tuple, tuple]:
        r = cfg.raw
        keys, values = r["linear_num_key_heads"], r["linear_num_value_heads"]
        if keys % world:
            raise ValueError(f"cannot split {keys} heads over {world} GPUs")
        width = 2 * keys * r["linear_key_head_dim"] + values * r["linear_value_head_dim"]
        return ((values // world, r["linear_key_head_dim"], r["linear_value_head_dim"]), (width // world, r["linear_conv_kernel_dim"] - 1))

    @classmethod
    def bytes_per_cell(cls, cfg, dtype, world: int = 1) -> int:
        (heads, k, v), (width, back) = cls.shapes(cfg, world)
        sizes = [torch.empty((), dtype=t).element_size() for t in (torch.promote_types(dtype, torch.float32), dtype)]
        return sum(cfg.recurrent(i) for i in range(cfg.num_layers)) * (heads * k * v * sizes[0] + width * back * sizes[1])

    def turn(self, lens: torch.Tensor, cells: torch.Tensor):
        """What run() has to know of a batch: lens and cells are as for Turn."""
        device = self.memory.device
        return delta.Rows(lens, cells, device) if delta and delta.fits(self.memory, self.recent.dtype) else Turn(lens, cells, device)

    @staticmethod
    def load(cfg, p: str, get, put, matrix) -> dict:
        """One projection for all of query, key, value, gate, and the strength and decay of the update, in this order."""
        r = cfg.raw
        K, V, k, v = (r[f"linear_{x}"] for x in ("num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim"))
        each, n = V // K, V // K * v
        rank, world = get.part
        apart = get(p + "in_proj_qkv.weight", optional=True)
        if apart is None:
            mixed, update = get(p + "in_proj_qkvz.weight", 0), get(p + "in_proj_ba.weight", 0)
            mixed = mixed.view(-1, 2 * k + 2 * n, mixed.shape[1]).split([k, k, n, n], 1)
            update = update.view(-1, 2 * each, update.shape[1]).split([each, each], 1)
            parts = [x.flatten(0, 1) for x in (*mixed, *update)]
        else:  # Qwen3.5
            parts = [x.chunk(world)[rank] for x in apart.split([K * k, K * k, V * v])] + [get(f"{p}in_proj_{x}.weight", 0) for x in "zba"]
        conv = get(p + "conv1d.weight").squeeze(1).split([K * k, K * k, V * v])
        full = torch.promote_types(torch.float32, get(p + "norm.weight").dtype)
        return {"mix": matrix(*parts),
                "conv": put(torch.cat([x.chunk(world)[rank] for x in conv])),
                "decay": put(-get(p + "A_log", 0).to(full).exp(), dtype=None), "decay_bias": put(get(p + "dt_bias", 0).to(full), dtype=None),
                "out_norm": put(get(p + "norm.weight")), "o": matrix(get(p + "out_proj.weight", 1))}

    def run(self, h, w, layer: int, turn: Turn, eps: float):
        """h: [tokens, hidden]. Returns what goes through the projection "o"."""
        if not isinstance(turn, Turn):
            return delta.run(h @ w["mix"], w, self.memory[layer], self.recent[layer], turn, eps)
        _, heads, k, v = self.memory[layer].shape
        width, up = self.recent.shape[2], heads * v
        mixed, gate, b, a = (h @ w["mix"]).split([width, up, heads, heads], 1)
        beta = b.to(self.exact).sigmoid()
        decay = w["decay"].to(self.exact) * F.softplus(a.to(self.exact) + w["decay_bias"].to(self.exact))
        if turn.single:
            out = self._step(mixed, beta, decay, w["conv"], layer, turn)
        else:
            out = h.new_empty(len(h), heads, v, dtype=self.exact)
            if turn.ones:
                at = turn.at
                out[at] = self._step(mixed[at], beta[at], decay[at], w["conv"], layer, turn.ones)
            out[turn.tokens] = self._read(mixed, beta, decay, w["conv"], layer, turn).flatten(0, 1)[turn.rows]
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
        out = out.to(h.dtype) * w["out_norm"]
        return (out.flatten(1).to(self.exact) * F.silu(gate.to(self.exact))).to(h.dtype)

    def _split(self, x, layer: int):
        """Query, key and value for each head that has a value, the first two of length 1."""
        _, heads, k, v = self.memory[layer].shape
        x = F.silu(x).to(self.exact)
        q, key, value = x.split([(x.shape[-1] - heads * v) // 2] * 2 + [heads * v], -1)
        q, key = (x.unflatten(-1, (-1, k)) for x in (q, key))
        q, key = (x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6) for x in (q, key))
        each = heads // q.shape[-2]
        if each > 1:
            q, key = (x.repeat_interleave(each, -2) for x in (q, key))
        return q * k ** -0.5, key, value.unflatten(-1, (heads, v))

    def _step(self, x, beta, decay, conv, layer: int, turn: Turn):
        """One token for each row."""
        memory, recent = self.memory[layer], self.recent[layer]
        past = torch.cat((recent.index_select(0, turn.source), x[:, :, None]), 2)
        recent.index_copy_(0, turn.target, past[:, :, 1:])
        q, k, v = self._split((past * conv).sum(2), layer)
        S = memory.index_select(0, turn.source) * decay.exp()[:, :, None, None]
        shape, (q, k, v) = S.shape, (x.flatten(0, 1) for x in (q, k, v))
        S = S.flatten(0, 1)
        new = (v - torch.bmm(k[:, None], S)[:, 0]) * beta.flatten()[:, None]
        S = torch.baddbmm(S, k[:, :, None], new[:, None])
        memory.index_copy_(0, turn.target, S.view(shape))
        return torch.bmm(q[:, None], S).view(shape[0], shape[1], -1)

    def _read(self, x, beta, decay, conv, layer: int, turn: Turn):
        """Rows of several tokens, all made equally long: what is added changes nothing. [rows, tokens, heads, value]."""
        memory, recent, valid = self.memory[layer], self.recent[layer], turn.valid
        x, beta, decay = (y[turn.place] * valid[:, :, None] for y in (x, beta, decay))
        n, L, C = x.shape
        past = torch.cat((recent.index_select(0, turn.source).mT, x), 1)  # [rows, back + tokens, width]
        back = past.shape[1] - L
        ends = turn.ends[:, None] + torch.arange(back, device=x.device)
        recent.index_copy_(0, turn.target, past.gather(1, ends[:, :, None].expand(-1, -1, C)).mT)
        q, k, v = self._split(sum(past[:, i:i + L] * conv[:, i] for i in range(back + 1)), layer)
        # [rows, heads, chunks, CHUNK, ...]
        q, k, v = (y.transpose(1, 2).unflatten(2, (-1, CHUNK)) for y in (q, k, v))
        beta, decay = (y.transpose(1, 2).unflatten(2, (-1, CHUNK)) for y in (beta, decay))
        total = decay.cumsum(3)
        above = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=x.device).triu(1)
        between = (total[..., None] - total[..., None, :]).masked_fill(above, float("-inf")).exp()  # decay from one token to another
        # What each token writes depends on what those before it in the chunk wrote: a triangular system.
        kb = k * beta[..., None]
        system = (kb @ k.mT) * between
        fresh = torch.linalg.solve_triangular(system, torch.cat((v * beta[..., None], kb * total.exp()[..., None]), -1), upper=False, unitriangular=True)
        fresh, old = fresh.split([v.shape[-1], k.shape[-1]], -1)
        within = (q @ k.mT) * between
        q, k, whole = q * total.exp()[..., None], k * (total[..., -1:] - total).exp()[..., None], total[..., -1].exp()[..., None, None]
        S, out = memory.index_select(0, turn.source), torch.empty_like(v)
        for i in range(L // CHUNK):
            new = fresh[:, :, i] - old[:, :, i] @ S
            out[:, :, i] = q[:, :, i] @ S + within[:, :, i] @ new
            S = S * whole[:, :, i] + k[:, :, i].mT @ new
        memory.index_copy_(0, turn.target, S)
        return out.flatten(2, 3).transpose(1, 2)
