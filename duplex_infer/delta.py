"""The gated delta rule in Triton. A state is large, 2 MB per layer in Qwen3-Next, so that what counts is to go over it once
to read and once to write, however many tokens there are in between. Written with PyTorch's operations, each token took ten times that.

Tokens of all rows lie one after another. x holds for each what comes out of the layer's first matrix: C numbers from which the
query, key and value are made, a gate for each number of the output, and for each head the strength of the update and its decay.

Short rows go token by token (_update). In long ones that is a chain of steps which leaves most of the GPU idle, so they are cut into blocks of
BLOCK tokens. With S the state before a block, a_t the decay from there up to token t, b_t the strength of its update, and
u_t = b_t (v_t - k_t S_t) what it adds in the direction of its key, where S_t is the state that it finds:

    u_t + b_t sum(i < t) a_t / a_i (k_t . k_i) u_i  =  b_t (v_t - a_t k_t S)

The matrix on the left depends on no state, so that it can be inverted for all blocks at the same time (_solve, by substitution, for the
powers of a matrix with keys that repeat would not stay small). What remains to be done in order are products of matrices (_blocks).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .ops import upload


BLOCK, SHORT = 32, 256  # rows of up to SHORT tokens are read token by token, and all if none is twice as long


class Rows:
    """Which rows a batch has, and the cells they read from and write to."""

    def __init__(self, lens: torch.Tensor, cells: torch.Tensor, device):
        """lens: tokens in each row; cells: [2, rows]."""
        source, target = cells.long().unbind(0)
        self.source, self.target, self.lens = (upload(x, device) for x in (source, target, lens))
        if bool((lens == 1).all()):  # a graph is recorded with these, and gets other cells written into them
            self.first, self.place, self.cells = torch.arange(len(lens), device=device), torch.zeros(len(lens), device=device, dtype=torch.long), self.source
            self.short, self.long = torch.arange(len(lens), device=device), None
            return
        first = lens.cumsum(0) - lens
        place = torch.arange(int(lens.sum())) - first.repeat_interleave(lens)
        self.first, self.place, self.cells = (upload(x, device) for x in (first, place, source.repeat_interleave(lens)))  # by row, by token, by token
        short = lens <= (SHORT if lens.max() > 2 * SHORT else 2 * SHORT)
        self.short, self.long = upload(short.nonzero()[:, 0], device), None
        if not short.all():
            long, first = lens[~short].long(), first[~short]
            blocks = (long + BLOCK - 1) // BLOCK
            ends = blocks.cumsum(0)
            begins = ends - blocks
            nth = (torch.arange(int(ends[-1])) - begins.repeat_interleave(blocks)) * BLOCK  # token of its row at which each block starts
            sizes = (long.repeat_interleave(blocks) - nth).clamp(max=BLOCK)
            self.long = [upload(x, device) for x in ((~short).nonzero()[:, 0], begins, ends, first.repeat_interleave(blocks) + nth, sizes)]


@triton.jit
def _look(x, recent, conv, place, cells, out, T, X, C, BACK: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """The convolution over each token and those before it, which may be in a cell, then SiLU."""
    t, c = tl.program_id(0) * BT + tl.arange(0, BT), tl.program_id(1) * BC + tl.arange(0, BC)
    rows, columns = t < T, c < C
    there = rows[:, None] & columns[None, :]
    p, cell = tl.load(place + t, mask=rows, other=0), tl.load(cells + t, mask=rows, other=0).to(tl.int64)
    total = tl.zeros((BT, BC), dtype=tl.float32)
    for i in tl.static_range(BACK + 1):
        j = p - BACK + i  # in its row; what is before that is in the cell
        own = tl.load(x + (t - BACK + i).to(tl.int64)[:, None] * X + c[None, :], mask=there & (j >= 0)[:, None], other=0.0)
        old = tl.load(recent + (cell[:, None] * C + c[None, :]) * BACK + (j + BACK)[:, None], mask=there & (j < 0)[:, None], other=0.0)
        total += (own.to(tl.float32) + old.to(tl.float32)) * tl.load(conv + c * (BACK + 1) + i, mask=columns, other=0.0).to(tl.float32)[None, :]
    total = total.to(out.dtype.element_ty).to(tl.float32)
    tl.store(out + t.to(tl.int64)[:, None] * C + c[None, :], (total / (1 + tl.exp(-total))).to(out.dtype.element_ty), mask=there)


@triton.jit
def _keep(x, recent, first, lens, source, target, X, C, BACK: tl.constexpr, BC: tl.constexpr):
    """The last tokens of each row, for the convolution to look back on."""
    r, c = tl.program_id(0), tl.program_id(1) * BC + tl.arange(0, BC)
    columns, n, start = c < C, tl.load(lens + r), tl.load(first + r).to(tl.int64)
    old, new = (tl.load(source + r).to(tl.int64) * C + c) * BACK, (tl.load(target + r).to(tl.int64) * C + c) * BACK
    for i in tl.static_range(BACK):  # both may be the same cell: what is written has been read by then
        j = n - BACK + i
        a = tl.load(x + (start + j) * X + c, mask=columns & (j >= 0), other=0.0)
        b = tl.load(recent + old + n + i, mask=columns & (j < 0), other=0.0)
        tl.store(recent + new + i, a + b, mask=columns)


@triton.jit
def _update(y, x, slope, bias, memory, short, first, lens, source, target, out, X, C, HEADS: tl.constexpr, SHARE: tl.constexpr,
            K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr):
    """Takes one row through one head, for some of the numbers of its values. SHARE heads have the same query and key."""
    r, h = tl.load(short + tl.program_id(0)), tl.program_id(1)
    k, v = tl.arange(0, K), tl.program_id(2) * BV + tl.arange(0, BV)
    n, start = tl.load(lens + r), tl.load(first + r).to(tl.int64)
    at = h * K * V + k[:, None] * V + v[None, :]
    S = tl.load(memory + tl.load(source + r).to(tl.int64) * (HEADS * K * V) + at)
    rate, shift, half = tl.load(slope + h), tl.load(bias + h), HEADS // SHARE * K
    for t in range(0, n):
        row, more = y + (start + t) * C, x + (start + t) * X + C + HEADS * V + h
        q, key = tl.load(row + h // SHARE * K + k).to(tl.float32), tl.load(row + half + h // SHARE * K + k).to(tl.float32)
        q = q / tl.sqrt((tl.sum(q * q, axis=0) + 1e-6) * K)
        key = key / tl.sqrt(tl.sum(key * key, axis=0) + 1e-6)
        value = tl.load(row + 2 * half + h * V + v).to(tl.float32)
        strength = 1 / (1 + tl.exp(-tl.load(more).to(tl.float32)))
        z = tl.load(more + HEADS).to(tl.float32) + shift
        S = S * tl.exp(rate * (tl.maximum(z, 0.0) + tl.log(1 + tl.exp(-tl.abs(z)))))
        S += key[:, None] * ((value - tl.sum(key[:, None] * S, axis=0)) * strength)[None, :]
        tl.store(out + ((start + t) * HEADS + h) * V + v, tl.sum(q[:, None] * S, axis=0))
    tl.store(memory + tl.load(target + r).to(tl.int64) * (HEADS * K * V) + at, S)


@triton.jit
def _block(row, more, slope, bias, there, k, h, half, HEADS: tl.constexpr, SHARE: tl.constexpr, K: tl.constexpr):
    """Queries, keys and the logarithms of the decays of a block of tokens for one head. Nothing, for tokens that are not there."""
    q = tl.load(row + h // SHARE * K + k[None, :], mask=there[:, None], other=0.0).to(tl.float32)
    key = tl.load(row + half + h // SHARE * K + k[None, :], mask=there[:, None], other=0.0).to(tl.float32)
    q = q / tl.sqrt((tl.sum(q * q, axis=1) + 1e-6) * K)[:, None]
    key = key / tl.sqrt(tl.sum(key * key, axis=1) + 1e-6)[:, None]
    z = tl.load(more + HEADS, mask=there, other=0.0).to(tl.float32) + tl.load(bias + h)
    return q, key, tl.where(there, tl.load(slope + h) * (tl.maximum(z, 0.0) + tl.log(1 + tl.exp(-tl.abs(z)))), 0.0)


@triton.jit
def _solve(y, x, slope, bias, start, sizes, adds, gives, X, C, HEADS: tl.constexpr, SHARE: tl.constexpr, K: tl.constexpr, V: tl.constexpr, B: tl.constexpr):
    """For one block and head: adds, the matrix that turns v_t - a_t k_t S into u_t, and gives, the one that turns it into what these add to the answers."""
    b, h, t = tl.program_id(0), tl.program_id(1), tl.arange(0, B)
    n, at = tl.load(sizes + b), tl.load(start + b).to(tl.int64) + t
    there, more = t < n, x + at * X + C + HEADS * V + h
    q, key, fall = _block(y + at[:, None] * C, more, slope, bias, there, tl.arange(0, K), h, HEADS // SHARE * K, HEADS, SHARE, K)
    strength = tl.where(there, 1 / (1 + tl.exp(-tl.load(more, mask=there, other=0.0).to(tl.float32))), 0.0)
    fallen, before = tl.cumsum(fall, axis=0), t[:, None] > t[None, :]
    fade, turned = tl.exp(tl.where(before, fallen[:, None] - fallen[None, :], 0.0)), tl.trans(key)
    known = tl.where(before, tl.dot(key, turned, input_precision="tf32x3") * fade, 0.0) * strength[:, None]
    place = (b.to(tl.int64) * HEADS + h) * B * B + t[:, None] * B + t[None, :]
    asked = tl.where(t[:, None] >= t[None, :], tl.dot(q, turned, input_precision="tf32x3") * fade, 0.0)
    tl.store(adds + place, known)  # there it takes no registers
    a = tl.where(t[:, None] == t[None, :], 1.0, 0.0)
    for i in range(1, n):
        line = tl.load(adds + (b.to(tl.int64) * HEADS + h) * B * B + i * B + t)
        a -= tl.where((t == i)[:, None], tl.sum(line[:, None] * a, axis=0)[None, :], 0.0)
    a = a * strength[None, :]
    tl.store(adds + place, a)
    tl.store(gives + place, tl.dot(asked, a, input_precision="tf32x3"))


@triton.jit
def _blocks(y, x, slope, bias, memory, rows, begins, ends, start, sizes, source, target, adds, gives, out, X, C, HEADS: tl.constexpr, SHARE: tl.constexpr,
            K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr, B: tl.constexpr):
    """Takes one long row through one head, for some of the numbers of its values."""
    i, h, t = tl.program_id(0), tl.program_id(1), tl.arange(0, B)
    r, k, v, half = tl.load(rows + i), tl.arange(0, K), tl.program_id(2) * BV + tl.arange(0, BV), HEADS // SHARE * K
    cell = h * K * V + k[:, None] * V + v[None, :]
    S = tl.load(memory + tl.load(source + r).to(tl.int64) * (HEADS * K * V) + cell)
    for b in range(tl.load(begins + i).to(tl.int32), tl.load(ends + i).to(tl.int32)):
        at = tl.load(start + b).to(tl.int64) + t
        there, row = t < tl.load(sizes + b), y + at[:, None] * C
        q, key, fall = _block(row, x + at * X + C + HEADS * V + h, slope, bias, there, k, h, half, HEADS, SHARE, K)
        fallen, whole = tl.cumsum(fall, axis=0), tl.sum(fall, axis=0)
        left, place = tl.exp(fallen)[:, None], (tl.cast(b, tl.int64) * HEADS + h) * B * B + t[:, None] * B + t[None, :]
        value = tl.load(row + 2 * half + h * V + v[None, :], mask=there[:, None], other=0.0).to(tl.float32)
        rest = value - tl.dot(key * left, S, input_precision="tf32x3")
        answer = tl.dot(q * left, S, input_precision="tf32x3") + tl.dot(tl.load(gives + place), rest, input_precision="tf32x3")
        tl.store(out + (at[:, None] * HEADS + h) * V + v[None, :], answer, mask=there[:, None])
        new = tl.dot(tl.load(adds + place), rest, input_precision="tf32x3")
        S = S * tl.exp(whole) + tl.dot(tl.trans(key * tl.exp(whole - fallen)[:, None]), new, input_precision="tf32x3")
    tl.store(memory + tl.load(target + r).to(tl.int64) * (HEADS * K * V) + cell, S)


@triton.jit
def _finish(y, x, norm, out, T, X, C, eps, HEADS: tl.constexpr, V: tl.constexpr, BT: tl.constexpr):
    """Norm and gate."""
    t, h, i = tl.program_id(0) * BT + tl.arange(0, BT), tl.program_id(1), tl.arange(0, V)
    there, at = (t < T)[:, None], h * V + i[None, :]
    a = tl.load(y + t.to(tl.int64)[:, None] * (HEADS * V) + at, mask=there, other=0.0)
    a = a / tl.sqrt(tl.sum(a * a, axis=1) / V + eps)[:, None]
    a = (a.to(out.dtype.element_ty).to(tl.float32) * tl.load(norm + i).to(tl.float32)[None, :]).to(out.dtype.element_ty).to(tl.float32)
    gate = tl.load(x + t.to(tl.int64)[:, None] * X + C + at, mask=there, other=0.0).to(tl.float32)
    tl.store(out + t.to(tl.int64)[:, None] * (HEADS * V) + at, (a * gate / (1 + tl.exp(-gate))).to(out.dtype.element_ty), mask=there)


def fits(memory: torch.Tensor, dtype: torch.dtype) -> bool:
    k, v = memory.shape[-2:]
    return memory.is_cuda and memory.dtype == torch.float32 and dtype in (torch.bfloat16, torch.float16) and min(k, v) >= 16 and not (k & k - 1 or v & v - 1)


def run(x, w: dict, memory, recent, turn, eps: float):
    """x: [tokens, C + heads * V + 2 * heads]; memory and recent: the layer's cells. Returns [tokens, heads * V]."""
    (T, X), (_, heads, K, V), (_, C, back), R = x.shape, memory.shape, recent.shape, len(turn.lens)
    y, raw, out = x.new_empty(T, C), x.new_empty((T, heads * V), dtype=torch.float32), x.new_empty(T, heads * V)
    _look[(-(-T // 16), -(-C // 64))](x, recent, w["conv"], turn.place, turn.cells, y, T, X, C, back, 16, 64)
    _keep[(R, -(-C // 128))](x, recent, turn.first, turn.lens, turn.source, turn.target, X, C, back, 128)
    slope, bias, share = w["decay"].float(), w["decay_bias"].float(), 2 * heads * K // (C - heads * V)
    if len(turn.short):
        each = min(V, 16 if len(turn.short) < 8 else 32)  # smaller ones keep the GPU busy with few rows, and take longer with many
        _update[(len(turn.short), heads, V // each)](y, x, slope, bias, memory, turn.short, turn.first, turn.lens, turn.source, turn.target, raw, X, C,
                                                     heads, share, K, V, each, num_warps=1)
    if turn.long:
        rows, begins, ends, start, sizes = turn.long
        adds, gives = (raw.new_empty(len(start), heads, BLOCK, BLOCK) for _ in range(2))
        _solve[(len(start), heads)](y, x, slope, bias, start, sizes, adds, gives, X, C, heads, share, K, V, BLOCK, num_warps=2, num_stages=1)
        each = 16  # wider ones do not fit into registers, which makes them many times slower
        _blocks[(len(rows), heads, V // each)](y, x, slope, bias, memory, rows, begins, ends, start, sizes, turn.source, turn.target, adds, gives, raw, X, C,
                                               heads, share, K, V, each, BLOCK, num_warps=4, num_stages=1)
    _finish[(-(-T // 8), heads)](raw, x, w["out_norm"], out, T, X, C, eps, heads, V, 8)
    return out
