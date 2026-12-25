"""Mixture-of-experts kernels in Triton: every (token, expert) pair in two launches per layer.

Pairs are grouped by expert into blocks of BM rows. A block belongs to one expert, so its product
is an ordinary matrix multiplication; blocks are never full of padding, and their number has a
bound that depends only on the batch size, which is what CUDA graphs need.
"""
import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .quant import Fp8, Int4Experts


@triton.jit
def _read(at, mask, FP8: tl.constexpr):
    """Weights as bfloat16; FP8 ones without their scale."""
    w = tl.load(at, mask=mask, other=0)
    if FP8:
        # Moving the bits to where a float32 has them leaves an exponent that is 120 too small.
        b = w.to(tl.int32)
        w = ((b & 0x7F) << 20 | (b & 0x80) << 24).to(tl.float32, bitcast=True) * 1.329227995784916e36
    return w.to(tl.bfloat16) if FP8 else w


@triton.jit
def _digits(at, shift, k, col, columns, mask):
    """4-bit weights as bfloat16, without their scale; shift, for each column, is in units of it."""
    byte = tl.load(at + (k // 2)[:, None] * columns + col[None, :], mask=mask, other=0).to(tl.int32)
    digit = (byte >> (k % 2 * 4)[:, None] & 15).to(tl.float32) + shift[None, :]
    return tl.where(mask, digit, 0.0).to(tl.bfloat16)


@triton.jit
def _gate_up(x, weight, scale, shift, out, pairs, experts, lora_a, lora_b, lora_mask, E, K, H, I,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr, R: tl.constexpr,
             GROUP: tl.constexpr):
    """out[pair] = silu(x W_gate) * (x W_up), with weight [E, H, 2 I]."""
    block, n = tl.program_id(0), tl.program_id(1)
    e = tl.load(experts + block)
    if e >= E:
        return
    pair = tl.load(pairs + block * BM + tl.arange(0, BM))
    used, row = pair >= 0, pair // K
    col = n * BN + tl.arange(0, BN)
    base = weight + e.to(tl.int64) * H * 2 * I
    gate = tl.zeros((BM, BN), dtype=tl.float32)
    up = tl.zeros((BM, BN), dtype=tl.float32)
    low, r = tl.zeros((BM, max(R, 1)), dtype=tl.float32), tl.arange(0, max(R, 1))
    for start in range(0, H, BK):
        k = start + tl.arange(0, BK)
        a = tl.load(x + row[:, None] * H + k[None, :], mask=used[:, None] & (k[None, :] < H), other=0.0)
        w = base + k[:, None] * 2 * I + col[None, :]
        inside = (k[:, None] < H) & (col[None, :] < I)
        if GROUP:  # 4 bits, with a scale and shift for every output and one or more times BK inputs
            at = (e.to(tl.int64) * (H // GROUP) + start // GROUP) * 2 * I + col
            q = weight + e.to(tl.int64) * (H // 2) * 2 * I
            gate += tl.dot(a, _digits(q, tl.load(shift + at, mask=col < I, other=0.0), k, col, 2 * I, inside)) \
                * tl.load(scale + at, mask=col < I, other=0.0)[None, :]
            up += tl.dot(a, _digits(q + I, tl.load(shift + at + I, mask=col < I, other=0.0), k, col, 2 * I, inside)) \
                * tl.load(scale + at + I, mask=col < I, other=0.0)[None, :]
        elif FP8:  # a scale for every 64 inputs, which is BK, and 64 outputs
            s = scale + (e * tl.cdiv(H, 64) + start // 64) * (2 * I // 64) + col // 64
            gate += tl.dot(a, _read(w, inside, FP8)) * tl.load(s, mask=col < I, other=0.0)[None, :]
            up += tl.dot(a, _read(w + I, inside, FP8)) * tl.load(s + I // 64, mask=col < I, other=0.0)[None, :]
        else:
            gate = tl.dot(a, _read(w, inside, FP8), acc=gate)
            up = tl.dot(a, _read(w + I, inside, FP8), acc=up)
        if R:
            at = lora_a + (e.to(tl.int64) * H + k[:, None]) * R + r[None, :]
            low = tl.dot(a, tl.load(at, mask=k[:, None] < H, other=0.0), acc=low)
    if R:
        low *= tl.load(lora_mask + row[:, None] * R + r[None, :], mask=used[:, None], other=0.0)
        at = lora_b + (e.to(tl.int64) * R + r[:, None]) * 2 * I + col[None, :]
        gate += tl.dot(low.to(tl.bfloat16), tl.load(at, mask=col[None, :] < I, other=0.0))
        up += tl.dot(low.to(tl.bfloat16), tl.load(at + I, mask=col[None, :] < I, other=0.0))
    y = gate * tl.sigmoid(gate) * up
    tl.store(out + pair[:, None] * I + col[None, :], y.to(out.dtype.element_ty),
             mask=used[:, None] & (col[None, :] < I))


@triton.jit
def _down(x, weight, scale, shift, gain, out, pairs, experts, lora_a, lora_b, lora_mask, E, K, H, I,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, FP8: tl.constexpr, R: tl.constexpr,
          GROUP: tl.constexpr):
    """out[pair] = gain[pair] * x[pair] W, with weight [E, I, H]."""
    block, n = tl.program_id(0), tl.program_id(1)
    e = tl.load(experts + block)
    if e >= E:
        return
    pair = tl.load(pairs + block * BM + tl.arange(0, BM))
    used = pair >= 0
    col = n * BN + tl.arange(0, BN)
    base = weight + e.to(tl.int64) * I * H
    y = tl.zeros((BM, BN), dtype=tl.float32)
    low, r = tl.zeros((BM, max(R, 1)), dtype=tl.float32), tl.arange(0, max(R, 1))
    for start in range(0, I, BK):
        k = start + tl.arange(0, BK)
        a = tl.load(x + pair[:, None] * I + k[None, :], mask=used[:, None] & (k[None, :] < I), other=0.0)
        inside = (k[:, None] < I) & (col[None, :] < H)
        if GROUP:
            at = (e.to(tl.int64) * (I // GROUP) + start // GROUP) * H + col
            q = weight + e.to(tl.int64) * (I // 2) * H
            y += tl.dot(a, _digits(q, tl.load(shift + at, mask=col < H, other=0.0), k, col, H, inside)) \
                * tl.load(scale + at, mask=col < H, other=0.0)[None, :]
        elif FP8:
            w = _read(base + k[:, None] * H + col[None, :], inside, FP8)
            s = scale + (e * tl.cdiv(I, 64) + start // 64) * tl.cdiv(H, 64) + col // 64
            y += tl.dot(a, w) * tl.load(s, mask=col < H, other=0.0)[None, :]
        else:
            y = tl.dot(a, _read(base + k[:, None] * H + col[None, :], inside, FP8), acc=y)
        if R:
            at = lora_a + (e.to(tl.int64) * I + k[:, None]) * R + r[None, :]
            low = tl.dot(a, tl.load(at, mask=k[:, None] < I, other=0.0), acc=low)
    if R:
        low *= tl.load(lora_mask + (pair // K)[:, None] * R + r[None, :], mask=used[:, None], other=0.0)
        at = lora_b + (e.to(tl.int64) * R + r[:, None]) * H + col[None, :]
        y += tl.dot(low.to(tl.bfloat16), tl.load(at, mask=col[None, :] < H, other=0.0))
    y *= tl.load(gain + pair, mask=used, other=0.0)[:, None]
    tl.store(out + pair[:, None] * H + col[None, :], y.to(out.dtype.element_ty),
             mask=used[:, None] & (col[None, :] < H))


@functools.lru_cache
def _one_per_block(K: int, BM: int, device):
    pairs = torch.full((K, BM), -1, dtype=torch.int32, device=device)
    pairs[:, 0] = torch.arange(K, device=device)
    return pairs.reshape(-1)


def _blocks(idx, E: int, BM: int):
    """Lays the pairs out in blocks. Returns the pair in each block row (-1: none) and the expert
    of each block (E: block unused)."""
    n = len(idx)
    chosen = torch.zeros(E, n, dtype=torch.int32, device=idx.device).scatter_(0, idx[None], 1)
    nth = chosen.cumsum(1, dtype=torch.int32)  # running count per expert gives each pair its row
    ends = ((nth[:, -1] + BM - 1) // BM).cumsum(0)  # last block of each expert, exclusive
    first = F.pad(ends, (1, 0))[idx]
    bound = min(n, E + n // BM)
    pairs = torch.full((bound * BM,), -1, dtype=torch.int32, device=idx.device)
    pairs[first * BM + nth.gather(0, idx[None])[0] - 1] = torch.arange(n, dtype=torch.int32, device=idx.device)
    experts = torch.searchsorted(ends, torch.arange(bound, device=idx.device), right=True)
    return pairs, experts.int()


def _padded(a, b, mask):
    """LoRA factors and the mask of their columns, with as many columns as the kernels can handle."""
    mask, extra = mask.repeat(1, a.shape[2] // mask.shape[1]), max(16, 1 << (a.shape[2] - 1).bit_length()) - a.shape[2]
    return F.pad(a, (0, extra)), F.pad(b, (0, 0, 0, extra)), F.pad(mask, (0, extra)).float()


def fused_experts(x, gain, idx, gate_up, down, lora=None):
    """See TorchOps.experts. Weights are bfloat16 tensors or Fp8."""
    (n, K), (E, I, H) = idx.shape, down.shape
    BM = 16 if n * K <= 32 * E else 64
    if n == 1:  # its experts are all different, so there is nothing to group
        pairs, experts = _one_per_block(K, BM, x.device), idx[0].int()
    else:
        pairs, experts = _blocks(idx.reshape(-1), E + 1, BM)
    hidden, out = x.new_empty(n * K, I), x.new_zeros(n * K, H)  # nobody writes for experts elsewhere
    up_lora, down_lora = (_padded(*pair, lora[2]) for pair in lora[:2]) if lora else ((None,) * 3,) * 2
    R = [0 if a is None else a.shape[2] for a in (up_lora[0], down_lora[0])]
    packed = isinstance(down, Int4Experts)
    if packed and (gate_up.group % 64 or down.group % 64):
        raise ValueError("4-bit experts need groups of 64 inputs or a multiple")
    size = dict(BM=BM, BN=128, BK=64, FP8=isinstance(down, Fp8), num_warps=4, num_stages=3)
    groups = [w.group if packed else 0 for w in (gate_up, down)]
    gate_up, down = ((w, None, None) if isinstance(w, torch.Tensor) else (w.q, w.scale, getattr(w, "shift", None))
                     for w in (gate_up, down))
    _gate_up[(len(experts), triton.cdiv(I, 128))](
        x, *gate_up, hidden, pairs, experts, *up_lora, E, K, H, I, R=R[0], GROUP=groups[0], **size)
    _down[(len(experts), triton.cdiv(H, 128))](
        hidden, *down, gain.reshape(-1).float(), out, pairs, experts, *down_lora, E, K, H, I, R=R[1], GROUP=groups[1], **size)
    return out.view(n, K, H).sum(1)
