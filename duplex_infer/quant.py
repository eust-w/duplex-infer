"""Weights in fewer bits: 4-bit integers for matrices, 8-bit floats (FP8) for experts.

4 bits: quantized while loading, or read from AWQ and GPTQ checkpoints. A weight is (q - 8) * scale + shift,
with q in 0..15 and one scale and shift per output and group of consecutive inputs. PyTorch's int4
kernel is best for up to 8 tokens. Its time grows with their number, so for some more there is a kernel
here that unpacks each weight once, on its way to the tensor cores. Large batches unpack the whole
matrix first, into a buffer that all matrices share, and use an ordinary product. With memory to
spare, unpacked copies can be kept instead.

Experts in 4 bits are read the same way as those in FP8 below, by the kernels in moe.py.

FP8: quantized while loading, or read from DeepSeek-V3 checkpoints. The kernels in moe.py turn it
into bfloat16 as they read it, so it needs no hardware support for FP8.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

GROUP = 64  # inputs per scale when quantizing here
FEW = 8  # tokens up to which PyTorch's kernel is best...
SOME = 48  # ...and up to which the kernel here beats unpacking the matrix...
MORE = 64, 1 << 24  # ...or, for matrices with more weights than that, up to so many
WIDE = 128  # outputs that one block of the unpacking kernel handles


def mxfp4(blocks, scales, dtype):
    """[experts, in, out] weights from the format of gpt-oss: [experts, out, in / 32, 16] with two 4-bit floats to a byte,
    lowest first, and the exponent that 32 of them share."""
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=blocks.device)
    digits = torch.stack((blocks & 15, blocks >> 4), -1).flatten(-2).long()
    out = torch.ldexp(torch.cat((values, -values))[digits], (scales.int() - 127)[..., None])  # exact, also in bfloat16
    return out.to(dtype).flatten(2).transpose(1, 2).contiguous()


class Int4:
    """An unpacked [out, in] weight, with scale and shift [out, in / group]."""

    def __init__(self, q, scale, shift):
        self.q, self.scale, self.shift = q, scale, shift

    @classmethod
    def quantize(cls, w) -> "Int4":
        if w.shape[1] % GROUP:
            raise ValueError(f"cannot quantize {tuple(w.shape)}: inputs have to be a multiple of {GROUP}")
        x = w.float().unflatten(1, (-1, GROUP))
        low, high = x.amin(-1), x.amax(-1)
        scale = ((high - low) / 15).clamp(min=1e-9)
        q = ((x - low[..., None]) / scale[..., None]).round().clamp(0, 15)
        return cls(q.to(torch.uint8).flatten(1), scale, low + 8 * scale)

    @classmethod
    def from_awq(cls, qweight, qzeros, scales) -> "Int4":
        """AutoAWQ's "gemm" layout: [in, out / 8] words that hold outputs 0 2 4 6 1 3 5 7."""
        def unpack(words):
            digits = words[..., None] >> torch.arange(0, 32, 4, dtype=torch.int32) & 15
            return digits[..., [0, 4, 1, 5, 2, 6, 3, 7]].flatten(1).T

        scale = scales.T.float()
        return cls(unpack(qweight).to(torch.uint8), scale, (8 - unpack(qzeros)) * scale)

    @classmethod
    def from_gptq(cls, qweight, qzeros, scales, offset: int) -> "Int4":
        """[in / 8, out] words that hold eight inputs, lowest first; zeros hold eight outputs a word."""
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        q = (qweight[:, None] >> shifts[:, None] & 15).flatten(0, 1).T
        zeros = (qzeros[..., None] >> shifts & 15).flatten(1)[:, :scales.shape[1]].T + offset
        scale = scales.T.float()
        return cls(q.to(torch.uint8), scale, (8 - zeros) * scale)

    def dense(self):
        spread = [x.repeat_interleave(self.group, 1) for x in (self.scale, self.shift)]
        return (self.q.float() - 8) * spread[0] + spread[1]

    def chunk(self, n: int, dim: int) -> list["Int4"]:
        parts = [x.chunk(n, dim) for x in (self.q, self.scale, self.shift)]
        out = [Int4(*x) for x in zip(*parts)]
        if any(x.q.shape[1] % x.scale.shape[1] or x.q.shape[1] // x.scale.shape[1] != self.group for x in out):
            raise ValueError("cannot split a quantized weight within a group")
        return out

    @property
    def group(self) -> int:
        return self.q.shape[1] // self.scale.shape[1]

    @staticmethod
    def cat(parts) -> "Int4":
        return Int4(*(torch.cat([getattr(p, x) for p in parts]) for x in ("q", "scale", "shift")))


class Int4Matrix:
    """The packed weight. ``h @ matrix`` works like with a dense [in, out] one."""

    scratch: dict = {}  # device -> buffer for unpacked weights; steps run one after another

    def __init__(self, w: Int4, device, dtype, keep: bool = False):
        q, self.group, self.shape = w.q.to(device), w.group, w.q.shape[::-1]
        # [groups, out, 2], as PyTorch wants it
        self.scales = torch.stack((w.scale, w.shift), -1).transpose(0, 1).to(device, dtype).contiguous()
        self.packed = self.dense = None
        if q.is_cuda and triton:
            self.packed = torch._convert_weight_to_int4pack(q[:, ::2] << 4 | q[:, 1::2], 2)
            size = q.numel()
            if keep:
                self.dense = self._unpacked(torch.empty(size, device=device, dtype=dtype))
            elif size > len(self.scratch.get(q.device, ())):
                self.scratch[q.device] = torch.empty(size, device=device, dtype=dtype)
        else:
            scale, shift = self.scales.repeat_interleave(self.group, 0).unbind(-1)
            self.dense = (q.T.to(dtype) - 8) * scale + shift

    def __rmatmul__(self, h):
        if self.packed is not None and len(h) <= FEW:
            return torch._weight_int4pack_mm(h.contiguous(), self.packed, self.group, self.scales)
        if self._direct(h):
            return self._product(h.contiguous(), None)
        return h @ (self._unpacked(self.scratch[h.device]) if self.dense is None else self.dense)

    def plus(self, h, bias):
        """h @ self + bias, in as many launches as without."""
        if len(h) > FEW and self._direct(h):
            return self._product(h.contiguous(), bias)
        return h @ self + bias

    def _direct(self, h):
        most = MORE[0] if self.shape[0] * self.shape[1] > MORE[1] else SOME
        return self.dense is None and len(h) <= most and not self.group % 64

    def _product(self, h, bias):
        (K, N), M = self.shape, len(h)
        # Splitting the inputs as well occupies more of the GPU. Measured on an A800, for matrices of 1.5B and 7B models.
        if self.group % 128:
            block, parts = 64, min(16, max(4, -(-800 * 64 // N)), max(1, K // 128))
        else:  # a group's scales are loaded once for all of a block
            block, parts = 128, min(16 if K > 8000 else 4 if N > 30000 else 8, max(1, K // 128))
        per = -(-K // parts // block) * block
        parts, rows = -(-K // per), 16 if M <= 16 else 32 if M <= 32 else 64
        sums, out = h.new_empty((parts, M, N), dtype=torch.float32), h.new_empty(M, N)
        # Pipelining the loads (num_stages) makes this a third slower.
        _multiply[(-(-M // rows), -(-N // block), parts)](
            h, self.packed, self.scales, sums, M, K, N, per, rows, block, block, self.group,
            num_warps=8 if block > 64 and M > 32 else 4, num_stages=1)
        _add[(-(-M * N // 1024),)](sums, out if bias is None else bias, out, M * N, N, parts, bias is not None, 1024)
        return out

    def _unpacked(self, buffer):
        K, N = self.shape
        dense = buffer[:K * N].view(K, N)
        _unpack[(K // 32, -(-N // WIDE))](self.packed, self.scales, dense, N, K // 32, self.group // 32, WIDE)
        return dense


class Int4Experts:
    """[experts, in, out] weights with two inputs to a byte, and scales per group of inputs."""

    def __init__(self, experts, device):
        """experts: for each the Int4 parts that share an input."""
        experts = [Int4.cat(parts) for parts in experts]
        self.group, self.shape = experts[0].group, (len(experts), *experts[0].q.shape[::-1])
        if experts[0].q.shape[1] % 2:
            raise ValueError("4-bit experts need an even number of inputs")
        self.q = torch.stack([(w.q[:, ::2] | w.q[:, 1::2] << 4).T.to(device) for w in experts]).contiguous()
        self.scale, shift = (torch.stack([getattr(w, x).T.float().to(device) for w in experts]).contiguous()
                             for x in ("scale", "shift"))
        self.shift = shift / self.scale - 8  # weight = (digit + this) * scale

    def __len__(self):
        return len(self.q)

    def dense(self):
        q = torch.stack((self.q & 15, self.q >> 4), 2).flatten(1, 2).float()
        scale, shift = (x.repeat_interleave(self.group, 1) for x in (self.scale, self.shift))
        return (q + shift) * scale


class Fp8:
    """An [out, in] weight of e4m3 floats with a scale for every 64 x 64 block."""

    SIDE = 64  # DeepSeek uses 128; smaller blocks can be split over more GPUs

    def __init__(self, q, scale):
        self.q, self.scale = q, scale  # q holds the bits, as uint8

    @classmethod
    def from_checkpoint(cls, q, scale_inv) -> "Fp8":
        scale = scale_inv.float().repeat_interleave(2, 0).repeat_interleave(2, 1)
        return cls(q.view(torch.uint8), scale[:-(-len(q) // cls.SIDE), :-(-q.shape[1] // cls.SIDE)])

    @classmethod
    def quantize(cls, w) -> "Fp8":
        n, w = cls.SIDE, w.float()
        padded = torch.nn.functional.pad(w, (0, -w.shape[1] % n, 0, -len(w) % n))
        scale = (padded.unflatten(1, (-1, n)).unflatten(0, (-1, n)).abs().amax((1, 3)) / 448).clamp(min=1e-30)
        return cls((w / cls._spread(scale, w.shape)).to(torch.float8_e4m3fn).view(torch.uint8), scale)

    @classmethod
    def _spread(cls, scale, shape):
        return scale.repeat_interleave(cls.SIDE, -2).repeat_interleave(cls.SIDE, -1)[..., :shape[-2], :shape[-1]]

    def __len__(self):
        return len(self.q)

    @property
    def shape(self):
        return self.q.shape

    def dense(self):
        return self.q.view(torch.float8_e4m3fn).float() * self._spread(self.scale, self.q.shape)

    def to(self, device) -> "Fp8":
        return Fp8(self.q.to(device), self.scale.to(device))

    def chunk(self, n: int, dim: int) -> list["Fp8"]:
        if self.q.shape[dim] % (n * self.SIDE):
            raise ValueError(f"cannot split {self.q.shape[dim]} FP8 weights over {n} GPUs")
        return [Fp8(*x) for x in zip(self.q.chunk(n, dim), self.scale.chunk(n, dim))]

    @classmethod
    def stack(cls, experts, device) -> "Fp8":
        """One [experts, in, out] weight, from the parts of each expert that share an input."""
        def join(name):
            return torch.stack([torch.cat([getattr(p, name).to(device) for p in parts]).T for parts in experts])

        if any(p.q.shape[0] % cls.SIDE for parts in experts for p in parts[:-1]):
            raise ValueError(f"FP8 experts need a width that is a multiple of {cls.SIDE} on each GPU")
        return cls(join("q").contiguous(), join("scale").contiguous())


if triton:
    @triton.jit
    def _multiply(x, packed, scales, sums, M, K, N, per, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  GROUP: tl.constexpr):
        """sums[part, m, n]: x times the weights of the inputs from part * per on. Reads what _unpack does."""
        m, n = tl.program_id(0) * BM + tl.arange(0, BM), tl.program_id(1) * BN + tl.arange(0, BN)
        part, y = tl.program_id(2), tl.zeros((BM, BN), dtype=tl.float32)
        rows, columns = m < M, n < N
        c, digit, k = tl.arange(0, BK // 8), tl.arange(0, 8), tl.arange(0, BK)
        order = k // 32 * 32 + k // 8 % 4 * 2 + k % 4 * 8 + k % 8 // 4  # the input each digit belongs to
        for start in range(part * per, min(K, part * per + per), BK):
            a = tl.load(x + m[:, None] * K + (start + order)[None, :], mask=rows[:, None], other=0.0)
            place = ((n // 8 * (K // 32) + start // 32) * 32 + n % 8 * 4)[None, :] + (c // 4 * 32 + c % 4)[:, None]
            words = tl.load(packed + place, mask=columns[None, :], other=0)
            # as in _unpack, but making a bfloat16 of 16 + q
            bits = ((words[:, None, :] >> (digit * 4)[None, :, None] & 15) << 3 | 0x4180).to(tl.int16)
            at = (start // GROUP * N + n) * 2
            scale = tl.load(scales + at, mask=columns, other=0.0).to(tl.float32)
            shift = tl.load(scales + at + 1, mask=columns, other=0.0).to(tl.float32) - 24 * scale
            y += tl.dot(a, tl.reshape(bits.to(tl.bfloat16, bitcast=True), (BK, BN))) * scale[None, :]
            y += tl.sum(a.to(tl.float32), axis=1)[:, None] * shift[None, :]
        tl.store(sums + (part * M + m[:, None]) * N + n[None, :], y, mask=rows[:, None] & columns[None, :])

    @triton.jit
    def _add(sums, bias, out, size, N, parts: tl.constexpr, biased: tl.constexpr, wide: tl.constexpr):
        i = tl.program_id(0) * wide + tl.arange(0, wide)
        y = tl.zeros((wide,), dtype=tl.float32)
        for part in tl.static_range(parts):
            y += tl.load(sums + part * size + i, mask=i < size, other=0.0)
        if biased:
            y += tl.load(bias + i % N).to(tl.float32)
        tl.store(out + i, y.to(out.dtype.element_ty), mask=i < size)

    @triton.jit
    def _unpack(packed, scales, dense, N, tiles, per_group: tl.constexpr, wide: tl.constexpr):
        """PyTorch packs [N / 8, K / 32, 8 outputs, 4] words. Word c holds eight inputs of one output:
        2c + 0 8 16 24 1 9 17 25, lowest digit first."""
        tile, n = tl.program_id(0), tl.program_id(1) * wide + tl.arange(0, wide)
        c, digit, there = tl.arange(0, 4), tl.arange(0, 8), n < N
        place = (n // 8 * tiles + tile) * 32 + n % 8 * 4
        words = tl.load(packed + place[None, :] + c[:, None], mask=there[None, :], other=0)
        # setting the top bits of the mantissa makes a float of 16 + q without a conversion
        bits = (words[None, :, :] >> (digit * 4)[:, None, None] & 15) << 19 | 0x41800000
        at = ((tile // per_group) * N + n) * 2
        scale = tl.load(scales + at, mask=there, other=0.0).to(tl.float32)
        shift = tl.load(scales + at + 1, mask=there, other=0.0).to(tl.float32) - 24 * scale
        value = bits.to(tl.float32, bitcast=True) * scale[None, None, :] + shift[None, None, :]
        k = tile * 32 + 2 * c[None, :] + digit[:, None] % 4 * 8 + digit[:, None] // 4
        tl.store(dense + k[:, :, None] * N + n[None, None, :], value.to(dense.dtype.element_ty),
                 mask=there[None, None, :])
