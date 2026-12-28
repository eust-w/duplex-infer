"""The Mimi codec: speech at 24 kHz to and from 12.5 frames per second of a few tokens each.

Both directions stream: a call takes one frame of every session in the batch, whose sessions may be
different ones each time. What a session leaves behind for its next frame, the ends of what the
convolutions read and the keys and values of the transformers, is kept in one row per session.
All of it has a fixed shape, so CUDA graphs can hold it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

RATE, FRAME = 24000, 1920  # samples per second, and per frame
RATIOS = 8, 6, 5, 4  # of the decoder; the encoder has them the other way round
HEADS, CONTEXT, PER_FRAME = 8, 250, 2  # of the transformers, which run at 25 steps per second


class _Tape:
    """What one frame leaves behind for the next, in the order in which the layers ask for it."""

    def __init__(self, rows=None):
        self.rows, self.at, self.new = rows, 0, []

    def take(self, x, *shape):
        n = shape[0] * shape[1]
        if self.rows is None:  # only to find out how much there is
            return x.new_zeros(len(x), *shape)
        self.at += n
        return self.rows[:, self.at - n:self.at].view(-1, *shape)

    def put(self, x) -> None:
        self.new.append(x.flatten(1))


class Mimi:
    def __init__(self, weights, sessions: int, codebooks: int, device):
        self.w, self.device, self.codebooks = {}, torch.device(device), codebooks
        self.weights = weights
        self.books = []
        for i in range(codebooks):
            p = "quantizer.rvq_first.vq.layers.0._codebook." if i == 0 else f"quantizer.rvq_rest.vq.layers.{i - 1}._codebook."
            used = weights.get(p + "cluster_usage").clamp(min=1e-5)
            self.books.append((weights.get(p + "embedding_sum") / used[:, None]).to(self.device, torch.float32))
        self.layers = 0
        while weights.get(f"encoder_transformer.transformer.layers.{self.layers}.norm1.weight") is not None:
            self.layers += 1
        size = len(self._get("downsample.conv.conv.conv.weight"))
        shape = 2, self.layers, sessions, CONTEXT, HEADS, size // HEADS
        self.heard, self.said = (torch.zeros(shape, device=self.device) for _ in range(2))
        self.freqs = 10000.0 ** (-torch.arange(size // HEADS // 2, device=self.device).float() * 2 * HEADS / size)
        # Running each direction once shows how much there is to remember.
        one = torch.zeros(1, dtype=torch.long, device=self.device)
        self.ears = self.mouth = None
        codes = self.encode(torch.zeros(1, FRAME, device=self.device), one, one)
        self.decode(codes, one, one)
        self.ears, self.mouth = (torch.zeros(sessions, n, device=self.device) for n in (self.ear_size, self.mouth_size))
        del self.weights  # by now everything needed is in self.w

    def _get(self, name):
        if name not in self.w:
            t = self.weights.get(name)
            self.w[name] = None if t is None else t.to(self.device, torch.float32)
        return self.w[name]

    @torch.inference_mode()
    def encode(self, pcm, slots, age):
        """pcm: [B, FRAME] samples; slots: the row of each session; age: how many frames it has had,
        0 to start over. Returns [B, codebooks]."""
        fresh = age == 0
        tape = _Tape(None if self.ears is None else self.ears[slots] * ~fresh[:, None])
        x = self._conv(tape, "encoder.model.0", pcm[:, None])
        for i, r in enumerate(reversed(RATIOS)):
            x = self._residual(tape, f"encoder.model.{1 + 3 * i}", x)
            x = self._conv(tape, f"encoder.model.{3 + 3 * i}", F.elu(x), r)
        x = self._conv(tape, f"encoder.model.{2 + 3 * len(RATIOS)}", F.elu(x))
        x = self._transformer("encoder_transformer", x, self.heard, slots, age)
        # This one starts with its first input repeated instead of with silence.
        x = self._conv(tape, "downsample.conv", x, PER_FRAME, first=fresh)
        self.ears, self.ear_size = self._keep(self.ears, slots, tape)
        codes = []
        for i, book in enumerate(self.books):
            if i < 2:  # the first token has a projection of its own; the others refine each other
                rest = F.conv1d(x, self._get(f"quantizer.rvq_{'rest' if i else 'first'}.input_proj.weight"))[..., 0]
            codes.append(torch.cdist(rest[None], book[None])[0].argmin(1))
            rest = rest - book[codes[-1]]
        return torch.stack(codes, 1)

    @torch.inference_mode()
    def decode(self, codes, slots, age):
        """The other way: [B, codebooks] to [B, FRAME]."""
        tape = _Tape(None if self.mouth is None else self.mouth[slots] * (age > 0)[:, None])
        parts = [book[codes[:, i]] for i, book in enumerate(self.books)]
        x = F.conv1d(parts[0][..., None], self._get("quantizer.rvq_first.output_proj.weight"))
        if len(parts) > 1:
            x = x + F.conv1d(sum(parts[1:])[..., None], self._get("quantizer.rvq_rest.output_proj.weight"))
        x = self._transposed(tape, "upsample.convtr", x, PER_FRAME, x.shape[1])
        x = self._transformer("decoder_transformer", x, self.said, slots, age)
        x = self._conv(tape, "decoder.model.0", x)
        for i, r in enumerate(RATIOS):
            x = self._transposed(tape, f"decoder.model.{2 + 3 * i}", F.elu(x), r)
            x = self._residual(tape, f"decoder.model.{3 + 3 * i}", x)
        x = self._conv(tape, f"decoder.model.{2 + 3 * len(RATIOS)}", F.elu(x))
        self.mouth, self.mouth_size = self._keep(self.mouth, slots, tape)
        return x[:, 0]

    @staticmethod
    def _keep(state, slots, tape):
        new = torch.cat(tape.new, 1)
        if state is not None:
            state.index_copy_(0, slots, new)
        return state, new.shape[1]

    def _conv(self, tape, name, x, stride=1, first=None):
        w = self._get(name + ".conv.conv.weight")
        n = w.shape[2] - stride
        if n:
            before = tape.take(x, x.shape[1], n)
            if first is not None:
                before = torch.where(first[:, None, None], x[..., :1], before)
            x = torch.cat((before, x), -1)
            tape.put(x[..., -n:])
        return F.conv1d(x, w, self._get(name + ".conv.conv.bias"), stride)

    def _transposed(self, tape, name, x, stride, groups=1):
        w, bias = (self._get(f"{name}.convtr.convtr.{part}") for part in ("weight", "bias"))
        n = w.shape[2] - stride
        x = F.conv_transpose1d(x, w, None, stride, groups=groups)
        body = x[..., :-n] + F.pad(tape.take(x, x.shape[1], n), (0, x.shape[-1] - 2 * n))
        tape.put(x[..., -n:])
        return body if bias is None else body + bias[:, None]

    def _residual(self, tape, name, x):
        return x + self._conv(tape, name + ".block.3", F.elu(self._conv(tape, name + ".block.1", F.elu(x))))

    def _transformer(self, name, x, kv, slots, age):
        """x: [B, size, PER_FRAME]. The keys and values form a ring of the last CONTEXT steps."""
        x, B, get = x.transpose(1, 2), len(x), self._get
        now = age[:, None] * PER_FRAME + torch.arange(PER_FRAME, device=x.device)  # [B, 2]
        ring, rows = torch.arange(CONTEXT, device=x.device), slots[:, None]
        last = now[:, -1:]
        step = last - (last - ring) % CONTEXT  # which step each place of the ring holds, below 0 if none
        seen = ((step >= 0)[:, None] & (step[:, None] <= now[..., None]))[:, None]
        angle = now[..., None, None].float() * self.freqs
        cos, sin = angle.cos(), angle.sin()

        def turn(t):  # pairs neighbouring dimensions
            a, b = t[..., 0::2], t[..., 1::2]
            return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

        for i in range(self.layers):
            p = f"{name}.transformer.layers.{i}."
            h = F.layer_norm(x, x.shape[-1:], get(p + "norm1.weight"), get(p + "norm1.bias"))
            q, k, v = F.linear(h, get(p + "self_attn.in_proj_weight")).view(B, PER_FRAME, 3, HEADS, -1).unbind(2)
            for pool, new in zip((kv[0, i], kv[1, i]), (turn(k), v)):
                pool[rows, now % CONTEXT] = new
            k, v = (pool[slots].transpose(1, 2) for pool in (kv[0, i], kv[1, i]))
            h = F.scaled_dot_product_attention(turn(q).transpose(1, 2), k, v, seen).transpose(1, 2).flatten(2)
            x = x + F.linear(h, get(p + "self_attn.out_proj.weight")) * get(p + "layer_scale_1.scale")
            h = F.layer_norm(x, x.shape[-1:], get(p + "norm2.weight"), get(p + "norm2.bias"))
            h = F.linear(F.gelu(F.linear(h, get(p + "linear1.weight"))), get(p + "linear2.weight"))
            x = x + h * get(p + "layer_scale_2.scale")
        return x.transpose(1, 2)
