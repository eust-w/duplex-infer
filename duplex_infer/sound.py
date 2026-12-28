"""Sound as input: Qwen2-Audio, and what Qwen2.5-Omni and Qwen3-Omni hear.

The server turns a recording into its log-mel spectrogram, which is a Picture like any other, see vision.py: a hash
of it stands for it in a session's log. The encoders are Whisper's, but for how they make fewer steps of the
spectrogram's, and for how far their layers see.
"""
from __future__ import annotations

import functools
import io
import math
import wave
from hashlib import blake2b

import numpy as np
import torch
import torch.nn.functional as F

RATE, HOP, FFT = 16000, 160, 400
KINDS = {"qwen2_audio": "whole", "qwen2_5_omni": "pieces", "qwen3_omni_moe": "stem"}
COUNT = "\ue002"  # in a text, for the number of a recording in the conversation
MARGIN = 4  # steps of silence that the first layers see after a recording that is padded


def settings(outer: dict) -> dict | None:
    """What the encoder needs of a config.json."""
    a, kind = outer.get("audio_config"), KINDS.get(outer.get("model_type"))
    if not a or not kind:
        return None
    return {"sounds": kind, "layers": a.get("encoder_layers", 32), "heads": a.get("encoder_attention_heads", 20), "width": a.get("d_model", 1280),
            "bands": a.get("num_mel_bins", 128), "piece": 2 * a.get("n_window", 50 if kind == "stem" else 100), "sight": a.get("n_window_infer", 800)}


def steps(kind: str, n: int, piece: int) -> int:
    """How many tokens a spectrogram of n steps becomes."""
    if kind != "stem":
        return ((n - 1) // 2 + 1) // 2
    rest = n % piece
    for _ in range(3):
        rest = (rest - 1) // 2 + 1
    return rest + n // piece * _short(piece)


def _short(n: int) -> int:
    for _ in range(3):
        n = (n - 1) // 2 + 1
    return n


# ---- in the server ---------------------------------------------------------------------------

def wav(pcm: bytes, rate: int) -> bytes:
    """Bare 16-bit samples as a file."""
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm[:len(pcm) // 2 * 2])
    return out.getvalue()


def decode(data: bytes, most: float = 3600.0) -> np.ndarray:
    """A recording as samples between -1 and 1 at 16 kHz. most: seconds."""
    try:
        with wave.open(io.BytesIO(data)) as f:
            if f.getsampwidth() == 2:
                rate, x = f.getframerate(), np.frombuffer(f.readframes(int(most * f.getframerate())), "<i2")
                return resample(x[:len(x) // f.getnchannels() * f.getnchannels()].reshape(-1, f.getnchannels()).mean(1) / 32768, rate)
    except (wave.Error, EOFError):
        pass
    try:
        import av
    except ImportError as e:
        raise ValueError("sound other than 16-bit WAV needs the av package") from e
    try:
        with av.open(io.BytesIO(data)) as box:
            stream, parts, n = box.streams.audio[0], [], 0
            rate, to = stream.rate, av.AudioResampler(format="fltp")
            for frame in box.decode(stream):
                for part in to.resample(frame):
                    parts.append(part.to_ndarray().mean(0))
                    n += len(parts[-1])
                if n > most * rate:
                    raise ValueError(f"the recording is longer than {most:.0f} s")
    except (av.error.FFmpegError, IndexError) as e:
        raise ValueError(f"cannot read the recording: {e}") from None
    if not n:
        raise ValueError("cannot read the recording: it has no sound")
    return resample(np.concatenate(parts), rate)


def resample(x: np.ndarray, rate: int, to: int = RATE) -> np.ndarray:
    """By a windowed sinc, as torchaudio does it."""
    if rate == to or not len(x):
        return x.astype(np.float32)
    g = math.gcd(rate, to)
    old, new = rate // g, to // g
    base = min(old, new) * 0.99
    reach = math.ceil(6 * old / base)
    t = (torch.arange(-reach, reach + old, dtype=torch.float64)[None] / old - torch.arange(new, dtype=torch.float64)[:, None] / new) * base
    t = t.clamp(-6, 6)
    kernel = torch.cos(t * math.pi / 12) ** 2 * torch.sinc(t) * base / old
    y = F.conv1d(F.pad(torch.from_numpy(np.asarray(x, np.float64))[None, None], (reach, reach + old)), kernel[:, None], stride=old)
    return y[0].T.flatten()[:math.ceil(new * len(x) / old)].numpy().astype(np.float32)


@functools.lru_cache
def _bands(n: int) -> torch.Tensor:
    """Slaney's filters: [frequencies, bands], linear up to 1 kHz and logarithmic from there."""
    def mel(f):
        return f * 3 / 200 if f < 1000 else 15 + math.log(f / 1000) * 27 / math.log(6.4)

    m = torch.linspace(0, mel(RATE / 2), n + 2, dtype=torch.float64)
    edges = torch.where(m < 15, m * 200 / 3, 1000 * torch.exp((m - 15) * math.log(6.4) / 27))
    f = torch.linspace(0, RATE / 2, FFT // 2 + 1, dtype=torch.float64)[:, None]
    up, down = (f - edges[:-2]) / (edges[1:-1] - edges[:-2]), (edges[2:] - f) / (edges[2:] - edges[1:-1])
    return (torch.minimum(up, down).clamp(min=0) * 2 / (edges[2:] - edges[:-2])).float()


def spectrogram(x: np.ndarray, bands: int) -> torch.Tensor:
    """Whisper's: [bands, steps]."""
    x = torch.from_numpy(x)
    power = torch.stft(x, FFT, HOP, window=torch.hann_window(FFT), return_complex=True)[:, :-1].abs() ** 2
    log = (_bands(bands).T @ power).clamp(min=1e-10).log10()
    return (torch.maximum(log, log.max() - 8) + 4) / 4


def listen(data: bytes, s: dict):
    """What a model with these settings gets to hear of a recording."""
    from .vision import Picture

    x = decode(data)
    if len(x) < FFT * 2:
        raise ValueError("the recording is too short")
    if s["sounds"] == "whole":
        if len(x) > 30 * RATE:
            raise ValueError("this model hears no more than 30 s at a time")
        n = -(-len(x) // HOP)
        mel = F.pad(spectrogram(np.pad(x, (0, 30 * RATE - len(x))), s["bands"]), (0, MARGIN))[:, :n + MARGIN]
    else:
        mel = spectrogram(x, s["bands"])
        n = mel.shape[1]
    mel = mel.contiguous().numpy()
    return Picture(blake2b(b"sound:%d:" % n + mel.tobytes(), digest_size=16).digest(), mel, 1, steps(s["sounds"], n, s["piece"]), flat=True)


# ---- on the GPU ------------------------------------------------------------------------------

def load(cfg, get, put) -> dict:
    s, root = cfg.sound, "audio_tower."

    def pair(name):
        bias = get(name + ".bias", optional=True)
        return put(get(name + ".weight")), None if bias is None else put(bias)

    w = {"first": [pair(root + n) for n in (("conv2d1", "conv2d2", "conv2d3") if s["sounds"] == "stem" else ("conv1", "conv2"))], "blocks": []}
    if s["sounds"] == "stem":
        w["join"] = pair(root + "conv_out")
    if s["sounds"] == "whole":
        w["places"] = put(get(root + "embed_positions.weight"))
        w["norm"], w["out"] = pair(root + "layer_norm"), [pair("multi_modal_projector.linear")]
    else:
        w["norm"], w["out"] = pair(root + "ln_post"), [pair(root + n) for n in (("proj1", "proj2") if s["sounds"] == "stem" else ("proj",))]
    for i in range(s["layers"]):
        b = f"{root}layers.{i}."
        w["blocks"].append({k: pair(b + n) for k, n in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.out_proj"),
                                                       ("norm1", "self_attn_layer_norm"), ("norm2", "final_layer_norm"), ("up", "fc1"), ("down", "fc2"))})
    return w


class Ear:
    """Called like vision.Encoder, with spectrograms."""

    def __init__(self, cfg, device, dtype):
        self.s, self.device, self.dtype = cfg.sound, device, dtype
        half = self.s["width"] // 2
        speeds = torch.exp(-math.log(10000) / (half - 1) * torch.arange(half).float())
        at = torch.arange(self.s["piece"])[:, None] * speeds[None]
        self.places = torch.cat((at.sin(), at.cos()), 1).to(device, dtype)

    @torch.inference_mode()
    def __call__(self, w, sounds, embed=None):
        """sounds: [recordings, bands, steps]. Returns [recordings, tokens, hidden]."""
        return torch.stack([self._hear(w["sound"], x.to(self.dtype)) for x in sounds])

    def _hear(self, w, x):
        s, kind = self.s, self.s["sounds"]
        if kind == "whole":
            n = x.shape[1] - MARGIN
            for i, layer in enumerate(w["first"]):
                x = F.gelu(F.conv1d(x[None] if not i else x, *layer, stride=1 + i, padding=1))
            n = sight = (n - 1) // 2 + 1
            x = x[0].T[:n] + w["places"][:n]
        else:
            n, piece = x.shape[1], s["piece"]
            count = -(-n // piece)
            last = n - (count - 1) * piece
            if count > 1:  # else there is nothing after it
                x = F.pad(x, (0, count * piece - n))
            x = x.view(len(x), count, -1).transpose(0, 1)  # pieces that do not hear each other yet
            if kind == "pieces":
                x = F.gelu(F.conv1d(x, *w["first"][0], padding=1))
                x[-1, :, last:] = 0
                x = F.gelu(F.conv1d(x, *w["first"][1], stride=2, padding=1)).mT
                last = (last - 1) // 2 + 1
                sight = x.shape[1]
            else:
                x = x[:, None]
                for layer in w["first"]:
                    x = F.gelu(F.conv2d(x, *layer, stride=2, padding=1))
                x = F.linear(x.permute(0, 3, 1, 2).flatten(2), *w["join"])
                last = _short(last)
                sight = x.shape[1] * (s["sight"] // piece)
            n = (count - 1) * x.shape[1] + last
            x = (x + self.places[:x.shape[1]]).flatten(0, 1)[:n]
        rows = -(-n // sight)
        width = sight if rows > 1 else n
        x = F.pad(x, (0, 0, 0, rows * width - n)).view(rows, width, -1)
        mask = None
        if rows * width > n:
            mask = (torch.arange(rows * width, device=x.device) < n).view(rows, 1, 1, width)
        for b in w["blocks"]:
            h = F.layer_norm(x, x.shape[-1:], *b["norm1"])
            q, k, v = (F.linear(h, *b[c]).view(rows, width, s["heads"], -1).transpose(1, 2) for c in "qkv")
            x = x + F.linear(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2), *b["o"])
            x = x + F.linear(F.gelu(F.linear(F.layer_norm(x, x.shape[-1:], *b["norm2"]), *b["up"])), *b["down"])
        x = x.flatten(0, 1)[:n]
        if kind != "stem":  # two steps become one
            x = x[:n // 2 * 2].view(n // 2, 2, -1).mean(1)
        x = F.layer_norm(x, x.shape[-1:], *w["norm"])
        for i, layer in enumerate(w["out"]):
            x = F.linear(F.gelu(x) if i else x, *layer)
        return x
