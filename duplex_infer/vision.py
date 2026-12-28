"""Images and videos, for Qwen2.5-VL, Qwen3-VL and Qwen3.5, and images for the models in sights.py.

The server decodes an image and scales it to the size at which the model shall see it: a Picture. In a
session's log it stands as one entry per token, which names the picture by a hash of its pixels, so that
whatever works on logs works with images too: equal prefixes share their keys, and an edit takes a picture
back like a word. The engine keeps what the encoder made of the pictures it needs next to the KV pool,
where the model looks it up as if it were part of the embedding table: a graph need not know of images.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import importlib.util
import io
import json
import logging
import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2b
from urllib.parse import urlsplit

import numpy as np
import torch
import torch.nn.functional as F

from . import sights, sound
from .ops import turn

log = logging.getLogger("duplex_infer")
FLASH = importlib.util.find_spec("flashinfer") is not None
MARK = 1 << 152  # entries of a log from here on are parts of pictures: MARK + hash (16 bytes) + index (3 bytes)
INDEX = (1 << 24) - 1
MARKS = re.compile("(\ue000[0-9a-f]{32}\ue001)")  # see Picture.mark
MOST = 256  # images per request


@dataclass(frozen=True)
class Picture:
    digest: bytes
    pixels: np.ndarray = field(repr=False, compare=False)  # [height, width, 3], 8 bits each; of a video [layers, 2, height, width, 3]
    rows: int  # of tokens
    columns: int
    times: tuple[int, ...] = (0,)  # position in time of each layer of rows and columns
    more: int = 0  # tokens besides those, that end rows
    flat: bool = False  # whether positions go on inside as in a text

    @classmethod
    def of(cls, pixels: np.ndarray, side: int, times=(0,), **more) -> "Picture":
        """side: how many pixels a token covers in each direction."""
        h, w = pixels.shape[-3:-1]
        about = b"%d,%d" % (h, w) + (b"" if pixels.ndim == 3 else repr(tuple(times)).encode()) + b":"
        return cls(blake2b(about + pixels.tobytes(), digest_size=16).digest(), pixels, h // side, w // side, tuple(times), **more)

    def __len__(self) -> int:
        return self.rows * self.columns * len(self.times) + self.more

    @property
    def shift(self) -> int:
        """By how much the position grows less than the number of tokens (which is negative)."""
        return 0 if self.flat else max(self.rows, self.columns, self.times[-1] + 1) - len(self)

    @property
    def mark(self) -> str:
        """Stands for it in a text until that is encoded."""
        return f"\ue000{self.digest.hex()}\ue001"

    @property
    def tokens(self) -> list[int]:
        first = MARK | int.from_bytes(self.digest, "big") << 24
        return list(range(first, first + len(self)))


@dataclass
class Seen:
    """What an image or a video becomes in a text: marks, and what the model wants around them."""
    text: str
    pictures: list[Picture]
    end: str = ""  # of the text: what templates write after an image themselves

    @property
    def bare(self) -> str:
        """For a text that is in the model's format already."""
        return self.text.removesuffix(self.end)


def unfold(config: dict) -> dict:
    """Of a model that also speaks, the part that listens, sees and answers in text."""
    if inner := config.get("thinker_config"):
        more = {k: v for k, v in config.items() if k == "quantization_config"}
        config = {**more, **inner, "model_type": config["model_type"]}
    return {**config, "model_type": config["model_type"].removesuffix("_thinker")}


def digest(token: int) -> bytes:
    return (token >> 24 & (1 << 128) - 1).to_bytes(16, "big")


# ---- in the server ---------------------------------------------------------------------------

def fit(height: int, width: int, side: int, least: int, most: int) -> tuple[int, int]:
    """The size at which a model sees an image, as it was trained: a multiple of side in each direction, with
    about the same proportions, and between least and most pixels."""
    if max(height, width) > 200 * min(height, width):
        raise ValueError("the longer side of an image must not be more than 200 times the shorter one")
    h, w = (max(side, round(x / side) * side) for x in (height, width))
    if h * w > most:
        by = math.sqrt(height * width / most)
        h, w = (max(side, math.floor(x / by / side) * side) for x in (height, width))
    elif h * w < least:
        by = math.sqrt(least / (height * width))
        h, w = (math.ceil(x * by / side) * side for x in (height, width))
    return h, w


class Eyes:
    """Turns the images in requests into pictures."""

    PIXELS = 100_000_000  # refuse to decode anything larger
    BYTES = 32 * 2**20
    VIDEO_BYTES = 256 * 2**20
    FRAMES = 768
    around = "<|vision_start|>", "<|vision_end|>"
    here = "<|vision_start|><|image_pad|><|vision_end|>"  # where an image goes in a text that is already in the model's format

    @classmethod
    def of(cls, model_dir: str, *options) -> "Eyes | None":
        with open(os.path.join(model_dir, "config.json")) as f:
            config = unfold(json.load(f))
        if config["model_type"] == "qwen2_audio":
            return Ears(model_dir, *options)
        if config["model_type"] in QWEN:
            return cls(model_dir, *options)
        return LOOKS[k](model_dir, *options) if (k := sights.kind(config)) and "vision_config" in config else None

    def __init__(self, model_dir: str, most: int, domains: tuple[str, ...] = ()):
        """most: tokens per image; domains: from where images may be fetched, "*" being anywhere."""
        with open(os.path.join(model_dir, "config.json")) as f:
            config = unfold(json.load(f))
        found = []
        for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
            path, some = os.path.join(model_dir, name), {}
            if os.path.exists(path):
                with open(path) as f:
                    some = json.load(f)
            found.append(some)
        options, self.films = found
        self.domains, self.config, self.options, self.tokens = domains, config, options, most
        if (ears := sound.settings(config)) is None:
            self.hear = None
        self.ears = ears
        self._settle(config.get("vision_config") or {}, options.get("size") or {}, options, most)

    def _settle(self, v: dict, size: dict, options: dict, most: int) -> None:
        self.side = v["patch_size"] * v["spatial_merge_size"]
        self.least = options.get("min_pixels") or size.get("shortest_edge") or 4 * self.side ** 2
        self.most = min(options.get("max_pixels") or size.get("longest_edge") or 1 << 24, most * self.side ** 2)
        self.least = min(self.least, self.most)
        self.timed = self.config["model_type"] in ("qwen2_5_vl", "qwen2_5_omni", "qwen3_omni_moe")  # its videos are one picture with positions in time
        # Pixels of a video: for each frame, or for later models in all.
        size = self.films.get("size") or {}
        if self.config["model_type"] == "qwen2_5_omni":
            self.here, self.around = "<|vision_bos|><|IMAGE|><|vision_eos|>", ("<|vision_bos|>", "<|vision_eos|>")
        self.span = (size.get("shortest_edge") or self.films.get("min_pixels") or (128 * self.side ** 2 if self.timed else 4096),
                     size.get("longest_edge") or self.films.get("max_pixels") or (768 * self.side ** 2 if self.timed else 24576 * 1024))

    def decode(self, data: bytes):
        """An image in RGB."""
        try:
            from PIL import Image, ImageOps
        except ImportError as e:
            raise ValueError("images need the pillow package") from e
        try:
            image = Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP", "GIF", "BMP"))
            if image.width * image.height > self.PIXELS:
                raise ValueError(f"the image has {image.width}x{image.height} pixels, which is too many")
            image = ImageOps.exif_transpose(image)
            if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:  # on white, not on whatever is hidden behind
                image = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
            image = image.convert("RGB")
        except (OSError, SyntaxError, Image.DecompressionBombError) as e:
            raise ValueError(f"cannot read the image: {e}") from None
        return image

    def look(self, data: bytes) -> Seen:
        """An image, which is one picture or several."""
        return self.show(self.decode(data))

    def show(self, image) -> Seen:
        picture = self.picture(image)
        return Seen(picture.mark.join(self.around), [picture])

    def hear(self, data: bytes) -> Seen:
        picture = sound.listen(data, self.ears)
        return Seen(picture.mark.join({"pieces": ("<|audio_bos|>", "<|audio_eos|>"), "stem": ("<|audio_start|>", "<|audio_end|>"),
                                       "whole": (f"Audio {sound.COUNT}: <|audio_bos|>", "<|audio_eos|>\n")}[self.ears["sounds"]]), [picture])

    def picture(self, image) -> Picture:
        from PIL import Image

        h, w = fit(image.height, image.width, self.side, self.least, self.most)
        if image.size != (w, h):
            image = image.resize((w, h), Image.Resampling.BICUBIC)
        return Picture.of(np.asarray(image), self.side)

    # ---- videos ----

    def frames(self, total: int, rate: float) -> list[int]:
        """Which frames of a video the model is shown: two per second."""
        n = min(max(int(total / rate * 2), 4), self.FRAMES, total)
        if self.timed:
            n = max(2, min(n, total) // 2 * 2) if total > 1 else 1
            return [int(i * total / n) for i in range(n)]
        return np.linspace(0, total - 1, n).round().astype(int).tolist()

    def watch(self, data: bytes) -> Seen:
        from PIL import Image

        frames, at, rate, total = film(data, self.frames)
        n = len(frames)
        if len(frames) % 2:  # they go in pairs
            frames, at = frames + frames[-1:], at + at[-1:]
        height, width, _ = frames[0].shape
        pairs, least, most = len(frames) // 2, *self.span
        if self.timed:  # so many pixels for each frame, but in all no more than there is room for
            most = min(most, self.tokens * self.side ** 2 // pairs)
        else:
            least, most = least / pairs / 2, min(most / pairs / 2, self.tokens * self.side ** 2)
        h, w = fit(height, width, self.side, least if least < most else 0, most)
        pixels = np.stack([np.asarray(Image.fromarray(x).resize((w, h), Image.Resampling.BICUBIC)) for x in frames]).reshape(pairs, 2, h, w, 3)
        if not self.timed:  # each pair is a picture, after the time it was taken at
            out = [Picture.of(x[None], self.side) for x in pixels]
            return Seen("".join(f"<{(at[2 * i] + at[2 * i + 1]) / 2 / rate:.1f} seconds><|vision_start|>{p.mark}<|vision_end|>" for i, p in enumerate(out)), out)
        apart = 2 * total / rate / n * self.config.get("position_id_per_seconds", self.config["vision_config"].get("tokens_per_second", 4))
        picture = Picture.of(pixels, self.side, [int(i * apart) for i in range(pairs)])
        return Seen(picture.mark.join(self.around), [picture])

    async def _fetch(self, url: str, most: int) -> bytes:
        import aiohttp

        host = urlsplit(url).hostname or ""
        if "*" not in self.domains and host not in self.domains:
            raise ValueError(f"files from {host or 'there'} are not allowed: send them as data: URLs, or start the server with --image-domain")
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as http:
                async with http.get(url, allow_redirects=False) as res:  # one could lead to a place that is not allowed
                    if res.status != 200:
                        raise ValueError(f"cannot fetch the image: status {res.status}")
                    data = b""
                    async for chunk in res.content.iter_chunked(1 << 16):
                        data += chunk
                        if len(data) > most:
                            raise ValueError("the file is too large")
                    return data
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise ValueError(f"cannot fetch the image: {type(e).__name__}") from None

    async def open(self, url: str, kind: str = "image") -> Seen:
        """kind: image, video or audio."""
        if not isinstance(url, str):
            raise ValueError(f"{kind}s have to be given as URLs")
        take = {"image": self.look, "video": getattr(self, "watch", None), "audio": getattr(self, "hear", None)}[kind]
        if take is None:
            raise ValueError(f"this model takes no {kind}")
        most = self.BYTES if kind == "image" else self.VIDEO_BYTES
        if url.startswith("data:"):
            head, _, body = url.partition(",")
            if not head.endswith(";base64"):
                raise ValueError("data: URLs have to be base64")
            try:
                data = base64.b64decode(body, validate=True)
            except binascii.Error as e:
                raise ValueError(f"cannot read the {kind}: {e}") from None
            if head.startswith("data:audio/pcm"):  # samples alone, as the Realtime protocol has them
                data = sound.wav(data, int((re.search(r"rate=(\d+)", head) or (0, 24000))[1]))
            if len(data) > most:
                raise ValueError("the file is too large")
        elif url.startswith(("http://", "https://")):
            data = await self._fetch(url, most)
        else:
            raise ValueError("files have to be data:, http: or https: URLs")
        return await asyncio.get_running_loop().run_in_executor(None, take, data)


class Ears(Eyes):
    """Of a model that hears and does not see."""
    here, look, watch = "<|audio_bos|><|AUDIO|><|audio_eos|>", None, None

    def _settle(self, v, size, options, most) -> None:
        pass


class Tiles(Eyes):
    """InternVL cuts an image into squares, and adds all of it once more in the size of one."""
    here = "<IMG_CONTEXT>"

    def _settle(self, v, size, options, most) -> None:
        v = sights.settings(self.config)
        self.size, self.each = v["image_size"], (v["image_size"] // v["patch_size"] // v["merge"]) ** 2
        self.least = options.get("min_patches") or self.config.get("min_dynamic_patch") or 1
        self.most = max(1, min(options.get("max_patches") or self.config.get("max_dynamic_patch") or 12, most // self.each - 1))

    def grid(self, width: int, height: int) -> tuple[int, int]:
        """Columns and rows of the squares: the shape most like the image's."""
        best, off = (1, 1), float("inf")
        for c, r in sorted(((c, r) for c in range(1, self.most + 1) for r in range(1, self.most + 1) if self.least <= c * r <= self.most), key=lambda x: x[0] * x[1]):
            d = abs(width / height - c / r)
            if d < off or d == off and width * height > 0.5 * self.size ** 2 * c * r:
                best, off = (c, r), d
        return best

    def square(self, image) -> Picture:
        from PIL import Image

        n = self.size
        pixels = np.asarray(image if image.size == (n, n) else image.resize((n, n), Image.Resampling.BICUBIC))
        return Picture.of(pixels, n // math.isqrt(self.each), flat=True)

    def show(self, image) -> Seen:
        from PIL import Image

        n, (c, r) = self.size, self.grid(*image.size)
        whole = image.resize((n * c, n * r), Image.Resampling.BICUBIC)
        out = [self.square(whole.crop((x * n, y * n, (x + 1) * n, (y + 1) * n))) for y in range(r) for x in range(c)]
        if len(out) > 1:
            out.append(self.square(image))
        return Seen(f"<img>{''.join(p.mark for p in out)}</img>\n", out, "\n")

    def frames(self, total: int, rate: float) -> list[int]:
        n = min(max(int(total / rate * 2), 4), 64, total)
        return [int(total / n * (i + 0.5)) for i in range(n)]

    def watch(self, data: bytes) -> Seen:
        from PIL import Image

        out = [self.square(Image.fromarray(x)) for x in film(data, self.frames)[0]]
        return Seen("\n".join(f"Frame{i + 1}: <img>{p.mark}</img>" for i, p in enumerate(out)) + "\n", out)


class Rows(Eyes):
    """Pixtral and Mistral 3 see images in their own size, with a token after each row."""
    here, watch = "[IMG]", None

    def _settle(self, v, size, options, most) -> None:
        v = sights.settings(self.config)
        self.side = v["patch_size"] * v["merge"]
        self.most, self.room = size.get("longest_edge") or v["image_size"], most

    def show(self, image) -> Seen:
        from PIL import Image

        by, n = max(image.width / self.most, image.height / self.most, 1), self.side
        while True:
            w, h = (-(-max(1, math.floor(x / by)) // n) * n for x in image.size)
            if h // n * (w // n + 1) <= self.room:
                break
            by *= 1.01  # no image takes more tokens than there is room for
        picture = Picture.of(np.asarray(image.resize((w, h), Image.Resampling.BICUBIC)), n, more=h // n, flat=True)
        return Seen(picture.mark, [picture])


class Square(Eyes):
    """Gemma 3 sees any image as a square of one size."""
    here, watch, around, way = "<start_of_image>", None, ("\n\n<start_of_image>", "<end_of_image>\n\n"), "BILINEAR"

    def _settle(self, v, size, options, most) -> None:
        v = sights.settings(self.config)
        self.size = size.get("height") or v["image_size"]
        self.side = self.size // math.isqrt(v["tokens"])

    def show(self, image) -> Seen:
        from PIL import Image

        picture = Picture.of(np.asarray(image.resize((self.size, self.size), Image.Resampling[self.way])), self.side, flat=True)
        return Seen(f"{self.around[0]}{picture.mark}{self.around[1]}", [picture], "\n" if self.around[1] == "\n" else "")


class Middle(Square):
    """LLaVA sees the middle of an image."""
    here, around, way = "<image>", ("", "\n"), "BICUBIC"

    def _settle(self, v, size, options, most) -> None:
        v = sights.settings(self.config)
        self.size, self.side = v["image_size"], v["patch_size"]

    def show(self, image) -> Seen:
        from PIL import Image

        n, by = self.size, self.size / min(image.size)
        w, h = (n if x == min(image.size) else int(x * by) for x in image.size)
        left, top = (w - n) // 2, (h - n) // 2
        return super().show(image.resize((w, h), Image.Resampling.BICUBIC).crop((left, top, left + n, top + n)))


QWEN = ("qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen2_5_omni", "qwen3_omni_moe")
LOOKS = {"internvl": Tiles, "pixtral": Rows, "siglip": Square, "clip": Middle}


def film(data: bytes, choose) -> tuple[list[np.ndarray], list[int], float, int]:
    """Decodes a video. choose: (frames, frames per second) -> which to take. Returns those, in RGB, which they are, the rate, and how many there are."""
    try:
        import av
    except ImportError:
        return _film(data, choose)
    try:
        with av.open(io.BytesIO(data)) as box:
            stream = box.streams.video[0]
            stream.thread_type = "AUTO"
            rate = float(stream.average_rate or stream.guessed_rate or 24)
            total = stream.frames or sum(1 for _ in box.decode(stream))
        if not total:
            raise ValueError("cannot read the video: it has no pictures")
        at = choose(total, rate)
        wanted, out = set(at), {}
        with av.open(io.BytesIO(data)) as box:
            for i, frame in enumerate(box.decode(box.streams.video[0])):
                if frame.width * frame.height > Eyes.PIXELS // 4:
                    raise ValueError("the video has too many pixels")
                if i in wanted:
                    out[i] = frame.to_ndarray(format="rgb24")
                if len(out) == len(wanted):
                    break
    except (av.error.FFmpegError, IndexError) as e:
        raise ValueError(f"cannot read the video: {e}") from None
    if not out:
        raise ValueError("cannot read the video: it has no pictures")
    last = max(out)  # files may promise more than they have
    return [out.get(i, out[last]) for i in at], at, rate, total


def _film(data: bytes, choose):
    try:
        import cv2
    except ImportError as e:
        raise ValueError("videos need the av or opencv-python-headless package") from e
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data)
        f.flush()
        box = cv2.VideoCapture(f.name)
        total, rate = int(box.get(cv2.CAP_PROP_FRAME_COUNT)), box.get(cv2.CAP_PROP_FPS) or 24.0
        if not box.isOpened() or total < 1:
            raise ValueError("cannot read the video")
        if box.get(cv2.CAP_PROP_FRAME_WIDTH) * box.get(cv2.CAP_PROP_FRAME_HEIGHT) > Eyes.PIXELS // 4:
            raise ValueError("the video has too many pixels")
        at, out = choose(total, rate), {}
        for i in range(max(at) + 1):
            if not box.grab():
                break
            if i in at:
                out[i] = cv2.cvtColor(box.retrieve()[1], cv2.COLOR_BGR2RGB)
        box.release()
    if not out:
        raise ValueError("cannot read the video: it has no pictures")
    last = max(out)
    return [out.get(i, out[last]) for i in at], at, rate, total


def link(part) -> tuple[str, str] | None:
    """Of an image, video or sound in a message, what it is and its URL, in any of the ways that protocols write one; None
    if it is something else."""
    if not isinstance(part, dict):
        return None
    if part.get("type") in ("video_url", "input_video", "video", "audio_url", "audio"):
        kind = "video" if "video" in part["type"] else "audio"
        url = part.get(part["type"]) or part.get(f"{kind}_url") or part.get(kind)
        return kind, url.get("url") if isinstance(url, dict) else url or ""
    if part.get("type") == "input_audio":  # OpenAI's, which has no URL
        given = part.get("input_audio") or {}
        return "audio", given.get("url") or f"data:audio/{given.get('format', 'wav')};base64,{given.get('data', '')}"
    url = picture(part)
    return None if url is None else ("image", url)


def picture(part: dict) -> str | None:
    if part.get("type") in ("image_url", "input_image"):  # OpenAI's
        url = part.get("image_url")
        return url.get("url") if isinstance(url, dict) else url or ""
    if part.get("type") == "image":
        source = part.get("source") or {}  # Anthropic's
        if source.get("type") == "base64":
            return f"data:{source.get('media_type', '')};base64,{source.get('data', '')}"
        return source.get("url") or part.get("image") or ""
    return None


async def see(eyes: Eyes | None, x, pictures: dict[str, Picture]):
    """Puts marks in place of the images anywhere in a request, and adds the pictures that they stand for."""
    if isinstance(x, list):
        return [await see(eyes, v, pictures) for v in x]
    if not isinstance(x, dict):
        return x
    found = link(x)
    if found is None:
        return {k: await see(eyes, v, pictures) if isinstance(v, (dict, list)) else v for k, v in x.items()}
    if eyes is None:
        raise ValueError(f"this model takes no {found[0]}s")
    if len(pictures) >= MOST:
        raise ValueError(f"more than {MOST} images")
    seen = await eyes.open(found[1], found[0])
    pictures.update((p.mark, p) for p in seen.pictures)
    return {"type": "text", "text": seen.text}


# ---- in the engine ---------------------------------------------------------------------------

@dataclass
class View:
    """A picture in a session's log."""
    start: int
    picture: Picture
    shift: int  # from the place in the log to the position, for what follows

    @property
    def end(self) -> int:
        return self.start + len(self.picture)


def places(views: list[View], a: int, end: int) -> tuple[list[int], list[int], list[int]]:
    """The position in time, height and width of the entries from a to end. After a picture, all go on from its larger side."""
    if not views or a >= views[-1].end:
        shift = views[-1].shift if views else 0
        p = list(range(a + shift, end + shift))
        return p, p, p
    t, h, w, shift = [], [], [], 0
    for v in views:
        if v.end <= a:
            shift = v.shift
            continue
        if v.start >= end:
            break
        for x in (t, h, w):
            x += range(a + shift, v.start + shift)
        first, p = v.start + shift, v.picture
        inside = range(max(a, v.start) - v.start, min(end, v.end) - v.start)
        if p.flat:
            for x in (t, h, w):
                x += (first + i for i in inside)
        else:
            t += [first + p.times[i // (p.rows * p.columns)] for i in inside]
            h += [first + i // p.columns % p.rows for i in inside]
            w += [first + i % p.columns for i in inside]
        a, shift = max(a, min(end, v.end)), v.shift
    for x in (t, h, w):
        x += range(a + shift, end + shift)
    return t, h, w


class Gallery:
    """Which pictures a GPU has at hand, and where. The least recently used give way."""

    def __init__(self, size: int):
        self.size = size
        self.clear()

    def clear(self) -> None:
        self.free, self.places = list(range(self.size - 1, -1, -1)), OrderedDict()

    def hang(self, pictures: list[Picture]) -> list[tuple[Picture, list[int]]]:
        """Makes room for all of these, which have to fit. Returns those that are new, and their places."""
        for p in pictures:
            if p.digest in self.places:
                self.places.move_to_end(p.digest)
        new = [p for p in pictures if p.digest not in self.places]
        keep, out = {p.digest for p in pictures}, []
        for p in new:
            while len(self.free) < len(p):
                oldest = next(d for d in self.places if d not in keep)
                self.free += self.places.pop(oldest)
            at = [self.free.pop() for _ in range(len(p))]
            self.places[p.digest] = at
            out.append((p, at))
        return out


# ---- on the GPU ------------------------------------------------------------------------------

def features(cfg) -> int:
    """How many values the encoder makes per token: an embedding, and for Qwen3-VL as much to be added after each of the first layers."""
    return cfg.hidden_size * (1 + len((cfg.vision or {}).get("deepstack_visual_indexes") or ()))


def load(cfg, get, put) -> dict:
    """The encoder's weights."""
    v = cfg.vision

    def pair(name, optional=False):
        bias = get(f"visual.{name}.bias", optional=optional)
        return put(get(f"visual.{name}.weight")), None if bias is None else put(bias)

    # An image is a video of two equal pictures, so the two halves of the first layer can be added up.
    patch = get("visual.patch_embed.proj.weight")
    w = {"patch": put(patch.to(torch.promote_types(patch.dtype, torch.float32)).sum(2).flatten(1)), "pair": put(patch.transpose(1, 2).flatten(1))}
    bias = get("visual.patch_embed.proj.bias", optional=True)
    w["patch_bias"] = None if bias is None else put(bias)
    new = "num_position_embeddings" in v
    if new:
        w["places"] = put(get("visual.pos_embed.weight"))
    w["blocks"] = []
    for i in range(v["depth"]):
        b, names = f"blocks.{i}.", ("linear_fc1", "linear_fc2") if new else ("gate_proj", "up_proj", "down_proj")
        apart = get(f"visual.{b}attn.q.weight", optional=True) is not None  # in the Omni models
        qkv = [torch.cat(x) for x in zip(*(pair(b + "attn." + x) for x in "qkv"))] if apart else pair(b + "attn.qkv")
        w["blocks"].append({"norm1": pair(b + "norm1", True), "norm2": pair(b + "norm2", True), "qkv": qkv, "o": pair(b + "attn.proj"),
                            "mlp": [pair(f"{b}mlp.{n}") for n in names]})
    if new and get("visual.merger.ln_q.weight", optional=True) is not None:  # Qwen3-Omni
        w["mergers"] = [[pair(f"{m}.{n}") for n in ("ln_q", "mlp.0", "mlp.2")]
                        for m in ("merger", *(f"merger_list.{i}" for i in range(len(v.get("deepstack_visual_indexes") or ()))))]
    elif new:
        w["mergers"] = [[pair(f"{m}.{n}") for n in ("norm", "linear_fc1", "linear_fc2")]
                        for m in ("merger", *(f"deepstack_merger_list.{i}" for i in range(len(v.get("deepstack_visual_indexes") or ()))))]
    else:
        w["mergers"] = [[pair("merger.ln_q", True), pair("merger.mlp.0"), pair("merger.mlp.2")]]
    return w


class Spans:
    """Attention among tokens that lie one after another, where each span of them only sees itself."""
    broken = False  # whether FlashInfer's has failed

    def __init__(self, lens: list[int], heads: int, width: int, device, dtype, room=None):
        self.packed, self.more = None, -width % 64  # its kernels want a multiple of 64; zeros change no product
        if room is not None and not Spans.broken:
            try:
                import flashinfer

                ends = torch.tensor([0, *lens]).cumsum(0).int()
                self.packed = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(room)
                self.packed.plan(ends.to(device), ends.to(device), heads, heads, width + self.more, causal=False, sm_scale=width ** -0.5,
                                 q_data_type=dtype, kv_data_type=dtype, disable_split_kv=True)  # or it would need far more room
                return
            except Exception as e:
                log.warning("encoding pictures with PyTorch's attention, one size at a time: %s", e)
                self.packed, Spans.broken = None, True
        sizes = torch.tensor(lens)
        starts = sizes.cumsum(0) - sizes
        # Those of equal length are computed together.
        self.alike = [(starts[sizes == n][:, None] + torch.arange(int(n))).to(device) for n in sizes.unique()]

    def __call__(self, q, k, v):
        """[tokens, heads, width] each."""
        if self.packed:
            return self.packed.run(*(F.pad(x, (0, self.more)) if self.more else x.contiguous() for x in (q, k, v)))[..., :q.shape[-1]]
        out = torch.empty_like(q)
        for at in self.alike:  # [spans, tokens]
            out[at] = F.scaled_dot_product_attention(*(x[at].transpose(1, 2) for x in (q, k, v))).transpose(1, 2)
        return out


class Encoder:
    packs = True  # takes pictures of different sizes at once

    def __init__(self, cfg, device, dtype, path: str | None):
        self.cfg, self.v, self.device, self.dtype = cfg, cfg.vision, device, dtype
        self.new = "num_position_embeddings" in self.v
        self.layouts: OrderedDict = OrderedDict()
        mean, std = ([0.5] * 3, [0.5] * 3) if self.new else ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
        if path and os.path.exists(file := os.path.join(path, "preprocessor_config.json")):
            with open(file) as f:
                c = json.load(f)
            mean, std = c.get("image_mean", mean), c.get("image_std", std)
        self.mean, self.std = (torch.tensor(x, device=device, dtype=torch.float32) for x in (mean, std))
        # Scratch space for the plans of FlashInfer's attention, over windows and whole pictures.
        self.rooms = [torch.zeros(32 << 20, dtype=torch.uint8, device=device) if FLASH and device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
                      else None for _ in range(2)]

    def _layout(self, H: int, W: int) -> dict:
        """What depends on the size alone; H, W: patches."""
        if (H, W) in self.layouts:
            self.layouts.move_to_end((H, W))
            return self.layouts[H, W]
        v, m = self.v, self.v["spatial_merge_size"]
        rows, cols = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")

        def group(x):  # the patches that become one token come one after another
            return x.reshape(H // m, m, W // m, m).transpose(1, 2).reshape(-1)

        rows, cols = group(rows), group(cols)
        out, order = {}, None
        if self.new:
            side = int(v["num_position_embeddings"] ** 0.5)

            def taps(x, n):
                at = x.float() * (side - 1) / max(n - 1, 1)
                low = at.floor()
                return torch.stack((low, (low + 1).clamp(max=side - 1)), 1).long(), torch.stack((1 - (at - low), at - low), 1)

            (r, rw), (c, cw) = taps(rows, H), taps(cols, W)
            out["taps"] = (r[:, :, None] * side + c[:, None]).flatten(1).to(self.device)
            out["weights"] = (rw[:, :, None] * cw[:, None]).flatten(1).to(self.device, self.dtype)[..., None]
        else:
            size = v["window_size"] // v["patch_size"] // m
            h, w = torch.meshgrid(torch.arange(H // m), torch.arange(W // m), indexing="ij")
            window = (h // size * (W // m) + w // size).flatten()  # to which one each token belongs
            order = torch.argsort(window, stable=True)
            out["back"] = torch.argsort(order).to(self.device)
            sizes = torch.unique_consecutive(window[order], return_counts=True)[1] * m * m
            out["windows"] = sizes.tolist()
            unit = (order[:, None] * m * m + torch.arange(m * m)).flatten()
            out["order"] = unit.to(self.device)
            rows, cols = rows[unit], cols[unit]
        half = v["hidden_size"] // v["num_heads"] // 2
        inv = 1.0 / 10000.0 ** (torch.arange(0, half, 2).float() / half)
        ang = torch.cat((torch.outer(rows.float(), inv), torch.outer(cols.float(), inv)), 1).repeat(1, 2)
        out["cos"], out["sin"] = (x.to(self.device, torch.promote_types(self.dtype, torch.float32)) for x in (ang.cos(), ang.sin()))
        self.layouts[H, W] = out
        if len(self.layouts) > 64:
            self.layouts.popitem(last=False)
        return out

    def _pack(self, sizes: list[tuple[int, int]]) -> dict:
        """The layout of pictures one after another."""
        parts, m = [self._layout(*size) for size in sizes], self.v["spatial_merge_size"] ** 2
        out, start = {}, 0
        for key in ("cos", "sin", "taps", "weights"):
            if key in parts[0]:
                out[key] = torch.cat([p[key] for p in parts]) if len(parts) > 1 else parts[0][key]
        if not self.new:
            order, back = [], []
            for p, (H, W) in zip(parts, sizes):
                order.append(p["order"] + start)
                back.append(p["back"] + start // m)
                start += H * W
            out["order"], out["back"] = torch.cat(order), torch.cat(back)
        heads = self.v["num_heads"]
        facts = heads, self.v["hidden_size"] // heads, self.device, self.dtype
        out["whole"] = Spans([H * W for H, W in sizes], *facts, self.rooms[0])
        out["parts"] = out["whole"] if self.new else Spans([n for p in parts for n in p["windows"]], *facts, self.rooms[1])
        return out

    def _attend(self, w, x, layout, whole: bool):
        (N, C), spans = x.shape, layout["whole" if whole else "parts"]
        q, k, v = (x := F.linear(x, *w["qkv"]).view(N, 3, self.v["num_heads"], -1)).unbind(1)
        cos, sin = layout["cos"], layout["sin"]
        if spans.packed and turn and cos.dtype == torch.float32:  # all of it in one launch
            H, D = q.shape[1:]
            if (wide := D + spans.more) in (64, 128):
                out = x.new_empty(3, N, H, wide)
                turn[(-(-N // 16), H)](x.contiguous(), cos, sin, out, N, H, D, wide, 16)
                return F.linear(spans.packed.run(*out)[..., :D].reshape(N, C), *w["o"])
        cos, sin = cos[:, None], sin[:, None]

        def rotate(x):
            a, b = x.to(cos.dtype).chunk(2, -1)
            return (x * cos + torch.cat((-b, a), -1) * sin).to(self.dtype)

        return F.linear(spans(rotate(q), rotate(k), v).reshape(N, C), *w["o"])

    def _merge(self, w, x, first: bool):
        """Four patches become one token."""
        norm, one, two = w
        m = self.v["spatial_merge_size"] ** 2
        if not self.new:
            x = F.rms_norm(x, norm[0].shape, norm[0], 1e-6).unflatten(0, (-1, m)).flatten(1)
        elif first:
            x = F.layer_norm(x, norm[0].shape, *norm, 1e-6).unflatten(0, (-1, m)).flatten(1)
        else:
            x = F.layer_norm(x.unflatten(0, (-1, m)).flatten(1), norm[0].shape, *norm, 1e-6)
        return F.linear(F.gelu(F.linear(x, *one)), *two)

    @torch.inference_mode()
    def __call__(self, w, pictures, embed=None):
        """pictures: the pixels of images, [height, width, 3] each, or of videos, [layers, 2, height, width, 3]. Returns the tokens of all,
        one after another."""
        p, m, deep = self.v["patch_size"], self.v["spatial_merge_size"], pictures[0].dim() // 2  # an image has one layer of one frame
        parts, sizes = [], []
        for x in pictures:
            x = x.view(-1, deep, *x.shape[-3:])
            L, H, W = len(x), x.shape[2] // p, x.shape[3] // p
            parts.append(x.view(L, deep, H // m, m, p, W // m, m, p, 3).permute(0, 2, 5, 3, 6, 1, 8, 4, 7).reshape(L * H * W, deep, 3, p * p))
            sizes += [(H, W)] * L  # no layer sees another
        x, layout = torch.cat(parts), self._pack(sizes)
        x = ((x.to(torch.float32) / 255 - self.mean[:, None]) / self.std[:, None]).to(self.dtype).flatten(1)
        return self._run(w, F.linear(x, w["pair" if deep == 2 else "patch"], w["patch_bias"]), layout)

    def _run(self, w, x, layout):
        v = self.v
        if self.new:
            x = x + (w["places"][layout["taps"]] * layout["weights"]).sum(1)
        else:
            x = x[layout["order"]]
        deep, taps = [], v.get("deepstack_visual_indexes") or ()
        for i, b in enumerate(w["blocks"]):
            def norm(x, scale, bias):
                return F.layer_norm(x, scale.shape, scale, bias, 1e-6) if self.new else F.rms_norm(x, scale.shape, scale, 1e-6)

            x = x + self._attend(b, norm(x, *b["norm1"]), layout, self.new or i in v["fullatt_block_indexes"])
            h = norm(x, *b["norm2"])
            if self.new:
                one, two = b["mlp"]
                h = F.linear(F.gelu(F.linear(h, *one), approximate="tanh"), *two)
            else:
                gate, up, down = b["mlp"]
                h = F.linear(F.silu(F.linear(h, *gate)) * F.linear(h, *up), *down)
            x = x + h
            if i in taps:
                deep.append(self._merge(w["mergers"][1 + list(taps).index(i)], x, False))
        out = self._merge(w["mergers"][0], x, True)
        if not self.new:
            out = out[layout["back"]]
        return torch.cat((out, *deep), -1)
