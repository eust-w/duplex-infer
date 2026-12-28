"""Keys on disk, for what no longer fits into host memory and for after a restart.

Every rank has a Shelf, which writes blocks from host memory to files (or stores on other machines, see store.py)
and reads them back, in threads of its own. The engine has a Catalog of what is there. A file is only ever used whole and with the right checksum, and
only by a model whose directory, named after a fingerprint of its weights, it is in; so files can be deleted
at any time, and several servers can share them.
"""
from __future__ import annotations

import contextlib
import glob
import logging
import os
import struct
import time
import zlib
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import blake2b

import torch

from .store import Remote, Shared, label

log = logging.getLogger("duplex_infer")
TOGETHER = 16  # blocks to ask a store for at once
HEAD = struct.Struct("<8sQI")  # magic, size, checksum
MAGIC = b"dxkv\0\0\0\1"
STORES = "tcp://"  # instead of a directory: host:port,host:port


def fingerprint(paths: list[str], *facts) -> str:
    """Of models by samples of their files, and of whatever else decides what their keys look like."""
    h = blake2b(repr(facts).encode(), digest_size=16)
    for path in paths:
        for name in ("config.json", "preprocessor_config.json"):
            if os.path.exists(file := os.path.join(path, name)):
                with open(file, "rb") as f:
                    h.update(f.read())
        for file in sorted(glob.glob(os.path.join(glob.escape(path), "*.safetensors"))):
            size = os.path.getsize(file)
            h.update(f"{os.path.basename(file)} {size}".encode())
            with open(file, "rb") as f:
                for i in range(64):  # the first one has the names and shapes of tensors
                    f.seek(size * i // 64)
                    h.update(f.read(1 << 14))
    return h.hexdigest()


def _file(directory: str, rank: int, world: int, name: bytes) -> str:
    return os.path.join(directory, f"{rank}-{world}", name.hex()[:2], name.hex())


class Shelf:
    def __init__(self, root: str, host: list, rank: int, world: int, facts: tuple):
        """host: pairs of a pool and its copy in host memory, of which each row is a block."""
        self.root, self.rank, self.world = root, rank, world
        self.remote = Remote(root.removeprefix(STORES).split(",")) if root.startswith(STORES) else None
        self.host = [t for _, t in host]
        self.cuda = host[0][0].is_cuda
        self.facts = (*facts, world, [(tuple(p.shape[:1] + p.shape[2:]), str(p.dtype)) for p, _ in host])
        self.size = sum(t[0].nbytes for t in self.host)
        self.directory: str | None = None
        self.writers, self.readers = ThreadPoolExecutor(2, "kv-write"), ThreadPoolExecutor(16 if self.remote else 8, "kv-read")
        self.writing: dict[int, Future] = {}  # by slot
        self.reading: dict[int, list[Future]] = {}  # by ticket
        self.copied = None  # an event after the last copies to and from host memory that the GPU was given

    def move(self, paths: list[str] | None) -> None:
        """To the keys of another model, or of none that could be used later."""
        self.directory = paths and os.path.join("" if self.remote else self.root, fingerprint(paths, *self.facts))
        if paths and not self.remote:
            for i in range(256):
                os.makedirs(os.path.join(self.directory, f"{self.rank}-{self.world}", f"{i:02x}"), mode=0o700, exist_ok=True)

    @property
    def backlog(self) -> int:
        self.writing = {slot: f for slot, f in self.writing.items() if not f.done()}
        return len(self.writing)

    def settle(self, slots) -> None:
        """Waits until these can be written over."""
        for slot in slots:
            if f := self.writing.pop(slot, None):
                f.exception()

    def mark(self) -> None:
        """Copies have been queued on the GPU, which has to be done with them before host memory is used."""
        if self.cuda:
            self.copied = torch.cuda.Event()
            self.copied.record()

    def _views(self, slot: int) -> list:
        return [memoryview(t[slot].reshape(-1).view(torch.uint8).numpy()) for t in self.host]

    def write(self, pairs) -> None:
        """pairs: slot, and the name of what is there."""
        for slot, name in pairs:
            if name is not None and self.directory:
                self.writing[slot] = self.writers.submit(self._write, slot, self._place(name), self.copied)

    def forget(self, names: list[bytes]) -> None:
        for name in names:
            with contextlib.suppress(OSError):
                os.unlink(self._place(name))

    def _place(self, name: bytes):
        return (label if self.remote else _file)(self.directory, self.rank, self.world, name)

    def _write(self, slot: int, file, copied) -> None:
        if copied:
            copied.synchronize()
        parts, crc = self._views(slot), 0
        for part in parts:
            crc = zlib.crc32(part, crc)
        if self.remote:
            with contextlib.suppress(OSError):  # it has told of that
                self.remote.save(file, parts, crc)
            return
        new = f"{file}.{os.getpid()}.tmp"
        try:
            with open(new, "wb") as f:
                f.write(HEAD.pack(MAGIC, self.size, crc))
                for part in parts:
                    f.write(part)
            os.replace(new, file)
        except OSError as e:
            log.warning("cannot keep keys on disk: %s", e)
            with contextlib.suppress(OSError):
                os.unlink(new)

    def read(self, ticket: int, pairs) -> None:
        before = [self.writing.pop(slot, None) for slot, _ in pairs]
        if self.remote:
            slots, names = [slot for slot, _ in pairs], [self._place(name) for _, name in pairs]
            self.reading[ticket] = [self.readers.submit(self._fetch, *([x[i] for i in which] for x in (slots, names, before)), self.copied)
                                    for which in self.remote.groups(names, TOGETHER)]
            return
        self.reading[ticket] = [self.readers.submit(self._read, slot, self._place(name), w, self.copied)
                                for (slot, name), w in zip(pairs, before)]

    def _fetch(self, slots: list[int], names: list[bytes], before: list, copied) -> None:
        for f in filter(None, before):
            f.exception()
        if copied:
            copied.synchronize()
        blocks = [self._views(slot) for slot in slots]
        try:
            for parts, right in zip(blocks, self.remote.load(names, blocks), strict=True):
                crc = 0
                for part in parts:
                    crc = zlib.crc32(part, crc)
                if crc != right:
                    raise ValueError("a block from a store is damaged")
        except OSError as e:
            raise ValueError(f"no answer from a store: {e}") from None

    def _read(self, slot: int, file, before, copied) -> None:
        if before:
            before.exception()
        if copied:
            copied.synchronize()
        with open(file, "rb", buffering=0) as f:
            head, crc = f.read(HEAD.size), 0
            if len(head) < HEAD.size or HEAD.unpack(head)[:2] != (MAGIC, self.size):
                raise ValueError(f"{file} is of another kind")
            for part in self._views(slot):
                at = 0
                while at < len(part):
                    n = f.readinto(part[at:])
                    if not n:
                        raise ValueError(f"{file} is cut short")
                    at += n
                crc = zlib.crc32(part, crc)
        if crc != HEAD.unpack(head)[2]:
            raise ValueError(f"{file} is damaged")

    def done(self, ticket: int) -> bool:
        return all(f.done() for f in self.reading[ticket])

    def wait(self, ticket: int) -> None:
        """Raises what went wrong, if anything did."""
        problems = [f.exception() for f in self.reading.pop(ticket)]
        if problem := next(filter(None, problems), None):
            raise problem

    def close(self) -> None:
        self.writers.shutdown()
        self.readers.shutdown()
        if self.remote:
            self.remote.close()

    def catalog(self, ranks: int, room: float):
        if self.remote:
            return Shared(Remote(self.remote.hosts), self.directory, ranks)
        return Catalog(self.directory, ranks, self.size * ranks, room)


class Catalog:
    """Which blocks are on disk. The least recently used are deleted when they take too much room."""

    def __init__(self, directory: str, world: int, size: int, room: float):
        """size: of a block, on all ranks. room: in bytes."""
        self.directory, self.world, self.most = directory, world, max(1, int(room // size))
        self.dropped: list[bytes] = []  # and not yet deleted on other machines
        found, ours = [], os.path.join(directory, f"0-{world}")
        for shard in os.scandir(ours):
            for entry in os.scandir(shard.path):
                with contextlib.suppress(OSError, ValueError):
                    changed = entry.stat().st_mtime
                    if not entry.name.endswith(".tmp"):
                        found.append((changed, bytes.fromhex(entry.name)))
                    elif changed < time.time() - 3600:  # left behind by a server that was killed
                        os.unlink(entry.path)
        self.names: OrderedDict[bytes, None] = OrderedDict((name, None) for _, name in sorted(found))
        self._trim()

    def _files(self, name: bytes) -> list[str]:
        return [_file(self.directory, rank, self.world, name) for rank in range(self.world)]

    def _trim(self) -> None:
        while len(self.names) > self.most:
            self.drop(next(iter(self.names)))

    def add(self, name: bytes) -> None:
        self.names[name] = None
        self.names.move_to_end(name)
        self._trim()

    def drop(self, name: bytes) -> None:
        self.names.pop(name, None)
        self.dropped.append(name)
        for file in self._files(name):
            with contextlib.suppress(OSError):
                os.unlink(file)

    def has(self, name: bytes) -> bool:
        if name not in self.names and not all(map(os.path.exists, self._files(name))):  # another server may have added it
            return False
        self.add(name)
        return True

    def first(self, names: list[bytes]) -> int:
        """How many of these are there, up to the first that is not."""
        return next((i for i, name in enumerate(names) if not self.has(name)), len(names))
