"""Reference-counted KV block allocator with a content-addressed prefix cache."""
from __future__ import annotations

from collections import OrderedDict
from hashlib import blake2b
from array import array


def chain_hash(prev: bytes, tokens) -> bytes:
    return blake2b(prev + array("q", tokens).tobytes(), digest_size=16).digest()


class BlockPool:
    """Block 0 is reserved as the write target for padding.

    A released block that carries a hash keeps its contents and stays matchable until the
    space is needed, so evicting an idle session is just releasing its blocks.
    """

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.free = list(range(num_blocks - 1, 0, -1))
        self.ref = [0] * num_blocks
        self.hash_of: dict[int, bytes] = {}
        self.by_hash: dict[bytes, int] = {}
        self.lru: OrderedDict[int, None] = OrderedDict()  # ref == 0 but still cached

    @property
    def available(self) -> int:
        return len(self.free) + len(self.lru)

    def alloc(self) -> int:
        if self.free:
            b = self.free.pop()
        else:
            b, _ = self.lru.popitem(last=False)
            self.forget(b)
        self.ref[b] = 1
        return b

    def release(self, b: int) -> None:
        self.ref[b] -= 1
        if self.ref[b] == 0:
            if b in self.hash_of:
                self.lru[b] = None
            else:
                self.free.append(b)

    def forget(self, b: int) -> None:
        h = self.hash_of.pop(b, None)
        if h is not None:
            del self.by_hash[h]

    def publish(self, b: int, h: bytes) -> None:
        if h not in self.by_hash and b not in self.hash_of:
            self.by_hash[h] = b
            self.hash_of[b] = h

    def acquire(self, h: bytes) -> int | None:
        b = self.by_hash.get(h)
        if b is None:
            return None
        if self.ref[b] == 0:
            del self.lru[b]
        self.ref[b] += 1
        return b
