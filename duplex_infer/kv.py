"""Reference-counted KV block allocator with a content-addressed prefix cache."""
from __future__ import annotations

from collections import Counter, OrderedDict
from hashlib import blake2b
from array import array


def chain_hash(prev: bytes, tokens) -> bytes:
    try:
        data = array("q", tokens).tobytes()
    except OverflowError:  # parts of pictures, see vision.py
        data = repr(tokens).encode()
    return blake2b(prev + data, digest_size=16).digest()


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
        self.host: HostCache | None = None  # where blocks go that lose their place here
        self.lasting = None  # a Catalog, if what sessions leave behind shall be written to disk

    @property
    def available(self) -> int:
        return len(self.free) + len(self.lru)

    def clear(self) -> None:
        """Forgets everything, also what is in use."""
        host, lasting = self.host, self.lasting
        self.__init__(self.num_blocks)
        self.host, self.lasting = host, lasting

    def forget_cached(self) -> None:
        """Forgets what nobody uses at the moment, and offers nothing that is in use to others."""
        self.free += self.lru
        self.lru.clear()
        self.hash_of.clear()
        self.by_hash.clear()

    def alloc(self) -> int:
        if self.free:
            b = self.free.pop()
        else:
            b, _ = self.lru.popitem(last=False)
            if self.host:
                self.host.save(b, self.hash_of[b])
            self.forget(b)
        self.ref[b] = 1
        return b

    def release(self, b: int) -> None:
        self.ref[b] -= 1
        if self.ref[b] == 0:
            if h := self.hash_of.get(b):
                self.lru[b] = None
                if self.lasting and h not in self.lasting.names and h not in self.host.slot_of:
                    self.host.save(b, h)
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


class HostCache:
    """Which blocks have a copy in host memory, the least recently used of which give way.

    Copies are only noted here. ``take`` returns them, to be made in this order before the GPU next
    writes to its pool: first all saves, then all loads.
    """

    def __init__(self, slots: int):
        self.slots = slots
        self.free = list(range(slots - 1, -1, -1))
        self.slot_of: OrderedDict[bytes, int] = OrderedDict()
        self.saves: list[tuple[int, int]] = []  # block, slot
        self.loads: dict[int, bytes] = {}  # block -> what it shall hold
        self.held: Counter = Counter()  # needed for loads to come

    def save(self, block: int, h: bytes) -> None:
        if self.loads.get(block) == h:  # given up before it arrived
            self.release(self.loads.pop(block))
        elif h in self.slot_of:
            self.slot_of.move_to_end(h)
        else:
            if not self.free:
                oldest = next((k for k in self.slot_of if not self.held[k]), None)
                if oldest is None:
                    return
                self.free.append(self.slot_of.pop(oldest))
            self.slot_of[h] = self.free.pop()
            self.saves.append((block, self.slot_of[h]))

    def reserve(self, n: int) -> list[int]:
        """Slots to be filled from elsewhere, or none if there are not as many."""
        spare = [k for k in self.slot_of if not self.held[k]][:max(0, n - len(self.free))]
        if len(self.free) + len(spare) < n:
            return []
        self.free += [self.slot_of.pop(k) for k in spare]
        slots = [self.free.pop() for _ in range(n)]
        self.saves = [(b, slot) for b, slot in self.saves if slot not in slots]
        return slots

    def fill(self, slots: list[int], names: list[bytes], good: bool) -> None:
        """What was reserved holds these now, or nothing."""
        for slot, h in zip(slots, names):
            if good and h not in self.slot_of:
                self.slot_of[h] = slot
            else:
                self.free.append(slot)

    def names(self, saves) -> list[bytes | None]:
        """What these leave in their slots; None if a later one writes over it."""
        whose = {slot: h for h, slot in self.slot_of.items()}
        last = {slot: i for i, (_, slot) in enumerate(saves)}
        return [whose.get(slot) if last[slot] == i else None for i, (_, slot) in enumerate(saves)]

    def hold(self, h: bytes) -> bool:
        """Whether there is a copy; it then stays until loaded or released."""
        if h not in self.slot_of:
            return False
        self.slot_of.move_to_end(h)
        self.held[h] += 1
        return True

    def release(self, h: bytes) -> None:
        self.held[h] -= 1
        if not self.held[h]:
            del self.held[h]

    def load(self, h: bytes, block: int) -> None:
        """h has to be held."""
        if block in self.loads:
            self.release(self.loads[block])
        self.loads[block] = h

    def take(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        saves, loads = self.saves, [(b, self.slot_of[h]) for b, h in self.loads.items()]
        self.saves, self.loads = [], {}
        self.held.clear()
        return saves, loads
