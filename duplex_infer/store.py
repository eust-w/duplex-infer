"""Keys in the memory of other machines, for servers on several machines to share.

    python -m duplex_infer.store --memory-gb 200

keeps blocks for whoever asks. Servers with ``--shared-kv host:port,host:port`` put there what ``--disk-kv`` would
put into files, and find what any of them has put there. Each block is on one of the stores, chosen by its name, so
that all servers look in the same place without talking to each other. A store can go away at any time: what it had
is then computed again.

Blocks are named after a fingerprint of the weights and all tokens up to their end, and carry a checksum. Whoever
can talk to a store can read what others left there and replace it, so set DUPLEX_STORE_SECRET (on both sides) unless
the network is trusted. The secret itself is never sent; what follows is not encrypted.
"""
from __future__ import annotations

import argparse
import contextlib
import hmac
import json
import logging
import os
import socket
import socketserver
import struct
import threading
import time
from collections import OrderedDict
from hashlib import blake2b

log = logging.getLogger("duplex_infer")
HELLO = b"dxkv-store-1\n"
ASK = struct.Struct("<cI")  # what to do, and with how many names
SIZE = struct.Struct("<QI")  # bytes, checksum
NAME = 32
MOST = 1 << 16  # names at once


def _secret() -> bytes:
    return os.environ.get("DUPLEX_STORE_SECRET", "").encode()


def _fill(sock: socket.socket, view) -> None:
    view = memoryview(view)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise ConnectionError("the other side is gone")
        view = view[n:]


def _take(sock: socket.socket, n: int) -> bytearray:
    data = bytearray(n)
    _fill(sock, data)
    return data


class Store(socketserver.ThreadingTCPServer):
    """Has a thread per connection. Those spend their time in the kernel, copying."""
    allow_reuse_address = daemon_threads = True
    request_queue_size = 128

    def __init__(self, address: tuple[str, int], room: float, secret: bytes | None = None):
        self.room, self.used = int(room), 0
        self.secret = _secret() if secret is None else secret
        self.blocks: OrderedDict[bytes, tuple[bytearray, int]] = OrderedDict()
        self.lock = threading.Lock()
        self.open: set[socket.socket] = set()
        self.counts = dict.fromkeys(("saved", "found", "missed", "evicted"), 0)
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, _Visit)

    def put(self, name: bytes, data: bytearray, crc: int) -> None:
        with self.lock:
            self._drop(name)
            self.blocks[name] = data, crc
            self.used += len(data)
            self.counts["saved"] += 1
            while self.used > self.room:
                self._drop(next(iter(self.blocks)))
                self.counts["evicted"] += 1

    def _drop(self, name: bytes) -> None:
        if old := self.blocks.pop(name, None):
            self.used -= len(old[0])

    def get(self, name: bytes) -> tuple[bytearray, int] | None:
        with self.lock:
            block = self.blocks.get(name)
            self.counts["found" if block else "missed"] += 1
            if block:
                self.blocks.move_to_end(name)
            return block

    def has(self, names: list[bytes]) -> bytes:
        with self.lock:
            for name in reversed(names):  # the start of a text is the last to go
                if name in self.blocks:
                    self.blocks.move_to_end(name)
            return bytes(name in self.blocks for name in names)

    def drop(self, names: list[bytes]) -> None:
        with self.lock:
            for name in names:
                self._drop(name)

    def stats(self) -> dict:
        with self.lock:
            return {**self.counts, "blocks": len(self.blocks), "bytes": self.used, "room": self.room, "connections": len(self.open)}

    def handle_error(self, request, client_address) -> None:
        log.warning("a connection from %s ended badly", client_address[0], exc_info=True)

    def server_close(self) -> None:
        super().server_close()
        with self.lock:
            for sock in self.open:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)


class _Visit(socketserver.BaseRequestHandler):
    server: Store

    def handle(self) -> None:
        sock, store = self.request, self.server
        with store.lock:
            store.open.add(sock)
        try:
            with contextlib.suppress(ConnectionError, TimeoutError):
                self._serve(sock, store)
        finally:
            with store.lock:
                store.open.discard(sock)

    @staticmethod
    def _serve(sock: socket.socket, store: Store) -> None:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(10)
        nonce = os.urandom(32)
        sock.sendall(HELLO + nonce)
        if not hmac.compare_digest(bytes(_take(sock, 32)), hmac.digest(store.secret, nonce, "sha256")):
            sock.sendall(b"\0")
            return
        sock.sendall(b"\1")
        while True:
            sock.settimeout(None)  # until the next request, which may be long after
            what, n = ASK.unpack(_take(sock, ASK.size))
            sock.settimeout(30)
            if n > MOST:
                return
            data = bytes(_take(sock, n * NAME))
            names = [data[i:i + NAME] for i in range(0, len(data), NAME)]
            if what == b"H":
                sock.sendall(store.has(names))
            elif what == b"G":
                for name in names:
                    block, crc = store.get(name) or (b"", 0)
                    sock.sendall(SIZE.pack(len(block), crc))
                    sock.sendall(block)
            elif what == b"P" and n == 1:
                size, crc = SIZE.unpack(_take(sock, SIZE.size))
                if not 0 < size <= store.room:
                    return
                store.put(names[0], _take(sock, size), crc)
                sock.sendall(b"\1")
            elif what == b"D":
                store.drop(names)
                sock.sendall(b"\1")
            elif what == b"S":
                told = json.dumps(store.stats()).encode()
                sock.sendall(SIZE.pack(len(told), 0) + told)
            else:
                return


def _connect(host: str, timeout: float) -> socket.socket:
    name, _, port = host.rpartition(":")
    sock = socket.create_connection((name.strip("[]"), int(port)), timeout)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        hello = bytes(_take(sock, len(HELLO) + 32))
        if not hello.startswith(HELLO):
            raise ConnectionError(f"{host} is not a store for keys")
        sock.sendall(hmac.digest(_secret(), hello[len(HELLO):], "sha256"))
        if _take(sock, 1) != b"\1":
            raise ConnectionError(f"{host} has another DUPLEX_STORE_SECRET")
        return sock
    except BaseException:
        sock.close()
        raise


class Remote:
    """Several stores, seen from a server. Can be used by many threads, each of which has connections of its own."""
    PAUSE = 10.0  # seconds without a store that could not be reached

    def __init__(self, hosts: list[str], timeout: float = 2.0):
        for host in hosts:
            if not host.rpartition(":")[0] or not host.rpartition(":")[2].isdecimal():
                raise ValueError(f"a store for keys is given as host:port, not {host!r}")
        self.hosts, self.timeout = hosts, timeout
        self.gone: dict[str, float] = {}  # until when not to try
        self.own = threading.local()
        self.socks: set[socket.socket] = set()

    def _host(self, name: bytes) -> str | None:
        now = time.monotonic()
        there = [h for h in self.hosts if self.gone.get(h, 0) <= now]
        return max(there, key=lambda h: blake2b(h.encode() + name, digest_size=8).digest(), default=None)

    @contextlib.contextmanager
    def _with(self, host: str):
        mine = self.own.__dict__.setdefault("socks", {})
        try:
            if host not in mine:
                mine[host] = _connect(host, self.timeout)
                self.socks.add(mine[host])
            yield mine[host]
        except BaseException as e:
            # What is left of an answer must not be taken for the next one.
            if sock := mine.pop(host, None):
                self.socks.discard(sock)
                sock.close()
            if isinstance(e, OSError):
                if self.gone.get(host, 0) <= time.monotonic():
                    log.warning("the store for keys at %s cannot be used: %s", host, e)
                self.gone[host] = time.monotonic() + self.PAUSE
            raise

    def has(self, names: list[bytes]) -> list[bool]:
        found, by_host = [False] * len(names), {}
        for i, name in enumerate(names):
            by_host.setdefault(self._host(name), []).append(i)
        by_host.pop(None, None)
        for host, which in by_host.items():
            with contextlib.suppress(OSError), self._with(host) as sock:
                for at in range(0, len(which), MOST):
                    part = which[at:at + MOST]
                    sock.sendall(ASK.pack(b"H", len(part)) + b"".join(names[i] for i in part))
                    for i, x in zip(part, _take(sock, len(part))):
                        found[i] = bool(x)
        return found

    def drop(self, names: list[bytes]) -> None:
        for name in names:
            if host := self._host(name):
                with contextlib.suppress(OSError), self._with(host) as sock:
                    sock.sendall(ASK.pack(b"D", 1) + name)
                    _take(sock, 1)

    def save(self, name: bytes, parts: list, crc: int) -> None:
        if host := self._host(name):
            with self._with(host) as sock:
                sock.sendall(ASK.pack(b"P", 1) + name + SIZE.pack(sum(map(len, parts)), crc))
                for part in parts:
                    sock.sendall(part)
                _take(sock, 1)

    def groups(self, names: list[bytes], most: int) -> list[list[int]]:
        """Which of these to ask for together: up to so many that are on the same store."""
        by_host: dict = {}
        for i, name in enumerate(names):
            by_host.setdefault(self._host(name), []).append(i)
        return [which[at:at + most] for which in by_host.values() for at in range(0, len(which), most)]

    def load(self, names: list[bytes], blocks: list[list]):
        """Fills the parts of each block in turn, and yields the checksum that they should have. All have to be on one store,
        which sends them without waiting to be asked for the next."""
        host = self._host(names[0])
        if not host:
            raise ValueError("no store for keys can be reached")
        with self._with(host) as sock:
            sock.sendall(ASK.pack(b"G", len(names)) + b"".join(names))
            for parts in blocks:
                size, crc = SIZE.unpack(_take(sock, SIZE.size))
                if size != sum(map(len, parts)):  # the rest is not read, so _with gives up the connection
                    raise ValueError("a block is of another kind" if size else "a block is gone")
                for part in parts:
                    _fill(sock, part)
                yield crc

    def close(self) -> None:
        for sock in list(self.socks):
            sock.close()
        self.socks.clear()


class Shared:
    """What a Catalog is for files: which blocks can be had. Stores make room by themselves."""
    KNOWN = 1 << 18
    dropped: list[bytes] = []

    def __init__(self, remote: Remote, directory: str, world: int):
        self.remote, self.directory, self.world = remote, directory, world
        self.names: OrderedDict[bytes, None] = OrderedDict()  # need not be sent again, as far as we know

    def add(self, name: bytes) -> None:
        self.names[name] = None
        self.names.move_to_end(name)
        if len(self.names) > self.KNOWN:
            self.names.popitem(last=False)

    def drop(self, name: bytes) -> None:
        self.names.pop(name, None)
        self.remote.drop([label(self.directory, r, self.world, name) for r in range(self.world)])

    def first(self, names: list[bytes]) -> int:
        """How many of these are there, up to the first that is not."""
        there = self.remote.has([label(self.directory, r, self.world, name) for name in names for r in range(self.world)])
        whole = [all(there[i:i + self.world]) for i in range(0, len(there), self.world)]
        for name, there_too in zip(names, whole):
            if there_too:
                self.add(name)
            else:  # it may have been, so it has to be sent again
                self.names.pop(name, None)
        return (*whole, False).index(False)


def label(directory: str, rank: int, world: int, name: bytes) -> bytes:
    return blake2b(f"{directory}/{rank}-{world}/".encode() + name, digest_size=NAME).digest()


def main() -> None:
    p = argparse.ArgumentParser(prog="duplex-infer-store", description=__doc__.split("\n")[0])
    p.add_argument("--host", default="127.0.0.1", help="set DUPLEX_STORE_SECRET when others than your servers can reach this")
    p.add_argument("--port", type=int, default=8200)
    p.add_argument("--memory-gb", type=float, default=16.0, metavar="GB", help="for blocks; the least recently used make room for new ones")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with Store((a.host, a.port), a.memory_gb * 2**30) as store:
        log.info("keeping up to %g GB of keys at %s:%d", a.memory_gb, *store.server_address[:2])
        with contextlib.suppress(KeyboardInterrupt):
            store.serve_forever()


if __name__ == "__main__":
    main()
