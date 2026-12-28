"""Keys on other machines: what one server leaves there, another one finds, and nothing depends on it."""
import contextlib
import os
import socket
import threading
import time
import zlib

import pytest
from test_disk import ask, counted
from test_engine import V, check_pool, drain, hf_greedy, make

from duplex_infer.store import Remote, Shared, Store


@pytest.fixture
def stores():
    made = []

    def start(n=1, room=2**26, **more):
        for _ in range(n):
            made.append(Store(("127.0.0.1", 0), room, **more))
            threading.Thread(target=made[-1].serve_forever, args=(0.05,), daemon=True).start()
        return made[-n:]

    yield start
    for s in made:
        s.shutdown()
        s.server_close()


def where(stores) -> str:
    return "tcp://" + ",".join(f"127.0.0.1:{s.server_address[1]}" for s in stores)


def finish(e, *sids):
    for sid in sids or list(e.sessions):
        e.close(sid)
    drain(e)
    check_pool(e)


@pytest.mark.parametrize("family,n,options", [("qwen2", 1, {}), ("qwen2", 3, {}), ("qwen2", 2, {"tensor_parallel": 2}), ("deepseek-v3", 2, {})], ids=str)
def test_one_server_finds_what_another_left(stores, family, n, options):
    there = stores(n)
    options = {"host_kv_gb": 0.001, "disk_kv": where(there), "num_blocks": 60, **options}
    logs = {str(i): [(i * 37 + j * j) % V for j in range(100)] for i in range(3)}
    hf, one = make(family, **options)
    want = {sid: hf_greedy(hf, log, 6) for sid, log in logs.items()}
    for sid, log in logs.items():
        ask(one, sid, log)
    assert drain(one) == want
    finish(one)
    one._swap()
    until(lambda: one.runner.shelf.backlog == 0)
    if options.get("tensor_parallel", 1) == 1:
        assert sum(len(s.blocks) for s in there) >= 3 * 12 and all(s.blocks for s in there)
    if options.get("tensor_parallel", 1) > 1:  # a process can be in one group only
        one.shut_down()
    _, two = make(family, **options)
    for sid, log in logs.items():
        ask(two, sid, log)
        ask(two, sid + "again", log)
    assert drain(two) == want | {sid + "again": x for sid, x in want.items()}
    assert two.stats["disk_hit_tokens"] == 3 * 96 and counted(two) <= 6 * 12
    finish(two)
    two.shut_down()
    if options.get("tensor_parallel", 1) == 1:
        one.shut_down()


def until(true, seconds=10):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_stores_that_lie_forget_or_vanish_do_no_harm(stores):
    [store] = stores()
    options = {"host_kv_gb": 0.001, "disk_kv": where([store]), "num_blocks": 60}
    log = [j * j % V for j in range(100)]
    hf, e = make(**options)
    want = hf_greedy(hf, log, 6)

    def again():
        ask(e, "a", log)
        assert drain(e)["a"] == want
        finish(e)
        e._swap()
        until(lambda: e.runner.shelf.backlog == 0)
        e.pool.forget_cached()  # so that only the store has them
        for h in list(e.pool.host.slot_of):
            e.pool.host.free.append(e.pool.host.slot_of.pop(h))

    again()
    n = len(store.blocks)
    assert n >= 12
    again()
    assert e.stats["disk_hit_tokens"] == 96
    for name, (data, crc) in list(store.blocks.items())[::3]:
        store.blocks[name] = data[:-1] + bytes([data[-1] ^ 1]), crc
    again()
    assert e.stats["disk_hit_tokens"] == 96
    again()  # what was damaged has been computed and sent again
    again()
    assert e.stats["disk_hit_tokens"] > 96
    store.blocks.clear()
    again()
    again()
    assert len(store.blocks) >= 12, "what the store forgot is sent again"
    before = e.stats["disk_hit_tokens"]
    store.shutdown()
    store.server_close()
    again()
    start = time.monotonic()
    again()  # does not try for a while
    assert time.monotonic() - start < 5 and e.stats["disk_hit_tokens"] == before
    e.shut_down()


def block(i, size=1000):
    data = bytes([i]) * size
    return bytes([i]) * 32, [memoryview(data)], zlib.crc32(data)


def test_a_store_has_room_for_so_much(stores):
    [store] = stores(room=5000)
    r = Remote(where([store])[6:].split(","))
    for i in range(8):
        r.save(*block(i))
        r.has([block(0)[0]])  # keeps it from being the oldest
    assert store.used == 5000 and r.has([bytes([i]) * 32 for i in range(9)]) == [True] + [False] * 3 + [True] * 4 + [False]
    r.save(*block(0))
    assert store.used == 5000 and len(store.blocks) == 5
    out = bytearray(1000)
    def load(name, parts):
        [crc] = r.load([bytes([name]) * 32], [parts])
        return crc

    assert load(7, [memoryview(out)[:300], memoryview(out)[300:]]) == block(7)[2] and out == block(7)[1][0]
    with pytest.raises(ValueError, match="gone"):
        load(1, [memoryview(out)])
    with pytest.raises(ValueError, match="another kind"):
        load(7, [memoryview(out)[:10]])
    assert load(7, [memoryview(out)]) == block(7)[2], "the connection is still in order"
    many = [bytearray(1000) for _ in range(3)]
    assert list(r.load([block(i)[0] for i in (7, 0, 6)], [[memoryview(x)] for x in many])) == [block(i)[2] for i in (7, 0, 6)]
    assert [x[0] for x in many] == [7, 0, 6]
    r.drop([bytes([7]) * 32])
    assert r.has([bytes([7]) * 32]) == [False] and store.stats()["blocks"] == 4
    with pytest.raises(OSError):
        r.save(*block(1, 6000))
    r.close()


def test_strangers_are_turned_away(stores, monkeypatch):
    [store] = stores(secret=b"right")
    monkeypatch.setenv("DUPLEX_STORE_SECRET", "wrong")
    hosts = where([store])[6:].split(",")
    r = Remote(hosts)
    with pytest.raises(OSError, match="another DUPLEX_STORE_SECRET"):
        r.save(*block(1))
    assert not store.blocks and r.has([block(1)[0]]) == [False]
    monkeypatch.setenv("DUPLEX_STORE_SECRET", "right")
    r = Remote(hosts)
    r.save(*block(1))
    assert len(store.blocks) == 1
    with socket.create_connection(store.server_address) as s:
        s.sendall(os.urandom(500))
        s.settimeout(5)
        with contextlib.suppress(ConnectionResetError):
            while s.recv(4096):
                pass
    assert r.has([block(1)[0]]) == [True]
    with pytest.raises(ValueError, match="host:port"):
        Remote(["here"])


def test_blocks_of_other_ranks_are_needed_too(stores):
    from duplex_infer.store import label

    [store] = stores()
    r = Remote(where([store])[6:].split(","))
    s = Shared(r, "model", 2)
    names = [bytes([i]) * 16 for i in range(4)]
    for name, rank in [(names[0], 0), (names[0], 1), (names[1], 0), (names[1], 1), (names[2], 1), (names[3], 0), (names[3], 1)]:
        r.save(label("model", rank, 2, name), *block(1)[1:])
    s.add(names[2])
    assert s.first(names) == 2 and list(s.names) == [names[0], names[1], names[3]]
    s.drop(names[0])
    assert s.first(names) == 0 and len(store.blocks) == 5


def test_blocks_are_asked_for_by_store(stores):
    r = Remote(where(stores() + stores())[6:].split(","))
    names = [bytes([i]) * 32 for i in range(50)]
    groups = r.groups(names, 8)
    assert sorted(i for g in groups for i in g) == list(range(50)) and max(map(len, groups)) == 8
    assert all(len({r._host(names[i]) for i in g}) == 1 for g in groups) and len({r._host(names[g[0]]) for g in groups}) == 2
