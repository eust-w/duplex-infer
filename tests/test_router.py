import asyncio
import contextlib

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from duplex_infer.router import PIECE, Balancer, Router, text_of


def balancer(n=3, **kw):
    b = Balancer([f"http://{i}" for i in range(n)], **kw)
    for w in b.workers:
        w.up = True
    return b


def test_who_gets_a_request():
    b = balancer(slack=2)
    assert len({b.pick("short").url for _ in range(3)}) == 3  # nothing to go by: in turn
    first = b.pick("a" * 5 * PIECE)
    other = b.pick("b" * 5 * PIECE)
    assert other is not first
    assert all(b.pick("a" * 5 * PIECE + x * PIECE) is first for x in "xyz")  # it has the start
    first.active = 2
    assert b.pick("a" * 5 * PIECE) is first
    first.active = 3  # too much to do
    second = b.pick("a" * 5 * PIECE)
    assert second is not first
    first.active = 0
    assert b.pick("a" * 5 * PIECE, tried=[first]) is second  # which has it now as well
    b.down(first)
    assert b.pick("a" * 5 * PIECE) is second
    first.up = True  # restarted, so it knows nothing
    assert b.pick("a" * 5 * PIECE) is second
    for w in b.workers:
        w.up = False
    assert b.pick("x") is None


def test_memory_is_bounded():
    b = balancer(remember=10)
    for i in range(20):
        b.pick(chr(65 + i) * 3 * PIECE)
    assert len(b.seen) == 10


def test_what_decides_in_other_dialects():
    a = text_of({"model": "m", "system": "s", "messages": [{"role": "user", "content": "x"}, {"role": "user", "content": [{"type": "tool_result", "content": "y"}]}]})
    assert a.index("s") < a.index("x") < a.index("tool_result")
    assert text_of({"input": "x"}) == text_of({"prompt": "x"}) == text_of({"text": "x"})
    assert "hello" in text_of({"instructions": "i", "input": [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}]})


def test_what_decides():
    ask = {"messages": [{"role": "user", "content": "x"}]}
    assert text_of({**ask, "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]}) == text_of(ask)
    assert text_of({**ask, "model": "a"}) != text_of(ask) != text_of({**ask, "tools": [1]})
    assert text_of({"prompt": [1, 2]}).endswith("[1,2]") or text_of({"prompt": [1, 2]}).endswith("[1, 2]")
    assert text_of([]) == ""


class Fake:
    """A server that says who it is."""

    def __init__(self, name, full=False):
        self.name, self.full, self.gone, self.seen = name, full, asyncio.Event(), []

    def app(self):
        app = web.Application()
        app.add_routes([web.get("/health", self.health), web.post("/v1/chat/completions", self.chat),
                        web.get("/v1/duplex", self.socket), web.post("/broken", self.broken)])
        return app

    async def health(self, request):
        return web.json_response({})

    async def chat(self, request):
        self.seen.append((dict(request.headers), await request.json(), request.query_string))
        res = web.StreamResponse(headers={"Content-Type": "text/event-stream", "X-Who": self.name})
        await res.prepare(request)
        long = (await request.json()).get("long")
        try:
            for i in range(200 if long else 3):
                await res.write(b"data: %d\n\n" % i)
                await asyncio.sleep(0.01)
        finally:
            if long:
                self.gone.set()
        return res

    async def broken(self, request):
        res = web.StreamResponse()
        await res.prepare(request)
        await res.write(b"half")
        request.transport.abort()
        return res

    async def socket(self, request):
        if self.full:
            return web.Response(status=503)
        ws = web.WebSocketResponse(protocols=["realtime"])
        await ws.prepare(request)
        await ws.send_str(self.name + request.query_string + request.headers.get("Authorization", ""))
        async for m in ws:
            if m.type == aiohttp.WSMsgType.BINARY:
                await ws.send_bytes(m.data[::-1])
            elif m.data == "bye":
                await ws.close(code=4001)
            else:
                await ws.send_str(m.data.upper())
        self.gone.set()
        return ws


@contextlib.asynccontextmanager
async def setup(*fakes, **kw):
    async with contextlib.AsyncExitStack() as stack:
        servers = [await stack.enter_async_context(TestServer(f.app())) for f in fakes]
        router = Router([str(s.make_url("")) for s in servers], check_every=0.05, **kw)
        yield await stack.enter_async_context(TestClient(TestServer(router.app()))), servers, router


def test_over_http():
    async def go():
        a, b = Fake("a"), Fake("b")
        async with setup(a, b) as (c, servers, router):
            def ask(x, **more):
                return c.post("/v1/chat/completions?q=1", json={"messages": [{"role": "user", "content": x * PIECE * 3}], **more},
                              headers={"Authorization": "Bearer k"})
            who = []
            for x in "ababab":
                async with ask(x) as r:
                    assert r.headers["X-Who"] and r.content_type == "text/event-stream"
                    assert await r.text() == "data: 0\n\ndata: 1\n\ndata: 2\n\n"
                    who.append(r.headers["X-Who"])
            assert who[:2] * 3 == who and len(set(who)) == 2
            headers, _, query = a.seen[0]
            assert headers["Authorization"] == "Bearer k" and query == "q=1"
            r = await ask("a", long=True)  # hangs up: so does the router
            await r.content.readany()
            r.close()
            await asyncio.wait_for({"a": a, "b": b}[who[0]].gone.wait(), 5)
            for _ in range(100):
                left = [w["active"] for w in await (await c.get("/workers")).json()]
                if left == [0, 0]:
                    break
                await asyncio.sleep(0.02)
            assert left == [0, 0]
            with pytest.raises(aiohttp.ClientError):  # half an answer does not pass for a whole one
                await (await c.post("/broken")).read()
            assert (await c.post("/v1/sessions")).status == 501
            assert 'duplex_router_up{worker="' in await (await c.get("/metrics")).text()
            await servers[0].close()
            for _ in range(3):  # at once, before the next check
                async with ask("a") as r:
                    assert r.status == 200 and r.headers["X-Who"] == "b"
            await servers[1].close()
            assert (await ask("a")).status == 503 and (await c.get("/health")).status == 503
    asyncio.run(go())


def test_sockets():
    async def go():
        a, b = Fake("a", full=True), Fake("b")
        async with setup(a, b) as (c, servers, router):
            for _ in range(3):  # a is full, so b gets them all
                async with c.ws_connect("/v1/duplex?x=1", protocols=["realtime"], headers={"Authorization": "Bearer k"}) as ws:
                    assert ws.protocol == "realtime" and await ws.receive_str() == "bx=1Bearer k"
                    await ws.send_str("hi")
                    assert await ws.receive_str() == "HI"
                    await ws.send_bytes(b"123")
                    assert await ws.receive_bytes() == b"321"
            await asyncio.wait_for(b.gone.wait(), 5)
            async with c.ws_connect("/v1/duplex") as ws:
                await ws.receive_str()
                await ws.send_str("bye")
                assert (await ws.receive()).type == aiohttp.WSMsgType.CLOSE and ws.close_code == 4001
            b.full = True
            with pytest.raises(aiohttp.WSServerHandshakeError) as e:
                await c.ws_connect("/v1/duplex")
            assert e.value.status == 503
    asyncio.run(go())


def test_servers_come_and_go():
    async def go():
        a, b = Fake("a"), Fake("b")
        async with setup(a, b, admin_key="s") as (c, servers, router):
            urls, key = [w.url for w in router.balancer.workers], {"Authorization": "Bearer s"}

            async def who():
                async with c.post("/v1/chat/completions", json={"messages": []}) as r:
                    await r.read()  # until then that server is busy
                    return r.headers["X-Who"]
            async with c.ws_connect("/v1/duplex") as ws:
                mine = urls["ab".index(await ws.receive_str())]
                other = next(u for u in urls if u != mine)
                for headers in ({}, {"Authorization": "Bearer x"}):
                    assert (await c.delete("/workers", json={"url": mine}, headers=headers)).status == 403
                for bad in ({}, [], {"url": 1}, {"url": "file:///x"}, {"url": "http://"}):
                    assert (await c.post("/workers", json=bad, headers=key)).status == 400
                r = await c.delete("/workers", json={"url": mine + "/"}, headers=key)
                assert [w["url"] for w in await r.json()] == [other]
                assert (await c.delete("/workers", json={"url": mine}, headers=key)).status == 404
                assert {await who() for _ in range(4)} == {"ab"[urls.index(other)]}
                await ws.send_str("still")  # who is there stays
                assert await ws.receive_str() == "STILL"
            for _ in range(2):  # twice is as good as once
                r = await c.post("/workers", json={"url": mine}, headers=key)
                assert [(w["url"], w["up"]) for w in await r.json()] == [(other, True), (mine, True)]
            assert {await who() for _ in range(4)} == {"a", "b"}
        async with setup(a) as (c, servers, router):
            assert (await c.post("/workers", json={"url": "http://x"}, headers={"Authorization": "Bearer "})).status == 403
    asyncio.run(go())


def test_the_target_stays_what_it_is():
    async def go():
        async with setup(Fake("a")) as (c, servers, router):
            reader, writer = await asyncio.open_connection(c.server.host, c.server.port)
            writer.write(b"GET @example.com/ HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            assert b" 400 " in (await reader.readline())
            writer.close()
    asyncio.run(go())


def test_what_concerns_every_server_reaches_all():
    got = []

    def server(name, gpus):
        async def admin(request):
            if request.headers.get("Authorization") != "Bearer boss":
                return web.json_response({"error": {"message": "no"}}, status=403)
            if request.path == "/model_info":
                return web.json_response({"success": True, "gpus": gpus})
            body = await request.json()
            got.append((name, body))
            return web.json_response({"success": body.get("fail") != name, "message": name}, status=400 if body.get("fail") == name else 200)

        app = web.Application()
        app.add_routes([web.get("/health", lambda _: web.json_response({})), web.route("*", "/{path:.*}", admin)])
        return TestServer(app)

    async def go():
        servers = [server("a", 2), server("b", 4), server("c", 1)]
        for s in servers:
            await s.start_server()
        async with TestClient(TestServer(Router([str(s.make_url("")) for s in servers], check_every=0.05).app())) as c:
            boss = {"Authorization": "Bearer boss"}
            r = await c.post("/flush_cache", json={}, headers=boss)
            assert r.status == 200 and len((await r.json())["workers"]) == 3 and [n for n, _ in sorted(got, key=lambda x: x[0])] == ["a", "b", "c"]
            got.clear()
            r = await c.post("/init_weights_update_group", json={"rank_offset": 1, "world_size": 8}, headers=boss)
            assert r.status == 200 and {n: b["rank_offset"] for n, b in got} == {"a": 1, "b": 3, "c": 7} and all(b["world_size"] == 8 for _, b in got)
            r = await c.post("/update_weights_from_disk", json={"fail": "b"}, headers=boss)
            assert r.status == 400 and (await r.json())["message"] == "b"
            assert (await c.post("/flush_cache", json={})).status == 400  # the servers check the key
            assert (await c.post("/init_weights_update_group", json={}, headers=boss)).status == 400
            await servers[2].close()
            await asyncio.sleep(0.3)
            assert (await c.post("/flush_cache", json={}, headers=boss)).status == 503
        for s in servers:
            await s.close()
    asyncio.run(go())
