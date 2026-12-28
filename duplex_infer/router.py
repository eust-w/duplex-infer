"""One address for several servers with the same model.

A request goes where the most of its text was sent before, for the keys that are still there, unless that
server has much more to do than another. A WebSocket stays with the server it was given to, which is
where its session lives. Servers that do not answer are left out until they do again.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import itertools
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import blake2b

import aiohttp
from aiohttp import web
from yarl import URL

from .admin import PATHS
from .wire import dumps, new_event_loop

log = logging.getLogger("duplex_infer")
PIECE = 256  # characters; what is compared is whole pieces from the start
HOP = {"connection", "keep-alive", "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length", "accept-encoding",
       "content-encoding"}


@dataclass(eq=False)
class Worker:
    url: str
    up: bool = False
    active: int = 0  # requests and open sockets
    served: int = 0


class Balancer:
    """Decides, without I/O, who gets a request."""

    def __init__(self, urls: list[str], slack: int = 8, ratio: float = 1.5, remember: int = 1 << 18):
        """A server may have ``slack`` requests and ``ratio`` times as many as the least busy one before
        that matters more than what it remembers. remember: how many pieces of text, over all servers."""
        self.workers = [Worker(u.rstrip("/")) for u in urls]
        self.slack, self.ratio, self.remember = slack, ratio, remember
        self.seen: OrderedDict[tuple[bytes, Worker], None] = OrderedDict()
        self.turn = itertools.count()

    def pieces(self, text: str) -> list[bytes]:
        out, h = [], b""
        for i in range(0, len(text) - PIECE + 1, PIECE):
            h = blake2b(h + text[i:i + PIECE].encode("utf-8", "surrogatepass"), digest_size=12).digest()
            out.append(h)
        return out

    def _known(self, w: Worker, pieces: list[bytes]) -> int:
        return next((i for i, h in enumerate(pieces) if (h, w) not in self.seen), len(pieces))

    def pick(self, text: str = "", tried=()) -> Worker | None:
        ready = [w for w in self.workers if w.up and w not in tried]
        if not ready:
            return None
        turn, least = next(self.turn), min(w.active for w in ready)
        calm = [w for w in ready if w.active <= max(least + self.slack, least * self.ratio)]
        pieces = self.pieces(text)
        known = {w: self._known(w, pieces) for w in calm}
        most = max(known.values())
        if most:
            best = min((w for w in calm if known[w] == most), key=lambda w: w.active)
        else:  # new to all: the least busy, and among those everyone in turn
            best = min(ready, key=lambda w: (w.active, (self.workers.index(w) - turn) % len(self.workers)))
        for h in pieces:
            self.seen[h, best] = None
            self.seen.move_to_end((h, best))
        while len(self.seen) > self.remember:
            self.seen.popitem(last=False)
        return best

    def down(self, w: Worker) -> None:
        if w.up:
            log.warning("%s does not answer", w.url)
            self._forget(w)  # it may be restarted

    def add(self, url: str) -> Worker:
        url = url.rstrip("/")
        w = next((w for w in self.workers if w.url == url), None)
        if not w:
            self.workers.append(w := Worker(url))
        return w

    def remove(self, url: str) -> Worker | None:
        """Gets nothing new; what it is doing goes on."""
        w = next((w for w in self.workers if w.url == url.rstrip("/")), None)
        if w:
            self.workers.remove(w)
            self._forget(w)
        return w

    def _forget(self, w: Worker) -> None:
        w.up = False
        for key in [k for k in self.seen if k[1] is w]:
            del self.seen[key]


def _words(m: dict) -> str:
    content = m.get("content")
    if isinstance(content, list) and all(isinstance(p.get("text"), str) for p in content):
        return "".join(p["text"] for p in content)
    return content if isinstance(content, str) else dumps(m).decode()  # calls and their results


def text_of(body) -> str:
    """What decides which keys a request can use: the adapter, the functions, and the text from its start."""
    if not isinstance(body, dict):
        return ""
    head = f"{body.get('model')}\n" + (dumps(body["tools"]).decode() if body.get("tools") else "")
    head += "".join(dumps(body[k]).decode() for k in ("system", "instructions") if body.get(k))  # Anthropic's and Responses'
    if "messages" in body or isinstance(body.get("input"), list) and body["input"] and isinstance(body["input"][0], dict):
        return head + "".join(f"\n{m.get('role')}\n" + _words(m)
                              for m in body.get("messages", body.get("input")))
    prompt = next((body[k] for k in ("prompt", "input", "text", "input_ids") if body.get(k)), "")
    return head + (prompt if isinstance(prompt, str) else dumps(prompt).decode())


class Router:
    def __init__(self, urls: list[str], check_every: float = 2.0, admin_key: str | None = None, **options):
        """admin_key: what those who add and remove servers have to know; None = nobody can."""
        self.balancer, self.check_every, self.admin_key = Balancer(urls, **options), check_every, admin_key

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 << 20)
        app.add_routes([web.get("/health", self.health), web.get("/workers", self.workers), web.get("/metrics", self.metrics),
                        web.post("/workers", self.change), web.delete("/workers", self.change),
                        web.route("*", "/{path:.*}", self.forward)])
        app.cleanup_ctx.append(self._run)
        return app

    async def _run(self, app):
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), auto_decompress=False,
                                         timeout=aiohttp.ClientTimeout(total=None, sock_connect=5)) as self.http:
            await self._check_all()
            task = asyncio.create_task(self._watch())
            yield
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(self.check_every)
            await self._check_all()

    async def _check_all(self) -> None:
        await asyncio.gather(*map(self._check, self.balancer.workers))

    async def _check(self, w: Worker) -> None:
        try:
            async with self.http.get(w.url + "/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                fine = r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            fine = False
        if fine:
            w.up = w in self.balancer.workers  # it may have been removed meanwhile
        else:
            self.balancer.down(w)

    async def health(self, _):
        up = sum(w.up for w in self.balancer.workers)
        return web.json_response({"status": "ok" if up else "no server answers", "workers": up}, status=200 if up else 503)

    async def workers(self, _):
        return web.json_response([{"url": w.url, "up": w.up, "active": w.active, "served": w.served} for w in self.balancer.workers])

    async def change(self, request):
        """Requests carry the users' keys and texts, so not everyone may say where they go."""
        given = request.headers.get("Authorization", "").removeprefix("Bearer ")
        if not self.admin_key or not hmac.compare_digest(given.encode("utf-8", "surrogateescape"), self.admin_key.encode()):
            return web.json_response({"error": {"message": "needs the key given as --admin-key"}}, status=403)
        try:
            url = (await request.json())["url"]
            if not url.startswith(("http://", "https://")) or not URL(url).host:
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError):
            return web.json_response({"error": {"message": 'expected {"url": "http://host:port"}'}}, status=400)
        if request.method == "POST":
            await self._check(self.balancer.add(url))
        elif not self.balancer.remove(url):
            return web.json_response({"error": {"message": "no such server"}}, status=404)
        return await self.workers(request)

    async def metrics(self, _):
        out = []
        for name, kind, field in (("up", "gauge", "up"), ("active", "gauge", "active"), ("requests_total", "counter", "served")):
            out.append(f"# TYPE duplex_router_{name} {kind}")
            out += [f'duplex_router_{name}{{worker="{w.url}"}} {int(getattr(w, field))}' for w in self.balancer.workers]
        return web.Response(text="\n".join(out) + "\n")

    async def forward(self, request: web.Request):
        if not request.raw_path.startswith("/"):  # or else it could name another host
            return web.json_response({"error": {"message": "bad path"}}, status=400)
        if request.path.startswith("/v1/sessions"):
            return web.json_response({"error": {"message": "sessions for streams span several requests; use their server directly"}}, status=501)
        if request.path in PATHS:
            return await self._everyone(request)
        socket = request.headers.get("Upgrade", "").lower() == "websocket"
        data, text = b"", ""
        if not socket:
            data = await request.read()
            with contextlib.suppress(ValueError, TypeError, AttributeError, KeyError):  # the server will say what is wrong
                text = text_of(await request.json()) if data else ""
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP and not k.lower().startswith("sec-websocket")}
        tried, full = [], None
        while w := self.balancer.pick(text, tried):
            tried.append(w)
            w.active += 1
            w.served += 1
            try:
                url = w.url + request.raw_path
                return await (self._socket(request, url, headers) if socket else self._plain(request, url, headers, data))
            except aiohttp.ClientConnectorError:  # nothing was sent, so another one can have it
                self.balancer.down(w)
            except aiohttp.WSServerHandshakeError as e:
                full = e.status
                if e.status != 503:  # not just full, so the others would say the same
                    break
            finally:
                w.active -= 1
        return web.json_response({"error": {"message": "all servers are full" if full == 503 else "refused by the server" if full else "no server answers"}},
                                 status=full or 503)

    async def _everyone(self, request):
        """What changes a server has to reach all of them, or their answers would differ."""
        workers = list(self.balancer.workers)
        if not workers or not all(w.up for w in workers):
            return web.json_response({"success": False, "message": "not all servers answer, and this has to reach every one"}, status=503)
        headers, data = {k: v for k, v in request.headers.items() if k.lower() not in HOP}, await request.read()

        async def ask(w: Worker, path: str, method: str, data) -> dict:
            try:
                async with self.http.request(method, _exact(w.url + path), headers=headers, data=data, allow_redirects=False) as r:
                    reply = await r.json(content_type=None)
                    if isinstance(reply, dict):
                        return {"success": r.status == 200, **reply}
                    return {"success": False, "message": f"unexpected answer with status {r.status}"}
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
                return {"success": False, "message": repr(e)}

        bodies = [data] * len(workers)
        if request.path == "/init_weights_update_group":  # each server's GPUs have ranks of their own, in the order of the servers
            try:
                body = await request.json()
                first = int(body["rank_offset"])
            except (ValueError, TypeError, KeyError):
                return web.json_response({"success": False, "message": "rank_offset has to be given"}, status=400)
            about = await asyncio.gather(*(ask(w, "/model_info", "GET", None) for w in workers))
            if not all("gpus" in a for a in about):
                return web.json_response({"success": False, "message": "not all servers say how many GPUs they have", "workers": about}, status=400)
            offsets = itertools.accumulate((a["gpus"] for a in about), initial=first)
            bodies = [dumps({**body, "rank_offset": at}) for at, _ in zip(offsets, workers)]
        replies = await asyncio.gather(*(ask(w, request.raw_path, request.method, body) for w, body in zip(workers, bodies)))
        fine = all(r["success"] for r in replies)
        worst = replies[0] if fine else next(r for r in replies if not r["success"])
        return web.json_response({**worst, "success": fine, "workers": {w.url: r for w, r in zip(workers, replies)}}, status=200 if fine else 400)

    async def _plain(self, request, url, headers, data):
        started = None
        try:
            async with self.http.request(request.method, _exact(url), headers=headers, data=data, allow_redirects=False) as r:
                started = web.StreamResponse(status=r.status, headers=[(k, v) for k, v in r.headers.items() if k.lower() not in HOP])
                await started.prepare(request)
                async for piece in r.content.iter_any():
                    await started.write(piece)
                return started
        except aiohttp.ClientConnectorError:
            raise
        except (aiohttp.ClientError, ConnectionError) as e:
            if started is None:
                return web.json_response({"error": {"message": f"the server failed: {e!r}"}}, status=502)
            if request.transport:  # an end that looks regular would pass for a whole answer
                request.transport.abort()
            return started

    async def _socket(self, request, url, headers):
        protocols = [p.strip() for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",") if p.strip()]
        async with self.http.ws_connect(_exact(url), headers=headers, protocols=protocols, max_msg_size=0) as server:
            client = web.WebSocketResponse(max_msg_size=0, protocols=[server.protocol] if server.protocol else (), compress=False)
            await client.prepare(request)

            async def pump(source, sink):
                async for m in source:
                    await (sink.send_str(m.data) if m.type == aiohttp.WSMsgType.TEXT else sink.send_bytes(m.data))

            ways = [asyncio.create_task(pump(client, server)), asyncio.create_task(pump(server, client))]
            try:
                await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for way in ways:
                    way.cancel()
                await asyncio.gather(*ways, return_exceptions=True)
                code = server.close_code or 0  # 1006 and the like stand for a connection that broke
                await client.close(code=code if code in (1000, 1001, 1008, 1009, 1011) or code >= 3000 else 1011)
            return client


def _exact(url: str):
    return URL(url, encoded=True)


def main() -> None:
    p = argparse.ArgumentParser("duplex-infer-router", description="Spreads requests over several servers with the same model.")
    p.add_argument("workers", nargs="*", metavar="URL", help="such as http://10.0.0.2:8100; servers check API keys themselves")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--slack", type=int, default=8, metavar="N",
                   help="how many requests more than the least busy server one may have before it is passed over, whatever it remembers")
    p.add_argument("--admin-key", default=os.environ.get("DUPLEX_ADMIN_KEY"), help="allows adding and removing servers while running")
    a = p.parse_args()
    if not a.workers and not a.admin_key:
        p.error("name a server, or give --admin-key to add some later")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(Router(a.workers, slack=a.slack, admin_key=a.admin_key).app(), host=a.host, port=a.port, access_log=None, loop=new_event_loop())


if __name__ == "__main__":
    main()
