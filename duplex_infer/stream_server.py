"""Serves models that watch streams (see stream.py), over HTTP and WebSockets. docs/streams.md describes the protocol.

A session exists on its own: a connection to its stream may break and come back. Events wait in a bounded outbox. If
nobody fetches them fast enough the oldest results go, which the client is told; observing never waits for that.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import struct
import threading
import time
import uuid
from collections import deque

import numpy as np
from aiohttp import WSMsgType, web

from .stream import Event, Observation, Scheduler, StreamConfig
from .stream_test_backend import DeterministicTestBackend
from .server import EngineClient, Front
from .wire import dumps

log = logging.getLogger("duplex_infer")

OUTBOX = 1024  # events
OUTBOX_BYTES = 64 << 20
IDLE = 300  # seconds without any request until a session is closed
RESULTS = ("latent_update", "prediction", "rollout_result", "task_result")  # what may be dropped


def pack(header: dict, array: np.ndarray | None = None) -> bytes:
    """A message with binary data: the length of the header, 4 bytes, little-endian; the header, JSON; the data."""
    if array is not None:
        header = {**header, "dtype": array.dtype.name, "shape": list(array.shape)}
    h = dumps(header)
    return struct.pack("<I", len(h)) + h + (b"" if array is None else np.ascontiguousarray(array).tobytes())


def unpack(data: bytes) -> tuple[dict, memoryview]:
    if len(data) < 4 or (end := 4 + struct.unpack_from("<I", data)[0]) > len(data):
        raise ValueError("a binary message starts with the length of its header, 4 bytes, little-endian")
    header = json.loads(data[4:end])
    if not isinstance(header, dict):
        raise ValueError("the header has to be an object")
    return header, memoryview(data)[end:]


def array(header: dict, data) -> np.ndarray:
    """The array in a message, for clients."""
    return np.frombuffer(data, header["dtype"]).reshape(header["shape"])


def make_backend(path: str, cfg: StreamConfig):
    if path == DeterministicTestBackend.name:
        return DeterministicTestBackend(cfg)
    from .vjepa import JepaBackend

    return JepaBackend(path, cfg)


def stream_main(path: str, cfg: StreamConfig, recv, send) -> None:
    """The worker process. One thread takes in commands while the other runs batches."""
    lock = threading.Lock()

    def answer(message):
        with lock:
            send.send(message)

    backend = make_backend(path, cfg)
    scheduler = Scheduler(backend, cfg, lambda events: answer(("events", events)))
    backend.warm_up()
    calls = {name: getattr(scheduler, name) for name in ("open", "describe", "interrupt", "resume", "reset", "close", "predict")}
    info = {"model": backend.model, "backend": backend.name, "revision": backend.revision, "capabilities": vars(backend.capabilities),
            "frames_per_block": backend.frames_per_block, "max_window_frames": backend.max_window * backend.frames_per_block}

    def handle(kind, *args):
        if kind == "stats":
            answer(("stats", args[0], scheduler.report()))
        elif kind == "info":
            answer(("stats", args[0], info))
        elif kind == "call":
            i, name, *rest = args
            try:
                reply = {"ok": calls[name](*rest)}
            except KeyError as e:
                reply = {"error": str(e.args[0]), "status": 404}
            except (ValueError, TypeError) as e:
                reply = {"error": str(e), "status": 400}
            answer(("stats", i, reply))
        elif kind == "observe":
            scheduler.observe(args[0])
        elif kind == "predict":
            sid, options = args
            try:
                scheduler.predict(sid, **options)
            except (KeyError, ValueError, TypeError) as e:
                answer(("events", [Event("error", sid, data={"request_id": options.get("request_id")},
                                         error={"code": "invalid_request", "message": str(e.args[0]).replace("Scheduler.predict() ", "")})]))

    def read():
        try:
            while True:
                for command in recv.recv():
                    handle(*command)
        except (EOFError, OSError):
            scheduler.stop()
        except BaseException:  # without this thread the worker is deaf
            log.exception("the worker cannot go on")
            os._exit(1)

    answer(("ready", None))
    threading.Thread(target=read, daemon=True).start()
    scheduler.run()


class StreamClient(EngineClient):
    async def ask(self, kind: str, *args):
        i = next(self.ids)
        self.replies[i] = self.loop.create_future()
        self.send((kind, i, *args))
        return await self.replies[i]

    async def call(self, name: str, *args):
        reply = await self.ask("call", name, *args)
        if "error" in reply:
            raise _problem(reply["status"], reply["error"])
        return reply["ok"]


def _problem(status: int, message: str, **headers):
    kind = {400: web.HTTPBadRequest, 404: web.HTTPNotFound, 409: web.HTTPConflict, 503: web.HTTPServiceUnavailable, 504: web.HTTPGatewayTimeout}[status]
    return kind(text=dumps({"error": {"message": message}}).decode(), content_type="application/json", headers=headers)


class _Session:
    """What the front end knows about one."""

    def __init__(self, sid: str, blocks: bool):
        self.sid, self.blocks = sid, blocks
        self.outbox: deque[Event] = deque()
        self.size = 0
        self.news = asyncio.Event()
        self.lost = 0  # results since the client was last told
        self.answers: dict[str, asyncio.Future] = {}
        self.taken = asyncio.Event()  # the worker had room for the last observation
        self.connected = False
        self.used = time.monotonic()

    def put(self, e: Event) -> None:
        if e.type == "accepted":
            return self.taken.set()
        answer = self.answers.pop(e.data.get("request_id"), None)
        if answer:
            if not answer.done():
                answer.set_result(e)
            return
        self.outbox.append(e)
        self.size += e.array.nbytes if e.array is not None else 0
        if len(self.outbox) > OUTBOX or self.size > OUTBOX_BYTES:
            self._shed()
        self.news.set()

    def _shed(self) -> None:
        """The oldest results go first; what happened to observations and requests stays, unless there is nothing else."""
        kept = deque()
        while self.outbox and (len(self.outbox) + len(kept) > OUTBOX or self.size > OUTBOX_BYTES):
            e = self.outbox.popleft()
            if e.type in RESULTS or len(kept) >= OUTBOX // 2:
                self.lost += 1
                self.size -= e.array.nbytes if e.array is not None else 0
            else:
                kept.append(e)
        self.outbox.extendleft(reversed(kept))

    async def next(self) -> Event:
        while not self.outbox:
            self.news.clear()
            await self.news.wait()
        if self.lost:
            lost, self.lost = self.lost, 0
            return Event("backpressure", self.sid, self.outbox[0].generation, data={"state": "on", "lost_events": lost})
        e = self.outbox.popleft()
        self.size -= e.array.nbytes if e.array is not None else 0
        return e


class StreamServer(Front):
    def __init__(self, path: str, cfg: StreamConfig, api_key: str | None = None):
        super().__init__(path, StreamClient(path, cfg, main=stream_main, daemon=True), api_key)
        self.sessions: dict[str, _Session] = {}
        self.alive = True

    def routes(self) -> list:
        one = "/v1/sessions/{id}"
        return [web.post("/v1/sessions", self.create), web.get(one, self.show), web.delete(one, self.delete),
                web.get(one + "/stream", self.stream), web.post(one + "/predict", self.predict),
                *(web.post(f"{one}/{name}", self.control) for name in ("interrupt", "resume", "reset")),
                web.get("/healthz", self.health), web.get("/readyz", self.ready)]

    def app(self) -> web.Application:
        app = super().app()

        async def tidy(app):
            self.info = await self.engine.ask("info")

            async def sweep():
                while True:
                    await asyncio.sleep(min(10, IDLE / 4))
                    for s in list(self.sessions.values()):
                        if time.monotonic() - s.used > IDLE:
                            s.put(Event("session_closed", s.sid, data={"reason": "idle"}))
                            await self._close(s)

            task = asyncio.create_task(sweep())
            yield
            task.cancel()

        app.cleanup_ctx.append(tidy)
        return app

    async def _watch(self) -> None:
        await self.engine.dead
        self.alive = False
        log.critical("the worker died; telling everybody, then exiting")
        for s in self.sessions.values():
            error = Event("worker_error", s.sid, error={"code": "worker_died", "message": "the worker died and the session with it"})
            for a in s.answers.values():
                if not a.done():
                    a.set_result(error)
            s.answers.clear()
            s.put(error)
            s.taken.set()
        await asyncio.sleep(1)
        os._exit(1)

    async def ready(self, _):
        return web.json_response({"status": "ready" if self.alive else "the worker died", **(self.info if self.alive else {})},
                                 status=200 if self.alive else 503)

    async def health(self, _):
        return web.json_response({"status": "ok" if self.alive else "the worker died"}, status=200 if self.alive else 503)

    async def prometheus(self, _):
        flat = await self.engine.stats()
        flat |= {f"encode_ms_{k}": v for k, v in flat.pop("encode_ms").items()}
        flat["lost_events"] = sum(s.lost for s in self.sessions.values())
        return web.Response(text="".join(f"duplex_stream_{k} {v}\n" for k, v in flat.items()))

    def _session(self, request) -> _Session:
        if not self.alive:
            raise _problem(503, "the worker died")
        s = self.sessions.get(request.match_info["id"])
        if s is None:
            raise _problem(404, "no such session")
        s.used = time.monotonic()
        return s

    async def _body(self, request) -> dict:
        try:
            body = await request.json() if request.can_read_body else {}
        except ValueError:
            raise _problem(400, "the body is not JSON") from None
        if not isinstance(body, dict):
            raise _problem(400, "the body has to be an object")
        return body

    async def create(self, request):
        if not self.alive:
            raise _problem(503, "the worker died")
        body, sid = await self._body(request), f"st_{uuid.uuid4().hex}"
        s = _Session(sid, body.get("policy") == "block")
        self.engine.handlers[sid] = s.put
        try:
            state = await self.engine.call("open", sid, body)
        except web.HTTPBadRequest as e:
            self.engine.handlers.pop(sid, None)
            if "all sessions are taken" in e.text:
                raise _problem(503, "all sessions are taken, try again later", **{"Retry-After": "5"}) from None
            raise
        except BaseException:  # the client went away while the worker was opening it
            self.engine.handlers.pop(sid, None)
            with contextlib.suppress(OSError):
                self.engine.send(("call", next(self.engine.ids), "close", sid))
            raise
        self.sessions[sid] = s
        return web.json_response({**state, **self.info}, status=201, dumps=lambda x: dumps(x).decode())

    async def show(self, request):
        s = self._session(request)
        return web.json_response(await self.engine.call("describe", s.sid) | {"waiting_events": len(s.outbox), "connected": s.connected})

    async def _close(self, s: _Session) -> None:
        self.sessions.pop(s.sid, None)
        self.engine.handlers.pop(s.sid, None)
        with contextlib.suppress(web.HTTPNotFound):
            await self.engine.call("close", s.sid)

    async def delete(self, request):
        s = self._session(request)
        s.put(Event("session_closed", s.sid, data={"reason": "deleted"}))
        await self._close(s)
        return web.json_response({"session_id": s.sid, "closed": True})

    async def control(self, request):
        s = self._session(request)
        return web.json_response(await self.engine.call(request.path.rsplit("/", 1)[1], s.sid))

    async def predict(self, request):
        """Waits for the result, which is not sent to the stream as well."""
        s, body = self._session(request), await self._body(request)
        rid = body["request_id"] = f"req_{uuid.uuid4().hex}"
        answer = s.answers[rid] = asyncio.get_running_loop().create_future()
        try:
            await self.engine.call("predict", s.sid, rid, *_predict_options(body))
            e = await asyncio.wait_for(answer, 60)
        except asyncio.TimeoutError:
            raise _problem(504, "no result after a minute") from None
        finally:
            s.answers.pop(rid, None)
        if e.type == "cancelled":
            raise _problem(409, f"cancelled: {e.data['reason']}")
        if e.type == "worker_error":
            raise _problem(400 if e.error["code"] == "invalid_request" else 503, e.error["message"])
        message = self._message(e)
        if e.array is not None:
            message |= {"dtype": e.array.dtype.name, "shape": list(e.array.shape), "data": base64.b64encode(np.ascontiguousarray(e.array)).decode()}
        return web.json_response(message, dumps=lambda x: dumps(x).decode())

    def _message(self, e: Event) -> dict:
        m = {"type": e.type, "session_id": e.sid, "generation": e.generation, "sequence_id": e.sequence_id, "timestamp": e.timestamp,
             "model": self.info["model"], "backend": self.info["backend"], **e.data}
        return m | {k: v for k, v in (("latency", e.latency), ("error", e.error)) if v is not None}

    async def stream(self, request):
        s = self._session(request)
        if s.connected:
            raise _problem(409, "the stream of this session has a connection already")
        s.connected = True
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=64 * 2**20)
        writing = None

        async def write():
            while True:
                e = await s.next()
                m = self._message(e)
                await (ws.send_bytes(pack(m, e.array)) if e.array is not None else ws.send_str(dumps(m).decode()))
                if e.type == "session_closed" or e.type == "worker_error" and e.error["code"] == "worker_died":
                    await ws.close(code=1000 if e.type == "session_closed" else 1011)
                    return

        try:
            await ws.prepare(request)
            writing = asyncio.create_task(write())
            async for msg in ws:  # never waits for writing: input and output are independent
                s.used = time.monotonic()
                if msg.type not in (WSMsgType.TEXT, WSMsgType.BINARY):
                    continue
                try:
                    if s.sid not in self.sessions:
                        break
                    await self._receive(s, *(unpack(msg.data) if msg.type == WSMsgType.BINARY else (json.loads(msg.data), None)))
                except web.HTTPException as e:
                    s.put(Event("error", s.sid, error={"code": "invalid_request", "message": json.loads(e.text)["error"]["message"]}))
                except (ValueError, TypeError, KeyError, AttributeError) as e:
                    s.put(Event("error", s.sid, error={"code": "invalid_request", "message": f"missing {e}" if isinstance(e, KeyError) else str(e)}))
        finally:
            if writing:
                writing.cancel()
            s.connected = False
        return ws

    async def _receive(self, s: _Session, m: dict, data) -> None:
        kind = m.pop("type")
        if kind == "observation":
            shape = tuple(int(x) for x in m["shape"])
            data = base64.b64decode(m["data"]) if data is None else data
            if min(shape, default=0) < 1 or int(np.prod(shape, dtype=object)) != len(data):
                raise ValueError(f"{len(data)} bytes are not 8-bit frames of shape {list(shape)}")
            for name in ("sequence_id", "timestamp"):
                if isinstance(m[name], bool) or not isinstance(m[name], int) or not 0 <= m[name] < 2**63:
                    raise ValueError(f"{name} has to be a whole number")
            if not isinstance(m.get("metadata", {}), dict):
                raise ValueError("metadata has to be an object")
            s.taken.clear()
            self.engine.send(("observe", Observation(s.sid, m["sequence_id"], m["timestamp"], m.get("modality", "video"),
                                                     np.frombuffer(data, np.uint8).reshape(shape), m.get("metadata", {}), m.get("generation"))))
            if s.blocks:  # not reading on is what slows the client down
                await s.taken.wait()
        elif kind == "predict":
            self.engine.send(("predict", s.sid, m))
        elif kind in ("interrupt", "resume", "reset"):
            await self.engine.call(kind, s.sid)
            if kind != "reset":  # that one has an event already
                s.put(Event("interrupted" if kind == "interrupt" else "resumed", s.sid))
        else:
            raise ValueError(f"unknown type {kind!r}")


def _predict_options(body: dict) -> tuple:
    known = ("horizon_frames", "actions", "task", "context_frames", "goal_sequence_id", "output", "deadline_ms", "offline")
    unknown = set(body) - {*known, "request_id"}
    if unknown:
        raise _problem(400, f"unknown: {', '.join(sorted(unknown))}")
    defaults = {"context_frames": 0, "offline": False}
    return tuple(body.get(k, defaults.get(k)) for k in known)
