"""HTTP + WebSocket front end. The engine runs in its own process, so tokenization,
detokenization and socket I/O never hold up a forward pass."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import hmac
import itertools
import json
import logging
import multiprocessing as mp
import os
import re
import threading
import uuid

from aiohttp import WSMsgType, web

from .admin import Admin
from .completions import Completions
from .conversation import ChatFormat, Conversation
from .dialects import Messages, Native, Responses
from .engine import Edit, Engine, EngineConfig, EngineLoop, SamplingParams
from .metrics import Metrics
from .model import read_config
from .parallel import apart, serve_node
from .realtime import ChatTalk, merge
from .scoring import Scoring
from .vision import Eyes
from .wire import drain, dumps, new_event_loop

log = logging.getLogger("duplex_infer")


def _engine_main(model_dir: str, cfg: EngineConfig, recv, send) -> None:
    engine = Engine.load(model_dir, cfg)
    # The longer one also warms up a GPU for prefill. Layers with states have kernels of their own for long inputs.
    for n in (64, cfg.local_prefill + 1, *[600] * bool(engine.cells)):
        engine.open("warmup")
        engine.edit("warmup", Edit(append=[1] * min(n, cfg.max_len - 16), generate=SamplingParams(max_tokens=8)))
        while engine.has_work:
            engine.step()
        engine.close("warmup")
    gc.collect()
    gc.freeze()  # nothing loaded so far will be freed; keep collections during serving short
    send.send(("ready", None))
    EngineLoop(engine, recv, send).run()


class EngineClient:
    """Async handle on the engine process. Commands passed in one ``send`` apply atomically."""

    def __init__(self, model_dir: str, cfg, main=_engine_main, daemon: bool | None = None):
        if daemon is None:
            daemon = cfg.tensor_parallel == 1 and not apart(cfg)  # daemons cannot have children
        ctx = mp.get_context("spawn")
        child_recv, self.tx = ctx.Pipe(duplex=False)
        self.rx, child_send = ctx.Pipe(duplex=False)
        self.proc = ctx.Process(target=main, args=(model_dir, cfg, child_recv, child_send), daemon=daemon)
        self.proc.start()
        child_recv.close()
        child_send.close()
        self.handlers: dict = {}
        self.replies: dict[int, asyncio.Future] = {}
        self.ids = itertools.count()

    async def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.ready = self.loop.create_future()
        self.dead = self.loop.create_future()
        threading.Thread(target=self._read, daemon=True).start()
        await self.ready

    def _read(self) -> None:
        try:
            while True:
                self.loop.call_soon_threadsafe(self._dispatch, self.rx.recv())
        except (EOFError, OSError):
            with contextlib.suppress(RuntimeError):  # the loop is closed if we are shutting down
                self.loop.call_soon_threadsafe(self._died)

    def _died(self) -> None:
        for f in (self.ready, *self.replies.values()):
            if not f.done():
                f.set_exception(RuntimeError("engine process died"))
        if not self.dead.done():
            self.dead.set_result(None)

    def _dispatch(self, msg) -> None:
        kind, *rest = msg
        if kind == "ready":
            self.ready.set_result(None)
        elif kind == "stats":
            self.replies.pop(rest[0]).set_result(rest[1])
        else:
            for ev in rest[0]:
                handler = self.handlers.get(ev.sid)
                if handler:
                    handler(ev)

    def send(self, *commands) -> None:
        self.tx.send(commands)

    def open(self, sid: str, handler, *edits: Edit, adapter: str | None = None) -> None:
        self.handlers[sid] = handler
        self.send(("open", sid, adapter), *(("edit", sid, e) for e in edits))

    def start_session(self, sid: str, handler, *options) -> None:
        self.handlers[sid] = handler
        self.send(("open", sid, *options))

    def edit(self, sid: str, edits: list[Edit]) -> None:
        if edits:
            self.send(*(("edit", sid, e) for e in edits))

    def close(self, sid: str) -> None:
        self.handlers.pop(sid, None)
        self.send(("close", sid))

    async def stats(self) -> dict:
        return await self._ask("stats")

    async def control(self, what: str, **options) -> dict:
        """Calls a method of the engine. Returns its result with "success", or else a message that tells why not."""
        return await self._ask("ask", what, options)

    async def _ask(self, op: str, *args) -> dict:
        i = next(self.ids)
        self.replies[i] = self.loop.create_future()
        self.send((op, i, *args))
        return await self.replies[i]


def _merge(messages: list[dict]) -> list[dict]:
    """Join consecutive text deltas, which only pile up when the client or server falls behind."""
    out: list[dict] = []
    for m in messages:
        if out and m["type"] == out[-1]["type"] == "response.delta" and m["response_id"] == out[-1]["response_id"]:
            out[-1] = {**m, "text": out[-1]["text"] + m["text"]}
        else:
            out.append(m)
    return out


class Front:
    """What servers have in common, whatever the engine behind them does."""
    page: str | None = None  # what the page for trying the model in a browser shows: chat or voice

    def __init__(self, model_dir: str, engine: EngineClient, api_key: str | None):
        self.model_name = os.path.basename(os.path.normpath(model_dir))
        self.engine, self.api_key, self.admin = engine, api_key, None

    def routes(self) -> list:
        raise NotImplementedError

    async def prometheus(self, _):
        raise NotImplementedError

    def app(self) -> web.Application:
        @web.middleware
        async def auth(request, handler):
            given = request.headers.get("Authorization", "").removeprefix("Bearer ") or request.headers.get("x-api-key", "")  # Anthropic's
            if not given:  # browsers can only send it along with the names of protocols
                offered = request.headers.get("Sec-WebSocket-Protocol", "").split(",")
                given = next((x.strip().removeprefix("openai-insecure-api-key.") for x in offered if "openai-insecure-api-key." in x), "")
            if self.admin and request.path in self.admin.paths:
                if not self.admin.allows(given):
                    return web.json_response({"error": {"message": "needs the key given as --admin-key"}}, status=403)
            elif self.api_key and request.path not in ("/", "/health", "/healthz", "/readyz") and not hmac.compare_digest(
                    given.encode(), self.api_key.encode()):
                return web.json_response({"error": {"message": "invalid API key"}}, status=401)
            return await handler(request)

        app = web.Application(middlewares=[auth], client_max_size=64 * 2**20)
        app.add_routes([
            *self.routes(),
            *([web.get("/", self.playground)] if self.page else ()),
            web.get("/v1/models", self.models),
            web.get("/health", self.health),
            web.get("/stats", self.stats),
            web.get("/metrics", self.prometheus),
        ])

        async def lifespan(app):
            await self.engine.start()
            log.info("engine ready")
            watcher = asyncio.create_task(self._watch())
            yield
            watcher.cancel()
            self.engine.proc.terminate()

        app.cleanup_ctx.append(lifespan)
        return app

    async def _watch(self) -> None:
        await self.engine.dead
        log.critical("engine process died; exiting")
        os._exit(1)

    async def playground(self, _):
        """Open to everybody, as it holds nothing about the server; it asks for the API key itself."""
        with open(os.path.join(os.path.dirname(__file__), "page.html"), encoding="utf-8") as f:
            return web.Response(text=f.read().replace("{{kind}}", self.page), content_type="text/html", headers={
                "X-Frame-Options": "DENY", "Cache-Control": "no-cache"})

    async def health(self, _):
        return web.json_response({"status": "ok"})

    async def models(self, _):
        return web.json_response({"object": "list", "data": [{"id": self.model_name, "object": "model"}]})

    async def stats(self, _):
        return web.json_response(await self.engine.stats())


class Server(Front):
    page = "chat"

    def __init__(self, model_dir: str, cfg: EngineConfig, api_key: str | None = None, admin_key: str | None = None,
                 max_image_tokens: int = 4096, image_domains: tuple[str, ...] = ()):
        super().__init__(model_dir, EngineClient(model_dir, cfg), api_key)
        self.model_dir, self.fmt = model_dir, ChatFormat(model_dir)
        self.labels = read_config(model_dir).labels
        self.eyes = Eyes.of(model_dir, min(max_image_tokens, cfg.image_tokens), image_domains)
        self.max_len, self.lora, self.adapting = cfg.max_len, dict(cfg.lora), bool(cfg.lora or cfg.lora_slots)
        self.metrics = Metrics()
        self.completions, self.scoring = Completions(self), Scoring(self)
        self.dialects = Messages(self), Responses(self), Native(self)
        self.admin, self.version = Admin(self, admin_key) if admin_key else None, "default"  # of the weights

    def routes(self) -> list:
        return [web.get("/v1/duplex", self.duplex), web.get("/v1/realtime", self.realtime),
                web.post("/v1/chat/completions", self.completions.handle),
                web.post("/v1/completions", self.completions.handle),
                *self.scoring.routes(), *(r for d in self.dialects for r in d.routes()), *(self.admin.routes() if self.admin else ())]

    async def models(self, _):
        return web.json_response({"object": "list", "data": [
            {"id": name, "object": "model"} for name in (self.model_name, *self.lora)]})

    def adapter(self, model: str | None) -> str | None:
        """Adapters are requested by model name. Without any, the name does not matter."""
        if not self.adapting or model in (None, self.model_name):
            return None
        if model not in self.lora:
            raise ValueError(f"unknown model {model!r}")
        return model

    async def prometheus(self, _):
        return web.Response(text=self.metrics.render(await self.engine.stats()))

    async def _open(self, urls: list[str], kind: str = "image") -> list:
        if urls and not self.eyes:
            raise ValueError(f"this model takes no {kind}s")
        return [await self.eyes.open(url, kind) for url in urls]

    async def realtime(self, request):
        """See realtime.py."""
        name = request.query.get("model")
        try:
            adapter = self.adapter(name)
        except ValueError as e:
            return web.json_response({"error": {"message": str(e)}}, status=404)
        ws = web.WebSocketResponse(heartbeat=30, protocols=("realtime",))
        await ws.prepare(request)
        sid, outbox, opened, timer = f"rt_{uuid.uuid4().hex}", asyncio.Queue(), False, self.metrics.timer("realtime")

        def put(events) -> None:
            for e in events:
                if e["type"] == "response.created":
                    timer.start()
                outbox.put_nowait(e)

        def on_event(ev) -> None:
            timer.token(ev)
            put(talk.token(ev))

        def begin(preamble) -> None:
            nonlocal opened
            opened = True
            self.engine.open(sid, on_event, preamble, adapter=adapter)

        async def writer():
            while True:
                for e in merge(await drain(outbox)):
                    await ws.send_str(dumps(e).decode())

        talk = ChatTalk(self.fmt, name if adapter else self.model_name, begin, lambda edits: self.engine.edit(sid, edits),
                        bool(self.eyes and self.eyes.hear))
        put(talk.begin())
        writing = asyncio.create_task(writer())
        try:
            async for msg in ws:
                try:
                    put(talk.receive(msg.data, [s for kind, url in talk.media(msg.data) for s in await self._open([url], kind)]))
                except (ValueError, TypeError, KeyError, AttributeError) as e:
                    put(talk.refuse(e, msg.data))
        finally:
            writing.cancel()
            if opened:
                self.engine.close(sid)
        return ws

    async def duplex(self, request):
        ws = web.WebSocketResponse(heartbeat=30, protocols=("realtime",))  # browsers give up unless one that they offered is chosen
        await ws.prepare(request)
        sid = f"dx_{uuid.uuid4().hex}"
        outbox: asyncio.Queue = asyncio.Queue()
        conv: Conversation | None = None
        timer = self.metrics.timer("duplex")

        def apply(result) -> None:
            edits, out = result
            self.engine.edit(sid, edits)
            for m in out:
                outbox.put_nowait(m)

        def on_event(ev) -> None:
            timer.token(ev)
            apply(conv.on_token(ev))

        async def writer():
            while True:
                for m in _merge(await drain(outbox)):
                    await ws.send_str(dumps(m).decode())

        writing = asyncio.create_task(writer())
        try:
            async for msg in ws:  # reading never waits for writing: that is the duplex part
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    m = json.loads(msg.data)
                    if m.get("type") == "session.create":
                        if conv:
                            raise ValueError("session already created")
                        adapter = self.adapter(m.pop("model", None))
                        conv = Conversation(self.fmt, **{k: v for k, v in m.items() if k != "type"})
                        self.engine.open(sid, on_event, conv.preamble, adapter=adapter)
                        outbox.put_nowait({"type": "session.created", "session_id": sid})
                    elif conv is None:
                        raise ValueError("send session.create first")
                    else:
                        if m.get("type") == "input.commit":
                            timer.start()
                        # These come before the text.
                        seen = [s for key, kind in (("images", "image"), ("videos", "video"), ("audios", "audio")) for s in await self._open(m.get(key) or [], kind)]
                        if seen:
                            self.engine.edit(sid, conv.show([p for s in seen for p in s.pictures]))
                            m["text"] = "".join(s.text for s in seen) + m.get("text", "")
                        apply(conv.handle(m))
                except (ValueError, TypeError, KeyError, AttributeError) as e:
                    outbox.put_nowait({"type": "error", "message": str(e)})
        finally:
            writing.cancel()
            if conv:
                self.engine.close(sid)
        return ws


UNUSED = ["original/*", "consolidated*", "onnx/*", "figures/*", *("*." + x for x in ("bin", "pth", "pt", "gguf", "onnx", "msgpack", "h5", "ipynb", "png", "jpg"))]


def locate(model: str) -> str:
    """The directory of a model, which is downloaded if this names one on Hugging Face and no directory."""
    if os.path.isdir(model):
        return model
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", model):
        raise SystemExit(f"{model} is no directory here, nor a name such as Qwen/Qwen3-8B on Hugging Face")
    from huggingface_hub import snapshot_download

    log.info("looking for %s on Hugging Face; what is not there yet will be downloaded", model)
    try:
        return snapshot_download(model, ignore_patterns=UNUSED)
    except Exception as e:  # no such model, a license to accept, no network, a full disk
        raise SystemExit(f"{model} is no directory here, and could not be downloaded: {e}") from None


def main() -> None:
    p = argparse.ArgumentParser(prog="duplex-infer")
    p.add_argument("model", help="directory with a model (HF layout) or its name on Hugging Face, such as Qwen/Qwen3-8B; or DeterministicTestBackend to try the protocol for streams without a model")
    p.add_argument("--host", default="127.0.0.1", help="use --api-key when exposing this")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--device", help="cuda (which is also what torch calls AMD's GPUs), mps for a Mac's, cpu, or what else torch knows; the first of these by default")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], help="bfloat16 by default, and float16 for V-JEPA 2, whose latents suffer from less precision")
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--kv-memory-gb", type=float, default=8.0)
    p.add_argument("--host-kv-gb", type=float, default=0.0, metavar="GB", help="host memory, per GPU, for keys that no longer fit on it")
    p.add_argument("--disk-kv", metavar="DIR", help="with --host-kv-gb: keep keys there as well, also for after a restart")
    p.add_argument("--disk-kv-gb", type=float, default=100.0, metavar="GB", help="how much, on all GPUs together")
    p.add_argument("--shared-kv", metavar="HOST:PORT,...",
                   help="with --host-kv-gb, instead of --disk-kv: keep keys in the memory of other machines, for all servers that share them; "
                        "start python -m duplex_infer.store there")
    p.add_argument("--max-batch", type=int, default=128)
    p.add_argument("--prefill-budget", type=int, default=2048, help="tokens to read per step while others listen")
    p.add_argument("--max-prefill", type=int, default=32768, help="the same when many wait")
    p.add_argument("--waves", type=int, default=3, help="in how many steps to read what many have asked at once; more of them pause answers more often, but for less long")
    p.add_argument("--tensor-parallel", type=int, default=1, help="number of GPUs, on all machines together; those for prefill come on top")
    p.add_argument("--expert-parallel", action="store_true",
                   help="with --tensor-parallel, give each GPU whole experts rather than a slice of every one")
    p.add_argument("--balance-experts", type=int, metavar="N",
                   help="with --expert-parallel, move experts now and then to spread the load evenly, "
                        "and leave room on each GPU for copies of N per layer")
    p.add_argument("--prefill-gpu", type=int, nargs="?", const=-1, default=0, metavar="N",
                   help="read long inputs on N more GPUs (1 by default), so that they never hold up answers under way; "
                        "with --tensor-parallel, on N more sets of that many; with --nodes, sets on machines of their own")
    p.add_argument("--prefill-size", type=int, default=0, metavar="M", help="M GPUs in each of these sets, rather than as many as answer")
    p.add_argument("--answer-nodes", type=int, default=1, metavar="A",
                   help="with --nodes and --prefill-gpu: the first A machines share --tensor-parallel, the others prefill")
    p.add_argument("--nodes", type=int, default=1, help="number of machines; run the same command on each")
    p.add_argument("--node-rank", type=int, default=0, help="which of them this is; the first one, 0, serves requests")
    p.add_argument("--master", default="127.0.0.1:29500", metavar="HOST:PORT",
                   help="address of the first machine on a private network; the next port is used as well")
    p.add_argument("--quantize", action="store_true",
                   help="4-bit weights, or 8-bit experts; AWQ and FP8 checkpoints need no flag")
    p.add_argument("--keep-unpacked", action="store_true",
                   help="also keep 4-bit weights in bfloat16: more memory, but faster with many sessions")
    p.add_argument("--lora", action="append", default=[], metavar="NAME=DIR",
                   help="load an adapter, used by requests whose model is NAME; repeatable")
    p.add_argument("--max-loaded-loras", type=int, default=0, metavar="N",
                   help="allow adapters to be loaded while the server runs, up to N with those given by --lora; see docs/training.md")
    p.add_argument("--max-lora-rank", type=int, default=16, metavar="R", help="for those: the largest rank to leave room for")
    p.add_argument("--speculative", type=int, default=0, metavar="N",
                   help="guess up to N tokens per step, with the model's MTP layer or else from earlier text")
    p.add_argument("--draft-model", metavar="MODEL", help="an EAGLE-3 model, given likewise, that does the guessing; 3 tokens by default")
    p.add_argument("--max-sessions", type=int, default=32, help="for a voice model or V-JEPA 2: people who can use it at once")
    p.add_argument("--look-back", type=float, metavar="SECONDS",
                   help="for a voice model: how far it remembers, at most and by default 240; less takes less memory")
    p.add_argument("--voices", metavar="DIR", help="for PersonaPlex: recordings of people to speak like, by file name")
    p.add_argument("--streaming", default="exact", choices=["exact", "cached"],
                   help="for V-JEPA 2: encode the whole window for each chunk, as the original does, or only what is new, "
                        "which is faster but only comes close; see docs/streams.md")
    p.add_argument("--max-window", type=int, default=64, metavar="FRAMES", help="for V-JEPA 2: the longest window that a session may ask for")
    p.add_argument("--max-wait-ms", type=float, default=0.0, help="for V-JEPA 2: hold back batches for others to join")
    p.add_argument("--max-image-tokens", type=int, default=4096, metavar="N", help="scale images down that would take more tokens than this")
    p.add_argument("--image-cache", type=int, default=16384, metavar="N", help="tokens' worth of encoded images to keep on each GPU")
    p.add_argument("--image-domain", action="append", default=[], metavar="HOST",
                   help="allow images to be fetched from there, * being anywhere; otherwise requests have to contain them. Repeatable")
    p.add_argument("--api-key", default=os.environ.get("DUPLEX_API_KEY"))
    p.add_argument("--admin-key", default=os.environ.get("DUPLEX_ADMIN_KEY"),
                   help="allows those who have it to replace weights, take back memory and so on; see docs/training.md")
    p.add_argument("--enable-sleep", action="store_true", help="allow GPU memory to be given back while the server runs")
    p.add_argument("--no-cuda-graphs", action="store_true")
    p.add_argument("--random-weights", action="store_true", help="for performance work")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # a line for each request while downloading
    import torch

    a.device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    name = os.path.basename(os.path.normpath(a.model))
    if a.model != "DeterministicTestBackend":
        a.model, a.draft_model = locate(a.model), a.draft_model and locate(a.draft_model)

    def serve(front: Front) -> None:
        front.model_name = name
        web.run_app(front.app(), host=a.host, port=a.port, access_log=None, loop=new_event_loop())

    if a.device.startswith("cuda") and torch.version.cuda:
        from .compiler import prepare
        prepare(torch.version.cuda)

    from . import vjepa
    from .moshi import find
    if a.model == "DeterministicTestBackend" or vjepa.find(a.model):
        from .stream import StreamConfig
        from .stream_server import StreamServer
        stream = StreamConfig(max_sessions=a.max_sessions, memory_gb=a.kv_memory_gb, max_window=a.max_window, max_wait_ms=a.max_wait_ms,
                              streaming=a.streaming, device=a.device, dtype=getattr(torch, a.dtype or "float16"))
        return serve(StreamServer(a.model, stream, a.api_key))
    a.dtype = a.dtype or "bfloat16"
    if find(a.model):
        from .voice import VoiceConfig, VoiceServer
        voice = VoiceConfig(max_sessions=a.max_sessions, kv_memory_gb=a.kv_memory_gb, device=a.device, dtype=getattr(torch, a.dtype),
                            context=int(a.look_back * 12.5) if a.look_back else None, cuda_graphs=not a.no_cuda_graphs, voices=a.voices)
        return serve(VoiceServer(a.model, voice, a.api_key))
    cfg = EngineConfig(max_len=a.max_len, kv_memory_gb=a.kv_memory_gb, host_kv_gb=a.host_kv_gb, disk_kv=f"tcp://{a.shared_kv}" if a.shared_kv else a.disk_kv, disk_kv_gb=a.disk_kv_gb, max_batch=a.max_batch,
                       prefill_budget=a.prefill_budget, max_prefill=a.max_prefill, waves=a.waves, device=a.device, dtype=getattr(torch, a.dtype),
                       tensor_parallel=a.tensor_parallel, expert_parallel=a.expert_parallel, spare_experts=a.balance_experts, prefill_gpu=max(1, a.nodes - a.answer_nodes) if a.prefill_gpu < 0 else a.prefill_gpu,
                       prefill_size=a.prefill_size, answer_nodes=a.answer_nodes, nodes=a.nodes,
                       node_rank=a.node_rank, master=a.master, speculative=a.speculative or 3 * bool(a.draft_model),
                       draft_model=a.draft_model, quantize=a.quantize,
                       keep_unpacked=a.keep_unpacked, lora=dict(x.split("=", 1) for x in a.lora),
                       lora_slots=max(0, a.max_loaded_loras - len(a.lora)), lora_rank=a.max_lora_rank,
                       cuda_graphs=not a.no_cuda_graphs, random_weights=a.random_weights, sleep=a.enable_sleep, image_tokens=a.image_cache)
    if a.node_rank:
        return serve_node(a.model, cfg)
    serve(Server(a.model, cfg, a.api_key, a.admin_key, a.max_image_tokens, tuple(a.image_domain)))


if __name__ == "__main__":
    main()
