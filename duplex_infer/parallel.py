"""More than one GPU. Mostly tensor parallelism; Prefiller, at the end, is the other way to use more of them.

Tensor parallelism: one process per GPU, rank 0 schedules, all ranks run every batch.

Only batch layouts travel between processes (CPU integers over pipes); activations are reduced
over NCCL inside the forward pass. Because KV block tables are part of the batch, workers hold
no scheduling state and cannot diverge from rank 0.

Both can be combined. If every set of GPUs for prefill is as large as the one that answers, and on the
same machine, rank r of that one runs its counterparts in the others itself: Prefiller. Otherwise they
are processes of their own, which may be on other machines and more or fewer: RemotePrefiller.

Ranks on other machines get the same messages over TCP. Those connections are not authenticated,
like the ones of torch.distributed itself: use a private network.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import multiprocessing as mp
import os
import select
import socket
import struct
import time
from functools import partial

import numpy as np
import torch
import torch.distributed as dist

from .disk import Shelf
from .lora import Adapters
from .model import Checkpoint, Model, RandomWeights, Runner, new_group, read_config, shape_of
from .ops import upload
from .push import connect
from .refresh import leave_all, obey


def build_runner(model_dir: str, cfg, num_blocks: int, rank: int = 0, world: int = 1, gpu: int | None = None,
                 group=None) -> Runner:
    if cfg.device == "cuda" and "OMP_NUM_THREADS" not in os.environ:
        # What there is to do on the CPU is copying. Spreading that over every core of the host gets a container
        # with a CPU limit throttled, which made loading take minutes and froze the engine for 10 ms per step.
        torch.set_num_threads(4)
    model_cfg = read_config(model_dir)
    weights = RandomWeights(model_cfg) if cfg.random_weights else Checkpoint(model_dir)
    gpu = rank % max(1, world // _spread(cfg)) if gpu is None else gpu
    device = f"cuda:{gpu}" if cfg.device == "cuda" else cfg.device
    if cfg.device == "cuda":
        torch.cuda.set_device(gpu)
    model = Model(model_cfg, weights, num_blocks, cfg.block_size, device, cfg.dtype, cfg.max_len, rank, world,
                  cfg.quantize, Adapters(cfg.lora, model_cfg, partial(shape_of, model_cfg), cfg.lora_slots, cfg.lora_rank) if cfg.lora or cfg.lora_slots else None,
                  mtp=model_cfg.mtp and cfg.speculative > 0 and not cfg.draft_model, keep_unpacked=cfg.keep_unpacked,
                  expert_parallel=cfg.expert_parallel, spare_experts=cfg.spare_experts, draft_model=cfg.draft_model, group=group, sleep=cfg.sleep, image_tokens=cfg.image_tokens, path=model_dir, num_states=cfg.num_states or 0)
    if cfg.device == "cuda" and world > 1 and _spread(cfg) == 1 and cfg.cuda_graphs:
        for m in (model, model.eagle and model.eagle.model):
            if m:
                m.push = model.push or connect(rank, world, model.device, group)
    runner = Runner(model, cfg.max_batch, cfg.cuda_graphs, cfg.speculative if cfg.draft_model else 0,
                    int(cfg.host_kv_gb * 2**30))
    if cfg.disk_kv and runner.host:
        runner.shelf = model.shelf = Shelf(cfg.disk_kv, runner.host, rank, world, (cfg.block_size, cfg.quantize))
        runner.shelf.move([model_dir] + [cfg.draft_model] * bool(cfg.draft_model))
    return runner


def _spread(cfg) -> int:
    """Over how many machines the GPUs that answer are spread. Those for prefill have machines of their
    own, if there are several."""
    return cfg.answer_nodes if cfg.prefill_gpu else cfg.nodes


def _size(cfg) -> int:
    """How many GPUs a set for prefill has."""
    return cfg.prefill_size or cfg.tensor_parallel


def apart(cfg) -> bool:
    """Whether the sets of GPUs for prefill are processes of their own."""
    return bool(cfg.prefill_gpu) and (cfg.nodes > 1 or _size(cfg) != cfg.tensor_parallel)


def _total(cfg) -> int:
    """Ranks are numbered through: first those that answer, then one set for prefill after the other."""
    return cfg.tensor_parallel + (cfg.prefill_gpu * _size(cfg) if apart(cfg) else 0)


class Link:
    """A connection to a rank on another machine, used like a multiprocessing pipe. A message is a
    JSON value, which may have bytes in it, or a pair of a list of integer arrays and such a value."""

    def __init__(self, sock):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = sock

    def send(self, message) -> None:
        arrays, value = message if isinstance(message, tuple) else ([], message)
        head = json.dumps([value, [(a.dtype.str, len(a)) for a in arrays]], default=lambda b: {"bytes": b.hex()}).encode()
        self.sock.sendall(struct.pack("<I", len(head)) + head + b"".join(a.tobytes() for a in arrays))

    def fileno(self) -> int:
        return self.sock.fileno()

    def _read(self, n: int) -> bytearray:
        data = bytearray(n)
        view = memoryview(data)
        while view:
            got = self.sock.recv_into(view)
            if not got:
                raise EOFError
            view = view[got:]
        return data

    def recv(self):
        value, shapes = json.loads(self._read(*struct.unpack("<I", self._read(4))), object_hook=lambda x: bytes.fromhex(x["bytes"]) if x.keys() == {"bytes"} else x)
        arrays = [np.frombuffer(self._read(n * np.dtype(t).itemsize), t) for t, n in shapes]
        return (arrays, value) if arrays else value


HELLO = b"duplex-infer rank"


def _connect(address, rank: int, timeout: float = 600) -> Link:
    """Waits for the first machine, which may start later."""
    end = time.monotonic() + timeout
    while True:
        try:
            sock = socket.create_connection(address, 10)
            sock.settimeout(None)
            sock.sendall(HELLO + struct.pack("<I", rank))
            return Link(sock)
        except OSError:
            if time.monotonic() > end:
                raise
            time.sleep(0.5)


def _master(cfg) -> tuple[str, int]:
    host, _, port = cfg.master.rpartition(":")
    return host, int(port)


def _remote_worker(model_dir, cfg, rank) -> None:
    host, port = _master(cfg)
    link = _connect((host, port + 1), rank)
    _worker(model_dir, cfg, link.recv(), rank, cfg.tensor_parallel, (host, port), link)


def serve_node(model_dir: str, cfg) -> None:
    """Runs the ranks of a machine other than the first, until that one stops."""
    ctx, here = mp.get_context("spawn"), cfg.tensor_parallel // _spread(cfg)
    if cfg.node_rank >= _spread(cfg):
        here = _size(cfg) * cfg.prefill_gpu // (cfg.nodes - _spread(cfg))
        first = cfg.tensor_parallel + (cfg.node_rank - _spread(cfg)) * here
        procs = [ctx.Process(target=_prefill_worker, args=(model_dir, cfg, first + i, i), daemon=True)
                 for i in range(here)]
    else:
        procs = [ctx.Process(target=_remote_worker, args=(model_dir, cfg, cfg.node_rank * here + i), daemon=True)
                 for i in range(here)]
    for p in procs:
        p.start()
    mp.connection.wait([p.sentinel for p in procs])  # none is of use without the others
    for p in procs:
        p.join(10)
        p.terminate()
    if any(p.exitcode for p in procs):
        raise RuntimeError("a worker failed")


def _join(cfg, rank: int, world: int, master: tuple[str, int], store=None) -> None:
    # Support for mixing costs 25 us per layer. Without it, a communicator used by a running graph
    # must not be used outside of graphs, not even later on the same stream. That does happen here
    # (carried tokens, steps too large for a graph), so StepGraphs records with its own.
    os.environ.setdefault("NCCL_GRAPH_MIXING_SUPPORT", "0")
    if cfg.nodes == 1:
        where = {"store": store or dist.TCPStore(*master, world, False)}
    else:
        where = {"init_method": "tcp://%s:%d" % master}
    dist.init_process_group("nccl" if cfg.device == "cuda" else "gloo",
                            rank=rank, world_size=world, **where)


def _leave() -> None:
    """Collective: every rank has to take part."""
    # Older torch (seen with 2.6) waits for gloo's threads to end without giving up the GIL, which such a
    # thread needs to free the tensor it sent last. Let it have the GIL first.
    time.sleep(0.05)
    leave_all()
    dist.destroy_process_group()


def _accept(cfg, count: int, num_blocks: int) -> list[Link]:
    """Connections to the ranks on other machines, in order."""
    links = {}
    with socket.create_server(("", _master(cfg)[1] + 1)) as server:
        while len(links) < count:
            sock = server.accept()[0]
            sock.settimeout(10)
            hello = b""
            with contextlib.suppress(OSError):
                while len(hello) < len(HELLO) + 4 and (more := sock.recv(len(HELLO) + 4 - len(hello))):
                    hello += more
            if len(hello) < len(HELLO) + 4 or not hello.startswith(HELLO):
                sock.close()  # someone else, such as a port scanner
                continue
            sock.settimeout(None)
            links[struct.unpack("<I", hello[len(HELLO):])[0]] = Link(sock)
    for link in links.values():
        link.send(num_blocks)
    return [links[rank] for rank in sorted(links)]


def _load(model_dir, cfg, num_blocks, rank, world, master, store=None) -> tuple[Runner, list["Prefiller | RemotePrefiller"]]:
    """What a rank of those that answer needs."""
    if _total(cfg) > 1:
        _join(cfg, rank, _total(cfg), master, store)
    team = list(range(world))
    runner = build_runner(model_dir, cfg, num_blocks, rank, world, group=new_group(team) if apart(cfg) and world > 1 else None)
    if apart(cfg):
        return runner, [RemotePrefiller(runner.model, i, rank, world, _size(cfg)) for i in range(cfg.prefill_gpu)]
    return runner, [Prefiller(model_dir, cfg, num_blocks, runner.model, i, rank, world, new_group(team) if world > 1 else None)
                    for i in range(cfg.prefill_gpu)]


def load(model_dir: str, cfg, num_blocks: int):
    """The runner, and the sets of GPUs for prefill."""
    if cfg.tensor_parallel > 1:
        runner = ParallelRunner(model_dir, cfg, num_blocks, cfg.tensor_parallel)
        return runner, runner.helpers
    store, master = _meet(cfg, 1)
    links = _accept(cfg, _total(cfg) - 1, num_blocks) if cfg.nodes > 1 else []
    if cfg.nodes == 1 and apart(cfg):
        links = _start_prefillers(model_dir, cfg, num_blocks, master)
    runner, helpers = _load(model_dir, cfg, num_blocks, 0, 1, master, store)
    _attach(helpers, links, _size(cfg))
    return runner, helpers


def _meet(cfg, world: int):
    """Where the ranks find each other: (store, address)."""
    if cfg.nodes > 1:
        return None, _master(cfg)
    if world == 1 and not apart(cfg):
        return None, None
    # Taken before anyone is told of it, so that no other program can have the port by then. TCPStore itself
    # would listen on every address, where macOS hands out ports that a program has on this one: it gets the calls.
    with socket.create_server(("127.0.0.1", 0), backlog=2048) as server:
        port = server.getsockname()[1]
        old = {"use_libuv": False} if torch.__version__ < (2, 16) else {}  # its libuv may not take a socket
        store = dist.TCPStore("127.0.0.1", port, _total(cfg), True, wait_for_workers=False,
                              master_listen_fd=server.detach(), **old)
    return store, ("127.0.0.1", port)


def _start_prefillers(model_dir, cfg, num_blocks, master) -> list:
    """Starts the sets of GPUs for prefill on this machine. Returns pipes to their ranks."""
    ctx, pipes = mp.get_context("spawn"), []
    for rank in range(cfg.tensor_parallel, _total(cfg)):
        ours, theirs = ctx.Pipe()
        ctx.Process(target=_prefill_worker, args=(model_dir, cfg, rank, rank, theirs, num_blocks, master), daemon=True).start()
        theirs.close()
        pipes.append(ours)
    return pipes


def _attach(helpers, links, size: int) -> None:
    for link in links:
        link.recv()  # ready
    for i, helper in enumerate(helpers):
        helper.links = links[i * size:(i + 1) * size]


def _worker(model_dir, cfg, num_blocks, rank, world, master, pipe) -> None:
    main, helpers = _load(model_dir, cfg, num_blocks, rank, world, master)
    pipe.send("ready")
    runner, device = main, contextlib.nullcontext
    while True:
        try:
            message = pipe.recv()
        except EOFError:
            os._exit(0)  # rank 0 is gone; skip NCCL teardown, which would wait for it
        if message is None:
            if main.shelf:
                main.shelf.close()
            main.graphs = None  # captured graphs hold on to the communicator
            _leave()
            return
        if isinstance(message, dict):
            if "command" in message:
                pipe.send(obey(_models(main, helpers), *message["command"]))
            elif "balance" in message:
                main.model.balance(message["balance"])
            elif "swap" in message:
                main.swap(*message["swap"])
            elif "fetch" in message:
                main.shelf.read(*message["fetch"])
            elif "forget" in message:
                main.shelf.forget(message["forget"])
            elif "op" in message:
                helpers[message["helper"]].do(message["op"], message["blocks"])
            else:  # who the next messages are for
                i = message["helper"]
                runner, device = (main, contextlib.nullcontext) if i is None else (helpers[i].runner, helpers[i].active)
            continue
        with device():
            _obey(runner, message)


def _models(runner: Runner, helpers) -> list[Model]:
    return [runner.model] + [h.runner.model for h in helpers if not h.remote]


def command(runner, helpers, op: str, *args) -> None:
    """Has every GPU follow a command from refresh.py, one after the other in the same order on each."""
    local, others = runner, [link for h in helpers for link in h.links]
    if isinstance(runner, ParallelRunner):
        local, others = runner.local, runner.pipes + others
    for other in others:
        other.send({"command": [op, args]})
    # The runner of a set for prefill stands for all ranks here; what this process has of it is its local one.
    models = [local.model] + [getattr(h.runner, "local", h.runner).model for h in helpers if not h.remote]
    problems = [obey(models, op, args)] + [other.recv() for other in others]
    if problem := next(filter(None, problems), None):
        raise ValueError(problem)


def _obey(runner: Runner, message) -> None:
    device, group = runner.model.device, runner.model.group
    if isinstance(message, int):
        following = torch.empty(abs(message), dtype=torch.int32 if message > 0 else torch.int64, device=device)
        dist.broadcast(following, 0, group)
        (runner.draft if message > 0 else runner.followed)(following)
        return
    (inputs, carried), more = message, None
    if isinstance(carried, dict) and "see" in carried:
        return runner.see(_unpack(inputs))
    if isinstance(carried, dict):
        *inputs, more = inputs
        carried, more = carried["carried"], torch.from_numpy(more)
    if isinstance(carried, list):
        if carried:
            runner.speculate(*_passes(inputs, carried))
        else:
            runner.follow(*map(torch.from_numpy, inputs))
        return
    carry = torch.empty(carried, dtype=torch.int64, device=device) if carried else None
    if carried:
        dist.broadcast(carry, 0, group)  # only rank 0 samples
    runner.run([torch.from_numpy(x) for x in inputs], carry, more)


def _pack(pictures) -> list:
    """As flat arrays, for messages."""
    return [np.asarray(x) for pixels, at in pictures for x in (np.array(pixels.shape, np.int32), pixels.reshape(-1), np.array(at, np.int32))]


def _unpack(arrays) -> list:
    return [(pixels.reshape(tuple(shape)), at.tolist()) for shape, pixels, at in zip(*(arrays[i::3] for i in range(3)))]


def _passes(arrays, rows):
    """Undoes the flattening in ParallelRunner.speculate."""
    x = [torch.from_numpy(a) for a in arrays]
    return [x[:6], *(x[i:i + 3] for i in range(6, len(x), 3))], rows[0]


class _Aside:
    """A pipe to a rank, for messages meant for its part of a set of GPUs for prefill."""

    def __init__(self, pipe, helper: int):
        self.pipe, self.helper = pipe, helper

    def send(self, message) -> None:
        for m in ({"helper": self.helper}, message, {"helper": None}):
            self.pipe.send(m)


class ParallelRunner:
    """Drop-in Runner that drives ``world`` ranks, itself being rank 0."""

    def __init__(self, model_dir: str, cfg, num_blocks: int, world: int):
        ctx = mp.get_context("spawn")
        self.pipes, self.procs, self.links = [], [], []
        here = world // _spread(cfg)
        store, master = _meet(cfg, world)
        if cfg.nodes > 1:
            links = _accept(cfg, _total(cfg) - here, num_blocks)
            self.pipes, self.links = links[:world - here], links[world - here:]
        elif apart(cfg):
            self.links = _start_prefillers(model_dir, cfg, num_blocks, master)
        for rank in range(1, here):
            ours, theirs = ctx.Pipe()
            p = ctx.Process(target=_worker, daemon=True,
                            args=(model_dir, cfg, num_blocks, rank, world, master, theirs))
            p.start()
            theirs.close()
            self.pipes.append(ours)
            self.procs.append(p)
        self.local, self.helpers = _load(model_dir, cfg, num_blocks, 0, world, master, store)
        for pipe in self.pipes:
            pipe.recv()
        self.model = self.local.model
        _attach(self.helpers, self.links, _size(cfg))
        for helper in self.helpers:
            helper.pipes = self.pipes
            if not helper.remote:
                helper.runner = self._aside(helper)

    def _aside(self, helper: "Prefiller") -> "ParallelRunner":
        """The same for the ranks of a set of GPUs for prefill, which live in the same processes."""
        aside = copy.copy(self)
        aside.local, aside.model = helper.runner, helper.runner.model
        aside.pipes = [_Aside(pipe, helper.index) for pipe in self.pipes]
        return aside

    def run(self, inputs, carry=None, more=None):
        arrays, carried = [x.numpy() for x in inputs], 0 if carry is None else len(carry)
        for pipe in self.pipes:
            pipe.send((arrays, carried) if more is None else ([*arrays, more.numpy()], {"carried": carried}))
        if carry is not None:
            dist.broadcast(carry, 0, self.model.group)
        return self.local.run(inputs, carry, more)

    def draft(self, following):
        for pipe in self.pipes:
            pipe.send(len(following))
        dist.broadcast(following, 0, self.model.group)
        return self.local.draft(following)

    def speculate(self, passes, rows):
        arrays = [x.numpy() for p in passes for x in p]
        for pipe in self.pipes:
            pipe.send((arrays, [rows]))  # every rank finds the same guesses
        return self.local.speculate(passes, rows)

    def balance(self, layer: int) -> None:
        for pipe in self.pipes:
            pipe.send({"balance": layer})
        self.model.balance(layer)

    @property
    def host_slots(self) -> int:
        return self.local.host_slots

    def see(self, pictures) -> None:
        for pipe in self.pipes:
            pipe.send((_pack(pictures), {"see": True}))
        self.local.see(pictures)

    def swap(self, saves, loads, names=()) -> None:
        for pipe in self.pipes:
            pipe.send({"swap": (saves, loads, names)})
        self.local.swap(saves, loads, names)

    def fetch(self, ticket: int, pairs) -> None:
        for pipe in self.pipes:
            pipe.send({"fetch": (ticket, pairs)})
        self.local.fetch(ticket, pairs)

    def forget(self, names) -> None:
        """What the catalog has deleted here may also be on the disks of other machines."""
        for pipe in self.pipes:
            pipe.send({"forget": names})

    @property
    def shelf(self):
        return self.local.shelf

    def follow(self, *inputs):
        arrays = [x.numpy() for x in inputs]
        for pipe in self.pipes:
            pipe.send((arrays, []))
        self.local.follow(*inputs)

    def followed(self, ids):
        for pipe in self.pipes:
            pipe.send(-len(ids))
        dist.broadcast(ids, 0, self.model.group)
        self.local.followed(ids)

    def close(self) -> None:
        for pipe in self.pipes + self.links:
            pipe.send(None)
        if self.shelf:
            self.shelf.close()
        self.local.graphs = None
        _leave()
        for p in self.procs:
            p.join(10)


class _Helper:
    """GPUs that read long inputs, so that answers under way on the first ones never wait for them.

    They have the same model and a KV pool with as many blocks, in which a session uses the same ones.
    What they have computed is copied between two steps. Every rank of those that answer has one of
    these for each set; the one of rank 0 has the others follow.
    """

    def __init__(self, main: Model, index: int):
        self.main, self.index = main, index
        self.pipes, self.links = [], []  # to the other ranks that answer, and to the GPUs for prefill if apart

    def do(self, op: str, blocks: list[int]) -> None:
        for pipe in self.pipes:
            pipe.send({"helper": self.index, "op": op, "blocks": blocks})
        {"fetch": self._fetch, "expect": self._expect, "take": self._take}[op](blocks)

    def fetch(self, blocks: list[int]) -> None:
        """Brings in what the GPUs that answer computed."""
        self.do("fetch", blocks)


class Prefiller(_Helper):
    """As many as answer, on the same machine, each looked after by the process of its counterpart."""

    remote = False

    def __init__(self, model_dir: str, cfg, num_blocks: int, main: Model, index: int = 0, rank: int = 0, world: int = 1,
                 group=None):
        super().__init__(main, index)
        self.cuda, self.parts, self.done = cfg.device == "cuda", [], None
        self.runner = build_runner(model_dir, dataclasses.replace(cfg, cuda_graphs=False, host_kv_gb=0), num_blocks, rank, world,
                                   (1 + index) * world + rank, group)
        if self.cuda:
            torch.cuda.set_device(main.device)

    def active(self):
        """Within this context, kernels that go by the current device run on the other GPU."""
        return torch.cuda.device(self.runner.model.device) if self.cuda else contextlib.nullcontext()

    @torch.inference_mode()
    def _fetch(self, blocks) -> None:
        for a, b in zip(self.main.pools, self.runner.model.pools):
            part = a.index_select(1, upload(blocks, a.device))
            b.index_copy_(1, upload(blocks, b.device), part.to(b.device, non_blocking=True))

    @torch.inference_mode()
    def _expect(self, blocks) -> None:
        self.parts = [a.index_select(1, upload(blocks, a.device)) for a in self.runner.model.pools]
        if self.cuda:
            with self.active():
                self.done = torch.cuda.Event()
                self.done.record()

    @torch.inference_mode()
    def _take(self, blocks) -> None:
        if self.done:
            self.done.synchronize()
        for part, b in zip(self.parts, self.main.pools):
            b.index_copy_(1, upload(blocks, b.device), part.to(b.device, non_blocking=True))
        self.parts = []

    def see(self, pictures) -> None:
        with self.active():
            self.runner.see(pictures)

    def deliver(self, blocks: list[int]):
        """Prepares results for the GPUs that answer. Returns a function that tells whether they are
        ready or, asked to wait, copies them. Queuing the copy any sooner would make the steps queued
        after it wait for the other GPU as well."""
        self.do("expect", blocks)

        def arrived(wait: bool) -> bool:
            if not wait:
                return self.done is None or self.done.query()
            self.do("take", blocks)
            return True

        return arrived


def _shares(cfg, answering: int, size: int, back: bool) -> list[tuple[int, int, int, int]]:
    """Which parts of the KV travel between a set of GPUs that answers and one for prefill, split up
    differently: (rank there, rank here, first and last + 1 of the heads). With latent attention all
    of a set have everything, so each receiver, ``back`` among those that answer, asks just one."""
    if cfg.mla:
        return [(d, d % size, 0, 1) for d in range(answering)] if back else sorted((p % answering, p, 0, 1) for p in range(size))
    K, out = cfg.num_kv_heads, []
    for d in range(answering):
        for p in range(size):
            low, high = max(d * K // answering, p * K // size), min((d + 1) * K // answering, (p + 1) * K // size)
            if low < high:
                out.append((d, p, low, high))
    return out  # everyone goes through its own in this order, so nobody waits in a circle


def _part(pool, blocks, low: int, high: int):
    """Some heads of some blocks; pool: [layers, blocks, tokens, heads, dim]."""
    return pool[:, :, :, low:high].index_select(1, blocks)


def _prefill_worker(model_dir: str, cfg, rank: int, gpu: int, link=None, num_blocks: int = 0, master=None) -> None:
    """The other side of RemotePrefiller."""
    world, answering = _size(cfg), cfg.tensor_parallel
    index, here = divmod(rank - answering, world)
    first = answering + index * world
    if link is None:
        master = _master(cfg)
        link = _connect((master[0], master[1] + 1), rank)
        num_blocks = link.recv()
    _join(cfg, rank, _total(cfg), master)
    group = new_group(list(range(first, first + world))) if world > 1 else None
    runner = build_runner(model_dir, dataclasses.replace(cfg, cuda_graphs=False, host_kv_gb=0), num_blocks, here, world, gpu, group)
    model = runner.model
    pools, device = model.pools, model.device
    base = 0 if model.cfg.mla else here * model.cfg.num_kv_heads // world
    gets, gives = ([(d, low - base, high - base) for d, p, low, high in _shares(model.cfg, answering, world, back) if p == here]
                   for back in (False, True))
    link.send("ready")
    with torch.inference_mode():
        while True:
            try:
                message = link.recv()
            except EOFError:
                os._exit(0)  # the first machine is gone; skip NCCL teardown, which would wait for it
            if message is None:
                _leave()
                return
            if isinstance(message, dict):
                link.send(obey([model], *message["command"]))
                continue
            if message[1] == "see":
                runner.see(_unpack(message[0]))
                continue
            (*inputs, blocks), op = [torch.from_numpy(x) for x in message[0]], message[1]
            blocks = upload(blocks.long(), device)
            if op == "fetch":
                for peer, low, high in gets:
                    for pool in pools:
                        part = pool.new_empty(len(pool), len(blocks), pool.shape[2], high - low, pool.shape[4])
                        dist.recv(part, peer)
                        pool[:, :, :, low:high].index_copy_(1, blocks, part)
                continue
            logits = runner.run(inputs)
            results = [(logits, 0)] * (here == 0) + [
                (_part(pool, blocks, low, high), peer) for peer, low, high in gives for pool in pools]
            if device.type == "cuda":
                torch.cuda.synchronize()
            link.send("done")
            for x, peer in results:
                dist.send(x.contiguous(), peer)


class RemotePrefiller(_Helper):
    """Processes of their own, here or on another machine, and not necessarily as many as answer.
    The first one also sends the logits, from which rank 0 samples."""

    remote = True

    def __init__(self, main: Model, index: int, rank: int, world: int, size: int):
        super().__init__(main, index)
        self.model, self.rank, self.first = main, rank, world + index * size
        base = 0 if main.cfg.mla else rank * main.cfg.num_kv_heads // world
        self.gives, self.gets = ([(self.first + p, low - base, high - base) for d, p, low, high in _shares(main.cfg, world, size, back)
                                  if d == rank] for back in (False, True))
        self.sent, self.coming, self.logits = [], [], None
        self.rows = 0  # of logits to come

    def _send(self, arrays, op: str) -> None:
        for link in self.links:
            link.send(([x.numpy() for x in arrays], op))

    def see(self, pictures) -> None:
        for link in self.links:
            link.send((_pack(pictures), "see"))

    def fetch(self, blocks: list[int]) -> None:
        self._send([torch.tensor(blocks, dtype=torch.int32)], "fetch")
        super().fetch(blocks)

    @torch.inference_mode()
    def _fetch(self, blocks) -> None:
        at = upload(blocks, self.main.device)
        parts = [(_part(pool, at, low, high).contiguous(), peer) for peer, low, high in self.gives for pool in self.main.pools]
        self.sent = [(part, dist.isend(part, peer)) for part, peer in parts]  # kept until they have left

    @torch.inference_mode()
    def _expect(self, blocks) -> None:
        def ask(peer, *shape):
            x = self.main.pools[0].new_empty(shape)
            return x, dist.irecv(x, peer)

        self.coming = [ask(self.first, self.rows, self.main.cfg.vocab_size)] if self.rank == 0 else []
        self.coming += [ask(peer, len(p), len(blocks), p.shape[2], high - low, p.shape[4])
                        for peer, low, high in self.gets for p in self.main.pools]

    @torch.inference_mode()
    def _take(self, blocks) -> None:
        for _, work in self.coming:
            work.wait()
        parts, self.coming = [x for x, _ in self.coming], []
        if self.rank == 0:
            self.logits = parts.pop(0)
        at, places = upload(blocks, self.main.device), [(low, high, pool) for _, low, high in self.gets for pool in self.main.pools]
        for part, (low, high, pool) in zip(parts, places):
            pool[:, :, :, low:high].index_copy_(1, at, part)

    def start(self, inputs, blocks: list[int]):
        """Queues a batch. Returns a function like that of Prefiller.deliver."""
        self._send([*inputs, torch.tensor(blocks, dtype=torch.int32)], "run")
        self.rows, busy = len(inputs[3]), list(self.links)

        def arrived(wait: bool) -> bool:
            while busy:
                if not wait and not select.select([busy[-1]], [], [], 0)[0]:
                    return False
                busy.pop().recv()
                if not busy:  # asked for only now, as steps queued after this would otherwise wait for the other GPUs
                    self.do("expect", blocks)
            if not wait:
                # Gloo, on the CPU, only finishes work that is waited for.
                return self.main.device.type == "cpu" or all(work.is_completed() for _, work in self.coming)
            self.do("take", blocks)
            return True

        return arrived

    def run(self, inputs, carry=None):
        """Stands in for a runner once the results have arrived."""
        return self.logits


def close(runner, helpers) -> None:
    """Ends all other processes. Every rank has to take part, or NCCL would wait."""
    leave_all()
    if isinstance(runner, ParallelRunner):
        runner.close()
        return
    if runner.shelf:
        runner.shelf.close()
    if helpers and helpers[0].remote:
        for helper in helpers:
            for link in helper.links:
                link.send(None)
        runner.graphs = None
        _leave()
