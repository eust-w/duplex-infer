"""Changing the weights of a running model, and lending its memory to others, as reinforcement learning does.

New weights are written over the old ones, because captured graphs have their addresses. For the same
reason memory that is given back returns at the same address: an Arena reserves addresses, and maps
memory to them only while it is needed.
"""
from __future__ import annotations

import ctypes
import dataclasses
from datetime import timedelta

import torch
import torch.distributed as dist

PLAIN = (torch.float64, torch.float32, torch.float16, torch.bfloat16)


def tensors(x):
    """All tensors in nested containers and objects, always in the same order."""
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from tensors(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from tensors(v)
    elif hasattr(x, "__dict__"):
        yield from tensors(vars(x))


class Asked:
    """Weights that note what was read of them: name -> (shape, dtype)."""

    def __init__(self, weights):
        self.weights, self.names = weights, {}

    def get(self, name: str):
        t = self.weights.get(name)
        if t is not None:
            self.names[name] = tuple(t.shape), t.dtype
        return t

    def soon(self, names: dict, **share) -> None:
        if hasattr(self.weights, "soon"):  # those from a trainer are in memory already
            self.weights.soon(names, **share)


def differs(known, shape, dtype) -> bool:
    """Whether a tensor cannot take the place of the one it was built with."""
    return known[0] != tuple(shape) or known[1] != dtype and not (known[1] in PLAIN and dtype in PLAIN)


OPTIONS = ("n_routed_experts", "num_experts_per_tok", "topk_method", "norm_topk_prob", "n_group", "topk_group", "first_k_dense_replace",
           "n_shared_experts", "routed_scaling_factor", "decoder_sparse_step", "mlp_only_layers", "num_nextn_predict_layers",
           "qk_nope_head_dim", "v_head_dim", "kv_lora_rank", "q_lora_rank")


def _essence(cfg) -> dict:
    """What has to stay the same about a model's configuration."""
    out = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.name not in ("raw", "max_position")}
    out["rope"] = {k: v for k, v in cfg.rope.items() if k not in ("type", "rope_theta") and v is not None}
    stored = cfg.raw.get("quantization_config") or {}
    return out | {k: cfg.raw.get(k) or None for k in OPTIONS} | {"quantization": (stored.get("quant_method"), stored.get("bits"))}


def check(model, path: str) -> None:
    """Complains if the checkpoint does not fit, before anything is changed."""
    from .model import Checkpoint, read_config

    ours, theirs = _essence(model.cfg), _essence(read_config(path))
    if other := [k for k in ours if ours[k] != theirs[k]]:
        raise ValueError(f"{path} is another kind of model: it differs in {', '.join(other)}")
    new = Checkpoint(path)
    for part in model.sources.values():
        for name, known in part.items():
            about = new.about(name)
            if about is None:
                raise ValueError(f"{path} has no tensor {name}")
            if differs(known, *about):
                raise ValueError(f"{name} is {about[0]} of {about[1]} in {path}, and not {known[0]} of {known[1]}")


def load(model, path: str) -> None:
    from .model import Checkpoint

    model.reload(Checkpoint(path))


# ---- weights sent by the program that trains them --------------------------------------------

groups: dict = {}  # name -> communicator; belongs to the process


def join(model, name: str, address: str, port: int, rank: int, world: int, backend: str) -> None:
    """Joins the trainers' communicator, set up like theirs: they start it with the function of the same kind that
    came with OpenRLHF and is found in all such programs, as torch itself offers only subsets of one group.
    rank: that of the first GPU here."""
    from torch.distributed import distributed_c10d as c10d
    from torch.distributed.rendezvous import rendezvous

    if name in groups:
        raise ValueError(f"there is a group {name!r} already")
    wait, rank = timedelta(seconds=120), rank + model.rank
    store, _, _ = next(rendezvous(f"tcp://{address}:{port}", rank, world, timeout=wait))
    group, _ = c10d._new_process_group_helper(world, rank, [], c10d.Backend(backend), c10d.PrefixStore(name, store),
                                              group_name=name, timeout=wait)
    c10d._world.pg_group_ranks[group] = {i: i for i in range(world)}
    groups[name] = group


def leave(model, name: str) -> None:
    if name not in groups:
        raise ValueError(f"there is no group {name!r}")
    _drop(name)


def _drop(name: str) -> None:
    group = groups.pop(name)
    if dist.get_backend(group) == "nccl":  # to destroy it would wait until the trainers do so too
        torch.cuda.synchronize()
        dist.distributed_c10d._abort_process_group(group)
    else:
        dist.destroy_process_group(group)


def leave_all() -> None:
    """Before the process ends."""
    for name in list(groups):
        _drop(name)


def _apart(model, name: str, shape) -> list | None:
    from .model import experts_in

    return None if model.cfg.model_type == "gpt_oss" else experts_in(name, shape)  # which are read whole


def expect(model, name: str, names, dtypes, shapes) -> None:
    """Complains if these tensors do not fit, before any is received."""
    from .model import canonical

    if name not in groups:
        raise ValueError(f"there is no group {name!r}")
    names = [canonical(n) for n in names]
    if not len(names) == len(dtypes) == len(shapes):
        raise ValueError("names, dtypes and shapes have to be of the same length")
    whole = [(n, dtype, tuple(shape)) for n, dtype, shape in zip(names, dtypes, shapes)]
    for n, dtype, shape in [(ours, dtype, (len(range(shape[1])[rows]), shape[2])) for n, dtype, shape in whole for ours, _, rows in _apart(model, n, shape) or ()] + [
            x for x in whole if not _apart(model, x[0], x[2])]:
        known = next((part[n] for part in model.sources.values() if n in part), None)
        if known is None and not (n == "lm_head.weight" and model.cfg.tie_embeddings):
            raise ValueError(f"the model has no tensor {n}")
        if known and differs(known, shape, _dtype(dtype)):
            raise ValueError(f"{n} is {tuple(shape)} of {dtype}, and not {known[0]} of {known[1]}")


def _dtype(name: str) -> torch.dtype:
    found = getattr(torch, name.removeprefix("torch."), None)
    if not isinstance(found, torch.dtype):
        raise ValueError(f"unknown dtype {name!r}")
    return found


def receive(model, name: str, names, dtypes, shapes) -> list:
    """Returns which parts of the model are complete and changed."""
    place = model.device if model.device.type == "cuda" else "cpu"  # which is what gloo sends
    from .model import canonical

    changed = []
    for n, dtype, shape in zip(names, dtypes, shapes):
        t = torch.empty(tuple(shape), dtype=_dtype(dtype), device=place)
        dist.broadcast(t, 0, group=groups[name])
        for ours, *at in _apart(model, canonical(n), t.shape) or [(canonical(n),)]:
            changed += model.feed(ours, t[tuple(at)] if at else t)
    return changed


# ---- memory ----------------------------------------------------------------------------------

class _Where(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _Properties(ctypes.Structure):  # CUmemAllocationProp
    _fields_ = [("type", ctypes.c_int), ("handles", ctypes.c_int), ("location", _Where), ("win32", ctypes.c_void_p),
                ("compression", ctypes.c_ubyte), ("rdma", ctypes.c_ubyte), ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _Access(ctypes.Structure):  # CUmemAccessDesc
    _fields_ = [("location", _Where), ("flags", ctypes.c_int)]


def _cuda(name: str, *args) -> None:
    error = getattr(ctypes.CDLL("libcuda.so.1"), name)(*args)
    if error:
        raise RuntimeError(f"{name} failed with CUDA error {error}")


class Arena:
    """A piece of memory that can be given back for a while."""

    ALIGN = 256

    def __init__(self, size: int, device: torch.device):
        self.device, self.kept, self.present = device, None, False
        if device.type != "cuda":
            self.size, self.storage = size, torch.UntypedStorage(size, device=device)
            self.present = True
            return
        torch.cuda.init()
        where = _Where(1, device.index)
        self.properties, self.access = _Properties(type=1, location=where), _Access(where, 3)
        grain, self.address = ctypes.c_size_t(), ctypes.c_ulonglong()
        _cuda("cuMemGetAllocationGranularity", ctypes.byref(grain), ctypes.byref(self.properties), 0)
        self.size = -(-size // grain.value) * grain.value
        _cuda("cuMemAddressReserve", ctypes.byref(self.address), ctypes.c_size_t(self.size), ctypes.c_size_t(0), ctypes.c_ulonglong(0), ctypes.c_ulonglong(0))
        self._map()
        self.storage = torch._C._construct_storage_from_data_pointer(self.address.value, device, self.size)

    def _map(self) -> None:
        with torch.cuda.device(self.device):
            self.handle, size = ctypes.c_ulonglong(), ctypes.c_size_t(self.size)
            _cuda("cuMemCreate", ctypes.byref(self.handle), size, ctypes.byref(self.properties), ctypes.c_ulonglong(0))
            try:
                _cuda("cuMemMap", self.address, size, ctypes.c_size_t(0), self.handle, ctypes.c_ulonglong(0))
                _cuda("cuMemSetAccess", self.address, size, ctypes.byref(self.access), ctypes.c_size_t(1))
            except RuntimeError:
                ctypes.CDLL("libcuda.so.1").cuMemRelease(self.handle)
                raise
            self.present = True

    def tensor(self, offset: int, shape, stride, dtype) -> torch.Tensor:
        return torch.empty(0, dtype=dtype, device=self.device).set_(self.storage, offset // dtype.itemsize, shape, stride)

    def release(self, keep: bool) -> None:
        """keep: remember the contents in host memory."""
        if not self.present:
            return
        if keep:
            self.kept = self.tensor(0, (self.size,), (1,), torch.uint8).to("cpu", copy=True)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.synchronize()
                _cuda("cuMemUnmap", self.address, ctypes.c_size_t(self.size))
                _cuda("cuMemRelease", self.handle)
        else:
            self.storage.resize_(0)
        self.present = False

    def restore(self) -> None:
        if self.present:
            return
        if self.device.type == "cuda":
            self._map()
        else:
            self.storage.resize_(self.size)
            self.present = True
        everything = self.tensor(0, (self.size,), (1,), torch.uint8)
        if self.kept is None:
            everything.zero_()
        else:
            everything.copy_(self.kept)
            self.kept = None


def settle(parts, device) -> list[Arena]:
    """Moves the tensors of each part into an arena of its own. Tensors that share memory go on sharing it."""
    moved, arenas, homes = {}, [], set()  # address of the old memory -> (what keeps it from being used again, arena, offset)
    for part in parts:
        mine, size = [t for t in tensors(part) if t.device == device and t.untyped_storage().data_ptr() not in homes], 0
        for t in mine:
            old = t.untyped_storage()
            if old.data_ptr() not in moved:
                moved[old.data_ptr()] = [old, None, size]
                size += -(-old.nbytes() // Arena.ALIGN) * Arena.ALIGN
        if size:
            arenas.append(Arena(size, device))
            homes.add(arenas[-1].storage.data_ptr())
        for t in mine:
            place = moved[t.untyped_storage().data_ptr()]
            if place[1] is None:
                place[1], n = arenas[-1], place[0].nbytes()
                arenas[-1].tensor(place[2], (n,), (1,), torch.uint8).copy_(torch.empty(0, dtype=torch.uint8, device=device).set_(place[0]))
            t.set_(place[1].storage, place[2] // t.dtype.itemsize + t.storage_offset(), t.shape, t.stride())
        for place in moved.values():
            place[0] = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return arenas


def release(model, tags, keep: bool) -> None:
    for tag in tags:
        for arena in model.arenas[tag]:
            arena.release(keep and tag == "weights")
    if model.device.type == "cuda":
        torch.cuda.empty_cache()


def restore(model, tags) -> None:
    for tag in tags:
        for arena in model.arenas[tag]:
            arena.restore()


def fits(model, name: str, path: str) -> None:
    """Complains if an adapter cannot be loaded now."""
    if not model.adapters:
        raise ValueError("start the server with --max-loaded-loras for this")
    model.adapters.later(name, path)


def attach(model, slot: int, name: str, path: str | None) -> None:
    model.attach(slot, model.adapters.later(name, path) if path else {})


def shelve(model, paths) -> None:
    if model.shelf:
        model.shelf.move(paths)


def arrived(model, ticket: int) -> None:
    if model.shelf:
        model.shelf.wait(ticket)


COMMANDS = {f.__name__: f for f in (shelve, arrived, check, load, join, leave, expect, receive, release, restore, fits, attach)}


def obey(models, op: str, args) -> str | None:
    """Has a process' own model, and those it looks after on other GPUs, follow a command. Returns what went wrong."""
    try:
        if op in ("join", "leave", "expect"):
            COMMANDS[op](models[0], *args)
        elif op == "receive":
            changed = receive(models[0], *args)
            for other in models[1:]:
                other.copy_parts(models[0], changed)
        else:
            for model in models:
                COMMANDS[op](model, *args)
    except Exception as e:  # any: whoever asked is waiting for the answer
        return str(e) or repr(e)
