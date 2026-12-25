"""Sums over the GPUs of one machine, for the small tensors of a decode step.

NCCL takes about 18 us for what the links between GPUs move in 3. Here every rank maps a buffer of
each other rank. One kernel writes this rank's numbers into all of those, waits for the numbers of
the others, and adds up; there is no other step. It launches like any kernel, so CUDA graphs can
hold it.

There are no flags, whose order relative to the numbers would have to be enforced. A buffer is all
zeros before the numbers arrive, every pair of them is sent as something other than zero, and who
has read a pair clears it again. This is how SGLang does it, too.

A rank can be at most one call ahead of another, since it needs that one's numbers to finish; two
buffers used in turn are therefore enough. By the time a rank sends the numbers of its next call,
it has cleared the buffer of the last one.
"""
from __future__ import annotations

import ctypes
import functools
import logging

import torch
import torch.distributed as dist
from torch.cuda._utils import _get_gpu_runtime_library

BLOCKS, CHUNK = 512, 4096  # the largest sum has BLOCKS * CHUNK numbers

SOURCE = """
typedef unsigned short u16;
typedef unsigned int u32;
#define BLOCKS %d
#define CHUNK %d

static inline __device__ float wide(u16 x) { return __uint_as_float((u32)x << 16); }

static inline __device__ u32 narrow(float x) {  // to the nearest, ties to even, as everywhere else
  u32 b = __float_as_uint(x);
  return x != x ? 0x7FC0u : (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
}

// Volatile accesses go to the memory itself, not to the cache of this part of the GPU.
static inline __device__ uint4 look(const uint4* at) {
  uint4 x;
  asm volatile("ld.volatile.global.v4.u32 {%%0, %%1, %%2, %%3}, [%%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(at));
  return x;
}
static inline __device__ void put(uint4* at, uint4 x) {
  asm volatile("st.volatile.global.v4.u32 [%%0], {%%1, %%2, %%3, %%4};" :: "l"(at), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w) : "memory");
}

static inline __device__ u32 mark(u32 pair) { return pair ? pair : 0x80000000u; }  // 0 is -0 as well

// In every rank's memory: calls [BLOCKS], then numbers [2][world][BLOCKS][CHUNK].
struct Ranks { char* at[8]; };

extern "C" __global__ void push_sum(u16* x, Ranks memory, int n, int each, int rank, int world) {
  int b = blockIdx.x, from = b * each, m = (n - from < each ? n - from : each) / 8;
  uint4* own = (uint4*)(x + from);
  u32* calls = (u32*)memory.at[rank];
  size_t start = (BLOCKS * 4 + 255) / 256 * 256;
  size_t half = (calls[b] & 1) * (size_t)world;
  for (int i = threadIdx.x; i < m; i += blockDim.x) {
    uint4 v = own[i];
    v = make_uint4(mark(v.x), mark(v.y), mark(v.z), mark(v.w));
    for (int p = 0; p < world; p++)
      if (p != rank) put((uint4*)(memory.at[p] + start + ((half + rank) * BLOCKS + b) * CHUNK * 2) + i, v);
  }
  for (int i = threadIdx.x; i < m; i += blockDim.x) {
    float low[4] = {0, 0, 0, 0}, high[4] = {0, 0, 0, 0};
    for (int p = 0; p < world; p++) {  // in the same order everywhere, so that all get the same
      uint4 v;
      if (p == rank) {
        v = own[i];
      } else {
        uint4* here = (uint4*)(memory.at[rank] + start + ((half + p) * BLOCKS + b) * CHUNK * 2) + i;
        do v = look(here); while (!v.x || !v.y || !v.z || !v.w);
        put(here, make_uint4(0, 0, 0, 0));
      }
      u32 part[4] = {v.x, v.y, v.z, v.w};
      for (int j = 0; j < 4; j++) {
        low[j] += wide(part[j] & 0xFFFF);
        high[j] += wide(part[j] >> 16);
      }
    }
    u32 sum[4];
    for (int j = 0; j < 4; j++) sum[j] = narrow(low[j]) | narrow(high[j]) << 16;
    own[i] = make_uint4(sum[0], sum[1], sum[2], sum[3]);
  }
  __syncthreads();
  if (threadIdx.x == 0) calls[b]++;
}
""" % (BLOCKS, CHUNK)


@functools.lru_cache
def _kernel(device: int):
    compiler = getattr(torch.cuda, "compile_kernel", None) or torch.cuda._compile_kernel
    return compiler(SOURCE, "push_sum")


def _runtime():
    """The CUDA runtime that torch has loaded."""
    with open("/proc/self/maps") as f:
        path = next(line.split()[-1] for line in f if "libcudart" in line)
    lib = ctypes.CDLL(path)
    lib.cudaGetErrorString.restype = ctypes.c_char_p

    def call(name, *args):
        error = getattr(lib, name)(*args)
        if error:
            raise RuntimeError(f"{name}: {lib.cudaGetErrorString(error).decode()}")

    return call


class PushSum:
    def __init__(self, rank: int, world: int, device):
        if world > 8:
            raise ValueError("at most 8 GPUs")
        self.rank, self.world = rank, world
        self.kernel = _kernel(torch.cuda.current_device())
        self.call, self.memory = _runtime(), ctypes.c_void_p()
        size = (BLOCKS * 4 + 255) // 256 * 256 + 2 * world * BLOCKS * CHUNK * 2
        self.call("cudaMalloc", ctypes.byref(self.memory), ctypes.c_size_t(size))
        self.call("cudaMemset", self.memory, 0, ctypes.c_size_t(size))
        handle = (ctypes.c_ubyte * 64)()
        self.call("cudaIpcGetMemHandle", handle, self.memory)
        self.handle = torch.tensor(list(handle), dtype=torch.uint8, device=device)
        self.ranks = None

    def join(self, handles) -> None:
        pointers = []
        for rank, handle in enumerate(handles):
            pointer = self.memory
            if rank != self.rank:
                pointer = ctypes.c_void_p()
                enable_peer_access = 1  # cudaIpcMemLazyEnablePeerAccess
                raw = (ctypes.c_ubyte * 64)(*handle.tolist())
                self.call("cudaIpcOpenMemHandle", ctypes.byref(pointer), _Handle(raw), enable_peer_access)
            pointers.append(pointer.value)
        self.ranks = _Ranks((ctypes.c_void_p * 8)(*pointers))

    def takes(self, x) -> bool:
        n = x.numel()
        return x.dtype == torch.bfloat16 and n <= BLOCKS * CHUNK and not n % 8 and x.is_contiguous() and not x.data_ptr() % 16

    def launch(self, x, n: int, each: int, threads: int) -> None:
        """What a torch kernel does when called, which cannot pass a struct."""
        args = ctypes.c_void_p(x.data_ptr()), self.ranks, *map(ctypes.c_int, (n, each, self.rank, self.world))
        pointers = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
        error = _get_gpu_runtime_library().cuLaunchKernel(
            self.kernel.func, -(-n // each), 1, 1, threads, 1, 1, 0, torch.cuda.current_stream()._as_parameter_, pointers, None)
        if error:
            raise RuntimeError(f"cuLaunchKernel: error {error}")

    def __call__(self, x) -> None:
        """In place. Every rank has to make the same calls in the same order, on one stream."""
        n = x.numel()
        each = max(1024, -(-n // BLOCKS) + 7 & ~7)
        self.launch(x, n, each, 128)


class _Ranks(ctypes.Structure):
    _fields_ = [("at", ctypes.c_void_p * 8)]


class _Handle(ctypes.Structure):  # passed by value
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


def connect(rank: int, world: int, device, group=None) -> PushSum | None:
    """Takes all ranks, which have to be on one machine. None if any of them cannot do it."""
    def agreed(fine: bool) -> bool:
        vote = torch.tensor([int(fine)], device=device)
        dist.all_reduce(vote, dist.ReduceOp.MIN, group=group)
        return bool(vote.item())

    push, problem = None, None
    try:
        push = PushSum(rank, world, device)
    except Exception as e:  # whatever is missing, NCCL does the same, only slower
        problem = e
    if agreed(push is not None):
        handles = [torch.empty_like(push.handle) for _ in range(world)]
        dist.all_gather(handles, push.handle, group)
        try:
            push.join(handles)
        except Exception as e:
            problem = e
        if agreed(problem is None):
            return push
    logging.getLogger("duplex_infer").warning("summing over GPUs with NCCL only: %s", problem or "not possible on another GPU")
    return None
