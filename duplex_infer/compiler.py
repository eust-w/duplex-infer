"""Finds what FlashInfer and Triton need to compile kernels for the GPU when a server first starts.

Machines with the CUDA toolkit have all of it. Otherwise nvcc comes from pip, whose packages lay it out differently
from what FlashInfer expects, so links make up for that."""
from __future__ import annotations

import ctypes
import glob
import importlib.util
import logging
import os
import shutil

log = logging.getLogger("duplex_infer")
TOOLKIT = "/usr/local/cuda"


def from_pip(major: str) -> str | None:
    """The directory with pip's bin/nvcc of this major version of CUDA, the one that torch was built for."""
    spec = importlib.util.find_spec("nvidia")
    for place in spec.submodule_search_locations or () if spec else ():
        if os.path.exists(os.path.join(place, f"cu{major}", "bin", "nvcc")):
            return os.path.join(place, f"cu{major}")
    return None


def _link(target: str, path: str) -> None:
    if os.path.lexists(path):
        if os.path.realpath(path) == os.path.realpath(target):
            return
        os.remove(path)
    os.symlink(target, path)


def _driver() -> str | None:
    """The file of the driver's library, wherever the system or a container put it."""
    try:
        ctypes.CDLL("libcuda.so.1")
        with open("/proc/self/maps") as f:
            return next((line.split()[-1] for line in f if "/libcuda.so" in line), None)
    except OSError:
        return None


def arrange(found: str, home: str, driver: str | None) -> str:
    """Makes home look like an installed toolkit."""
    os.makedirs(os.path.join(home, "lib64"), exist_ok=True)
    for name in ("bin", "include", "nvvm"):
        _link(os.path.join(found, name), os.path.join(home, name))
    for file in glob.glob(os.path.join(found, "lib", "*")):
        name = os.path.basename(file)
        _link(file, os.path.join(home, "lib64", name))
        if ".so." in name:  # compilers look for the name without a version
            _link(file, os.path.join(home, "lib64", name.split(".so.")[0] + ".so"))
    if driver:
        _link(driver, os.path.join(home, "lib64", "libcuda.so"))
    return home


def prepare(cuda: str) -> None:
    """To be called before the engine's processes start, which inherit CUDA_HOME. cuda: the version torch was built for."""
    if importlib.util.find_spec("flashinfer") is None:
        return
    if not shutil.which(os.environ.get("CXX", "c++")):
        raise SystemExit("A C++ compiler is needed to prepare kernels for the GPU. On Debian and Ubuntu: apt install g++")
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or shutil.which("nvcc") or os.path.exists(TOOLKIT):
        return
    found = from_pip(cuda.split(".")[0])
    if not found:
        log.warning("nvcc is missing. If the server does not start: pip install 'cuda-toolkit[nvcc]==%s.*'", cuda)
        return
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    os.environ["CUDA_HOME"] = arrange(found, os.path.join(cache, "duplex_infer", f"cuda-{cuda}"), _driver())
