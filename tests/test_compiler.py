import os

import pytest

from duplex_infer import compiler


@pytest.fixture
def bare(tmp_path, monkeypatch):
    """A machine with FlashInfer and pip's nvcc, but no toolkit."""
    site = tmp_path / "nvidia" / "cu13"
    for file in ("bin/nvcc", "include/cuda.h", "nvvm/bin/cicc", "lib/libcudart.so.13", "lib/libcudart_static.a"):
        (site / file).parent.mkdir(parents=True, exist_ok=True)
        (site / file).write_text(file)
    (tmp_path / "libcuda.so.1").write_text("driver")

    class Spec:
        submodule_search_locations = [str(tmp_path / "nvidia")]

    monkeypatch.setattr(compiler.importlib.util, "find_spec", lambda name: Spec)
    monkeypatch.setattr(compiler.shutil, "which", lambda name: "/usr/bin/c++" if name == "c++" else None)
    monkeypatch.setattr(compiler, "TOOLKIT", str(tmp_path / "none"))
    monkeypatch.setattr(compiler, "_driver", lambda: str(tmp_path / "libcuda.so.1"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    for name in ("CXX", "CUDA_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CUDA_HOME", "")
    return monkeypatch


def test_pip_looks_like_a_toolkit(bare):
    for _ in range(2):  # the second time, the links are there already
        bare.setenv("CUDA_HOME", "")
        compiler.prepare("13.2")
        home = os.environ["CUDA_HOME"]
        for file, holds in {"bin/nvcc": "bin/nvcc", "include/cuda.h": "include/cuda.h", "nvvm/bin/cicc": "nvvm/bin/cicc",
                            "lib64/libcudart.so": "lib/libcudart.so.13", "lib64/libcudart_static.a": "lib/libcudart_static.a",
                            "lib64/libcuda.so": "driver"}.items():
            with open(os.path.join(home, file)) as f:
                assert f.read() == holds


def test_what_is_there_already_is_used(bare):
    bare.setenv("CUDA_HOME", "/opt/cuda")
    compiler.prepare("13.2")
    assert os.environ["CUDA_HOME"] == "/opt/cuda"


def test_other_versions_are_left_alone(bare, caplog):
    compiler.prepare("12.8")
    assert not os.environ["CUDA_HOME"] and "cuda-toolkit[nvcc]==12.8" in caplog.text


def test_says_that_a_compiler_is_missing(bare):
    bare.setattr(compiler.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="g\\+\\+"):
        compiler.prepare("13.2")
