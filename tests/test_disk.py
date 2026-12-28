"""Keys on disk: what comes back is what was there, or is computed again."""
import glob
import os
import random
import threading

import pytest
import torch
from test_engine import V, check_pool, checkpoint, drain, free_ports, hf_greedy, host_gb, make

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams


def files(d):
    return [f for f in glob.glob(f"{d}/*/*/*/*") if not f.endswith(".tmp")]


def ask(e, sid, log, n=6, **more):
    e.open(sid, **more)
    e.edit(sid, Edit(append=log, generate=SamplingParams(max_tokens=n)))


def counted(e):
    read, e.stats["prefill_tokens"] = e.stats["prefill_tokens"], 0
    return read


@pytest.mark.parametrize("family,options", [("qwen2", {}), ("qwen2", {"tensor_parallel": 2}), ("deepseek-v3", {}), ("qwen2", {"prefill_gpu": 1, "local_prefill": 16}),
                                            ("qwen2", {"speculative": 3})], ids=str)
def test_keys_outlive_the_engine(tmp_path, family, options):
    logs = {str(i): [(i * 37 + j * j) % V for j in range(100)] for i in range(3)}
    options = {"host_kv_gb": 0.001, "disk_kv": str(tmp_path), "num_blocks": 60, **options}
    hf, e = make(family, **options)
    want = {sid: hf_greedy(hf, log, 6) for sid, log in logs.items()}
    for sid, log in logs.items():
        ask(e, sid, log)
    assert drain(e) == want and counted(e) >= 300
    for sid in logs:
        e.close(sid)
    drain(e)
    e.shut_down()
    assert len(files(tmp_path)) >= 3 * 12 * options.get("tensor_parallel", 1)

    _, e = make(family, **options)
    for sid, log in logs.items():
        ask(e, sid, log)
        ask(e, sid + "again", log)  # waits for the same
    got = drain(e)
    assert got == want | {sid + "again": x for sid, x in want.items()}
    assert e.stats["disk_hit_tokens"] == 3 * 96 and counted(e) <= 6 * 12
    for sid in list(e.sessions):
        e.close(sid)
    check_pool(e)
    e.shut_down()


def test_damaged_and_missing_files_do_no_harm(tmp_path):
    options = {"host_kv_gb": 0.001, "disk_kv": str(tmp_path)}
    log = [j * j % V for j in range(100)]
    hf, e = make(**options)
    want = hf_greedy(hf, log, 6)
    for harm in ("flip", "cut", "delete", "empty", "other"):
        ask(e, "a", log)
        assert drain(e)["a"] == want
        e.close("a")
        drain(e)
        e.shut_down()
        for f in files(tmp_path)[::3]:
            if harm == "delete":
                os.unlink(f)
                continue
            data = bytearray(open(f, "rb").read())
            if harm == "flip":
                data[len(data) // 2] ^= 1
            open(f, "wb").write({"cut": data[:-9], "empty": b"", "flip": data, "other": b"x" * len(data)}[harm])
        _, e = make(**options)
        ask(e, "a", log)
        assert drain(e)["a"] == want
        e.close("a")
        drain(e)
    e.shut_down()


def test_machines_with_disks_of_their_own(tmp_path):
    from duplex_infer.parallel import serve_node

    hf, d = checkpoint("qwen2")
    logs = {str(i): [(i * 37 + j * j) % V for j in range(100)] for i in range(8)}
    want = {sid: hf_greedy(hf, log, 6) for sid, log in logs.items()}
    disks = [tmp_path / "first", tmp_path / "second"]
    for start in range(2):
        cfg = dict(max_len=512, num_blocks=60, block_size=8, device="cpu", dtype=torch.float64, tensor_parallel=2, nodes=2,
                   master=f"127.0.0.1:{free_ports()}", host_kv_gb=0.001, disk_kv_gb=host_gb(50))
        other = threading.Thread(target=serve_node, args=(d, EngineConfig(**cfg, node_rank=1, disk_kv=str(disks[1]))))
        other.start()
        e = Engine.load(d, EngineConfig(**cfg, disk_kv=str(disks[0])))
        for sid in list(logs) if not start else ["7", "6"]:
            ask(e, sid, logs[sid])
            assert drain(e) == {sid: want[sid]}
            e.close(sid)
            drain(e)
        assert not start or e.stats["disk_hit_tokens"] == 2 * 96
        e.shut_down()
        other.join(20)
        assert not other.is_alive()
        kept = [len(files(disk)) for disk in disks]
        assert kept[0] == e.disk.most < 8 * 12 and kept[1] <= kept[0] + 13  # what the last step pushed out goes with the next


def test_little_room_everywhere(tmp_path):
    """Sessions push each other from GPU to host memory to disk, and that is full as well."""
    size = host_gb(1)
    hf, e = make(num_blocks=30, host_kv_gb=host_gb(24), disk_kv=str(tmp_path), disk_kv_gb=size * 70)
    e.FAR = 16
    rng = random.Random(0)
    logs = {str(i): [rng.randrange(V) for _ in range(rng.randrange(60, 130))] for i in range(8)}
    for sid in logs:
        e.open(sid)
        e.edit(sid, Edit(append=logs[sid]))
    drain(e)
    for turn in range(6):
        some = rng.sample(sorted(logs), 3)
        for sid in some:
            keep = rng.randrange(40, len(logs[sid]))
            more = [rng.randrange(V) for _ in range(rng.randrange(1, 30))]
            logs[sid] = logs[sid][:keep] + more
            e.edit(sid, Edit(keep=keep, append=more, generate=SamplingParams(max_tokens=5)))
        got = drain(e)
        for sid in some:
            assert got[sid] == hf_greedy(hf, logs[sid], 5)
            logs[sid] += got[sid]
        assert len(e.disk.names) <= e.disk.most
    assert e.stats["disk_hit_tokens"] and e.stats["disk_saved_blocks"] > 70
    for sid in logs:
        e.close(sid)
    drain(e)
    check_pool(e)
    e.shut_down()
    assert len(files(tmp_path)) <= e.disk.most
    host = e.pool.host
    assert sorted([*host.free, *host.slot_of.values()]) == list(range(host.slots))


def test_other_weights_have_other_keys(tmp_path):
    from test_engine import checkpoint

    options = {"host_kv_gb": 0.001, "disk_kv": str(tmp_path / "kv")}
    log = [j * j % V for j in range(100)]
    hf, e = make(**options)
    ask(e, "a", log)
    drain(e)
    e.close("a")
    drain(e)
    import torch
    from safetensors.torch import load_file, save_file
    import shutil

    d = checkpoint("qwen2")[1]
    shutil.copytree(d, tmp_path / "new")
    file = str(tmp_path / "new" / "model.safetensors")
    save_file({k: v * 1.5 if "v_proj" in k else v for k, v in load_file(file).items()}, file)
    from transformers import AutoModelForCausalLM

    other = AutoModelForCausalLM.from_pretrained(tmp_path / "new", dtype=torch.float64)
    e.update_from_disk(str(tmp_path / "new"))
    ask(e, "a", log)
    assert drain(e)["a"] == hf_greedy(other, log, 6) and not e.stats["disk_hit_tokens"]
    e.close("a")
    e.update_from_disk(d)  # these are known
    ask(e, "a", log)
    assert drain(e)["a"] == hf_greedy(hf, log, 6) and e.stats["disk_hit_tokens"] == 96
    e.shut_down()


def test_needs_host_memory(tmp_path):
    with pytest.raises(ValueError, match="host_kv_gb"):
        make(disk_kv=str(tmp_path))
