"""New weights and borrowed memory while the engine runs."""
import asyncio
import contextlib
import json
import multiprocessing as mp
import socket
import tempfile

import pytest
import torch
from test_engine import FAMILIES, V, check_pool, checkpoint, drain, hf_greedy, make

from duplex_infer import Edit, SamplingParams

PROMPT = [i * 11 % V for i in range(40)]


def other(family, seed=7):
    """The same kind of model with different weights, and where they are."""
    torch.manual_seed(seed)
    hf = FAMILIES[family]().double().eval()
    hf.config._experts_implementation = "eager"
    for p in hf.parameters():
        if not p.data.any():
            p.data.normal_(0, 0.05)
    d = tempfile.mkdtemp()
    hf.save_pretrained(d)
    return hf, d


def ask(e, sid, n=8, prompt=PROMPT, **kw):
    e.open(sid)
    e.edit(sid, Edit(append=prompt, generate=SamplingParams(max_tokens=n, **kw)))


@pytest.mark.parametrize("family,cfg", [
    ("qwen2", {}), ("qwen3", {"tensor_parallel": 2}), ("qwen3-moe", {"tensor_parallel": 2, "expert_parallel": True, "spare_experts": 1}),
    ("deepseek-v3", {"sleep": True}), ("qwen2", {"prefill_gpu": 1, "local_prefill": 8, "sleep": True, "tensor_parallel": 2}),
    ("qwen2", {"prefill_gpu": 1, "prefill_size": 2, "local_prefill": 8}), ("qwen2", {"host_kv_gb": 0.0001, "sleep": True})])
def test_new_weights_from_disk(family, cfg):
    hf, e = make(family, **cfg)
    new, path = other(family)
    try:
        ask(e, "a")
        old = drain(e)["a"]
        assert old == hf_greedy(hf, PROMPT, 8)
        ask(e, "b", 12)
        said = []
        while len(said) < 4:
            said += [ev.token for ev in e.step()]
        assert e.update_from_disk(path, version="7")["num_paused_requests"] == 1
        said += [ev.token for ev in e._take_events()] + drain(e)["b"]
        cut = next(n for n in range(4, 13) if said[n:] == hf_greedy(new, PROMPT + said[:n], 12 - n))  # goes on with the new ones
        assert said[:cut] == hf_greedy(hf, PROMPT, cut)
        ask(e, "c")
        fresh = drain(e)["c"]
        assert fresh == hf_greedy(new, PROMPT, 8) != old and e.about()["weight_version"] == "7"
        if e.cfg.sleep:
            e.release()
            ask(e, "d")
            assert not e.has_work and e.about()["is_sleeping"] and not e.step()
            with pytest.raises(ValueError, match="resume"):
                e.update_from_disk(path)
            e.restore(["weights"])
            assert not e.has_work
            e.restore()
            assert drain(e)["d"] == fresh
            e.release(["weights"], keep=False)
            e.restore()
            ask(e, "f")
            assert not e.has_work and e.about()["waits_for_weights"]
            e.update_from_disk(checkpoint(family)[1])
            assert drain(e)["f"] == old
        check_pool(e)
    finally:
        e.shut_down()


def test_weights_that_do_not_fit_change_nothing(tmp_path):
    hf, e = make("qwen2")
    ask(e, "a")
    with pytest.raises(ValueError, match="another kind"):
        e.update_from_disk(checkpoint("qwen3")[1])
    from safetensors.torch import load_file, save_file
    from pathlib import Path
    (tmp_path / "config.json").write_text((Path(checkpoint("qwen2")[1]) / "config.json").read_text())
    w = load_file(Path(checkpoint("qwen2")[1]) / "model.safetensors")
    name = "model.layers.1.mlp.down_proj.weight"
    save_file({**w, name: w[name][:, 1:].contiguous()}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=name):
        e.update_from_disk(str(tmp_path))
    with pytest.raises(ValueError, match="enable-sleep"):
        e.release()
    assert drain(e)["a"] == hf_greedy(hf, PROMPT, 8)


def test_pause_abort_and_flush():
    hf, e = make("qwen2", sleep=True)
    ask(e, "x-1", 50)
    ask(e, "y-1", 6)
    e.step()
    e.pause("in_place")
    assert not e.has_work
    e.abort("x-")
    ended = [ev for ev in e._take_events() if ev.token is None]
    assert [(ev.sid, ev.finish) for ev in ended] == [("x-1", "aborted")]
    e.proceed()
    drain(e)
    assert e.sessions["y-1"].tokens[len(PROMPT):] == hf_greedy(hf, PROMPT, 6)
    e.close("x-1"), e.close("y-1")
    e.flush_cache()
    ask(e, "z", 3)
    e.pause("retract")
    e.proceed()
    assert drain(e)["z"] == hf_greedy(hf, PROMPT, 3) and not e.stats["prefix_hit_tokens"]
    e.pause()
    e.abort(everything=True)
    check_pool(e)


def _train(address, port, world, path, queue):
    """The trainer's side, as in OpenRLHF, verl and others."""
    from datetime import timedelta

    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.distributed import distributed_c10d as c10d
    from torch.distributed.rendezvous import rendezvous

    store, _, _ = next(rendezvous(f"tcp://{address}:{port}", 0, world, timeout=timedelta(seconds=60)))
    group, _ = c10d._new_process_group_helper(world, 0, [], c10d.Backend("gloo"), c10d.PrefixStore("g", store), group_name="g", timeout=timedelta(seconds=60))
    c10d._world.pg_group_ranks[group] = {i: i for i in range(world)}
    weights = load_file(path + "/model.safetensors")
    while (names := queue.get()) is not None:
        for n in names:
            dist.broadcast(weights[n], 0, group=group)


@pytest.mark.parametrize("tensor_parallel,prefill_gpu", [(1, 0), (2, 0), (1, 1)])
def test_new_weights_from_a_trainer(tensor_parallel, prefill_gpu):
    hf, e = make("qwen3-moe", tensor_parallel=tensor_parallel, prefill_gpu=prefill_gpu, local_prefill=8, sleep=True)
    new, path = other("qwen3-moe")
    from safetensors.torch import load_file
    weights = load_file(path + "/model.safetensors")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    trainer = ctx.Process(target=_train, args=("127.0.0.1", port, 1 + tensor_parallel, path, queue), daemon=True)
    trainer.start()
    try:
        e.join_group("g", "127.0.0.1", port, 1, 1 + tensor_parallel, "gloo")
        with pytest.raises(ValueError, match="already"):
            e.join_group("g", "127.0.0.1", port, 1, 1 + tensor_parallel, "gloo")
        e.release(["weights"], keep=False)
        e.restore()
        names = sorted(weights)
        first, second = names[::2], names[1::2]  # layers are complete only with the second half

        def about(names):
            return names, [str(weights[n].dtype).removeprefix("torch.") for n in names], [list(weights[n].shape) for n in names]

        with pytest.raises(ValueError, match="no tensor"):
            e.update_from_group("g", ["model.x"], ["float32"], [[1]])
        ask(e, "a")
        for part in (first, second):
            assert not e.has_work
            queue.put(part)
            e.update_from_group("g", *about(part))
        assert drain(e)["a"] == hf_greedy(new, PROMPT, 8)
        assert not e.runner.model.arrived
        e.leave_group("g")
    finally:
        queue.put(None)
        with contextlib.suppress(Exception):
            e.shut_down()
        trainer.join(10)
        trainer.terminate()


def test_adapters_over_http(model_dir, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    from safetensors.torch import save_file

    from duplex_infer.engine import EngineConfig
    from duplex_infer.server import Server

    key = "base_model.model.model.layers.0.self_attn.o_proj.lora_"
    save_file({key + "A.weight": torch.ones(2, 64), key + "B.weight": torch.ones(64, 2)}, tmp_path / "adapter_model.safetensors")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 2}))

    async def go():
        cfg = EngineConfig(max_len=512, num_blocks=100, device="cpu", dtype=torch.float32, lora_slots=1)
        async with TestClient(TestServer(Server(model_dir, cfg, admin_key="boss").app())) as c:
            boss = {"Authorization": "Bearer boss"}

            async def ask(model=None):
                r = await c.post("/v1/completions", json={"model": model, "prompt": "hello", "max_tokens": 8, "temperature": 0, "ignore_eos": True, "logprobs": 0})
                return r.status, (await r.json()).get("choices", [{}])[0].get("logprobs")

            plain = await ask()
            assert (await ask("mine"))[0] == 400
            body = {"lora_name": "mine", "lora_path": str(tmp_path)}
            assert (await c.post("/load_lora_adapter", json=body)).status == 403
            r = await c.post("/load_lora_adapter", json=body, headers=boss)
            assert r.status == 200 and (await r.json())["loaded_adapters"] == {"mine": str(tmp_path)}
            assert "mine" in [m["id"] for m in (await (await c.get("/v1/models")).json())["data"]]
            status, changed = await ask("mine")
            assert status == 200 and changed != plain[1] and await ask() == plain
            assert (await c.post("/v1/load_lora_adapter", json=body, headers=boss)).status == 400
            assert (await c.post("/v1/load_lora_adapter", json={**body, "lora_name": "x", "lora_path": "/nowhere"}, headers=boss)).status == 400
            assert (await c.post("/unload_lora_adapter", json={"lora_name": "mine"}, headers=boss)).status == 200
            assert (await ask("mine"))[0] == 400 and await ask() == plain
    asyncio.run(go())


def test_over_http(model_dir):
    from aiohttp.test_utils import TestClient, TestServer

    from duplex_infer.admin import PATHS
    from duplex_infer.engine import EngineConfig
    from duplex_infer.server import Server

    async def go():
        cfg = EngineConfig(max_len=1024, num_blocks=200, device="cpu", dtype=torch.float32, sleep=True)
        server = Server(model_dir, cfg, api_key="k", admin_key="boss")
        assert set(server.admin.paths) == set(PATHS)
        async with TestClient(TestServer(server.app())) as c:
            user, boss = {"Authorization": "Bearer k"}, {"Authorization": "Bearer boss"}
            assert (await c.post("/flush_cache", headers=user)).status == 403
            assert (await c.post("/flush_cache", headers=boss)).status == 200

            async def gen(**kw):
                return await (await c.post("/generate", headers=user, json={"text": "hello", "sampling_params": {"max_new_tokens": 6, "temperature": 0, "ignore_eos": True}, **kw})).json()

            before = await gen()
            assert before["meta_info"]["weight_version"] == "default" and len(before["output_ids"]) == 6
            assert (await (await c.post("/sleep?level=1", headers=boss)).json())["success"]
            waiting = asyncio.create_task(gen(return_logprob=True, logprob_start_len=0, top_logprobs_num=2))
            await asyncio.sleep(0.2)
            assert not waiting.done() and (await (await c.get("/is_sleeping", headers=boss)).json())["is_sleeping"]
            assert (await c.post("/wake_up", headers=boss)).status == 200
            after = await waiting
            info = after["meta_info"]
            assert after["output_ids"] == before["output_ids"] == [t for _, t, _ in info["output_token_logprobs"]]
            assert len(info["input_token_logprobs"]) == info["prompt_tokens"] and len(info["output_top_logprobs"][0]) == 2
            r = await c.post("/update_weights_from_disk", headers=boss, json={"model_path": model_dir, "weight_version": "2"})
            assert (await r.json())["success"] and (await gen())["meta_info"]["weight_version"] == "2"
            assert (await c.post("/update_weights_from_disk", headers=boss, json={"model_path": "/nowhere"})).status == 400
            long = asyncio.create_task(gen(rid="mine", sampling_params={"max_new_tokens": 900, "ignore_eos": True}))
            while (await (await c.get("/stats", headers=user)).json())["decode_tokens"] < 30:
                await asyncio.sleep(0.01)
            await c.post("/abort_request", headers=boss, json={"rid": "mine"})
            assert (await long)["meta_info"]["finish_reason"]["type"] == "abort"
            two = await gen(text=["hello", "how are"], sampling_params=[{"max_new_tokens": 2, "ignore_eos": True}, {"max_new_tokens": 3, "ignore_eos": True}])
            assert [x["meta_info"]["completion_tokens"] for x in two] == [2, 3]
            assert "error" in await gen(sampling_params={"max_tokens": 3})
            text = await (await c.post("/generate", headers=user, json={"input_ids": [1, 5], "stream": True, "sampling_params": {"max_new_tokens": 4, "ignore_eos": True}})).text()
            assert text.endswith("data: [DONE]\n\n") and '"finish_reason":{"type":"length"' in text.replace(" ", "")
        async with TestClient(TestServer(Server(model_dir, cfg).app())) as c:
            assert (await c.post("/flush_cache")).status == 404
    asyncio.run(go())
