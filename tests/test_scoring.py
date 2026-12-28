"""Embeddings, probabilities of labels and of the input, against transformers."""
import random

import pytest
import torch
from test_engine import V, check_pool, make

from duplex_infer import Edit, SamplingParams


def run(e):
    out = {}
    while e.has_work:
        for ev in e.step():
            out.setdefault(ev.sid, ev)
    return out


@pytest.mark.parametrize("family,cfg", [("qwen2", {}), ("qwen3", {"tensor_parallel": 2}), ("qwen2", {"speculative": 4}), ("llama3", {"prefill_gpu": 1, "local_prefill": 8}),
                                        ("deepseek-v3", {}), ("qwen3-moe", {"host_kv_gb": 0.0001})])
def test_numbers_match_transformers(family, cfg):
    hf, e = make(family, prefill_budget=32, **cfg)
    rng = random.Random(1)
    prompts = [[rng.randrange(V) for _ in range(n)] for n in (1, 7, 40, 90)]
    prompts.append(prompts[-1][:50] + [3, 4, 5])  # shares keys with another
    kinds = {"embed": dict(max_tokens=1, embed=True), "labels": dict(max_tokens=1, labels=(5, 9, 5)), "prompt": dict(max_tokens=4, prompt_logprobs=2),
             "plain": dict(max_tokens=6), "few": dict(max_tokens=3, labels=(7,))}
    for i, p in enumerate(prompts):
        for kind, params in kinds.items():
            e.open(f"{kind}{i}")
            e.edit(f"{kind}{i}", Edit(append=p, generate=SamplingParams(**params)))
    out = run(e)
    for i, p in enumerate(prompts):
        with torch.no_grad():
            full = hf(torch.tensor([p]), output_hidden_states=True)
        likely = full.logits[0].float().log_softmax(-1)
        assert torch.allclose(torch.tensor(out[f"embed{i}"].values), full.hidden_states[-1][0, -1].float(), atol=1e-4)
        assert torch.allclose(torch.tensor(out[f"labels{i}"].values), likely[-1, [5, 9, 5]], atol=1e-4)
        assert torch.allclose(torch.tensor(out[f"few{i}"].values), likely[-1, [7]], atol=1e-4)
        seen = out[f"prompt{i}"].prompt
        assert len(seen) == len(p) - 1 and out[f"plain{i}"].values is out[f"plain{i}"].prompt is None
        for j, (value, top) in enumerate(seen):
            assert abs(value - likely[j, p[j + 1]]) < 1e-4
            assert [t for t, _ in top] == likely[j].topk(2)[1].tolist()
    check_pool(e)
    e.shut_down()


def test_input_is_scored_whatever_happens_to_memory():
    """Its keys may be known, or be lost halfway."""
    hf, e = make(num_blocks=16, prefill_budget=24, waves=0)
    p = [i * 7 % V for i in range(60)]
    e.open("before")
    e.edit("before", Edit(append=p, generate=SamplingParams(max_tokens=1)))
    run(e)
    e.open("x")
    e.edit("x", Edit(append=p, generate=SamplingParams(max_tokens=2, prompt_logprobs=0)))
    e.step()
    e.open("first")
    e.edit("first", Edit(append=p[::-1], generate=SamplingParams(max_tokens=20, priority=1)))
    seen = run(e)["x"].prompt
    likely = hf(torch.tensor([p])).logits[0].float().log_softmax(-1)
    assert torch.allclose(torch.tensor([v for v, _ in seen]), likely[range(59), p[1:]], atol=1e-4)
    assert e.stats["preemptions"]


@pytest.fixture(scope="module", params=[1, 3])
def judge(request, model_dir, tmp_path_factory):
    """A model that scores conversations, and its directory with the tokenizer of the tiny chat model."""
    import shutil

    from transformers import AutoConfig, Qwen2ForSequenceClassification

    d = tmp_path_factory.mktemp("judge")
    c = AutoConfig.from_pretrained(model_dir)
    c.num_labels, c.pad_token_id = request.param, 0
    if request.param == 3:
        c.id2label = {0: "bad", 1: "fine", 2: "good"}
        c.label2id = {v: k for k, v in c.id2label.items()}
    torch.manual_seed(3)
    hf = Qwen2ForSequenceClassification(c).double().eval()
    hf.save_pretrained(d)
    shutil.copy(f"{model_dir}/tokenizer.json", d)
    return hf, str(d)


@pytest.mark.parametrize("ranks", [1, 2])
def test_classes_match_transformers(judge, ranks):
    from duplex_infer import Engine, EngineConfig

    hf, d = judge
    e = Engine.load(d, EngineConfig(max_len=512, num_blocks=100, block_size=8, device="cpu", dtype=torch.float64, tensor_parallel=ranks))
    prompts = {str(n): [(7 * i + n) % V for i in range(n)] for n in (1, 9, 60)}
    for sid, p in prompts.items():
        e.open(sid)
        e.edit(sid, Edit(append=p, generate=SamplingParams(max_tokens=1, classify=True)))
    out = run(e)
    for sid, p in prompts.items():
        with torch.no_grad():
            assert torch.allclose(torch.tensor(out[sid].values), hf(torch.tensor([p])).logits[0].float(), atol=1e-5)
    e.shut_down()


def test_classes_over_http(judge, model_dir):
    import asyncio

    from aiohttp.test_utils import TestClient, TestServer

    from duplex_infer.engine import EngineConfig
    from duplex_infer.server import Server

    hf, d = judge

    async def go():
        cfg = EngineConfig(max_len=512, num_blocks=100, device="cpu", dtype=torch.float32)
        server = Server(d, cfg)
        ids = server.fmt.tk.encode("hello world").ids
        with torch.no_grad():
            want = hf(torch.tensor([ids])).logits[0].tolist()
        async with TestClient(TestServer(server.app())) as c:
            r = await (await c.post("/v1/classify", json={"input": ["hello world", "how are you"]})).json()
            assert r["data"][0]["scores"] == pytest.approx(want, abs=1e-3) and len(r["data"]) == 2 and r["data"][0]["num_classes"] == len(want)
            assert r["data"][0]["label"] == hf.config.id2label[want.index(max(want))]
            assert sum(r["data"][0]["probs"]) == pytest.approx(1) or len(want) == 1
            r = await (await c.post("/classify", json={"text": "hello world"})).json()
            assert r["embedding"] == pytest.approx(want, abs=1e-3) and r["meta_info"]["prompt_tokens"] == len(ids)
            assert len(await (await c.post("/classify", json={"input_ids": [ids, ids[:1]]})).json()) == 2
            assert (await c.post("/v1/classify", json={"input": []})).status == 400
        async with TestClient(TestServer(Server(model_dir, cfg).app())) as c:
            assert (await c.post("/v1/classify", json={"input": "hello"})).status == 400
    asyncio.run(go())
