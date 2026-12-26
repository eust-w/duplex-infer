"""Paths that only exist on GPUs: FlashInfer kernels, graph replay and NCCL tensor parallelism."""
import json
import random

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams
from duplex_infer.model import Model, ModelConfig, RandomWeights, Runner, read_config
from duplex_infer.ops import TorchOps
from duplex_infer.quant import Fp8, Int4, Int4Experts, Int4Matrix
from duplex_infer.sampling import SampleState, sample

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BASE = dict(vocab_size=500, hidden_size=512, intermediate_size=1024, num_hidden_layers=3,
            num_attention_heads=8, max_position_embeddings=2048, rms_norm_eps=1e-6, rope_theta=10000.0)
CONFIGS = {
    "qwen2": dict(BASE, model_type="qwen2", num_key_value_heads=4),
    "deepseek_v3": dict(BASE, model_type="deepseek_v3", q_lora_rank=64, kv_lora_rank=128, qk_rope_head_dim=64,
                        qk_nope_head_dim=32, v_head_dim=32, moe_intermediate_size=64, n_routed_experts=16,
                        num_experts_per_tok=4, n_shared_experts=1, first_k_dense_replace=1, n_group=4,
                        topk_group=2, norm_topk_prob=True, routed_scaling_factor=2.5),
    "qwen3_moe": dict(BASE, model_type="qwen3_moe", num_key_value_heads=4, head_dim=64, moe_intermediate_size=64, num_experts=16,
                      num_experts_per_tok=4, norm_topk_prob=True),
}


class Portable(TorchOps):
    """TorchOps standing in for an already built FlashOps."""


def generate(d, **kw):
    e = Engine.load(d, EngineConfig(max_len=1024, num_blocks=2000, random_weights=True, **kw))
    rng = random.Random(0)
    try:
        for i in range(21):  # spans several batch and length buckets as sessions finish
            e.open(str(i), "x" if e.cfg.lora and i % 2 else None)
            e.edit(str(i), Edit(append=[rng.randrange(500) for _ in range(rng.randrange(1, 300))],
                                generate=SamplingParams(max_tokens=rng.randrange(5, 40))))
        out = {}
        while e.has_work:
            for ev in e.step():
                out.setdefault(ev.sid, []).append(ev.token)
        return out, e.runner
    finally:
        e.shut_down()


@pytest.mark.parametrize("family", CONFIGS)
def test_graphs_and_ranks_match_eager(family, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CONFIGS[family]))
    want, _ = generate(tmp_path, cuda_graphs=False)
    got, runner = generate(tmp_path)
    assert runner.graphs.graphs
    same = sum(got[sid] == want[sid] for sid in want)
    assert same >= len(want) - 2, same  # bfloat16 ties may resolve differently between kernels
    if torch.cuda.device_count() > 1:
        ranks, runner = generate(tmp_path, tensor_parallel=2)
        assert runner.model.push  # not NCCL
        if family == "deepseek_v3":
            for kw in ({}, {"spare_experts": 2, "balance_every": 10}, {"spare_experts": 1, "balance_every": 10, "quantize": True}):
                like = want if not kw.get("quantize") else generate(tmp_path, cuda_graphs=False, quantize=True)[0]
                split, _ = generate(tmp_path, tensor_parallel=2, expert_parallel=True, **kw)
                assert sum(split[sid][0] == like[sid][0] for sid in want) >= len(want) - 2
        if torch.cuda.device_count() > 3:
            for kw in ({}, {"expert_parallel": True}) if family == "deepseek_v3" else ({}, {"speculative": 3}):
                for answer, prefill, groups in ((2, 2, 1), (1, 2, 1), (2, 1, 2)) if not kw else ((2, 2, 1), (2, 1, 1)):
                    split, _ = generate(tmp_path, tensor_parallel=answer, prefill_gpu=groups, prefill_size=prefill, local_prefill=40, **kw)
                    assert sum(split[sid][0] == want[sid][0] for sid in want) >= len(want) - 2
                    # The KV has to have arrived too, or what follows would be nothing alike.
                    assert sum(split[sid][:4] == want[sid][:4] for sid in want) >= len(want) // 2
        # Summation order differs across ranks, so only the first token is safe to compare.
        assert sum(ranks[sid][0] == want[sid][0] for sid in want) >= len(want) - 2


@pytest.mark.parametrize("family", CONFIGS)
@pytest.mark.parametrize("ranks", [1, 2])
def test_blocks_come_back_from_host_memory(family, ranks, tmp_path):
    if torch.cuda.device_count() < ranks:
        pytest.skip("needs two GPUs")
    (tmp_path / "config.json").write_text(json.dumps(CONFIGS[family]))
    e = Engine.load(tmp_path, EngineConfig(max_len=1024, num_blocks=100, random_weights=True, tensor_parallel=ranks, host_kv_gb=1))
    try:
        held = {}
        for turn in range(2):
            for i in range(12):  # three fit on the GPU
                sid = f"{turn}-{i}"
                e.open(sid)
                e.edit(sid, Edit(append=[(i * 37 + j * j) % 500 for j in range(480 + i)], generate=SamplingParams(max_tokens=2)))
                while e.has_work:
                    e.step()
                s = e.sessions[sid]
                if turn:
                    assert all(torch.equal(x, y) for x, y in zip(held[i], (p[:, s.blocks[:29]] for p in e.runner.model.pools)))
                else:
                    held[i] = [p[:, s.blocks[:29]].clone() for p in e.runner.model.pools]
                e.close(sid)
        assert e.stats["host_hit_tokens"] >= 12 * 29 * 16 and held[0][0].any()
    finally:
        e.shut_down()


@pytest.mark.parametrize("kv_heads", [8, 32])
def test_wide_attention(kv_heads, tmp_path):
    """The attention kernels need more scratch space than for the small models above."""
    shape = {"num_attention_heads": 32, "num_key_value_heads": kv_heads, "head_dim": 128}
    (tmp_path / "config.json").write_text(json.dumps(CONFIGS["qwen2"] | {"model_type": "llama"} | shape))
    kw = {"dtype": torch.float16}  # other kernels for graphs than without; bfloat16 has too many ties for that
    want, _ = generate(tmp_path, cuda_graphs=False, **kw)
    got, _ = generate(tmp_path, **kw)
    assert sum(got[sid] == want[sid] for sid in want) >= len(want) - 2


@pytest.mark.parametrize("family", CONFIGS)
@pytest.mark.parametrize("feature", ["quantize", "keep_unpacked", "lora", "speculative", "mtp", "eagle", "prefill_gpu"])
def test_features_match_eager(feature, family, tmp_path, monkeypatch):
    if feature == "prefill_gpu" and torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    config = dict(CONFIGS[family])
    if feature == "mtp":
        if family == "qwen3_moe":
            pytest.skip("has no such layer")
        config |= {"num_nextn_predict_layers": 1, "model_type": config["model_type"].replace("qwen2", "mimo")}
    (tmp_path / "config.json").write_text(json.dumps(config))
    kw = {"quantize": True} if feature == "quantize" else {"speculative": 8} if feature in ("speculative", "mtp") else {}
    if feature == "keep_unpacked":
        kw = {"quantize": True, "keep_unpacked": True}
    if feature == "eagle":
        config |= {"num_hidden_layers": 7}
        (tmp_path / "config.json").write_text(json.dumps(config))
        shapes, d = RandomWeights(read_config(tmp_path)), tmp_path / "draft"
        w = {k[15:]: shapes.get(k).clone() for k in (f"model.layers.0.{x}.weight" for x in (
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm"))}
        w |= {f"self_attn.{x}_proj.weight": torch.randn(n, 1024) / 20 for x, n in (("q", 512), ("k", 256), ("v", 256))}
        w["self_attn.o_proj.weight"] = torch.randn(512, 512) / 20
        w = {"layers.0." + k: v for k, v in w.items()} | {
            "layers.0.hidden_norm.weight": torch.ones(512), "norm.weight": torch.ones(512), "fc.weight": torch.randn(512, 1536) / 20}
        d.mkdir()
        save_file(w, d / "model.safetensors")
        (d / "config.json").write_text(json.dumps(CONFIGS["qwen2"] | {"num_hidden_layers": 1}))
        kw = {"speculative": 3, "draft_model": str(d)}
    if feature == "prefill_gpu":
        kw = {"prefill_gpu": torch.cuda.device_count() - 1, "local_prefill": 40}
    if feature == "lora":
        shapes, r = RandomWeights(read_config(tmp_path)), 4
        tensors = {}
        for i in range(shapes.cfg.num_layers):
            names = ("q_proj", "k_proj", "v_proj") if family != "deepseek_v3" else ("q_a_proj", "q_b_proj", "kv_b_proj")
            for name in [f"self_attn.{x}" for x in names] + ["self_attn.o_proj"]:
                out, size = shapes.get(f"model.layers.{i}.{name}.weight").shape
                key = f"base_model.model.model.layers.{i}.{name}.lora_"
                tensors |= {key + "A.weight": torch.randn(r, size) * 0.1, key + "B.weight": torch.randn(out, r) * 0.1}
        save_file(tensors, tmp_path / "adapter_model.safetensors")
        (tmp_path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": r}))
        kw = {"lora": {"x": str(tmp_path)}}
    want, _ = generate(tmp_path, cuda_graphs=False, **{**kw, "speculative": 0, "draft_model": None, "prefill_gpu": 0})
    guesses, speculate = [], Runner.speculate

    def both(self, passes, rows):
        by_graph = speculate(self, passes, rows)
        graphs, self.graphs = self.graphs, None
        plain, self.graphs = speculate(self, passes, rows), graphs
        n = [rows] + [len(p[0]) for p in passes[1:]]  # the rest means nothing
        guesses.extend((by_graph[:k, i] == plain[:k, i]).float().mean().item() for i, k in enumerate(n) if k)
        return by_graph

    monkeypatch.setattr(Runner, "speculate", both)
    got, _ = generate(tmp_path, **kw)
    assert feature != "eagle" or len(guesses) > 40 and sum(guesses) / len(guesses) > 0.95, guesses
    assert sum(got[sid] == want[sid] for sid in want) >= len(want) - 3
    if feature in ("quantize", "lora"):
        assert generate(tmp_path)[0] != want


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("n", [1, 9, 16, 17, 33, 300])
@pytest.mark.parametrize("shape", [(200, 256), (2056, 1536), (1536, 8960)])
def test_int4_product(n, keep, shape):
    w = torch.randn(shape, device="cuda") + 0.5
    q = Int4.quantize(w)
    dense = (q.q.unflatten(1, (-1, q.group)).float() - 8) * q.scale[..., None] + q.shift[..., None]
    x = torch.randn(n, shape[1], device="cuda").bfloat16()
    want = x.float() @ dense.flatten(1).T
    got = x @ Int4Matrix(q, torch.device("cuda"), torch.bfloat16, keep)
    assert (got.float() - want).norm() < 0.01 * want.norm()


@pytest.mark.parametrize("n,k,E,BM", [(2, 3, 5, 16), (16, 8, 128, 16), (64, 8, 100, 16), (512, 8, 160, 64), (511, 8, 3, 64)])
def test_pairs_are_grouped_by_expert(n, k, E, BM):
    from duplex_infer.moe import _blocks, _sorted_blocks, choose

    torch.manual_seed(n)
    logits = torch.randn(n, E, device="cuda") * 3
    if k <= E:
        for norm in (False, True):
            got, want = choose(logits, k, norm, 1.5), Portable.choose(None, logits, k, norm, 1.5)
            order = [x[1].argsort(-1) for x in (got, want)]
            assert torch.equal(got[1].gather(1, order[0]), want[1].gather(1, order[1]))
            assert torch.allclose(got[0].gather(1, order[0]), want[0].gather(1, order[1]), rtol=1e-5)
    idx = torch.randint(0, E + 1, (n * k,), device="cuda")  # E is elsewhere
    found = []
    for pairs, experts in (_blocks(idx, E, BM), _sorted_blocks(idx, E + 1, BM)):
        found.append({(e, tuple(p)) for e, p in zip(experts.tolist(), pairs.view(-1, BM).tolist()) if e < E})
    assert found[0] == found[1]
    assert sorted(i for _, p in found[0] for i in p if i >= 0) == (idx < E).nonzero()[:, 0].tolist()


@pytest.mark.parametrize("kind,elsewhere,adapted", [
    ("bf16", False, False), ("bf16", True, False), ("bf16", True, True), ("fp8", False, False),
    ("fp8", True, True), ("int4", False, False), ("int4", True, True)])
@pytest.mark.parametrize("n,k,E", [(1, 6, 64), (5, 3, 4), (64, 6, 64), (200, 8, 100), (700, 8, 32)])
def test_fused_experts_match_torch(n, k, E, kind, elsewhere, adapted):
    from duplex_infer.moe import fused_experts

    torch.manual_seed(0)
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    x, gain = rand(n, 200), rand(n, k).float()
    idx = (torch.rand(n, E, device="cuda") * torch.linspace(1, 3, E, device="cuda")).topk(k, -1)[1]  # uneven load
    I, H = (72, 200) if kind == "bf16" else (64, 200) if kind == "fp8" else (128, 192)
    x = x[:, :H].contiguous()
    weights = rand(E, H, 2 * I) / 14, rand(E, I, H) / 8
    lora = None
    if adapted:  # two adapters of rank 3
        a, b = [rand(E, H, 12) / 10, rand(E, 12, 2 * I) / 5], [rand(E, I, 6) / 10, rand(E, 6, H) / 5]
        lora = a, b, torch.eye(3, device="cuda").bfloat16()[:, 1:].repeat_interleave(3, 1)[torch.arange(n) % 3]
    if elsewhere:
        idx = torch.where(idx % 3 == 1, E, idx)
        idx[0, 0] = 0  # at least one is here
    if kind == "int4":
        weights = [Int4Experts([[Int4.quantize(e.T)] for e in w], "cuda") for w in weights]
    if kind == "fp8":
        weights = [Fp8.stack([[Fp8.quantize(e.T * 2.0 ** (i % 5))] for i, e in enumerate(w)], "cuda") for w in weights]
    args = x, gain, idx, *weights, lora
    want = Portable.experts(Portable.__new__(Portable), *args).float()
    got = fused_experts(*args).float()
    assert torch.equal(got[want.norm(dim=-1) == 0], want[want.norm(dim=-1) == 0])
    error = ((got - want).norm(dim=-1) / want.norm(dim=-1).clamp(min=1e-9)).max().item()
    assert error < 0.03


@pytest.mark.parametrize("family", CONFIGS)
def test_flashinfer_matches_torch(family):
    """Prefill, append and graph decode give the logits of the portable implementation, which
    test_engine.py compares with transformers."""
    cfg = ModelConfig.from_hf(CONFIGS[family])
    results = []
    for portable in (True, False):
        model = Model(cfg, RandomWeights(cfg), 400, 16, "cuda", torch.bfloat16, 1024)
        assert model.ops.graphs
        if portable:
            model.ops.__class__ = Portable
            for name in ("choose", "experts", "moe_graph_limit"):
                vars(model.ops).pop(name, None)
            model.ops._rope_table(*model.ops.table.chunk(2, -1))
        runner = Runner(model, 8, cuda_graphs=not portable)
        rng, lens = random.Random(1), [0] * 5
        blocks = [list(range(1 + 60 * i, 61 + 60 * i)) for i in range(5)]
        out = []
        for new in ([130, 1, 16, 77, 300], [17, 40, 1, 16, 3], [1] * 5, [1, 9, 1, 1, 2], [1] * 5):
            tokens, pos, slots, table = [], [], [], []
            for i, n in enumerate(new):
                span = range(lens[i], lens[i] + n)
                tokens += [rng.randrange(500) for _ in span]
                pos += span
                slots += [blocks[i][p // 16] * 16 + p % 16 for p in span]
                lens[i] += n
                table += blocks[i][:-(-lens[i] // 16)]
            i32 = torch.int32
            out.append(runner.run([torch.tensor(tokens, dtype=i32), torch.tensor(pos, dtype=i32), torch.tensor(slots),
                                   torch.tensor(new, dtype=i32), torch.tensor(table, dtype=i32)]).float().clone())
        results.append(out)
    for step, (a, b) in enumerate(zip(*results)):
        error = ((a - b).norm(dim=-1) / a.norm(dim=-1)).max().item()
        assert error < 0.03, (step, error)


def _sum_on_ranks(rank, world, port, failed):
    import torch.distributed as dist

    from duplex_infer.push import BLOCKS, CHUNK, connect

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    push = connect(rank, world, device)
    assert push
    rng = torch.Generator().manual_seed(0)
    x = torch.zeros(64, 3584, dtype=torch.bfloat16, device=device)
    seen = torch.zeros(300, 64, 3584, dtype=torch.bfloat16, device=device)
    noise = torch.randn(world, 2 * BLOCKS * CHUNK, generator=rng).bfloat16()
    for i in range(60):  # sizes vary, so blocks fall behind others in their counts
        n = 8 * int(torch.randint(1, BLOCKS * CHUNK // 8 + 1, (), generator=rng)) if i % 3 else [8, 1024, 1032, BLOCKS * CHUNK][i // 3 % 4]
        parts = noise[:, 8 * i:8 * i + n]
        mine = parts[rank].to(device, copy=True)
        assert push.takes(mine)
        push(mine)
        want = torch.zeros(n)
        for p in parts:
            want += p.float()
        failed[rank] += int((mine.cpu() != want.bfloat16()).sum())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):  # the count of calls goes on inside of a graph, and one call follows another
        y = x + rank
        push(y)
        push(y)
    for i in range(300):
        x.fill_(i % 7)
        if rank == i % world:  # never at the same pace
            torch.cuda.synchronize()
        g.replay()
        seen[i] = y
    want = torch.arange(300, device=device) % 7 * world ** 2 + world * sum(range(world))
    failed[rank] += int((seen != want.view(-1, 1, 1)).sum())
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3, 4])
def test_sums_over_gpus(world):
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    failed = torch.zeros(world, dtype=torch.long).share_memory_()
    torch.multiprocessing.spawn(_sum_on_ranks, (world, port, failed), world)
    assert not failed.any(), failed


@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_sampling_without_seeds(top_p):
    probs = torch.tensor([0.4, 0.3, 0.2, 0.06, 0.04], device="cuda")
    logits = torch.full((8000, 500), -100.0, device="cuda")
    logits[:, 100:105] = probs.log() * 1.5
    p = SamplingParams(temperature=1.5, top_p=top_p)
    ids = sample(logits, [(p, SampleState(p), [], 0)] * 8000)[0] - 100
    want = probs if top_p == 1 else torch.tensor([4, 3, 2, 0, 0], device="cuda") / 9
    got = torch.bincount(ids, minlength=5).float() / 8000
    assert (got - want).abs().max() < 0.03, got
    assert (got[want == 0] == 0).all()


def test_voice_matches_the_portable_code(monkeypatch):
    """A model that listens and speaks at once, on the GPU with and without graphs, and on the CPU with float32.
    Tokens of a random model are often close calls that rounding decides, so all get the same past before every
    frame, and what counts is how far apart the logits are."""
    pytest.importorskip("moshi.models.loaders")
    import pathlib
    import tempfile

    import test_moshi

    from duplex_infer import moshi

    with tempfile.TemporaryDirectory() as d:
        path = test_moshi.publish((test_moshi.original_codec(), test_moshi.original_model()), pathlib.Path(d))
        kinds = {"cpu": ("cpu", torch.float32, False), "rounded": ("cpu", torch.bfloat16, False),
                 "eager": ("cuda", torch.bfloat16, False), "graph": ("cuda", torch.bfloat16, True)}
        models = {k: moshi.Moshi.load(path, num_blocks=16, block_size=16, sessions=4, device=x, dtype=t) for k, (x, t, _) in kinds.items()}
    graphs = {k: moshi.FrameGraphs(models[k], 4, g) for k, (_, _, g) in kinds.items()}
    assert graphs["graph"].graphs and not graphs["eager"].graphs
    seen, pick = [], moshi.pick
    monkeypatch.setattr(moshi, "pick", lambda logits, *a: (seen.append(logits.float().cpu()), pick(logits, *a))[1])
    sound = [test_moshi.speech(30, i) for i in range(3)]
    error, equal, wave = {"rounded": 0.0, "eager": 0.0}, [], []
    for t in range(30):
        rows = [i for i in range(3) if t >= 3 * i]  # 1, 2 and then 3 sessions; the graph is for 4
        n, at = len(rows), torch.tensor([t - 3 * i for i in rows])
        blocks = [[1 + 4 * i + j for j in range(s // 16 + 1)] for i, s in zip(rows, at.tolist())]
        given = (torch.stack([sound[i][s] for i, s in zip(rows, at)]), torch.tensor(rows) + 1, at, torch.ones(n, dtype=torch.long),
                 torch.tensor([b[-1] * 16 for b in blocks]) + at % 16, torch.zeros(n, 2), torch.full((n, 2), 25))
        out, logits = {}, {}
        for k, m in models.items():
            m.tokens.copy_(models["cpu"].tokens if k != "cpu" else m.tokens)
        for k, m in models.items():
            seen.clear()
            out[k] = [x.float().cpu() for x in graphs[k].run(*given, torch.zeros(n, 9, moshi.TOP_K, device=m.device), at.int() + 1,
                                                             torch.tensor(sum(blocks, []), dtype=torch.int32))]
            logits[k] = seen[0] if seen else None
        for k in error:
            error[k] = max(error[k], float((logits[k] - logits["cpu"]).norm() / logits["cpu"].norm()))
        a, b = (models[k].tokens[torch.tensor(rows) + 1, :9].cpu() for k in ("eager", "graph"))
        equal.append((a == b).float().mean())
        wave.append(float((out["eager"][0] - out["graph"][0]).norm() / out["eager"][0].norm()))
    print(error, torch.stack(equal).mean(), max(wave))
    assert error["eager"] < 2 * error["rounded"] + 0.01, error
    assert torch.stack(equal).mean() > 0.9
    assert sorted(wave)[len(wave) // 2] < 0.05, wave


def test_voices_share_prompts_on_the_gpu():
    """Opening, prompts and moving windows, with graphs."""
    pytest.importorskip("moshi.models.loaders")
    import pathlib
    import tempfile

    import test_moshi
    import test_voice

    with tempfile.TemporaryDirectory() as d:
        path = test_moshi.publish((test_moshi.original_codec(), test_moshi.original_model()), pathlib.Path(d))
        e = test_voice.engine(path, device="cuda", dtype=torch.bfloat16, block_size=4, num_blocks=60)
    first = []
    for sid in ("a", "b", "c"):
        assert e.open(sid, test_voice.Voice(**test_voice.GREEDY), [5, 6, 7]) is None
        first.append(e.moshi.tokens[e.sessions[sid].slot].clone())
        e.hear(sid, test_voice.samples(test_moshi.speech(60, 1)))
    assert torch.equal(first[0][:, 15 % 3], first[1][:, 15 % 3]) and e.stats["prompts"] == 1  # step 15 is the first
    said = {sid: [] for sid in e.sessions}
    while e.has_work:
        for f in e.step():
            said[f.sid].append((f.text, f.sound))
    assert said["a"] == said["b"] == said["c"] and len(said["a"]) == 60
    assert all(len(s.blocks) <= 10 for s in e.sessions.values())


@pytest.mark.parametrize("streaming", ["exact", "cached"])
def test_vjepa_streams(tmp_path, streaming):
    """Sessions that remember more and less share batches; the result is that of the slow path on the CPU."""
    from transformers import VJEPA2Config, VJEPA2Model

    from duplex_infer.stream import Observation, Scheduler, StreamConfig
    from duplex_infer.vjepa import JepaBackend

    torch.manual_seed(0)
    VJEPA2Model(VJEPA2Config(crop_size=64, frames_per_clip=16, hidden_size=128, num_attention_heads=2, num_hidden_layers=3, pred_hidden_size=64,
                             pred_num_attention_heads=2, pred_num_hidden_layers=2)).save_pretrained(tmp_path)
    video = np.random.default_rng(0).integers(0, 256, (3, 24, 64, 64, 3), np.uint8)

    def run(device):
        events, cfg = [], StreamConfig(max_sessions=3, num_blocks=40, max_window=16, streaming=streaming, device=device, dtype=torch.bfloat16)
        s = Scheduler(JepaBackend(str(tmp_path), cfg), cfg, events.extend)
        for j in range(3):
            s.open(str(j), {"output": "full", "window_frames": 12, "horizon_frames": 2})
        for i in range(0, 24, 2):
            for j in range(3):
                if i >= 4 * j:
                    s.observe(Observation(str(j), i, i, "video", video[j, i:i + 2]))
            while s.step():
                pass
        assert not [e for e in events if e.type == "worker_error"]
        return {(e.sid, e.type, e.sequence_id): torch.from_numpy(e.array).float() for e in events if e.array is not None}

    a, b = run("cuda"), run("cpu")
    assert a.keys() == b.keys() and len(a) == 60
    for k in a:
        assert (a[k] - b[k]).norm() < 0.05 * b[k].norm(), k
