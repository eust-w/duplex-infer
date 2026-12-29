"""LoRA adapters and weights in few bits, against transformers models with the change merged in."""
import copy
import json
import os
import re

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_engine import MLA, V, checkpoint, drain, hf_greedy
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams
from duplex_infer.quant import Fp8, Int4

PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def load(d, **kw):
    return Engine.load(str(d), EngineConfig(**{**dict(
        max_len=512, num_blocks=200, block_size=8, device="cpu", dtype=torch.float64), **kw}))


def weight_of(hf, name):
    """A view of a weight by its name in checkpoints; transformers keeps those of all experts in one tensor."""
    m = re.fullmatch(r"(.*experts)\.(\d+)\.(gate|up|down)_proj", name)
    if not m:
        return hf.get_submodule(name).weight.data
    experts = hf.get_submodule(m[1])
    if m[3] == "down":
        return experts.down_proj.data[int(m[2])]
    return experts.gate_up_proj.data[int(m[2])].chunk(2)[m[3] == "up"]


def make_adapter(hf, path, r, targets, seed):
    """Writes a random adapter; returns the model with it merged."""
    gen, merged, tensors = torch.Generator().manual_seed(seed), copy.deepcopy(hf), {}
    for i, layer in enumerate(merged.model.layers):
        for name in targets:
            try:
                w = weight_of(layer, name)
            except AttributeError:
                continue  # the first layers of a mixture of experts are dense
            a = torch.randn(r, w.shape[1], generator=gen) * 0.1
            b = torch.randn(w.shape[0], r, generator=gen) * 0.1
            w += (2 * r / r) * b.double() @ a.double()
            key = f"base_model.model.model.layers.{i}.{name}.lora_"
            tensors[key + "A.weight"], tensors[key + "B.weight"] = a, b
    path.mkdir()
    save_file(tensors, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 2 * r}))
    return merged


LATENT = tuple(f"self_attn.{x}_proj" for x in ("q_a", "q_b", "kv_b", "o")) + ("self_attn.kv_a_proj_with_mqa",) \
    + PROJECTIONS[4:] + tuple(f"mlp.shared_experts.{x}_proj" for x in ("gate", "up", "down"))


EXPERTS = tuple(f"mlp.experts.{e}.{x}_proj" for e in (0, 1, 2, 5) for x in ("gate", "up", "down"))


@pytest.mark.parametrize("ranks,by_expert", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("family,every,some", [
    ("qwen2", PROJECTIONS, PROJECTIONS[:3]), ("deepseek-v3", LATENT + EXPERTS, LATENT[1:3]),
    ("deepseek-v2-lite", ("self_attn.q_proj", *LATENT[2:]), LATENT[2:4]),
    ("qwen3-moe", PROJECTIONS + EXPERTS, PROJECTIONS[:3])])
def test_adapters_share_a_batch(tmp_path, ranks, by_expert, family, every, some):
    hf, d = checkpoint(family)
    models = {None: hf, "all": make_adapter(hf, tmp_path / "all", 4, every, 1),
              "attn": make_adapter(hf, tmp_path / "attn", 2, some, 2)}
    e = load(d, lora={k: str(tmp_path / k) for k in ("all", "attn")}, tensor_parallel=ranks, expert_parallel=by_expert)
    try:
        prompt = list(range(40))  # the same for all: cached keys must not leak between adapters
        for _ in range(2):
            for name in models:
                e.open(str(name), name)
                e.edit(str(name), Edit(append=prompt, generate=SamplingParams(max_tokens=12)))
            got = drain(e)
            answers = {str(name): hf_greedy(m, prompt, 12) for name, m in models.items()}
            assert got == answers and len({tuple(x) for x in answers.values()}) == 3
            for name in models:
                e.close(str(name))
        assert e.stats["prefix_hit_tokens"] == 3 * 32  # all from the second round
    finally:
        if ranks > 1:
            e.runner.close()


def test_an_adapter_may_change_only_some_projections(tmp_path):
    hf, d = checkpoint("qwen2")
    merged = make_adapter(hf, tmp_path / "a", 2, PROJECTIONS[:1] + PROJECTIONS[5:6], 1)
    e = load(d, lora={"a": str(tmp_path / "a")})
    e.open("x", "a")
    e.edit("x", Edit(append=list(range(20)), generate=SamplingParams(max_tokens=12)))
    assert drain(e)["x"] == hf_greedy(merged, list(range(20)), 12) != hf_greedy(hf, list(range(20)), 12)


@pytest.mark.parametrize("options", [{}, {"tensor_parallel": 2}, {"prefill_gpu": 1, "local_prefill": 16}, {"sleep": True}], ids=str)
@pytest.mark.parametrize("family,every", [("qwen2", PROJECTIONS), ("deepseek-v3", LATENT), ("glm4-moe", PROJECTIONS + LATENT[-3:]), ("phi3", ("self_attn.qkv_proj", "mlp.gate_up_proj"))])
def test_adapters_come_and_go(tmp_path, family, every, options):
    hf, d = checkpoint(family)
    models = {name: make_adapter(hf, tmp_path / name, r, every, i) for i, (name, r) in enumerate({"a": 2, "b": 3, "c": 1, "big": 5}.items())}
    models[None] = hf
    path, prompt = {k: str(tmp_path / str(k)) for k in models}, list(range(40))
    e = load(d, lora={"a": path["a"]}, lora_slots=1, lora_rank=3, **options)

    def ask(*names):
        for name in names:
            e.open(str(name), name)
            e.edit(str(name), Edit(append=prompt, generate=SamplingParams(max_tokens=10)))
        assert drain(e) == {str(name): hf_greedy(models[name], prompt, 10) for name in names}
        for name in names:
            e.close(str(name))

    try:
        ask(None, "a")
        e.open("live", "a")
        e.edit("live", Edit(append=prompt, generate=SamplingParams(max_tokens=30)))
        for _ in range(5):
            e.step()
        e.load_adapter("b", path["b"])  # in the middle of an answer
        assert drain(e)["live"][-10:] == hf_greedy(models["a"], prompt, 30)[-10:]
        ask(None, "a", "b")
        for name, why in (("b", "already"), ("big", "rank 5"), ("c", "no room")):
            with pytest.raises(ValueError, match=why):
                e.load_adapter(name, path[name])
        with pytest.raises(ValueError, match="still use"):
            e.unload_adapter("a")
        e.close("live")
        e.unload_adapter("a")
        with pytest.raises(ValueError, match="no adapter"):
            e.open("x", "a")
        e.load_adapter("c", path["c"])  # where a was: keys computed with that must not be used
        ask("c", None, "b")
        if options.get("sleep"):
            e.release()
            with pytest.raises(ValueError, match="released"):
                e.unload_adapter("c")
            e.restore()
            e.update_from_disk(d)  # adapters stay
            ask("c", None, "b")
    finally:
        e.shut_down()


def test_unsupported_adapters_are_refused(tmp_path):
    hf, d = checkpoint("qwen2")
    make_adapter(hf, tmp_path / "a", 2, PROJECTIONS[:1], 1)
    good = load_file(tmp_path / "a" / "adapter_model.safetensors")
    key = next(iter(good))
    for i, (bad, why) in enumerate((({k: v for k, v in good.items() if k != key}, "half"), ({**good, key: good[key][:, :5]}, "another model"),
                                    ({**good, "base_model.model.lm_head.lora_A.weight": torch.zeros(2, 48)}, "not supported"))):
        (tmp_path / str(i)).mkdir()
        save_file({k: v.contiguous() for k, v in bad.items()}, tmp_path / str(i) / "adapter_model.safetensors")
        (tmp_path / str(i) / "adapter_config.json").write_text((tmp_path / "a" / "adapter_config.json").read_text())
        with pytest.raises(ValueError, match=why):
            load(d, lora={"a": str(tmp_path / str(i))})
    e = load(d)
    with pytest.raises(ValueError, match="max-loaded-loras"):
        e.load_adapter("a", str(tmp_path / "a"))


def test_quantization_error_is_half_a_step():
    w = torch.randn(24, 256)
    q = Int4.quantize(w)
    back = (q.q.unflatten(1, (-1, q.group)).float() - 8) * q.scale[..., None] + q.shift[..., None]
    assert ((back.flatten(1) - w).abs() <= q.scale.repeat_interleave(q.group, 1) / 2 + 1e-5).all()


def awq(w, group):
    """What AutoAWQ stores for a weight, and the weight that stands for."""
    x = w.unflatten(1, (-1, group))
    low, high = x.amin(-1).clamp(max=0), x.amax(-1).clamp(min=0)
    scale = ((high - low) / 15).float().double()
    zero = (-low / scale).round().clamp(0, 15)
    q = ((x / scale[..., None]).round() + zero[..., None]).clamp(0, 15)

    def pack(digits):  # [rows, outputs]
        words = torch.zeros(len(digits), digits.shape[1] // 8, dtype=torch.int64)
        for i, place in enumerate([0, 2, 4, 6, 1, 3, 5, 7]):
            words |= digits[:, place::8].long() << 4 * i
        return torch.where(words >= 1 << 31, words - (1 << 32), words).int()

    stored = {"qweight": pack(q.flatten(1).T), "qzeros": pack(zero.T), "scales": scale.T.float().contiguous()}
    return stored, ((q - zero[..., None]) * scale[..., None]).flatten(1)


def gptq(w, group):
    """The same for AutoGPTQ."""
    stored, w = awq(w, group)
    scale = stored["scales"]
    q = (w.T / scale.double().repeat_interleave(group, 0)).round()  # still without the zero point
    zero = (-q.unflatten(0, (-1, group)).amin(1)).clamp(1, 15)
    q = (q + zero.repeat_interleave(group, 0)).clamp(0, 15)

    def pack(digits):  # the last dimension becomes words
        words = (digits.long().unflatten(-1, (-1, 8)) << torch.arange(0, 32, 4)).sum(-1)
        return torch.where(words >= 1 << 31, words - (1 << 32), words).int().contiguous()

    stored = {"qweight": pack(q.T).T.contiguous(), "qzeros": pack(zero - 1), "scales": scale,
              "g_idx": (torch.arange(len(q)) // group).int()}
    return stored, ((q - zero.repeat_interleave(group, 0)) * scale.double().repeat_interleave(group, 0)).T


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("method,family", [("awq", "qwen2"), ("gptq", "qwen2"), ("awq", "deepseek-v3"), ("gptq", "deepseek-v3")])
def test_4_bit_checkpoint(tmp_path, method, family, ranks):
    if family == "qwen2":
        hf, d = checkpoint("qwen2")
        hf = copy.deepcopy(hf)
    else:
        torch.manual_seed(3)
        hf = DeepseekV3ForCausalLM(DeepseekV3Config(**{
            **MLA, "moe_intermediate_size": 64, "v_head_dim": 16, "intermediate_size": 160}, q_lora_rank=24)).double().eval()
        hf.config._experts_implementation, d = "eager", tmp_path / "dense"
        hf.save_pretrained(d)
    tensors = load_file(f"{d}/model.safetensors")
    names = [k[:-7] for k in tensors if k.endswith("_proj.weight") or k.endswith("_mqa.weight")]
    for full in names:
        stored, w = {"awq": awq, "gptq": gptq}[method](tensors.pop(f"{full}.weight").double(), 8)
        weight_of(hf, full)[:] = w
        tensors |= {f"{full}.{k}": v for k, v in stored.items()}
    save_file(tensors, tmp_path / "model.safetensors")
    config = json.load(open(f"{d}/config.json"))
    config["quantization_config"] = {"quant_method": method, "bits": 4, "group_size": 8}
    (tmp_path / "config.json").write_text(json.dumps(config))
    e = load(tmp_path, tensor_parallel=ranks)
    try:
        for i in range(3):
            e.open(str(i))
            e.edit(str(i), Edit(append=[(i * 31 + j * 7) % V for j in range(20)], generate=SamplingParams(max_tokens=15)))
        got = drain(e)
        for i in range(3):
            assert got[str(i)] == hf_greedy(hf, [(i * 31 + j * 7) % V for j in range(20)], 15)
    finally:
        if ranks > 1:
            e.runner.close()


@pytest.fixture(scope="module")
def fp8_model(tmp_path_factory):
    """A checkpoint in DeepSeek-V3's own format, and the model it stands for."""
    torch.manual_seed(2)
    hf = DeepseekV3ForCausalLM(DeepseekV3Config(**{
        **MLA, "hidden_size": 192, "moe_intermediate_size": 128, "intermediate_size": 160}, q_lora_rank=20)).double().eval()
    hf.config._experts_implementation = "eager"
    d = tmp_path_factory.mktemp("fp8")
    hf.save_pretrained(d)
    tensors = load_file(d / "model.safetensors")
    for name in [k for k in tensors if "_proj" in k]:
        w = tensors[name].float()
        blocks = [[b.abs().max() / 448 for b in row.split(128, 1)] for row in w.split(128)]
        scale = torch.tensor(blocks)
        spread = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[:w.shape[0], :w.shape[1]]
        tensors[name] = (w / spread).to(torch.float8_e4m3fn)
        tensors[name + "_scale_inv"] = scale
    config = json.load(open(d / "config.json"))
    plain = {k: v.float() * tensors[k + "_scale_inv"].repeat_interleave(128, 0).repeat_interleave(128, 1)[
        :v.shape[0], :v.shape[1]] if k + "_scale_inv" in tensors else v
        for k, v in tensors.items() if not k.endswith("_scale_inv")}
    save_file({k: v.contiguous() for k, v in plain.items()}, d / "model.safetensors")
    reference = DeepseekV3ForCausalLM.from_pretrained(d, dtype=torch.float64).eval()
    reference.config._experts_implementation = "eager"
    save_file(tensors, d / "model.safetensors")
    config["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}
    (d / "config.json").write_text(json.dumps(config))
    return reference, d


@pytest.mark.parametrize("ranks,by_expert", [(1, False), (2, False), (2, True)])
def test_fp8_checkpoint(fp8_model, ranks, by_expert):
    hf, d = fp8_model
    e = load(d, tensor_parallel=ranks, expert_parallel=by_expert)
    try:
        experts = e.runner.model.layers[-1]["experts_down"]
        assert isinstance(experts, Fp8) and experts.q.dtype == torch.uint8 and experts.shape == (
            (4, 128, 192) if by_expert else (8, 128 // ranks, 192))
        for i in range(3):
            e.open(str(i))
            e.edit(str(i), Edit(append=[(i * 31 + j * 7) % V for j in range(20)], generate=SamplingParams(max_tokens=15)))
        got = drain(e)
        for i in range(3):
            assert got[str(i)] == hf_greedy(hf, [(i * 31 + j * 7) % V for j in range(20)], 15)
    finally:
        if ranks > 1:
            e.runner.close()


@pytest.mark.parametrize("side,rank,world,want", [
    (None, 1, 2, slice(None)), (0, 0, 1, slice(None)), (0, 1, 2, slice(4, 7)), (0, 3, 4, slice(6, 7)), (1, 1, 2, slice(None))])
def test_reads_ahead_what_a_rank_needs(tmp_path, monkeypatch, side, rank, world, want):
    from duplex_infer import model

    names = [f"model.layers.0.mlp.experts.{e}.up_proj.weight" for e in range(3)]
    tensors = {name: torch.randn(7, 6) for name in names}
    scales = {name + "_scale_inv": torch.randn(2, 2) for name in names[:2]}
    save_file(tensors | scales | {"other": torch.randn(9)}, tmp_path / "model.safetensors")
    pread, seen = os.pread, []
    monkeypatch.setattr(model, "PIECE", 20)
    monkeypatch.setattr(model.os, "pread", lambda fd, n, at: seen.append((at, pread(fd, n, at))) or seen[-1][1])
    model.Checkpoint(str(tmp_path)).soon({name: side for name in [*names, "missing"]}, rank, world)
    start = {name: x[0] for name, x in model.places(str(tmp_path / "model.safetensors")).items()}
    expected = {start[name] + want.indices(7)[0] * 24 + i: b for name, t in tensors.items() for i, b in enumerate(t[want].numpy().tobytes())}
    expected |= {start[name] + i: b for name, t in scales.items() for i, b in enumerate(t.numpy().tobytes())}
    assert {at + i: b for at, piece in seen for i, b in enumerate(piece)} == expected
    assert sum(len(piece) for _, piece in seen) == len(expected)  # nothing twice


def test_fp8_rounding():
    w = torch.randn(200, 130) * torch.logspace(-3, 3, 200)[:, None]
    q = Fp8.quantize(w)
    assert ((q.dense() - w).abs() <= w.abs() / 16 + q._spread(q.scale, w.shape) * 2 ** -10).all()
    assert torch.equal(torch.cat([x.dense() for x in Fp8.quantize(w[:128]).chunk(2, 0)]), Fp8.quantize(w[:128]).dense())
    with pytest.raises(ValueError, match="cannot split"):
        q.chunk(2, 0)
