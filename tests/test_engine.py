import contextlib
import functools
import json
import multiprocessing as mp
import random
import socket
import tempfile
import threading
import time
from collections import Counter

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM, DeepseekV3Config, DeepseekV3ForCausalLM
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, GptOssConfig, GptOssForCausalLM, MiniMaxM2Config, MiniMaxM2ForCausalLM
from transformers import Glm4Config, Glm4ForCausalLM, Glm4MoeConfig, Glm4MoeForCausalLM
from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM, Phi3Config, Phi3ForCausalLM, Qwen2Config, Qwen2ForCausalLM
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM, Qwen3NextConfig, Qwen3NextForCausalLM
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams
from duplex_infer.engine import EngineLoop
from duplex_infer.kv import BlockPool

V = 200
KW = dict(vocab_size=V, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
MLA = dict(KW, num_key_value_heads=4, num_hidden_layers=3, kv_lora_rank=16, qk_rope_head_dim=8,
           qk_nope_head_dim=12, v_head_dim=10, moe_intermediate_size=24, n_routed_experts=8,
           num_experts_per_tok=3, n_shared_experts=2, first_k_dense_replace=1, n_group=4, topk_group=2)
YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64, "rope_theta": 10000.0}
LLAMA3 = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
          "original_max_position_embeddings": 64, "rope_theta": 10000.0}
FAMILIES = {
    "qwen2": lambda: Qwen2ForCausalLM(Qwen2Config(**KW)),
    "qwen3": lambda: Qwen3ForCausalLM(Qwen3Config(**KW, head_dim=16)),
    "qwen3-yarn": lambda: Qwen3ForCausalLM(Qwen3Config(**KW, head_dim=16, rope_parameters=dict(YARN))),
    "qwen3-moe": lambda: Qwen3MoeForCausalLM(Qwen3MoeConfig(
        **{**KW, "num_hidden_layers": 4}, head_dim=16, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=24,
        norm_topk_prob=True, mlp_only_layers=[1])),
    "mistral": lambda: MistralForCausalLM(MistralConfig(**KW, head_dim=16, sliding_window=20)),
    "phi3": lambda: Phi3ForCausalLM(Phi3Config(**KW, pad_token_id=0, partial_rotary_factor=0.5)),
    "glm4": lambda: Glm4ForCausalLM(Glm4Config(**KW, head_dim=16, attention_bias=True, pad_token_id=0)),
    "glm4-moe": lambda: Glm4MoeForCausalLM(Glm4MoeConfig(
        **{**KW, "num_hidden_layers": 3}, head_dim=16, moe_intermediate_size=24, n_routed_experts=8, num_experts_per_tok=3, n_shared_experts=1,
        first_k_dense_replace=1, attention_bias=True, use_qk_norm=True)),
    "gemma3": lambda: Gemma3ForCausalLM(Gemma3TextConfig(
        **{**KW, "num_hidden_layers": 4}, head_dim=16, sliding_window=12, query_pre_attn_scalar=24,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
        rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                         "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1000000.0}})),
    "minimax-m2": lambda: MiniMaxM2ForCausalLM(MiniMaxM2Config(
        **KW, head_dim=16, num_local_experts=8, num_experts_per_tok=3, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5})),
    "gpt-oss": lambda: GptOssForCausalLM(GptOssConfig(**KW, head_dim=16, num_local_experts=8, num_experts_per_tok=3, sliding_window=12, rope_parameters={
        "rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0, "truncate": False, "original_max_position_embeddings": 64, "rope_theta": 150000.0})),
    "qwen2-moe": lambda: Qwen2MoeForCausalLM(Qwen2MoeConfig(
        **KW, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=24, shared_expert_intermediate_size=40, norm_topk_prob=False)),
    "qwen3-next": lambda: Qwen3NextForCausalLM(Qwen3NextConfig(
        **{**KW, "num_hidden_layers": 4}, head_dim=16, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=24, shared_expert_intermediate_size=24,
        linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=8, linear_value_head_dim=8, mlp_only_layers=[1],
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25})),
    "llama3": lambda: LlamaForCausalLM(LlamaConfig(**KW, rope_parameters=dict(LLAMA3))),
    "deepseek-v2-lite": lambda: DeepseekV2ForCausalLM(DeepseekV2Config(
        **MLA, q_lora_rank=None, topk_method="greedy", routed_scaling_factor=1.0,
        rope_parameters=dict(YARN, mscale=0.707, mscale_all_dim=0.707))),
    "deepseek-v2": lambda: DeepseekV2ForCausalLM(DeepseekV2Config(
        **MLA, q_lora_rank=20, topk_method="group_limited_greedy", routed_scaling_factor=16.0)),
    "deepseek-v3": lambda: DeepseekV3ForCausalLM(DeepseekV3Config(
        **MLA, q_lora_rank=20, norm_topk_prob=True, routed_scaling_factor=2.5,
        rope_parameters=dict(YARN, mscale=1.0, mscale_all_dim=1.0))),
}
_saved: dict = {}


def checkpoint(family):
    """Random model saved in the released checkpoint layout, plus the reference model."""
    if family not in _saved:
        torch.manual_seed(1)
        hf = FAMILIES[family]().double().eval()
        hf.config._experts_implementation = "eager"  # the fast path has no float64 kernel
        for name, b in hf.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.data.uniform_(-0.1, 0.1)
        for name, p in hf.named_parameters():  # leave no parameter at its zero initial value
            if not p.data.any():
                p.data.normal_(0, 0.05)
        d = tempfile.mkdtemp()
        hf.save_pretrained(d)
        _saved[family] = hf, d
    return _saved[family]


def make(family="qwen2", **cfg):
    hf, d = checkpoint(family)
    # The memory is for the states of recurrent layers: by default each rank would take 4 GB for them.
    kw = dict(max_len=512, num_blocks=200, block_size=8, device="cpu", dtype=torch.float64, kv_memory_gb=0.25)
    return hf, Engine.load(d, EngineConfig(**{**kw, **cfg}))


def hf_greedy(hf, tokens, n):
    ids = list(tokens)
    with torch.no_grad():
        for _ in range(n):
            ids.append(int(hf(torch.tensor([ids]), use_cache=False).logits[0, -1].argmax()))
    return ids[len(tokens):]


def drain(engine, limit=5000, until=lambda: False):
    out = {}
    for _ in range(limit):
        if not engine.has_work or until():
            return out
        events = engine.step()
        if not events and (engine.away or engine.fetching):
            time.sleep(0.002)  # another machine is computing, or the disk is read
        for ev in events:
            assert ev.token is not None, ev
            out.setdefault(ev.sid, []).append(ev.token)
    raise AssertionError("engine did not converge")


def host_gb(slots):
    """Host memory for that many blocks of the qwen2 model above: 2 layers, 8 tokens, keys and values of 2 heads with 12 float64."""
    return slots * 2 * 8 * 2 * 2 * 12 * 8 / 2**30


def check_pool(engine):
    """Every block is free, cached, or referenced exactly as often as sessions use it."""
    pool, used = engine.pool, {}
    for s in engine.sessions.values():
        assert len(s.blocks) * engine.cfg.block_size >= s.kv_len
        for b in s.blocks:
            used[b] = used.get(b, 0) + 1
    assert 0 not in used
    for b in range(1, pool.num_blocks):
        assert pool.ref[b] == used.get(b, 0)
        assert (b in pool.free) + (b in pool.lru) + (b in used) == 1
    assert {h: b for b, h in pool.hash_of.items()} == pool.by_hash
    if cells := engine.cells:
        used = Counter(c for s in engine.sessions.values() for c in (s.cell, *s.kept.values()) if c)
        for c in range(1, cells.num_blocks):
            assert cells.ref[c] == used[c] and (c in cells.free) + (c in cells.lru) + (c in used) == 1
        assert not engine.runner.model.states.memory[:, 0].any() and {h: b for b, h in cells.hash_of.items()} == cells.by_hash


@pytest.mark.parametrize("family", FAMILIES)
def test_batched_generation_matches_transformers(family):
    hf, e = make(family, prefill_budget=16)
    rng = random.Random(0)
    prompts = {f"s{i}": [rng.randrange(V) for _ in range(rng.randrange(1, 70))] for i in range(5)}
    for sid, p in prompts.items():
        e.open(sid)
        e.edit(sid, Edit(append=p, generate=SamplingParams(max_tokens=9)))
    out = drain(e)
    for sid, p in prompts.items():
        assert out[sid] == hf_greedy(hf, p, 9)
    check_pool(e)


@pytest.mark.parametrize("speculative,prefill_gpu", [(0, 0), (6, 0), (0, 1), (6, 1), (0, 2)])
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("num_blocks,host,disk", [(200, 0, False), (14, 0, False), (14, 5, False), (14, 100, False), (14, 5, True)])  # roomy / constant eviction and preemption
def test_random_edits_leave_no_trace_in_kv(seed, num_blocks, host, disk, speculative, prefill_gpu, monkeypatch, tmp_path, family="qwen2", states=None):
    """Whatever edits happened, each token equals greedy decoding of the final log."""
    hf, e = make(family, num_blocks=num_blocks, num_states=states, prefill_budget=24, speculative=speculative, prefill_gpu=prefill_gpu, local_prefill=4,
                 host_kv_gb=host_gb(host), disk_kv=str(tmp_path) if disk else None, disk_kv_gb=host_gb(30))
    assert e.runner.host_slots == host
    e.FAR = 8
    rng, ranks = random.Random(seed), random.Random(seed)
    if prefill_gpu:  # results arrive now or a few steps later, and are not on the first GPU before
        def slow(helper, deliver, blocks):
            for pool in e.runner.model.pools:
                pool[:, blocks] = 1e3
            helper.runner.model.pools[0][:, [b for b in range(num_blocks) if not e.pool.ref[b]]] = 1e3
            left, finish = rng.randrange(4), deliver(blocks)

            def arrived(wait):
                nonlocal left
                left -= 1
                if left == -1 or wait and left >= 0:
                    left = -1
                    finish(True)
                return left < 0

            return arrived

        for helper in e.prefillers:
            monkeypatch.setattr(helper, "deliver", functools.partial(slow, helper, helper.deliver))

    def guess(s, most):
        """Partly right, wherever it goes wrong."""
        right = hf_greedy(hf, s.tokens, max(0, min(most, rng.randrange(5))))
        return (right + [rng.randrange(V) for _ in range(rng.randrange(3))])[:max(0, most)]

    monkeypatch.setattr("duplex_infer.engine.Session.continuation", guess)
    shared = [rng.randrange(V) for _ in range(20)]
    stops = tuple(rng.sample(range(V), V // 5))  # ends many answers with the next step under way
    finished = 0
    sids = [f"s{i}" for i in range(4)]
    for sid in sids:
        e.open(sid)
        e.edit(sid, Edit(append=list(shared)))
    for _ in range(60):
        s = e.sessions[rng.choice(sids)]
        keep = rng.randrange(len(s.tokens) + 1) if rng.random() < 0.4 else None
        base = len(s.tokens) if keep is None else keep
        n = rng.randrange(1, 12) if base < 60 else 0
        go = rng.choice([None, False, SamplingParams(max_tokens=rng.randrange(1, 12), stop_ids=stops, priority=ranks.randrange(3))])
        if keep == 0 and n == 0:
            n = 1
        before = list(s.tokens)
        landed = e.edit(s.sid, Edit(keep=keep, append=[rng.randrange(V) for _ in range(n)], generate=go))
        for ev in landed:
            if ev.sid == s.sid:
                assert ev.token == hf_greedy(hf, before, 1)[0]
                before.append(ev.token)
        for _ in range(rng.randrange(4)):
            before = {x.sid: list(x.tokens) for x in e.sessions.values()}
            for ev in e.step():
                assert ev.token == hf_greedy(hf, before[ev.sid], 1)[0]
                before[ev.sid].append(ev.token)
                assert (ev.finish == "stop") == (ev.token in stops)
                finished += ev.finish == "stop"
            check_pool(e)
    drain(e)
    assert finished
    if speculative:
        assert 0 < e.stats["confirmed_tokens"] < e.stats["guessed_tokens"]
    if prefill_gpu:
        assert e.stats["delegated_tokens"] > 50
    if num_blocks == 14:
        assert e.stats["evictions"] + e.stats["preemptions"] > 0
    assert host or not e.stats["host_hit_tokens"]
    if disk:
        assert e.stats["disk_saved_blocks"]
    for sid in sids:
        e.close(sid)
    check_pool(e)
    assert e.pool.available == num_blocks - 1


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("num_blocks,states", [(200, 100), (200, 8), (14, 100), (14, 8)])
def test_random_edits_with_states(seed, num_blocks, states, monkeypatch, tmp_path):
    test_random_edits_leave_no_trace_in_kv(seed, num_blocks, 0, False, 0, 0, monkeypatch, tmp_path, "qwen3-next", states)


def test_states_are_found_again():
    """An answer that is cut short costs what follows the last state that was kept, and so does a known start."""
    hf, e = make("qwen3-next", num_states=30)
    prompt = [(7 * i) % V for i in range(100)]
    e.open("a")
    e.edit("a", Edit(append=prompt, generate=SamplingParams(max_tokens=50)))
    drain(e)
    before = e.stats["prefill_tokens"]
    e.edit("a", Edit(keep=135, append=[1, 2], generate=SamplingParams(max_tokens=4)))
    assert e.sessions["a"].kv_len == 128
    said = e.sessions["a"].tokens[:]
    assert drain(e)["a"] == hf_greedy(hf, said, 4) and e.stats["prefill_tokens"] - before <= 9
    e.open("b")
    e.edit("b", Edit(append=prompt[:98] + [3], generate=SamplingParams(max_tokens=4)))
    assert drain(e)["b"] == hf_greedy(hf, prompt[:98] + [3], 4) and e.sessions["b"].cached == 96
    check_pool(e)
    with pytest.raises(ValueError, match="recurrent"):
        make("qwen3-next", speculative=2)


@pytest.mark.parametrize("family,ranks", [("qwen2", 2), ("qwen3-moe", 2), ("deepseek-v3", 2), ("minimax-m2", 2), ("gpt-oss", 2), ("qwen3-next", 2),
                                          ("qwen2", 4), ("qwen3-next", 4)])  # there are only two heads of keys
def test_ranks_match_transformers(family, ranks):
    hf, e = make(family, tensor_parallel=ranks)
    try:
        prompts = {"a": list(range(1, 30)), "b": [7, 8, 9]}
        for sid, p in prompts.items():
            e.open(sid)
            e.edit(sid, Edit(append=p, generate=SamplingParams(max_tokens=6)))
        out = drain(e)
        for sid, p in prompts.items():
            assert out[sid] == hf_greedy(hf, p, 6)
    finally:
        e.runner.close()


def free_ports() -> int:
    """The first of two in a row, out of the range from which the system picks ports for others."""
    while True:
        port = random.SystemRandom().randrange(20000, 30000)
        with socket.socket() as a, socket.socket() as b, contextlib.suppress(OSError):
            a.bind(("127.0.0.1", port))
            b.bind(("127.0.0.1", port + 1))
            return port


def test_strangers_do_not_disturb_the_start():
    from duplex_infer.parallel import _accept, _connect

    port, links = free_ports(), []
    waiting = threading.Thread(target=lambda: links.extend(_accept(EngineConfig(master=f"127.0.0.1:{port}"), 2, 7)))
    waiting.start()
    second = _connect(("127.0.0.1", port + 1), 2)
    for greeting in (b"", b"GET / HTTP/1.1\r\nHost: somewhere\r\n\r\n", b"\xff" * 4):
        with socket.create_connection(("127.0.0.1", port + 1)) as s:
            s.sendall(greeting)
    first = _connect(("127.0.0.1", port + 1), 1)
    waiting.join(20)
    assert first.recv() == second.recv() == 7
    for i, link in enumerate(links):
        link.send(i)
    assert (first.recv(), second.recv()) == (0, 1)


@pytest.mark.parametrize("family", ["qwen2", "qwen3-moe", "deepseek-v3"])
@pytest.mark.parametrize("cfg", [dict(tensor_parallel=2), dict(prefill_gpu=1, local_prefill=4),
                                 dict(prefill_gpu=2, local_prefill=4, nodes=3, prefill_budget=20),
                                 dict(prefill_gpu=1, local_prefill=4, tensor_parallel=2),
                                 dict(prefill_gpu=1, local_prefill=4, tensor_parallel=2, nodes=1),
                                 dict(prefill_gpu=2, local_prefill=4, tensor_parallel=2, nodes=1, prefill_budget=20),
                                 dict(prefill_gpu=2, local_prefill=4, prefill_size=2, nodes=1, prefill_budget=20),
                                 dict(prefill_gpu=1, local_prefill=4, tensor_parallel=2, prefill_size=1, nodes=1),
                                 dict(prefill_gpu=2, local_prefill=4, tensor_parallel=2, prefill_size=1, nodes=2),
                                 dict(prefill_gpu=1, local_prefill=4, tensor_parallel=2, answer_nodes=2, nodes=3)])
def test_other_gpus_and_machines(cfg, family):
    from duplex_infer.parallel import serve_node

    port = free_ports()
    hf, d = checkpoint(family)
    cfg = dict(dict(nodes=2), **cfg, max_len=512, num_blocks=60, block_size=8, device="cpu", dtype=torch.float64,
               master=f"127.0.0.1:{port}")
    others = [threading.Thread(target=serve_node, args=(d, EngineConfig(**cfg, node_rank=1 + i)))
              for i in range(cfg["nodes"] - 1)]
    for other in others:
        other.start()  # may come first; it waits
    e = Engine.load(d, EngineConfig(**cfg))
    try:
        for sid in "abc":
            e.open(sid)
        logs = {sid: [] for sid in "abc"}
        for turn in range(4):  # the KV made on one machine is of use on the other
            for i, sid in enumerate(logs):
                more = [(turn * 31 + i * 7 + j * j) % V for j in range(5 + 17 * ((turn + i) % 3))]
                keep = max(0, len(logs[sid]) - 3 * i)
                logs[sid] = logs[sid][:keep] + more
                e.edit(sid, Edit(keep=keep, append=more, generate=SamplingParams(max_tokens=6)))
            got = drain(e)
            for sid, log in logs.items():
                assert got[sid] == hf_greedy(hf, log, 6)
                log += got[sid]
        assert not e.cfg.prefill_gpu or e.stats["delegated_tokens"] > 100
    finally:
        e.shut_down()
    for other in others:
        other.join(20)
        assert not other.is_alive()


@pytest.mark.parametrize("ranks", [1, 2])
def test_idle_sessions_come_back_from_host_memory(ranks):
    hf, e = make(num_blocks=30, tensor_parallel=ranks, host_kv_gb=host_gb(120) / ranks)
    try:
        logs = {str(i): [(i * 37 + j * j) % V for j in range(100)] for i in range(6)}  # two fit on the GPU
        for sid in logs:
            e.open(sid)
        for turn in range(3):
            for sid, log in logs.items():
                more = [] if not turn else [turn, 5, 6]
                log += more
                e.edit(sid, Edit(append=more if turn else log, generate=SamplingParams(max_tokens=6)))
                log += drain(e)[sid]
                assert log[-6:] == hf_greedy(hf, log[:-6], 6)
            read, e.stats["prefill_tokens"] = e.stats["prefill_tokens"], 0
        assert read < 6 * 20  # the last turn: all but the new words and an incomplete block
        assert e.stats["host_hit_tokens"] > 1000
        check_pool(e)
    finally:
        e.shut_down() if ranks > 1 else None


def test_listening_goes_on_when_memory_is_full():
    hf, e = make(num_blocks=41, host_kv_gb=host_gb(200))  # 320 tokens
    e.WORTH = 32
    logs = {str(i): [(i * 37 + j * j) % V for j in range(100)] for i in range(5)}
    for sid, log in logs.items():
        e.open(sid)
        e.edit(sid, Edit(append=log))
        drain(e)
        assert e.sessions[sid].pending <= 1  # read, though only three fit
    evictions = e.stats["evictions"]
    for i in range(8):  # few words are not worth fetching what is away; with the 4 left over from a block, 32 are
        logs["0"] += (more := [i, 7, 8, 9])
        e.edit("0", Edit(append=more))
        drain(e)
        assert (e.sessions["0"].pending <= 1) == (i >= 6) and (e.stats["evictions"] > evictions) == (i >= 6)
    for sid, log in logs.items():
        e.edit(sid, Edit(generate=SamplingParams(max_tokens=4)))
    assert drain(e) == {sid: hf_greedy(hf, log, 4) for sid, log in logs.items()}
    check_pool(e)


@pytest.mark.parametrize("host", [0, 400])
def test_too_many_answers_at_once(host, monkeypatch):
    monkeypatch.setattr("duplex_infer.engine.time", type("Clock", (), dict(vars(time), monotonic=staticmethod(lambda: 5.0)))())
    hf, e = make(num_blocks=41, host_kv_gb=host_gb(host))
    prompts = {str(i): [(i * 31 + j * j) % V for j in range(80)] for i in range(8)}  # three fit
    for sid, p in prompts.items():  # all at the same time
        e.open(sid)
        e.edit(sid, Edit(append=p, generate=SamplingParams(max_tokens=70)))
    out, ended, started_before_any_end = {}, 0, 0
    while e.has_work:
        for ev in e.step():
            assert ev.token is not None
            started_before_any_end += ev.sid not in out and not ended
            out.setdefault(ev.sid, []).append(ev.token)
            ended += bool(ev.finish)
    assert out == {sid: hf_greedy(hf, p, 70) for sid, p in prompts.items()}
    if host:  # they take turns, of 32 tokens, and nothing goes to and fro in between
        assert started_before_any_end == 8 and e.stats["preemptions"] <= 8 * 3 and e.stats["prefill_tokens"] < 8 * 80 + 24 * 8
    else:
        assert started_before_any_end < 8 and e.stats["preemptions"] <= 8
    check_pool(e)


def test_large_moe_batch_uses_dynamic_dispatch():
    hf, e = make("deepseek-v3")
    n = e.runner.model.ops.moe_graph_limit + 4
    for i in range(n):
        e.open(str(i))
        e.edit(str(i), Edit(append=[i + 1] * (i % 5 + 1), generate=SamplingParams(max_tokens=3)))
    out = drain(e)
    for i in range(0, n, 5):
        assert out[str(i)] == hf_greedy(hf, [i + 1] * (i % 5 + 1), 3)


def test_splice_while_generating_keeps_decoding():
    hf, e = make()
    e.open("a")
    e.edit("a", Edit(append=[1, 2, 3], generate=SamplingParams(max_tokens=50), tag="r1"))
    first = [ev for _ in range(5) for ev in e.step()]
    first += e.edit("a", Edit(append=[7, 8, 9]))  # delivers the token that was in flight
    log = list(e.sessions["a"].tokens)
    assert len(first) == 5 and log == [1, 2, 3] + [ev.token for ev in first] + [7, 8, 9]
    e.step()  # the very next step already answers with the new input in context
    assert e.step()[0].token == hf_greedy(hf, log, 1)[0]


def test_decoding_continues_during_long_prefill():
    _, e = make(prefill_budget=16)
    e.open("talker")
    e.edit("talker", Edit(append=[1], generate=SamplingParams(max_tokens=100)))
    e.step()
    e.open("reader")
    e.edit("reader", Edit(append=[5] * 160, generate=SamplingParams(max_tokens=1)))
    for _ in range(9):
        assert [ev.sid for ev in e.step()] == ["talker"]


def test_prefill_grows_with_the_number_waiting():
    _, e = make(prefill_budget=16, max_prefill=64, waves=0)

    def admit(sids):
        for sid in sids:
            e.open(sid)
            e.edit(sid, Edit(append=[len(e.sessions)] * 16, generate=SamplingParams(max_tokens=50)))
        before = e.stats["prefill_tokens"]
        e.step()
        return e.stats["prefill_tokens"] - before

    assert admit("abcdefgh") == 64  # nobody is listening yet: bounded by max_prefill only
    drain(e, until=lambda: e.stats["prefill_tokens"] >= 128)
    assert admit("x") == 16  # one more against eight listening
    drain(e, until=lambda: not any(s.pending > 1 for s in e.sessions.values()))
    assert admit("ijk") == 48


def test_many_at_once_are_read_in_few_steps():
    _, e = make(prefill_budget=16)

    def steps(sids, n):
        for sid in sids:
            e.open(sid)
            e.edit(sid, Edit(append=[len(e.sessions)] * n, generate=SamplingParams(max_tokens=100)))
        read = []
        while any(s.pending > 1 for s in e.sessions.values()):
            before = e.stats["prefill_tokens"]
            e.step()
            read.append(e.stats["prefill_tokens"] - before)
        return read

    assert steps("abcdefghijkl", 24) == [96, 96, 96]
    assert steps("m", 48) == [16, 16, 16], "one more does not hold up the others for long"
    e.step()
    assert steps("nopq", 24) == [32, 32, 32], "not in small steps once fewer than a quarter wait"
    assert e.wave == 0 or not e.step() or e.wave == 0


def test_shared_prefix_is_computed_once():
    _, e = make()
    prefix = list(range(80))
    e.open("a")
    e.edit("a", Edit(append=prefix + [1]))
    drain(e)
    before = e.stats["prefill_tokens"]
    e.open("b")
    e.edit("b", Edit(append=prefix + [2, 3]))
    drain(e)
    assert e.stats["prefill_tokens"] - before == 2


def test_overflow_is_rejected_and_log_unchanged():
    _, e = make(max_len=32)
    e.open("a")
    e.edit("a", Edit(append=[1] * 10))
    events = e.edit("a", Edit(append=[2] * 30, generate=SamplingParams()))
    assert events[0].finish.startswith("error") and e.sessions["a"].tokens == [1] * 10


@pytest.mark.parametrize("prefill_gpu", [0, 1])
@pytest.mark.parametrize("priority,order", [(0, "abcd"), (5, "adbc")])
def test_priority_goes_first(priority, order, prefill_gpu):
    hf, e = make(num_blocks=21, prefill_gpu=prefill_gpu, local_prefill=4)  # 160 tokens
    prompts = {sid: [(i * 31 + j * j) % V for j in range(60)] for i, sid in enumerate("abcd")}

    def ask(sid, priority):
        e.open(sid)
        e.edit(sid, Edit(append=prompts[sid], generate=SamplingParams(max_tokens=15, priority=priority)))
    done, got = [], {}

    def run(steps):
        for _ in range(steps):
            if not e.has_work:
                return
            for ev in e.step():
                got.setdefault(ev.sid, []).append(ev.token)
                done.extend([ev.sid] if ev.finish else [])
    ask("a", 0)
    ask("b", 0)
    run(6)
    assert not done and got["a"] and got["b"]  # both speak, and there is no room for a third
    ask("c", 0)
    ask("d", priority)  # if it matters more, one of them makes way, which is b
    run(400)
    assert "".join(done) == order and bool(e.stats["preemptions"]) == bool(priority)
    assert got == {sid: hf_greedy(hf, p, 15) for sid, p in prompts.items()}  # those who made way lost nothing
    check_pool(e)


def test_request_larger_than_memory_is_shed_not_spun():
    _, e = make(num_blocks=5)
    e.open("a")
    e.edit("a", Edit(append=[1] * 100, generate=SamplingParams(max_tokens=2)))
    events = []
    for _ in range(20):
        events += e.step()
    assert [ev.finish for ev in events] == ["overloaded"] and not e.sessions["a"].params


def test_idle_loop_batches_all_waiting_commands():
    """Commands queued while the engine was idle share one step rather than taking one each."""
    _, e = make(prefill_budget=1024)
    commands, tx = mp.Pipe(duplex=False)
    rx, events = mp.Pipe(duplex=False)
    for i in range(20):
        tx.send([("open", str(i)), ("edit", str(i), Edit(append=[i + 1] * 5))])
    tx.send([("stats", 0)])
    loop = threading.Thread(target=EngineLoop(e, commands, events).run, daemon=True)
    loop.start()
    rx.recv()
    while e.has_work:
        time.sleep(0.01)
    tx.send([("shutdown",)])
    loop.join(10)
    assert e.stats["prefill_tokens"] == 100 and e.stats["steps"] == 1


def test_large_commands_do_not_wait_for_a_step(monkeypatch):
    """An image does not fit into a pipe; whoever sends it is not held up by what the engine is doing."""
    _, e = make()
    commands, tx = mp.Pipe(duplex=False)
    rx, events = mp.Pipe(duplex=False)
    busy, go_on, step = threading.Event(), threading.Event(), e.step
    monkeypatch.setattr(e, "step", lambda: (busy.set(), go_on.wait(20), step())[2])
    loop = threading.Thread(target=EngineLoop(e, commands, events).run, daemon=True)
    loop.start()
    tx.send([("open", "a"), ("edit", "a", Edit(append=[1, 2, 3], generate=SamplingParams(max_tokens=2, ignore_eos=True)))])
    assert busy.wait(20)
    sender = threading.Thread(target=tx.send, args=([("ask", 0, "no such thing", {"x": bytes(1 << 22)})],), daemon=True)
    sender.start()
    sender.join(10)
    assert not sender.is_alive() and not go_on.is_set()
    go_on.set()
    got = []
    while "stats" not in got:
        got.append(rx.recv()[0])
    tx.close()  # as when the server is gone
    loop.join(10)
    assert not loop.is_alive()


def test_steps_are_queued_just_in_time(monkeypatch):
    """On a device that takes 40 ms per step: it never idles, yet the next step waits for late input."""
    _, e = make()

    class Clock:  # simulated, so that a busy machine cannot fail this
        now = free = 0.0
        monotonic = time.monotonic

        def perf_counter(self):
            return self.now

    clock = Clock()

    def slow_download(tensors):
        clock.now += 0.001  # to prepare a step
        clock.free = ends = max(clock.free, clock.now) + 0.04

        def wait():
            clock.now = max(clock.now, ends)
            return tensors
        return wait

    monkeypatch.setattr("duplex_infer.engine.time", clock)
    monkeypatch.setattr("duplex_infer.engine.download", slow_download)
    e.open("a")
    e.edit("a", Edit(append=[1, 2, 3], generate=SamplingParams(max_tokens=25, ignore_eos=True)))
    slack = []
    while e.has_work:
        e.step()
        slack.append(e.slack())
        clock.now += slack[-1]
    assert clock.now == pytest.approx(0.001 + 25 * 0.04)  # not a moment idle
    assert sorted(slack)[len(slack) // 2] > 0.035


def hf_draft(hf, mimo, tensors, prefix, names, text):
    """What an MTP layer with these weights, whose decoder layer is a copy of the last one, expects after text."""
    weights = [tensors[f"{prefix}{n}.weight"] for n in names]

    def norm(x, w):
        return x / (x.pow(2).mean(-1, keepdim=True) + hf.config.rms_norm_eps).sqrt() * w

    kept, ids = {}, torch.tensor([text])
    hook = hf.model.norm.register_forward_hook(lambda _, before, after: kept.update(h=before[0] if mimo else after))
    with torch.no_grad():
        hf(ids[:, :-1])
        hook.remove()
        token, hidden = norm(hf.model.embed_tokens(ids[:, 1:]), weights[0]), norm(kept["h"], weights[1])
        x = torch.cat((hidden, token) if mimo else (token, hidden), -1) @ weights[3].T
        n = x.shape[1]
        out = hf.model.layers[-1](
            x, attention_mask=torch.full((n, n), -torch.inf, dtype=x.dtype).triu(1)[None, None],
            position_embeddings=hf.model.rotary_emb(x, torch.arange(n)[None]))
        out = out[0] if isinstance(out, tuple) else out
        return hf.lm_head(norm(out, weights[2]))[0, -1].argmax().item()


@pytest.mark.parametrize("family,ranks,prefill_gpu", [
    ("mimo", 1, 0), ("deepseek-v3", 1, 0), ("deepseek-v3", 2, 0), ("mimo", 1, 1), ("deepseek-v3", 2, 1)])
def test_mtp_layer_drafts(family, ranks, prefill_gpu, tmp_path):
    """Its drafts change nothing but speed, and do not depend on how the text was computed."""
    hf, d = checkpoint("qwen2" if family == "mimo" else family)
    tensors, H = load_file(f"{d}/model.safetensors"), KW["hidden_size"]
    config = json.load(open(f"{d}/config.json"))
    ours, theirs, names = ("model.layers.1.", "model.mtp_layers.0.", (
        "token_layernorm", "hidden_layernorm", "final_layernorm", "input_proj")) if family == "mimo" else (
        "model.layers.2.", "model.layers.3.", ("enorm", "hnorm", "shared_head.norm", "eh_proj"))
    config["num_nextn_predict_layers"] = 1
    config["model_type"] = "mimo" if family == "mimo" else config["model_type"]
    tensors |= {k.replace(ours, theirs): v.clone() for k, v in tensors.items() if k.startswith(ours)}
    for name in names:
        tensors[f"{theirs}{name}.weight"] = torch.rand(H).double() if "proj" not in name else torch.randn(H, 2 * H).double() / 7
    save_file(tensors, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(config))
    kw = dict(max_len=512, num_blocks=200, block_size=8, device="cpu", dtype=torch.float64, prefill_budget=16,
              prefill_gpu=prefill_gpu, local_prefill=4)
    e = Engine.load(str(tmp_path), EngineConfig(**kw, speculative=4, tensor_parallel=ranks))
    try:
        prompts, seen = {f"s{i}": [(i * 37 + j * j) % V for j in range(11 * i + 3)] for i in range(4)}, {}
        for sid, p in prompts.items():
            e.open(sid)
            e.edit(sid, Edit(append=p, generate=SamplingParams(max_tokens=12)))
        out = {sid: [] for sid in prompts}
        while e.has_work:
            for ev in e.step():
                out[ev.sid].append(ev.token)
            for sid, s in e.sessions.items():
                if s.draft and s.draft[0] == len(s.tokens):
                    seen[tuple(s.tokens)] = s.draft[1]
        assert out == {sid: hf_greedy(hf, p, 12) for sid, p in prompts.items()}
        assert not prefill_gpu or e.stats["delegated_tokens"] > 50
        assert e.stats["guessed_tokens"] > 20 and len(set(seen.values())) > 3
        for text, draft in seen.items():
            assert draft == hf_draft(hf, family == "mimo", tensors, theirs, names, text)
        for i, (text, draft) in enumerate(list(seen.items())[::7]):  # now in one go, from nothing
            e.pool = BlockPool(200)
            e.open(f"again{i}")
            e.edit(f"again{i}", Edit(append=list(text[:-1]), generate=SamplingParams(max_tokens=2)))
            e.cfg.prefill_budget = 512
            while not e.sessions[f"again{i}"].draft:
                e.step()
            assert e.sessions[f"again{i}"].draft == (len(text), draft)
            drain(e)
            e.close(f"again{i}")
    finally:
        if ranks > 1:
            e.runner.close()


def test_finished_answer_costs_no_extra_step():
    _, e = make()
    e.open("a")
    e.edit("a", Edit(append=[1, 2, 3, 4], generate=SamplingParams(max_tokens=3, ignore_eos=True)))
    while e.has_work:
        e.step()
    assert e.stats["steps"] == 3


@pytest.mark.parametrize("sampling", [{}, dict(temperature=0.01, seed=3)])
def test_guessing_changes_speed_but_not_output(sampling):
    def answer(**cfg):
        _, e = make(**cfg)
        e.open("a")
        e.edit("a", Edit(append=[5, 6, 7, 8] * 5, generate=SamplingParams(max_tokens=80, ignore_eos=True, **sampling)))
        return drain(e)["a"], e.stats

    plain, _ = answer()
    fast, stats = answer(speculative=8)
    assert fast == plain and len(fast) == 80
    assert stats["steps"] < 70 and stats["confirmed_tokens"] > 10
