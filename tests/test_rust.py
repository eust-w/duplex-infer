"""The server in Rust against this one: the same commands, and after each the same events, keys, free memory and counts."""
import json
import os
import random
import shutil
import subprocess

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_engine import V, checkpoint

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server")
BUILT = os.environ.get("DUPLEX_INFER")  # the program, for machines with a GPU but without Rust
pytestmark = pytest.mark.skipif(not BUILT and not shutil.which("cargo"), reason="needs Rust")
COUNTS = ("steps", "decode_tokens", "prefill_tokens", "prefix_hit_tokens", "rewinds", "evictions", "preemptions")


@pytest.fixture(scope="module")
def program():
    if BUILT:
        return BUILT
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=ROOT, check=True)
    return os.path.join(ROOT, "target", "release", "duplex-infer")


def python(d, commands, options):
    e = Engine.load(d, EngineConfig(device="cpu", dtype=torch.float64, **options))
    out = []
    for c in commands:
        c = dict(c)
        op, sid = c.pop("op"), c.pop("sid", None)
        try:
            if op == "open":
                events = e.open(sid) or []
            elif op == "close":
                events = e.close(sid) or []
            elif op == "step":
                events = [x for _ in range(c["n"]) for x in e.step()]
            else:
                if isinstance(c.get("keep"), list):
                    c["keep"] = tuple(c["keep"])
                if isinstance(c.get("generate"), dict):
                    c["generate"] = SamplingParams(**c["generate"])
                events = e.edit(sid, Edit(**c))
            said = {"events": [{k: getattr(x, k) for k in ("sid", "tag", "token", "end", "finish", "cached")} for x in events]}
        except (KeyError, ValueError) as err:
            said = {"error": type(err).__name__}
        out.append(said | {"sessions": [[s.sid, s.kv_len, len(s.tokens)] for s in e.sessions.values()],
                           "blocks": [e.pool.available, len(e.pool.lru)], "work": e.has_work})
    return [*out, {"stats": {k: e.stats[k] for k in COUNTS}}]


def compare(program, d, commands, options):
    run = subprocess.run([program, "trace", d, json.dumps(options)], input="".join(json.dumps(c) + "\n" for c in commands), text=True, capture_output=True)
    assert not run.returncode, run.stderr
    ours, theirs = [json.loads(x) for x in run.stdout.splitlines()], python(d, commands, options)
    for i, (a, b) in enumerate(zip(ours, theirs, strict=True)):
        assert a == b, (i, commands[max(0, i - 5):i + 1])
    return theirs


def conversation(rng, max_len):
    """What people might do, and some things that they should not."""
    shared = [rng.randrange(V) for _ in range(60)]
    names, commands, length = [f"s{i}" for i in range(rng.randrange(1, 9))], [], {}

    def words(most):
        return [rng.randrange(V) for _ in range(rng.randrange(most))]

    for _ in range(rng.randrange(20, 90)):
        sid, roll = rng.choice(names), rng.random()
        if sid not in length and roll < 0.95:
            commands.append({"op": "open", "sid": sid})
            length[sid] = 0
        elif roll < 0.05:
            commands.append({"op": "close", "sid": sid})
            length.pop(sid, None)
        elif roll < 0.5:
            commands.append({"op": "step", "n": rng.choice((1, 1, 2, 5, 20))})
        elif roll < 0.52:
            commands.append({"op": "open", "sid": sid})
        else:
            c = {"op": "edit", "sid": sid, "append": rng.choice((words(6), words(40), shared[:rng.randrange(1, 60)]))}
            if rng.random() < 0.02:
                c["append"] = [rng.randrange(V) for _ in range(max_len)]
            if rng.random() < 0.3:
                c["keep"] = rng.choice((0, rng.randrange(80), rng.randrange(-2, 10), ["a", rng.randrange(-3, 4)], ["b", 0]))
            if rng.random() < 0.2:
                c["instead"] = list(range(rng.randrange(V)))
            if "keep" in c or "instead" in c:
                c["append"] = c["append"] or [1]  # an answer to an empty log ends the Python version, see server/PORTING.md
            if rng.random() < 0.3:
                c["close"] = rng.randrange(5)
            if rng.random() < 0.4:
                c["mark"], c["tail"] = rng.choice("ab"), words(5)
            if (roll := rng.random()) < 0.1:
                c["generate"] = False
            elif roll < 0.7:
                c["append"] = c["append"] or [1]  # there is nothing to answer in an empty log
                c["tag"] = rng.choice(("", "x", "y", None))
                c["generate"] = {"max_tokens": rng.choice((0, 1, 2, 9, 40)), "priority": rng.choice((0, 0, 0, 1, -1)), "ignore_eos": rng.random() < 0.3,
                                 "stop_ids": [rng.randrange(V) for _ in range(rng.choice((0, 3, 60)))]}
            commands.append(c)
    return [*commands, {"op": "step", "n": 300}, {"op": "edit", "sid": "nobody"}]


def crowd(rng):
    """More people than there is memory for, of whom some matter more."""
    commands = []
    for i in range(rng.randrange(6, 16)):
        commands += [{"op": "open", "sid": f"s{i}"}, {"op": "edit", "sid": f"s{i}", "append": [rng.randrange(V) for _ in range(rng.randrange(1, 60))], "generate": {
            "max_tokens": rng.randrange(10, 60), "ignore_eos": True, "priority": rng.choice((0, 0, 0, 1, 2))}}, {"op": "step", "n": rng.choice((0, 0, 1, 4))}]
        if rng.random() < 0.3:  # says more while others answer
            commands.append({"op": "edit", "sid": f"s{rng.randrange(i + 1)}", "append": [rng.randrange(V) for _ in range(rng.randrange(1, 9))]})
    return [*commands, *[{"op": "step", "n": 5}] * 100, {"op": "step", "n": 500}]


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama3"])
def test_the_same_whatever_happens(program, family):
    _, d = checkpoint(family)
    seen = {"events": 0, "tokens": 0, "commands": 0, "errors": 0}
    counts = dict.fromkeys(COUNTS, 0)
    ends = set()
    for seed in range(90):
        rng = random.Random(seed)
        options = {"max_len": rng.choice((64, 200)), "block_size": rng.choice((4, 8, 16)), "num_blocks": rng.choice((12, 24, 60, 200)), "max_batch": rng.choice((2, 128)),
                   "prefill_budget": rng.choice((7, 32, 2048)), "max_prefill": rng.choice((64, 32768)), "waves": rng.choice((0, 3))}
        if crowded := seed % 3 == 0:
            options |= {"max_len": 200, "num_blocks": rng.choice((160, 260)) // options["block_size"]}
        out = compare(program, d, crowd(rng) if crowded else conversation(rng, options["max_len"]), options)
        assert not out[-2]["work"]
        events = [e for x in out for e in x.get("events", ())]
        ends |= {e["finish"] for e in events}
        for name, n in (("commands", len(out) - 1), ("events", len(events)), ("tokens", sum(e["token"] is not None for e in events)), ("errors", sum("error" in x for x in out))):
            seen[name] += n
        counts = {k: n + out[-1]["stats"][k] for k, n in counts.items()}
    print(family, seen, counts)
    assert all(seen.values()) and all(counts.values()) and ends == {None, "stop", "length", "overloaded", "error: context is full"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=str)
def test_reads_weights_as_they_are_released(program, tmp_path, dtype):
    _, d = checkpoint("qwen3")
    shutil.copy(f"{d}/config.json", tmp_path)
    weights = {k: x.to(dtype) for k, x in load_file(f"{d}/model.safetensors").items()}
    for i in range(2):  # in several files
        save_file(dict(list(weights.items())[i::2]), tmp_path / f"model-{i}.safetensors")
    commands = [{"op": "open", "sid": "a"}, {"op": "edit", "sid": "a", "append": list(range(30)), "generate": {"max_tokens": 40}}, {"op": "step", "n": 60}]
    compare(program, str(tmp_path), commands, {"max_len": 200, "block_size": 8, "num_blocks": 50})


@pytest.mark.parametrize("change,message", [
    ({"model_type": "mamba"}, "mamba"), ({"use_sliding_window": True}, "sliding"), ({"rope_parameters": {"rope_type": "yarn"}}, "yarn"),
    ({"quantization_config": {"quant_method": "awq"}}, "quantized"), ({"hidden_size": 52, "head_dim": 12}, "numbers")])
def test_says_what_it_cannot_do(program, tmp_path, change, message):
    _, d = checkpoint("qwen2")
    shutil.copy(f"{d}/model.safetensors", tmp_path)
    with open(f"{d}/config.json") as f:
        (tmp_path / "config.json").write_text(json.dumps(json.load(f) | change))
    run = subprocess.run([program, "trace", str(tmp_path), '{"max_len": 200, "num_blocks": 20}'], input="", text=True, capture_output=True)
    assert run.returncode == 1 and message in run.stderr and "panicked" not in run.stderr


# Head sizes, how many heads share keys, sizes that vectors do not divide, and all types that weights are released in.
SHAPES = {"qwen2": ("qwen2", 384, 6, 1, 64, 700, torch.bfloat16, False), "qwen3": ("qwen3", 256, 4, 2, 128, 512, torch.float32, False),
          "tied": ("llama", 320, 10, 10, 32, 800, torch.float16, True), "llama": ("llama", 512, 8, 4, 64, 800, torch.bfloat16, False)}


def small(d, kind, hidden, heads, kv, dim, wide, dtype, tied, layers=3, vocab=1001):
    torch.manual_seed(0)
    with open(f"{d}/config.json", "w") as f:
        json.dump({"model_type": kind, "vocab_size": vocab, "hidden_size": hidden, "intermediate_size": wide, "num_hidden_layers": layers, "num_attention_heads": heads,
                   "num_key_value_heads": kv, "head_dim": dim, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 8192, "tie_word_embeddings": tied}, f)

    def matrix(rows, cols):
        return (torch.randn(rows, cols) * cols ** -0.5 * 1.5).to(dtype)

    def norm(n):
        return (1 + 0.2 * torch.randn(n)).to(dtype)

    w = {"model.embed_tokens.weight": torch.randn(vocab, hidden).to(dtype), "model.norm.weight": norm(hidden)}
    if not tied:
        w["lm_head.weight"] = matrix(vocab, hidden)
    for i in range(layers):
        p = f"model.layers.{i}."
        for name, n in (("q", heads), ("k", kv), ("v", kv)):
            w[p + f"self_attn.{name}_proj.weight"] = matrix(n * dim, hidden)
            if kind == "qwen2":
                w[p + f"self_attn.{name}_proj.bias"] = (0.3 * torch.randn(n * dim)).to(dtype)
            if kind == "qwen3" and name != "v":
                w[p + f"self_attn.{name}_norm.weight"] = norm(dim)
        w |= {p + "self_attn.o_proj.weight": matrix(hidden, heads * dim), p + "mlp.gate_proj.weight": matrix(wide, hidden), p + "mlp.up_proj.weight": matrix(wide, hidden),
              p + "mlp.down_proj.weight": matrix(hidden, wide), p + "input_layernorm.weight": norm(hidden), p + "post_attention_layernorm.weight": norm(hidden)}
    save_file(w, f"{d}/model.safetensors")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("shape", SHAPES)
def test_a_gpu_computes_the_same(program, tmp_path, shape):
    small(tmp_path, *SHAPES[shape])

    def run(*args, **options):
        r = subprocess.run([program, *args], text=True, capture_output=True, **options)
        assert not r.returncode, r.stderr
        return [json.loads(x) for x in r.stdout.splitlines()]

    for tokens, longest in ((1200, 400), (1000, 2500)):
        out, = run("check", str(tmp_path), str(tokens), str(longest))
        print(shape, out)
        assert out["error"] < 0.03 * out["spread"] and out["regret"] < 0.1 * out["spread"] and out["same"] >= 0.8 * out["choices"]

    # The same happens to everyone, whatever is said. Scores that are almost equal may be in another order, and then the rest of an answer differs.
    same = tokens = 0
    for seed in range(12):
        rng = random.Random(seed)
        options = {"max_len": 200, "block_size": rng.choice((8, 16)), "num_blocks": rng.choice((24, 60, 200)), "prefill_budget": rng.choice((7, 32, 2048))}
        commands = crowd(rng) if seed % 3 == 0 else conversation(rng, options["max_len"])
        for c in commands:
            if isinstance(c.get("generate"), dict):
                c["generate"]["stop_ids"] = []
        lines = "".join(json.dumps(c) + "\n" for c in commands)
        a, b = (run(command, str(tmp_path), json.dumps(options), input=lines) for command in ("trace", "trace-gpu"))
        for x, y in zip(a, b, strict=True):
            for e, f in zip(x.get("events", ()), y.get("events", ()), strict=True):
                e, f = e.pop("token"), f.pop("token")
                assert (e is None) == (f is None)
                tokens += e is not None
                same += e is not None and e == f
            assert x == y
    print(shape, same, "of", tokens, "tokens the same")
    assert same > 0.4 * tokens
