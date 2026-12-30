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
from duplex_infer.conversation import ChatFormat, Conversation, Detokenizer

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server")
TOKENIZERS = os.environ.get("DUPLEX_TOKENIZERS", "").split()  # directories with those of released models, to compare as well
BUILT = os.environ.get("DUPLEX_INFER")  # the program, for machines with a GPU but without Rust
pytestmark = pytest.mark.skipif(not BUILT and not shutil.which("cargo"), reason="needs Rust")
COUNTS = ("steps", "decode_tokens", "prefill_tokens", "prefix_hit_tokens", "rewinds", "evictions", "preemptions")


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    if BUILT:
        return BUILT
    own = tmp_path_factory.mktemp("program") / "duplex-infer"
    for _ in range(5):  # cargo replaces the program each time, also when others run tests at the same time
        subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=ROOT, check=True)
        try:
            return shutil.copy(os.path.join(ROOT, "target", "release", "duplex-infer"), own)
        except FileNotFoundError:
            pass
    raise RuntimeError("others keep replacing the program")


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
            said = {"events": [{k: getattr(x, k) for k in ("sid", "tag", "token", "end", "finish", "cached")} | (
                {"likely": {"chosen": x.logprob, "top": [list(t) for t in x.top]}} if x.logprob is not None else {}) for x in events]}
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
        where = i, commands[max(0, i - 5):i + 1]
        for x, y in zip(a.get("events", ()), b.get("events", ())):
            x, y = x.pop("likely", None), y.pop("likely", None)
            assert (x is None) == (y is None), where
            if x:
                assert [n for n, _ in x["top"]] == [n for n, _ in y["top"]], where
                assert [x["chosen"], *(v for _, v in x["top"])] == pytest.approx([y["chosen"], *(v for _, v in y["top"])], abs=1e-4), where
        assert a == b, where
    return theirs


def choice(rng):
    """Ways to choose tokens. Not top_k, with which a seed gives another text than with the Python version."""
    out = {}
    if rng.random() < 0.6:
        out |= {"temperature": rng.choice((0.3, 1.0, 1.5)), "top_p": rng.choice((1.0, 0.9, 0.4)), "min_p": rng.choice((0.0, 0.0, 0.2)), "seed": rng.randrange(-5, 2 ** 40)}
    if rng.random() < 0.3:
        out |= {"repetition_penalty": rng.choice((1.0, 1.3, 0.8)), "presence_penalty": rng.choice((0.0, 0.5, -0.5)), "frequency_penalty": rng.choice((0.0, 0.2))}
    if rng.random() < 0.2:
        out["logprobs"] = rng.randrange(6)
    return out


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
                                 "stop_ids": [rng.randrange(V) for _ in range(rng.choice((0, 3, 60)))], **choice(rng)}
            commands.append(c)
    return [*commands, {"op": "step", "n": 300}, {"op": "edit", "sid": "nobody"}]


def crowd(rng):
    """More people than there is memory for, of whom some matter more."""
    commands = []
    for i in range(rng.randrange(6, 16)):
        commands += [{"op": "open", "sid": f"s{i}"}, {"op": "edit", "sid": f"s{i}", "append": [rng.randrange(V) for _ in range(rng.randrange(1, 60))], "generate": {
            "max_tokens": rng.randrange(10, 60), "ignore_eos": True, "priority": rng.choice((0, 0, 0, 1, 2)), **choice(rng)}}, {"op": "step", "n": rng.choice((0, 0, 1, 4))}]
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


class Talk:
    """A conversation with an engine that is run by hand, like the one that `trace-talk` follows."""

    def __init__(self, fmt, d, options):
        self.fmt, self.engine, self.conv, self.said = fmt, Engine.load(d, EngineConfig(device="cpu", dtype=torch.float64, **options)), None, []

    def apply(self, result):
        edits, out = result
        self.said += out
        for ev in [ev for e in edits for ev in self.engine.edit("s", e)]:
            self.apply(self.conv.on_token(ev))

    def begin(self, options, stops):
        conv = Conversation(self.fmt, **options)
        conv.params.stop_ids = tuple(stops)
        self.conv = conv
        self.engine.close("s")
        self.engine.open("s")
        self.apply(([conv.preamble], []))

    def step(self, n):
        for _ in range(n):
            events = []
            while not events and self.engine.has_work:
                events = self.engine.step()
            for ev in events:
                self.apply(self.conv.on_token(ev))

    def obey(self, turn):
        (kind, what), = turn.items()
        self.said, failed = [], False
        try:
            if kind == "begin":
                self.begin(*what)
            elif kind == "step":
                self.step(what)
            else:
                self.apply(self.conv.handle(what))
        except ValueError:
            failed = True
        return {"said": self.said, "failed": failed, "log": self.engine.sessions["s"].tokens}


def talk(rng, vocab):
    """What a client may send, in an order that a client may choose."""
    texts = ["hello", " how", "hello wor", "ld, how are you", " today?", "", "天气", "🤖", "wea", "ther", "hello there, how is the weather"]
    turns, answers = [], 0
    for _ in range(rng.randrange(2, 5)):
        answers = 0
        turns.append({"begin": [{"instructions": rng.choice(("", "hello", "be brief 你好")), "policy": rng.choice(("interrupt", "interrupt", "interrupt", "inject", "queue")),
                                 "thinking": rng.random() < 0.3, "max_tokens": rng.choice((1, 3, 12, 40)), "temperature": 0}, [rng.randrange(vocab) for _ in range(rng.choice((0, 0, 20)))]]})
        for _ in range(rng.randrange(5, 50)):
            roll = rng.random()
            if roll < 0.3:
                turns.append({"step": rng.choice((1, 1, 2, 5, 20))})
                continue
            if roll < 0.6:
                m = {"type": rng.choice(("input.append", "input.append", "input.update")), "text": rng.choice(texts)}
            elif roll < 0.75:
                m = {"type": "input.commit"}
                answers += 1
            elif roll < 0.9:
                m = {"type": "playback", "response_id": f"resp_{rng.randrange(max(1, answers - 2), answers + 2)}", "tokens": rng.randrange(-1 if rng.random() < 0.1 else 0, 15)}
            else:
                m = {"type": rng.choice(("response.cancel", "response.resume", "response.resume", "input.append", "nonsense"))}
            turns.append({"say": m})
        turns.append({"step": 60})
    return turns


@pytest.mark.parametrize("part", range(4))
def test_the_same_conversations(program, model_dir, part):
    fmt = ChatFormat(model_dir)
    seen, kinds = 0, {}
    for seed in range(part, 240, 4):
        rng = random.Random(seed)
        options = {"max_len": rng.choice((90, 1024)), "block_size": rng.choice((4, 16)), "num_blocks": 300}
        if seed % 5 == 0:
            options |= {"max_len": 200, "num_blocks": 200 // options["block_size"] + 1}
        turns = talk(rng, fmt.tk.get_vocab_size())
        run = subprocess.run([program, "trace-talk", model_dir, json.dumps(options)], input="".join(json.dumps(t) + "\n" for t in turns), text=True, capture_output=True)
        assert not run.returncode, (seed, run.stderr)
        theirs = Talk(fmt, model_dir, options)
        for i, (turn, line) in enumerate(zip(turns, run.stdout.split("\n")[:-1], strict=True)):
            want = theirs.obey(turn)
            assert json.loads(line) == want, (seed, turns[max(0, i - 8):i + 1])
            seen += 1
            for m in want["said"]:
                kind = m.get("reason") or m["type"]
                kinds[kind] = kinds.get(kind, 0) + 1
            kinds["refused"] = kinds.get("refused", 0) + want["failed"]
    print(seen, kinds)
    assert {"response.created", "response.delta", "response.truncated", "response.resumed", "refused", "stop", "length", "interrupted", "cancelled", "spliced"} <= set(kinds)


PIECES = ["hello", " world", "\n", "\n\n", "  ", "\t", "全双工", "推理", "🤖", "👩‍👩‍👧", "don't", "I'LL", "123456", "3.14", "<think>", "</think>", "<|im_end|>", "<|eot_id|>", "</s>", "é", "e\u0301",
          "Ελλάδα", "한국어", "עברית", "\u3000", "\u00a0", "{% x %}", "{{ y }}", "def f(x):\n    return x\n", "...", "!?", " a", "ſ", "ﬁ", "\r\n", "ก็", "मानक", "\u200b", "𝒳", "'", '"q"', "<", ">", "&"]


def texts(rng, size):
    """Things to write as tokens or as text."""
    def text(n=12):
        return "".join(rng.choice(PIECES) for _ in range(rng.randrange(n)))

    out = [{"encode": text(30)} for _ in range(300)] + [{"decode": [rng.randrange(size) for _ in range(40)]} for _ in range(200)]
    out += [{"begin": rng.choice(["", text(), "Be brief."])} for _ in range(100)]
    for _ in range(300):
        m = [{"role": rng.choice(["system", "developer"]), "content": text()}] * (rng.random() < 0.5)
        for i in range(rng.choice((1, 3, 5))):
            m.append({"role": ["user", "assistant"][i % 2], "content": rng.choice([text(), " q ", [{"type": "text", "text": text()}], "<think>\nwhy\n</think>\n\nyes"])})
        out.append({"render": [m, rng.random() < 0.5, rng.choice([{}, {}, {"date_string": "1 Jan 2026"}])]})
    return out


@pytest.mark.parametrize("where", [None, *TOKENIZERS])
def test_the_same_texts(program, model_dir, where):
    d = where or model_dir
    f = ChatFormat(d)

    def write(line):
        (kind, what), = line.items()

        def pieces(ids):
            words = Detokenizer(f.tk)
            return [words.push(x, i + 1 == len(ids)) for i, x in enumerate(ids)]

        try:
            if kind == "encode":
                ids = f.encode(what)
                return {"pieces": pieces(ids), "ids": ids}
            if kind == "decode":
                return {"pieces": pieces(what)}
            if kind == "begin":
                return dict(zip(("ids", "first"), f.begin(what)))
            return {"ids": f.render(*what)}
        except ValueError as e:
            return {"error": str(e)}

    lines = texts(random.Random(0), f.tk.get_vocab_size())
    run = subprocess.run([program, "trace-text", d], input="".join(json.dumps(x) + "\n" for x in lines), text=True, capture_output=True)
    assert not run.returncode, run.stderr
    about, *said = [json.loads(x) for x in run.stdout.split("\n") if x]
    assert about == {"eos": f.eos, "bos": f.bos, "user": f.user, "next_user": f.next_user, "stops": list(f.stops), "reasons": f.reasons, "opening": [f.opening(True), f.opening(False)]}
    for line, ours in zip(lines, said, strict=True):
        theirs = write(line)
        assert ours == theirs or ("error" in ours and "error" in theirs), line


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

    out, = run("check-choices", str(tmp_path), "150")
    print(shape, out)
    assert out["same"] >= 0.995 * out["choices"] and out["explained"] and out["worst"] < 1e-3

    # The same happens to everyone, whatever is said. Scores that are almost equal may be in another order, and then the rest of an answer differs.
    same = tokens = others = 0
    ways = {"temperature", "top_p", "min_p", "seed", "repetition_penalty", "presence_penalty", "frequency_penalty", "logprobs"}
    for seed in range(18):
        rng = random.Random(seed)
        options = {"max_len": 200, "block_size": rng.choice((8, 16)), "num_blocks": rng.choice((24, 60, 200)), "prefill_budget": rng.choice((7, 32, 2048))}
        commands = crowd(rng) if seed % 3 == 0 else conversation(rng, options["max_len"])
        greedy = seed % 2 == 0
        for c in commands:
            if isinstance(c.get("generate"), dict):
                c["generate"]["stop_ids"] = []
                if greedy:
                    c["generate"] = {k: v for k, v in c["generate"].items() if k not in ways}
            if not greedy:  # what these do depends on the last token
                c.pop("instead", None)
                c.pop("close", None)
        lines = "".join(json.dumps(c) + "\n" for c in commands)
        a, b = (run(command, str(tmp_path), json.dumps(options), input=lines) for command in ("trace", "trace-gpu"))
        for x, y in zip(a, b, strict=True):
            for e, f in zip(x.get("events", ()), y.get("events", ()), strict=True):
                for z in (e, f):
                    z.pop("likely", None)  # another token is not as likely
                e, f = e.pop("token"), f.pop("token")
                assert (e is None) == (f is None)
                tokens += greedy and e is not None
                same += greedy and e is not None and e == f
                others += not greedy and e is not None
            assert x == y
    print(shape, same, "of", tokens, "tokens the same, and", others, "by chance or with penalties")
    assert same > 0.4 * tokens and others
