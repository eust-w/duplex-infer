import asyncio
import json
import random
import shutil

import pytest
import torch

from duplex_infer.completions import Choice
from duplex_infer.engine import TokenEvent
from duplex_infer.metrics import Metrics
from duplex_infer.sampling import SamplingParams
from duplex_infer.tools import Calls, Channels, ChatTemplate, Forced, Reasoning, join, parse_tools

WEATHER = {"type": "function", "function": {"name": "weather", "description": "Tells the weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "clock"}}
KNOWN = parse_tools({"tools": [WEATHER, CLOCK]})[1]
SEP, BEGIN, END = "<｜tool▁sep｜>", "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"
PARIS, NOON = ("weather", {"city": "巴黎", "days": 2}), ("clock", {})
ARGS = json.dumps(PARIS[1], ensure_ascii=False)
WRITTEN = [  # format, what the model says, the text and the calls in it
    ("hermes", f'Let me look.\n<tool_call>\n{{"name": "weather", "arguments": {ARGS}}}\n</tool_call>\n<tool_call>\n{{"name": "clock", "arguments": {{}}}}\n</tool_call>',
     "Let me look.", [PARIS, NOON]),
    ("hermes", "<tool_call>\n<function=weather>\n<parameter=city>\n巴黎\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>",
     "", [PARIS]),
    ("hermes", "a <tool_call>oops</tool_call> b", "a <tool_call>oops</tool_call> b", []),
    ("hermes", 'cut <tool_call>{"name": "wea', 'cut <tool_call>{"name": "wea', []),
    ("hermes", "1 < 2 <tool", "1 < 2 <tool", []),
    ("deepseek", f"Sure.<｜tool▁calls▁begin｜>{BEGIN}function{SEP}weather\n```json\n{ARGS}\n```{END}\n{BEGIN}function{SEP}clock\n```json\n{{}}\n```{END}<｜tool▁calls▁end｜>",
     "Sure.", [PARIS, NOON]),
    ("deepseek", f"<｜tool▁calls▁begin｜>{BEGIN}function{SEP}weather\n{ARGS}\n{END}{BEGIN}function{SEP}clock{SEP}{{}}{END}<｜tool▁calls▁end｜>", "", [PARIS, NOON]),
    ("deepseek", f"<｜tool▁calls▁begin｜>{BEGIN}clock{SEP}{{}}{END}<｜tool▁calls▁end｜>\n\nIt is noon.", "", [NOON]),
    ("deepseek", f"<｜tool▁calls▁begin｜>{BEGIN}weather{SEP}{ARGS}{END}{BEGIN}clock{SEP}{{}}{END}<｜tool▁calls▁end｜>", "", [PARIS, NOON]),
    ("kimi", f"Sure.<|tool_calls_section_begin|><|tool_call_begin|>functions.weather:0<|tool_call_argument_begin|>{ARGS}<|tool_call_end|>"
     "<|tool_call_begin|>functions.clock:1<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>", "Sure.", [PARIS, NOON]),
    ("minimax", 'Sure.\n<minimax:tool_call>\n<invoke name="weather">\n<parameter name="city">巴黎</parameter>\n<parameter name="days">2</parameter>\n</invoke>\n'
     '<invoke name="clock">\n</invoke>\n</minimax:tool_call>', "Sure.", [PARIS, NOON]),
    ("harmony", f"<|call|>weather<|message|>{ARGS}<|end|>", "", [PARIS]),
    ("llama", f'{{"name": "weather", "parameters": {ARGS}}}; {{"name": "clock", "parameters": {{}}}}', "", [PARIS, NOON]),
    ("llama", f'<|python_tag|>{{"name": "weather", "parameters": {ARGS}}}', "", [PARIS]),
    ("llama", 'It is {"name": 1}', 'It is {"name": 1}', []),
    ("llama", '{"answer": 42}', '{"answer": 42}', []),
]


def in_pieces(text, seed):
    rng = random.Random(seed)
    while text:
        n = rng.randrange(1, 9)
        yield text[:n], not text[n:]
        text = text[n:]


def named(pieces):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in join(pieces)]


@pytest.mark.parametrize("form,said,text,calls", WRITTEN)
def test_calls_are_found_however_the_text_arrives(form, said, text, calls):
    for seed in range(20):
        parser, got, found = Calls(form, KNOWN), "", []
        for piece, final in in_pieces(said, seed):
            t, c = parser.push(piece, final)
            got, found = got + t, found + c
        assert (got, named(found)) == (text, calls)
        assert len({c["id"] for c in join(found)}) == len(join(found)) and [c["index"] for c in join(found)] == list(range(len(calls)))
    if len(calls) > 1:
        assert named(Calls(form, KNOWN, 1).push(said, True)[1]) == calls[:1]


@pytest.mark.parametrize("started,said,thought,answer", [
    (True, "well\nhm</think>\n\nYes <think>", "well\nhm", "Yes <think>"), (False, "<think>\nwell</think>\n\nYes", "well", "Yes"),
    (False, "\n<b>Yes</think>", "", "\n<b>Yes</think>"), (True, "cut sh</thi", "cut sh</thi", ""), (False, "<th", "", "<th"),
    (True, "</think>Yes", "", "Yes")])
def test_reasoning_is_told_apart(started, said, thought, answer):
    for seed in range(20):
        r, got = Reasoning(started), ["", ""]
        for piece, final in in_pieces(said, seed):
            got = [a + b for a, b in zip(got, r.push(piece, final))]
        assert got == [thought, answer]


@pytest.mark.parametrize("form,said,calls", [(form, said, calls) for form, said, _, calls in WRITTEN if calls])
def test_arguments_come_out_as_they_are_written(form, said, calls):
    parser, seen, late = Calls(form, KNOWN), "", 0
    for i, c in enumerate(said):
        for p in parser.push(c, False)[1]:
            seen += p["function"]["arguments"]
            late += i < len(said) - 1
    assert late > len(calls) and json.loads(seen[:seen.index("}") + 1]) == calls[0][1]


@pytest.mark.parametrize("said,text,arguments", [
    ('<tool_call>{"name": "weather", "arguments": {"city": "a </tool_call> \\" } b"}}</tool_call> ok', " ok", '{"city": "a </tool_call> \\" } b"}'),
    ('<tool_call>{"name": "weather", "arguments": {"city": "Par', "", '{"city": "Par'),  # out of tokens
    ('<tool_call>{"name": "weather", "arguments": {"city": </tool_call>so', "so", '{"city": '),
    ('<tool_call>{"arguments": {"city": "Rome"}, "name": "weather"}</tool_call>', "", '{"city": "Rome"}'),
    ("<tool_call><function=weather>\n<parameter=city>\nRome\n</parameter>\n</tool_call>", "", '{"city": "Rome"}'),
    ("<tool_call>\n<function=clock>\n</function>\n</tool_call>", "", "{}")])
def test_odd_calls(said, text, arguments):
    for seed in range(20):
        parser, got, found = Calls("hermes", KNOWN), "", []
        for piece, final in in_pieces(said, seed):
            t, c = parser.push(piece, final)
            got, found = got + t, found + c
        assert got == text and join(found)[0]["function"]["arguments"] == arguments and parser.count == 1


def test_text_is_not_held_back():
    calls, r = Calls("hermes", KNOWN), Reasoning(True)
    assert calls.push("hello <")[0] == "hello " and calls.push("b>")[0] == "<b>"
    assert r.push("so <")[0] == "so " and r.push("/think>\n")[0] == "" and r.push("\nYes") == ("", "Yes")


def test_choices():
    ask = {"tools": [WEATHER, CLOCK]}
    assert parse_tools({**ask, "tool_choice": "none"}) == ([], {}, None) and parse_tools({}) == ([], {}, None)
    assert len(parse_tools({**ask, "tool_choice": "required"})[2]["anyOf"]) == 2
    only = parse_tools({**ask, "tool_choice": {"type": "function", "function": {"name": "clock"}}})[2]
    assert only["properties"]["name"] == {"const": "clock"}
    for bad in ({"tool_choice": "required"}, {**ask, "tool_choice": {"function": {"name": "x"}}}, {"tools": [{"type": "web"}]}):
        with pytest.raises(ValueError):
            parse_tools(bad)
    assert named(Forced(KNOWN).push('{"name": "clock", "arguments": {}}', True)[1]) == [NOON]
    assert Forced(KNOWN).push('{"name": "clo', True) == ('{"name": "clo', [])


TEMPLATE = """{%- if tools %}# Tools: {% for t in tools %}{{ t | tojson }}{% endfor %} <tool_call>{% endif %}
{%- for m in messages %}<｜User｜>{{ m.role }}:{{ m.content }}
{%- for c in m.tool_calls or [] %}{{ c.function.name }}({{ c.function.arguments.city }}){% endfor %}{% endfor %}<｜Assistant｜>"""


def test_templates(tmp_path):
    with pytest.raises(ValueError, match="no support"):
        ChatTemplate(str(tmp_path)).render([], [WEATHER], True)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": TEMPLATE, "bos_token": {"content": "<s>"}}))
    call = {"id": "1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "巴黎"}'}}
    turns = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "content": "sunny"}]
    text = ChatTemplate(str(tmp_path)).render(turns, [WEATHER], True)
    assert text.endswith("user:hi<｜User｜>assistant:weather(巴黎)<｜User｜>tool:sunny<｜Assistant｜>") and '"Tells the weather"' in text
    # Such as DeepSeek's: the arguments as text; it also has a mark of its own.
    (tmp_path / "chat_template.jinja").write_text("{% if tools %}<｜tool▁calls▁begin｜>{% endif %}{{ bos_token + messages[1].tool_calls[0].function.arguments }}")
    t = ChatTemplate(str(tmp_path))
    assert t.form == "deepseek" and t.render(turns, [], True) == '<s>{"city": "巴黎"}'
    (tmp_path / "chat_template.jinja").write_text("tools <tool_call>{{ raise_exception('no') }}")
    with pytest.raises(ValueError, match="no"):
        ChatTemplate(str(tmp_path)).render(turns, [], True)


@pytest.fixture(scope="module")
def tool_dir(model_dir, tmp_path_factory):
    d = tmp_path_factory.mktemp("tools") / "m"
    shutil.copytree(model_dir, d)
    (d / "chat_template.jinja").write_text(TEMPLATE)
    return str(d)


def test_an_answer_with_everything(tool_dir):
    """What the model says is made up; the rest is as in the server."""
    from duplex_infer.conversation import ChatFormat

    class Engine:
        def open(self, sid, handler, *edits, adapter=None):
            self.handler = handler

        def close(self, sid):
            self.closed = True

    class Api:
        engine, fmt = Engine(), ChatFormat(tool_dir)
        server = type("S", (), {"metrics": Metrics()})

    out, api = [], Api()
    said = 'hm, 好的</think>\n\nOne moment.\n<tool_call>{"name": "clock", "arguments": {}}</tool_call>'
    c = Choice(api, "x", 0, SamplingParams(stop_ids=(api.fmt.eos,)), [], True, out.append, Reasoning(True), Calls("hermes", KNOWN))
    c.start([1], None)
    ids = api.fmt.encode(said) + [api.fmt.eos]
    for i, t in enumerate(ids):
        api.engine.handler(TokenEvent("x", None, t, i, "stop" if i == len(ids) - 1 else None))
    parts = [p for _, p, *_ in out]
    assert "".join(p.get("reasoning_content", "") for p in parts) == "hm, 好的"
    assert "".join(p.get("content", "") for p in parts).rstrip() == "One moment."
    calls = [x for p in parts for x in p.get("tool_calls", ())]
    assert named(calls) == [NOON] and calls[0]["index"] == 0
    assert out[-1][-1] == "tool_calls" and out[-1][2] == len(ids) and api.engine.closed


def test_over_http(tool_dir, model_dir):
    pytest.importorskip("xgrammar")
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_infer.engine import EngineConfig
    from duplex_infer.server import Server

    async def go():
        cfg = EngineConfig(max_len=1024, num_blocks=200, device="cpu", dtype=torch.float32)
        body = {"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "weather?"}]}],
                "tools": [{"type": "function", "function": {"name": "weather", "parameters": {
                    "type": "object", "properties": {"city": {"enum": ["Paris", "Rome"]}}, "required": ["city"], "additionalProperties": False}}}, CLOCK],
                "max_tokens": 60, "seed": 1}
        async with TestClient(TestServer(Server(tool_dir, cfg).app())) as c:
            force = {**body, "tool_choice": {"type": "function", "function": {"name": "weather"}}}
            r = await (await c.post("/v1/chat/completions", json=force)).json()
            choice = r["choices"][0]
            call, = choice["message"]["tool_calls"]
            name, arguments = call["function"]["name"], json.loads(call["function"]["arguments"])
            assert name == "weather" and arguments["city"] in ("Paris", "Rome")
            assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None and "index" not in choice["message"]["tool_calls"][0]
            text = await (await c.post("/v1/chat/completions", json={**force, "stream": True})).text()
            deltas = [json.loads(x[6:])["choices"][0]["delta"] for x in text.splitlines() if x.startswith("data: {") and '"choices":[]' not in x.replace(" ", "")]
            assert deltas[0]["role"] == "assistant" and named([t for d in deltas for t in d.get("tool_calls", ())]) == [(name, arguments)]
            history = body["messages"] + [{"role": "assistant", "content": None, "tool_calls": choice["message"]["tool_calls"]},
                                          {"role": "tool", "tool_call_id": "x", "content": "sunny"}]
            r = await c.post("/v1/chat/completions", json={**body, "messages": history, "max_tokens": 5, "ignore_eos": True})
            assert r.status == 200 and (await r.json())["usage"]["completion_tokens"] == 5
            assert (await c.post("/v1/chat/completions", json={**force, "regex": "a"})).status == 400
            assert (await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})).status == 400
        async with TestClient(TestServer(Server(model_dir, cfg).app())) as c:  # has no template for tools
            r = await c.post("/v1/chat/completions", json=body)
            assert r.status == 400 and "no support" in (await r.json())["error"]["message"]
    asyncio.run(go())


HARMONY = "<|channel|>analysis<|message|>Look it up.<|end|><|start|>assistant<|channel|>commentary<|message|>One moment.<|end|><|start|>assistant"


@pytest.mark.parametrize("begun,said,thought,answer,calls", [
    (False, f"{HARMONY} to=functions.weather<|channel|>commentary json<|message|>{ARGS}", "Look it up.", "One moment.", [PARIS]),
    (False, f"{HARMONY}<|channel|>commentary to=functions.weather <|constrain|>json<|message|>{ARGS}<|call|>", "Look it up.", "One moment.", [PARIS]),
    (False, "<|channel|>analysis<|message|>Hm.<|end|><|start|>assistant<|channel|>final<|message|>1 < 2 <|x", "Hm.", "1 < 2 <|x", []),
    (False, "<|channel|>commentary to=python code<|message|>1+1<|call|>", "1+1", "", []),
    (True, "Yes.", "", "Yes.", []), (False, "<|channel|>ana", "", "", [])])
def test_channels(begun, said, thought, answer, calls):
    for seed in range(20):
        c, parser, got, found = Channels(begun, True), Calls("harmony", KNOWN), ["", ""], []
        for piece, final in in_pieces(said, seed):
            t, a = c.push(piece, final)
            a, more = parser.push(a, final)
            got, found = [got[0] + t, got[1] + a], found + more
        assert (got, named(found)) == ([thought, answer], calls)
    assert Channels(begun, False).push(said, True) == (thought, answer)


def test_calls_as_kimi_and_gpt_oss_want_them(tmp_path):
    calls = [{"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}} for i, n in (("a", "weather"), ("b", "clock"))]
    turns = [{"role": "user", "content": "?"}, {"role": "assistant", "content": "", "tool_calls": calls, "reasoning_content": "hm"},
             {"role": "tool", "tool_call_id": "b", "name": "clock", "content": "noon"}, {"role": "tool", "tool_call_id": "a", "content": "sunny"}]
    path = tmp_path / "chat_template.jinja"
    path.write_text("{# tools <|tool_calls_section_begin|> #}{% for m in messages %}{{ m.name or m.role }}{% for c in m.tool_calls %}[{{ c.id }}]{% endfor %}{{ m.tool_call_id }};{% endfor %}")
    assert ChatTemplate(str(tmp_path)).render(turns, [], True) == "user;assistant[functions.weather:0][functions.clock:1];tool" "functions.clock:1;toolfunctions.weather:0;"
    path.write_text("{# tools <|channel|>commentary #}{{ reasoning_effort }}{% for m in messages %}{{ m.role }}{% for c in m.tool_calls %}({{ m.thinking }}){{ c.function.name }}{% endfor %}{{ m.content }};{% endfor %}")
    assert ChatTemplate(str(tmp_path)).render(turns, [], True, options={"reasoning_effort": "high"}) == (
        "highuser?;assistant(hm)weather;toolsunny;assistant()clock;toolnoon;")
