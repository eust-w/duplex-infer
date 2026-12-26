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
from duplex_infer.tools import Calls, ChatTemplate, Forced, Reasoning, parse_tools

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
    ("deepseek", f"<｜tool▁calls▁begin｜>{BEGIN}weather{SEP}{ARGS}{END}{BEGIN}clock{SEP}{{}}{END}<｜tool▁calls▁end｜>", "", [PARIS, NOON]),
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


def named(calls):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]


@pytest.mark.parametrize("form,said,text,calls", WRITTEN)
def test_calls_are_found_however_the_text_arrives(form, said, text, calls):
    for seed in range(20):
        parser, got, found = Calls(form, KNOWN), "", []
        for piece, final in in_pieces(said, seed):
            t, c = parser.push(piece, final)
            got, found = got + t, found + c
        assert (got, named(found)) == (text, calls)
        assert len({c["id"] for c in found}) == len(found)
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
    assert named(Forced().push('{"name": "clock", "arguments": {}}', True)[1]) == [NOON]
    assert Forced().push('{"name": "clo', True) == ('{"name": "clo', [])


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
            (name, arguments), = named(choice["message"]["tool_calls"])
            assert name == "weather" and arguments["city"] in ("Paris", "Rome")
            assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None and "index" not in choice["message"]["tool_calls"][0]
            text = await (await c.post("/v1/chat/completions", json={**force, "stream": True})).text()
            deltas = [json.loads(x[6:])["choices"][0]["delta"] for x in text.splitlines() if x.startswith("data: {") and '"choices":[]' not in x]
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
