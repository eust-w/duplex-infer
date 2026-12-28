"""Responses and Messages, with the clients that OpenAI and Anthropic publish where they are installed."""
import asyncio
import json
import shutil

import pytest
import torch
from aiohttp.test_utils import TestClient, TestServer

from duplex_infer.completions import Choice
from duplex_infer.dialects import Message, Response
from duplex_infer.engine import EngineConfig, TokenEvent
from duplex_infer.metrics import Metrics
from duplex_infer.sampling import SamplingParams
from duplex_infer.server import Server
from duplex_infer.tools import Calls, Reasoning

TEMPLATE = """<｜begin▁of▁sentence｜>{%- if tools %}Tools: {% for t in tools %}{{ t | tojson }}{% endfor %} <tool_call>{% endif %}
{%- for m in messages %}{% if m.role == 'system' %}{{ m.content }}{% elif m.role == 'user' %}<｜User｜>{{ m.content }}
{%- elif m.role == 'tool' %}<｜User｜><tool_response>{{ m.content }}</tool_response>
{%- else %}<｜Assistant｜>{{ m.content }}{% for c in m.tool_calls or [] %}<tool_call>{{ c.function | tojson }}</tool_call>{% endfor %}<｜end▁of▁sentence｜>{% endif %}
{%- endfor %}{% if add_generation_prompt %}<｜Assistant｜>{% endif %}"""
SCHEMA = {"type": "object", "properties": {"city": {"enum": ["Paris", "Rome"]}}, "required": ["city"], "additionalProperties": False}
KNOWN = {"weather": SCHEMA}
SAID = 'hm</think>\n\nLet me see.\n<tool_call>{"name": "weather", "arguments": {"city": "Paris"}}</tool_call>'


@pytest.fixture(scope="module")
def tool_dir(model_dir, tmp_path_factory):
    d = tmp_path_factory.mktemp("dialects") / "m"
    shutil.copytree(model_dir, d)
    (d / "chat_template.jinja").write_text(TEMPLATE)
    return str(d)


MARKS = "<｜tool▁calls▁begin｜>{{ m.tool_calls }}<｜tool▁calls▁end｜><｜end▁of▁sentence｜>"
SHORT = """{%- for m in messages %}{% if m.role == 'system' %}<｜begin▁of▁sentence｜>{{ m.content }}{% elif m.role == 'user' %}<｜User｜>{{ m.content }}
{%- elif m.tool_calls %}""" + MARKS + """{% else %}<｜Assistant｜>LEAD{{ m.content }}<｜end▁of▁sentence｜>{% endif %}{% endfor %}
{%- if add_generation_prompt %}<｜Assistant｜>END{% endif %}"""


NEW = "{% if not thinking %}</think>{% else %}<think>{% endif %}{# <｜Assistant｜></think> #}"


@pytest.mark.parametrize("lead,end,thinks", [("</think>", NEW, True), ("", "{# ```json #}", False)])
def test_deepseek_is_told_of_functions(tool_dir, tmp_path, lead, end, thinks):
    """Its own templates (V3.1 and V3-0324 here) write calls, but do not say which functions there are."""
    from tokenizers import Tokenizer

    from duplex_infer.conversation import ChatFormat

    d = tmp_path / "m"
    shutil.copytree(tool_dir, d)
    tk = Tokenizer.from_file(str(d / "tokenizer.json"))
    tk.add_tokens(["<think>", "</think>"])
    tk.save(str(d / "tokenizer.json"))
    (d / "chat_template.jinja").write_text(SHORT.replace("LEAD", lead).replace("END", end))
    f = ChatFormat(str(d))
    tools = [{"type": "function", "function": {"name": "weather", "description": "Tells {it}", "parameters": SCHEMA}}]
    turns = [{"role": "system", "content": "S"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]
    assert f.reasons == thinks and f.chat.form == "deepseek"
    for thinking in (True, False):
        assert f.tk.decode(f.render(turns, thinking), skip_special_tokens=False) == f.chat.render(turns, [], thinking)
    text = f.chat.render(turns, tools, False)
    assert text.startswith("<｜begin▁of▁sentence｜>S\n\n") and "Tells {it}" in text and json.dumps(SCHEMA) in text
    assert ("Parameters: " in text) == bool(lead) and ("```json" in text) != bool(lead) and "<｜User｜>q" in text
    assert f.chat.render(turns[1:2], tools, False).count("weather") == 1
    (d / "chat_template.jinja").write_text(SHORT.replace("LEAD", "").replace("END", "{# ```json </think> #}"))  # R1-0528, which begins to think by itself
    f = ChatFormat(str(d))
    assert f.reasons and f.write(turns, tools, True).endswith("<｜User｜>b<｜Assistant｜><think>\n")
    assert f.write(turns, tools, False).endswith("<think>\n\n</think>\n\n") and f.write(turns, tools, True, answer=False).endswith("<｜User｜>b")
    (d / "chat_template.jinja").write_text(SHORT.replace("LEAD", "").replace("END", "<think>\n{# ```json #}"))  # the first R1
    assert ChatFormat(str(d)).chat.form is None


def play(tool_dir, answer, said=SAID, finish="stop"):
    """All events for an answer that is made up."""
    from duplex_infer.conversation import ChatFormat

    class Engine:
        def open(self, sid, handler, *edits, adapter=None):
            self.handler = handler

        def close(self, sid):
            pass

    class Api:
        engine, fmt = Engine(), ChatFormat(tool_dir)
        server = type("S", (), {"metrics": Metrics()})

    out, api = answer.first(), Api()
    ids = api.fmt.encode(said) + [api.fmt.eos] * (finish == "stop")

    def emit(piece):
        _, parts, _, _, finish = piece
        out.extend(answer.add(parts))
        if finish:
            out.extend(answer.close() + answer.last(finish, c))

    c = Choice(api, "x", 0, SamplingParams(stop_ids=(api.fmt.eos,)), [], True, emit, Reasoning(True), Calls("hermes", KNOWN))
    c.start([1], None)
    for i, t in enumerate(ids):
        api.engine.handler(TokenEvent("x", None, t, i, finish if i == len(ids) - 1 else None, cached=4 if not i else None))
    return out, len(ids)


def test_message_events(tool_dir):
    m = Message("m", 10)
    out, n = play(tool_dir, m)
    assert [e["type"] for e in out if e["type"] != "content_block_delta"] == [
        "message_start", *["content_block_start", "content_block_stop"] * 3, "message_delta", "message_stop"]
    whole = m.whole()
    assert [b["type"] for b in whole["content"]] == ["thinking", "text", "tool_use"] and whole["content"][2]["input"] == {"city": "Paris"}
    assert whole["stop_reason"] == "tool_use" and whole["usage"] == {"input_tokens": 6, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 0, "output_tokens": n}
    for i, field in enumerate(("thinking", "text", "partial_json")):
        said = "".join(e["delta"][field] for e in out if e["type"] == "content_block_delta" and e["index"] == i)
        assert said == ("hm", "Let me see.", '{"city": "Paris"}')[i]
    cut = Message("m", 10)
    play(tool_dir, cut, SAID[:-20], "length")
    assert cut.whole()["content"][2]["input"] == {} and cut.reason == "max_tokens"
    anthropic = pytest.importorskip("anthropic")
    from pydantic import TypeAdapter
    from anthropic.types import RawMessageStreamEvent
    for e in out:
        TypeAdapter(RawMessageStreamEvent).validate_python(e)
    anthropic.types.Message.model_validate(whole)


def test_response_events(tool_dir):
    kept = []
    r = Response({"tools": []}, "m", 10, kept.append)
    out, n = play(tool_dir, r)
    assert [e["sequence_number"] for e in out] == list(range(len(out))) and out[-1]["type"] == "response.completed" and kept == [r]
    assert [(i["type"], i["status"]) for i in r.about["output"]] == [("reasoning", "completed"), ("message", "completed"), ("function_call", "completed")]
    assert r.about["usage"]["output_tokens_details"]["reasoning_tokens"] > 0 and r.about["usage"]["input_tokens_details"]["cached_tokens"] == 4
    assert "".join(e["delta"] for e in out if e["type"] == "response.function_call_arguments.delta") == r.about["output"][2]["arguments"] == '{"city": "Paris"}'
    pytest.importorskip("openai")
    from openai.types.responses import Response as Theirs, ResponseStreamEvent
    from pydantic import TypeAdapter
    for e in out:
        TypeAdapter(ResponseStreamEvent).validate_python(e)
    Theirs.model_validate(r.about)


def serve(path, go, **kw):
    async def main():
        cfg = EngineConfig(max_len=1024, num_blocks=200, device="cpu", dtype=torch.float32)
        async with TestServer(Server(path, cfg, api_key="k", **kw).app()) as s:
            await go(s)
    asyncio.run(main())


def test_responses_over_http(tool_dir):
    pytest.importorskip("xgrammar")

    async def go(server):
        async with TestClient(server) as c:
            async def ask(status=200, **body):
                r = await c.post("/v1/responses", json={"max_output_tokens": 80, "temperature": 0, **body}, headers={"Authorization": "Bearer k"})
                assert r.status == status, await r.text()
                return await r.json()

            tool = {"type": "function", "name": "weather", "parameters": SCHEMA}
            first = await ask(input="weather?", instructions="hello", tools=[tool], tool_choice="required")
            call, = first["output"]
            assert call["type"] == "function_call" and json.loads(call["arguments"])["city"] in ("Paris", "Rome") and first["status"] == "completed"
            result = {"type": "function_call_output", "call_id": call["call_id"], "output": "sunny"}
            stated = await ask(input=[{"role": "developer", "content": "hello"}, {"role": "user", "content": [{"type": "input_text", "text": "weather?"}]}, call, result], tools=[tool])
            linked = await ask(input=[result], instructions="hello", tools=[tool], previous_response_id=first["id"])
            assert linked["output"][0]["content"] == stated["output"][0]["content"] and linked["usage"]["input_tokens"] == stated["usage"]["input_tokens"]
            assert linked["status"] == "incomplete" and linked["incomplete_details"] == {"reason": "max_output_tokens"}
            path, key = f"/v1/responses/{first['id']}", {"Authorization": "Bearer k"}
            assert (await (await c.get(path, headers=key)).json())["output"] == [call] and (await c.delete(path, headers=key)).status == 200
            assert (await c.get(path, headers=key)).status == 404
            await ask(404, input="x", previous_response_id=first["id"])
            hidden = await ask(input="hello", store=False, max_output_tokens=400, temperature=1, seed=1, text={"format": {"type": "json_schema", "name": "x", "schema": SCHEMA}})
            assert json.loads(hidden["output"][0]["content"][0]["text"])["city"] and (await c.get(f"/v1/responses/{hidden['id']}", headers=key)).status == 404
            for bad in ({}, {"input": "x", "background": True}, {"input": "x", "tools": [{"type": "web_search"}]}, {"input": [{"role": "user", "content": [{"type": "input_image"}]}]}):
                await ask(400, **bad)
    serve(tool_dir, go)


def test_with_their_clients(tool_dir):
    anthropic, openai = pytest.importorskip("anthropic"), pytest.importorskip("openai")
    pytest.importorskip("xgrammar")

    async def go(server):
        base = f"http://127.0.0.1:{server.port}"
        async with anthropic.AsyncAnthropic(api_key="k", base_url=base) as a, openai.AsyncOpenAI(api_key="k", base_url=base + "/v1") as o:
            tools = [{"name": "weather", "description": "d", "input_schema": SCHEMA}]
            turns = [{"role": "user", "content": "weather?"}]
            options = dict(model="m", system="hello", tools=tools, max_tokens=50)
            m = await a.messages.create(messages=turns, tool_choice={"type": "tool", "name": "weather"}, **options)
            use, = m.content
            assert m.stop_reason == "tool_use" and use.input["city"] in ("Paris", "Rome")
            turns += [{"role": "assistant", "content": m.content}, {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": use.id, "content": [{"type": "text", "text": "sunny"}]}, {"type": "text", "text": "thanks"}]}]
            async with a.messages.stream(messages=turns, **options) as s:
                text = "".join([t async for t in s.text_stream])
                final = await s.get_final_message()
            assert final.content[0].text == text and final.usage.output_tokens and final.stop_reason in ("end_turn", "max_tokens")
            counted = await a.messages.count_tokens(model="m", system="hello", tools=tools, messages=turns)
            assert counted.input_tokens == final.usage.input_tokens + final.usage.cache_read_input_tokens
            plain = dict(model="m", messages=[{"role": "user", "content": "hello"}], max_tokens=30, extra_body={"ignore_eos": True, "temperature": 0})
            free = (await a.messages.create(**plain)).content[0].text
            cut = await a.messages.create(**plain, stop_sequences=[free[5:7]])
            assert cut.stop_reason == "stop_sequence" and cut.stop_sequence == free[5:7]
            with pytest.raises(anthropic.BadRequestError):
                await a.messages.create(model="m", messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "http://x"}}]}], max_tokens=1)
            with pytest.raises(anthropic.AuthenticationError):
                await a.with_options(api_key="wrong").messages.create(model="m", messages=turns, max_tokens=1)

            events = [e async for e in await o.responses.create(model="m", input="hello", max_output_tokens=12, stream=True)]
            words = [e.delta for e in events if e.type == "response.output_text.delta"]
            assert "".join(words) == events[-1].response.output_text and events[-1].type in ("response.incomplete", "response.completed")
            vectors = await o.embeddings.create(model="m", input=["hello", "how are you"])  # asks for base64
            again = await o.embeddings.create(model="m", input="hello", encoding_format="float", dimensions=8)
            assert len(vectors.data) == 2 and abs(sum(x * x for x in vectors.data[1].embedding) - 1) < 1e-4
            assert len(again.data[0].embedding) == 8 and vectors.data[0].embedding[0] / vectors.data[0].embedding[1] == pytest.approx(
                again.data[0].embedding[0] / again.data[0].embedding[1], rel=1e-3)
    serve(tool_dir, go)


def test_numbers_over_http(model_dir):
    async def go(server):
        async with TestClient(server) as c:
            async def ask(path, status=200, **body):
                r = await c.post(path, json=body, headers={"Authorization": "Bearer k"})
                assert r.status == status, await r.text()
                return await r.json()

            ids = await ask("/tokenize", prompt="hello world")
            assert (await ask("/detokenize", tokens=ids["tokens"]))["text"] == "hello world" and ids["count"] == len(ids["tokens"])
            assert (await ask("/tokenize", prompt=["hello", "a"]))["count"] == [len(x) for x in (await ask("/tokenize", prompt=["hello", "a"]))["tokens"]]
            raw = await ask("/v1/score", query="hello ", items=["world", "you"], label_token_ids=[5, 6, 7])
            scaled = await ask("/v1/score", query="hello ", items=["world", "you"], label_token_ids=[5, 6, 7], apply_softmax=True)
            for a, b in zip(raw["scores"], scaled["scores"]):
                assert sum(b) == pytest.approx(1) and [x / sum(a) for x in a] == pytest.approx(b, rel=1e-4)
            assert "single tokens" in (await ask("/v1/rerank", 400, query="q", documents=["a"]))["error"]["message"]
            for path, bad in (("/v1/embeddings", {}), ("/v1/embeddings", {"input": []}), ("/v1/embeddings", {"input": "x", "dimensions": 10**6}), ("/v1/embeddings", {"input": [10**9]}),
                              ("/v1/score", {"query": "a", "items": [[1]], "label_token_ids": [1]}), ("/v1/score", {"query": "a", "items": "b", "label_token_ids": []}), ("/tokenize", {})):
                await ask(path, 400, **bad)
            assert (await (await c.get("/stats", headers={"Authorization": "Bearer k"})).json())["sessions"] == 0
    serve(model_dir, go)
