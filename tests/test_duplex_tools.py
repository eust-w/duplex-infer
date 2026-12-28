"""Functions called in a conversation that goes on. What the model says is made up; the log has to be what its template writes."""
import json
import shutil

import pytest
from test_dialects import SCHEMA, tool_dir  # noqa: F401

from duplex_infer.conversation import ChatFormat, Conversation
from duplex_infer.engine import TokenEvent
from duplex_infer.realtime import ChatTalk

TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": SCHEMA}}]
CALL = '<tool_call>{"name": "weather", "arguments": {"city": "Paris"}}</tool_call>'


class Rig:
    """Applies edits to a log like the engine does."""

    def __init__(self, tool_dir, **kw):
        self.fmt = ChatFormat(tool_dir)
        self.log, self.marks, self.tag, self.out = [], {}, None, []
        self.conv = Conversation(self.fmt, "hello", tools=TOOLS, **kw)
        self.edit([self.conv.preamble])

    def edit(self, edits):
        for e in edits:
            if e.keep is not None:
                n = e.keep if isinstance(e.keep, int) else self.marks[e.keep[0]] + e.keep[1]
                assert 0 <= n <= len(self.log)
                del self.log[n:]
                self.marks = {k: v for k, v in self.marks.items() if v <= n}
            if e.close is not None and self.log[-1] != e.close:
                self.log.append(e.close)
            self.log += e.append
            if e.mark:
                self.marks[e.mark] = len(self.log)
            self.log += e.tail
            if e.generate is not None:
                self.tag = e.tag if e.generate else None

    def send(self, kind, **kw):
        edits, out = self.conv.handle({"type": kind, **kw})
        self.edit(edits)
        self.out += out
        return out

    def say(self, text, end=True):
        got = []
        for t in self.fmt.encode(text) + [self.fmt.eos] * end:
            self.log.append(t)
            finish = "stop" if t == self.fmt.eos else None
            tag, self.tag = self.tag, None if finish else self.tag
            edits, out = self.conv.on_token(TokenEvent("s", tag, t, len(self.log), finish))
            self.edit(edits)
            got += out
        self.out += got
        return got

    def text(self):
        return self.fmt.tk.decode(self.log, skip_special_tokens=False)

    def written(self, *turns, answer=True):
        return self.fmt.chat.render([{"role": "system", "content": "hello"}, *turns], TOOLS, False, answer)


def user(text):
    return {"role": "user", "content": text}


def called(m):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": m["call_id"], "type": "function", "function": {"name": m["name"], "arguments": m["arguments"]}}]}


def result(text):
    return {"role": "tool", "content": text}


def test_a_call_and_its_result(tool_dir):  # noqa: F811
    r = Rig(tool_dir)
    r.send("input.append", text="weather?")
    r.send("input.commit")
    assert r.text() == r.written(user("weather?"))
    call, done = r.say(CALL)
    assert call["type"] == "response.tool_call" and call["name"] == "weather" and json.loads(call["arguments"]) == {"city": "Paris"}
    assert done["reason"] == "tool_calls"
    r.send("playback", response_id=done["response_id"], tokens=1)  # does not take the call back
    with pytest.raises(ValueError, match="no call"):
        r.send("tool.result", call_id="x", output="")
    assert [m["type"] for m in r.send("tool.result", call_id=call["call_id"], output="sunny")] == ["response.created"]
    history = user("weather?"), called(call), result("sunny")
    assert r.text() == r.written(*history)
    said = r.say("It is sunny")
    assert "".join(m.get("text", "") for m in said) == "It is sunny" and said[-1]["reason"] == "stop"
    r.send("input.append", text="thanks")
    r.send("input.commit")
    assert r.text() == r.written(*history, {"role": "assistant", "content": "It is sunny"}, user("thanks"))


def test_a_template_that_writes_the_last_answer_differently(tool_dir, tmp_path):  # noqa: F811
    """Qwen3's puts an empty think block into an answer that nothing follows."""
    d = tmp_path / "m"
    shutil.copytree(tool_dir, d)
    form = (d / "chat_template.jinja").read_text()
    changed = form.replace("{%- else %}<｜Assistant｜>", "{%- else %}<｜Assistant｜>{% if loop.last %}<think>\n\n</think>{% endif %}")
    assert changed != form
    (d / "chat_template.jinja").write_text(changed)
    call = [{"id": "a", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}]
    same = [ChatFormat(str(x)).results(call * n, ["sunny"] * n, TOOLS, False) for n in (1, 2) for x in (tool_dir, d)]
    assert same[0] == same[1] and same[2] == same[3] and same[0] != same[2]


def test_what_deepseek_makes_up_after_a_call_is_cut(tool_dir):  # noqa: F811
    r = Rig(tool_dir)
    r.fmt.chat.form = "deepseek"
    r.send("input.append", text="weather?")
    r.send("input.commit")
    said = '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>weather<｜tool▁sep｜>{"city": "Paris"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    out = r.say(said + " It is sunny.")
    assert [m["type"] for m in out] == ["response.tool_call", "response.done"] and r.tag is None


def test_the_user_goes_on_before_the_result(tool_dir):  # noqa: F811
    r = Rig(tool_dir)
    r.send("input.append", text="weather?")
    r.send("input.commit")
    call = r.say(CALL)[0]
    r.send("input.append", text="and be")
    assert r.send("tool.result", call_id=call["call_id"], output="sunny") == []
    r.send("input.append", text=" quick")
    r.send("input.commit")
    assert r.text() == r.written(user("weather?"), called(call), result("sunny"), user("and be quick"))


def test_a_result_while_the_model_speaks(tool_dir):  # noqa: F811
    r = Rig(tool_dir)
    r.send("input.append", text="weather?")
    r.send("input.commit")
    call = r.say(CALL)[0]
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.say("one mo", end=False)
    assert r.send("tool.result", call_id=call["call_id"], output="sunny") == []
    assert [m["type"] for m in r.say("ment")][-2:] == ["response.done", "response.created"]
    assert r.text().endswith("one moment<｜end▁of▁sentence｜><｜User｜><tool_response>sunny</tool_response><｜Assistant｜>")


def test_interrupting_the_answer_to_a_result(tool_dir):  # noqa: F811
    r = Rig(tool_dir)
    r.send("input.append", text="weather?")
    r.send("input.commit")
    call = r.say(CALL)[0]
    r.send("tool.result", call_id=call["call_id"], output="sunny")
    before = r.text()
    r.send("input.append", text="wait")  # before anything was said: the result stays
    assert r.text() == before + "<｜end▁of▁sentence｜><｜User｜>wait"
    assert r.send("response.resume")[0]["type"] == "response.resumed" and r.text() == before
    r.say("It is su", end=False)
    r.send("input.append", text="wait")
    r.send("response.resume")
    assert "".join(m.get("text", "") for m in r.say("nny")) == "nny" and r.text() == before + "It is sunny<｜end▁of▁sentence｜>"


def test_text_around_calls_and_several_of_them(tool_dir):  # noqa: F811
    r = Rig(tool_dir)
    r.send("input.append", text="weather?")
    r.send("input.commit")
    out = r.say("Let me see.\n" + CALL + "\n" + CALL)
    calls = [m for m in out if m["type"] == "response.tool_call"]
    assert "".join(m.get("text", "") for m in out) == "Let me see." and len(calls) == 2
    assert r.send("tool.result", call_id=calls[1]["call_id"], output="b") == []
    assert r.send("tool.result", call_id=calls[0]["call_id"], output="a")
    assert r.text().endswith("<tool_response>a</tool_response><｜User｜><tool_response>b</tool_response><｜Assistant｜>")


def test_realtime(tool_dir):  # noqa: F811
    r = Rig(tool_dir)
    r.log, r.marks = [], {}
    talk = ChatTalk(r.fmt, "m", lambda preamble: r.edit([preamble]), r.edit)
    flat = {"type": "function", "name": "weather", "parameters": SCHEMA}

    def send(kind, **kw):
        return talk.receive(json.dumps({"type": kind, **kw}))

    def say(text):
        out = []
        for t in r.fmt.encode(text) + [r.fmt.eos]:
            r.log.append(t)
            out += talk.token(TokenEvent("s", r.tag, t, len(r.log), "stop" if t == r.fmt.eos else None))
        return out

    assert send("session.update", session={"type": "realtime", "instructions": "hello", "tools": [flat]})[0]["session"]["tools"] == [flat]
    asked = send("conversation.item.create", item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]})[-1]["item"]["id"]
    assert [e["type"] for e in send("response.create")] == ["response.created"]
    out = say(CALL)
    done = out[-1]["response"]
    item, = done["output"]
    assert done["status"] == "completed" and item["type"] == "function_call" and json.loads(item["arguments"]) == {"city": "Paris"}
    assert next(e for e in out if e["type"] == "conversation.item.added")["previous_item_id"] == asked
    answer = send("conversation.item.create", previous_item_id=item["id"], item={"type": "function_call_output", "call_id": item["call_id"], "output": "sunny"})
    assert [e["type"] for e in answer] == ["conversation.item.added", "conversation.item.done"]
    more = send("response.create")
    assert r.text() == r.written(user("weather?"), called(item), result("sunny"))
    more += say("sunny")
    assert more[-1]["response"]["output"][0]["content"][0]["text"] == "sunny"
    pytest.importorskip("openai")
    from openai.types.realtime.realtime_server_event import RealtimeServerEvent
    from pydantic import TypeAdapter
    for e in out + answer + more:
        TypeAdapter(RealtimeServerEvent).validate_python(e)
