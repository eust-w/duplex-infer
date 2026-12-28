"""/v1/realtime: the protocol of OpenAI's Realtime API, for the clients that exist for it.

Two kinds of models speak it. One that listens and speaks at once (voice.py) gets sound all the time; the whole
session is one response, because such a model decides by itself when to talk. A chat model gets text, images and
recordings if it was made for them, and answers upon response.create. What a client asks for and cannot have is an error if it would change the answers;
other settings are ignored, and session.updated tells what is in effect.
"""
from __future__ import annotations

import base64
import json
import uuid
from dataclasses import fields, replace

import numpy as np

from .conversation import Conversation

RATE = 24000
PCM = {"type": "audio/pcm", "rate": RATE}
NO_LIMIT = 1 << 30
SOUND = f"data:audio/pcm;rate={RATE};base64,"  # what clients send
HERE = {"output_index": 0, "content_index": 0}


class Refused(ValueError):
    def __init__(self, message: str, code: str = "not_supported", param: str | None = None):
        super().__init__(message)
        self.code, self.param = code, param


def new_id(kind: str) -> str:
    return f"{kind}_{uuid.uuid4().hex[:24]}"


def event(kind: str, **rest) -> dict:
    return {"type": kind, "event_id": new_id("event"), **rest}


def failure(e: Exception | str, cause: str | None = None, server: bool = False) -> dict:
    return event("error", error={"type": "server_error" if server else "invalid_request_error", "message": str(e),
                                 "code": getattr(e, "code", "server_error" if server else "invalid_value"),
                                 "param": getattr(e, "param", None), "event_id": cause})


def merge(events: list[dict]) -> list[dict]:
    """Joins consecutive pieces of text, which only pile up when the client or the server falls behind."""
    out: list[dict] = []
    for e in events:
        if out and e["type"] == out[-1]["type"] and e["type"] in ("response.output_text.delta", "response.output_audio_transcript.delta") \
                and e["item_id"] == out[-1]["item_id"]:
            out[-1] = {**e, "delta": out[-1]["delta"] + e["delta"]}
        else:
            out.append(e)
    return out


class Reply:
    """A response with a message, of text or of sound with its transcript, and perhaps calls of functions."""

    def __init__(self, sound: bool, previous: str | None, id: str | None = None, **about):
        self.sound, self.previous, self.id, self.item, self.text = sound, previous, id or new_id("resp"), new_id("item"), ""
        self.about = {"output_modalities": ["audio" if sound else "text"], **about}
        self.place = {"response_id": self.id, "item_id": self.item, **HERE}
        self.begun, self.calls = False, []

    def _message(self, status: str, content: bool) -> dict:
        part = {"type": "output_audio", "transcript": self.text} if self.sound else {"type": "output_text", "text": self.text}
        return {"id": self.item, "object": "realtime.item", "type": "message", "role": "assistant", "status": status,
                "content": [part] if content else []}

    def _response(self, status: str, output: list, **rest) -> dict:
        return {"id": self.id, "object": "realtime.response", "status": status, "output": output, **self.about, **rest}

    def _part(self) -> dict:
        return {"type": "audio", "transcript": self.text} if self.sound else {"type": "text", "text": self.text}

    def begin(self, message: bool = True) -> list[dict]:
        """message: start that as well, rather than when there is something to say."""
        return [event("response.created", response=self._response("in_progress", []))] + (self._begin() if message else [])

    def _begin(self) -> list[dict]:
        self.begun = True
        item = self._message("in_progress", False)
        return [event("response.output_item.added", response_id=self.id, output_index=0, item=item),
                event("conversation.item.added", previous_item_id=self.previous, item=item),
                event("response.content_part.added", **self.place, part=self._part())]

    def say(self, text: str = "", sound: bytes = b"") -> list[dict]:
        out = [] if self.begun else self._begin()
        self.text += text
        if text:
            out.append(event("response.output_audio_transcript.delta" if self.sound else "response.output_text.delta", **self.place, delta=text))
        if sound:
            out.append(event("response.output_audio.delta", **self.place, delta=base64.b64encode(sound).decode()))
        return out

    def call(self, call_id: str, name: str, arguments: str) -> list[dict]:
        previous = self.calls[-1]["id"] if self.calls else self.item if self.begun else self.previous
        item = {"id": new_id("item"), "object": "realtime.item", "type": "function_call", "status": "in_progress", "call_id": call_id, "name": name, "arguments": ""}
        done = {**item, "status": "completed", "arguments": arguments}
        place = {"response_id": self.id, "output_index": self.begun + len(self.calls)}
        self.calls.append(done)
        words = {**place, "item_id": item["id"], "call_id": call_id}
        return [event("response.output_item.added", **place, item=item), event("conversation.item.added", previous_item_id=previous, item=item),
                event("response.function_call_arguments.delta", **words, delta=arguments),
                event("response.function_call_arguments.done", **words, name=name, arguments=arguments),
                event("conversation.item.done", previous_item_id=previous, item=done), event("response.output_item.done", **place, item=done)]

    @property
    def last(self) -> str | None:
        """The last item of the conversation, with this response."""
        return self.calls[-1]["id"] if self.calls else self.item if self.begun else self.previous

    def end(self, status: str = "completed", reason: str | None = None, error: str | None = None, tokens: int | None = None, read: int = 0) -> list[dict]:
        out = [] if self.begun or self.calls else self._begin()
        item = self._message("completed" if status == "completed" else "incomplete", True)
        if not self.begun:
            item = None
        elif self.sound:
            out += [event("response.output_audio.done", **self.place), event("response.output_audio_transcript.done", **self.place, transcript=self.text)]
        else:
            out += [event("response.output_text.done", **self.place, text=self.text)]
        details = {"type": status, **({"reason": reason} if reason else {}), **({"error": {"type": "server_error", "code": error}} if error else {})}
        if item:
            out += [event("response.content_part.done", **self.place, part=self._part()),
                    event("conversation.item.done", previous_item_id=self.previous, item=item),
                    event("response.output_item.done", response_id=self.id, output_index=0, item=item)]
        return out + [event("response.done", response=self._response(status, [item] * bool(item) + self.calls, status_details=details,
                                                                    usage=None if tokens is None else {
                                                                        "input_tokens": read, "output_tokens": tokens, "total_tokens": read + tokens}))]


def _settings(m: dict) -> dict:
    s = m.get("session")
    if not isinstance(s, dict):
        raise Refused("session.update needs a session", "invalid_value", "session")
    if s.get("type", "realtime") != "realtime":
        raise Refused("only sessions of type realtime are supported", param="session.type")
    return s


def _function(t: dict) -> dict:
    """From the way functions are written here to that of chat completions."""
    if t.get("type") != "function" or not isinstance(t.get("name"), str):
        raise Refused("only tools of type function, with a name, are supported", param="session.tools")
    return {"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters") if t.get(k) is not None}}


def _parse(data: str) -> dict:
    m = json.loads(data)
    if not isinstance(m, dict) or not isinstance(m.get("type"), str):
        raise Refused("expected an object with a type", "invalid_value", "type")
    return m


class VoiceTalk:
    """A session with a model that listens and speaks at once. ``call`` starts it and takes the sound."""

    SAMPLING = {"temperature": "text_temperature", "top_k": "text_top_k", "audio_temperature": "temperature", "audio_top_k": "top_k", "seed": "seed"}

    def __init__(self, call, voice_type, words, model: str):
        self.call, self.words, self.model, self.id = call, words, model, new_id("sess")
        self.Voice, self.voice, self.rest, self.reply = voice_type, voice_type(), b"", None

    def session(self) -> dict:
        v = self.voice
        out = {"format": PCM, **({"voice": v.voice} if v.voice else {})}
        return {"type": "realtime", "object": "realtime.session", "id": self.id, "model": self.model, "output_modalities": ["audio"],
                "instructions": v.instructions or "", "audio": {"input": {"format": PCM, "turn_detection": None}, "output": out}, "tools": [],
                "sglang": {"sampling": {theirs: getattr(v, ours) for theirs, ours in self.SAMPLING.items() if getattr(v, ours) is not None}}}

    def begin(self) -> list[dict]:
        return [event("session.created", session=self.session())]

    def refuse(self, e: Exception, data) -> list[dict]:
        try:
            cause = json.loads(data).get("event_id")
        except (ValueError, TypeError, AttributeError):
            cause = None
        return [failure(e, cause if isinstance(cause, str) else None)]

    def receive(self, data) -> list[dict]:
        m = _parse(data)
        kind = m["type"]
        if kind == "input_audio_buffer.append":
            if not self.call.started:
                self.call.start(self.voice)
            sound = self.rest + base64.b64decode(m["audio"], validate=True)
            whole = len(sound) // 2 * 2
            self.rest = sound[whole:]
            self.call.sound(np.frombuffer(sound[:whole], "<i2"))
            return []
        if kind == "session.update":
            return self._update(_settings(m))
        if kind == "input_audio_buffer.clear":  # everything has been heard already
            self.rest = b""
            return [event("input_audio_buffer.cleared")]
        if kind in ("input_audio_buffer.commit", "response.create", "response.cancel", "conversation.item.create", "conversation.item.truncate"):
            raise Refused(f"{kind}: this model listens all the time and decides by itself when to speak")
        raise Refused(f"unknown or unsupported event {kind!r}", param="type")

    def _update(self, s: dict) -> list[dict]:
        if s.get("tools"):
            raise Refused("this model does not call functions", param="session.tools")
        audio, extra = s.get("audio") or {}, s.get("sglang") or {}
        for side in ("input", "output"):
            given = (audio.get(side) or {}).get("format")
            if given and (given.get("type") != PCM["type"] or given.get("rate", RATE) != RATE):
                raise Refused("only audio/pcm at 24000 Hz is supported", param=f"session.audio.{side}.format")
        if s.get("output_modalities") and "audio" not in s["output_modalities"]:
            raise Refused("this model always speaks", param="session.output_modalities")
        new = {f.name: getattr(self.voice, f.name) for f in fields(self.voice)}
        if s.get("instructions") is not None:
            new["instructions"] = s["instructions"]
        voice = extra.get("voice", (audio.get("output") or {}).get("voice"))
        if voice is not None:
            new["voice"] = voice.get("id") if isinstance(voice, dict) else voice
        for name, value in (extra.get("sampling") or {}).items():
            if name not in self.SAMPLING:
                raise Refused(f"unknown setting {name!r}", param=f"session.sglang.sampling.{name}")
            new[self.SAMPLING[name]] = value
        voice = self.Voice(**new)
        if self.call.started and voice != self.voice:
            raise Refused("voice, instructions and sampling cannot change once there has been sound")
        self.voice = voice
        return [event("session.updated", session=self.session())]

    def write(self, frame) -> list[dict]:
        out = []
        if frame.error:
            return [failure(frame.error, server=True)] + (self.reply.end("failed", error="server_error") if self.reply else [])
        if frame.sound is None:
            return out
        if not self.reply:
            self.reply = Reply(True, None)
            out = self.reply.begin()
        return out + self.reply.say(self.words(frame.text), frame.sound)


class ChatTalk:
    """A session with a chat model, in text. ``edit`` hands edits to the engine, ``open`` starts the session there."""

    def __init__(self, fmt, model: str, open, edit, hears: bool = False):
        self.fmt, self.model, self.open, self.edit, self.id = fmt, model, open, edit, new_id("sess")
        self.instructions, self.options, self.conv, self.reply, self.last = "", {}, None, None, None
        self.metadata, self.limit, self.tools, self.buffer = None, None, [], []
        self.hears = hears

    def session(self) -> dict:
        return {"type": "realtime", "object": "realtime.session", "id": self.id, "model": self.model, "output_modalities": ["text"],
                "instructions": self.instructions, "tools": self.tools, "tool_choice": "auto",
                "max_output_tokens": "inf" if self.options.get("max_tokens") == NO_LIMIT else self.options.get("max_tokens", 512)}

    def begin(self) -> list[dict]:
        return [event("session.created", session=self.session())]

    refuse = VoiceTalk.refuse

    def media(self, data) -> list[tuple[str, str]]:
        """What images and recordings an event has or refers to, as their kinds and URLs. They have to be opened before
        it is given to receive()."""
        if '"input_audio_buffer.commit"' in data and self.buffer:
            return [("audio", SOUND + base64.b64encode(b"".join(self.buffer)).decode())]
        if "input_image" not in data and "input_audio" not in data:
            return []
        content = (_parse(data).get("item") or {}).get("content") or []
        return [("image", p.get("image_url")) if p["type"] == "input_image" else ("audio", SOUND + p.get("audio", ""))
                for p in content if p.get("type") in ("input_image", "input_audio")]

    def _hear(self, kind: str, m: dict, seen: list) -> list[dict]:
        if kind == "input_audio_buffer.append":
            self.buffer.append(base64.b64decode(m["audio"], validate=True))
            if sum(map(len, self.buffer)) > 2 ** 27:
                self.buffer.clear()
                raise Refused("the buffer is full, and was cleared", "invalid_value", "audio")
            return []
        if kind == "input_audio_buffer.clear":
            self.buffer.clear()
            return [event("input_audio_buffer.cleared")]
        if not seen:
            raise Refused("the buffer is empty", "input_audio_buffer_commit_empty")
        self.buffer.clear()
        item = {"id": new_id("item"), "type": "message", "role": "user", "content": [{"type": "input_audio"}]}
        return [event("input_audio_buffer.committed", item_id=item["id"], previous_item_id=self.last), *self._item({"item": item}, seen)]

    def receive(self, data, pictures=()) -> list[dict]:
        m = _parse(data)
        kind = m["type"]
        if kind == "session.update":
            return self._update(_settings(m))
        if kind == "conversation.item.create":
            return self._item(m, list(pictures))
        if self.hears and kind in ("input_audio_buffer.append", "input_audio_buffer.commit", "input_audio_buffer.clear"):
            return self._hear(kind, m, list(pictures))
        if kind == "response.create":
            return self._answer(m.get("response") or {})
        if kind == "response.cancel":
            if not self.reply or m.get("response_id") not in (None, self.reply.id):
                raise Refused("there is no such response to cancel", "response_cancel_not_active")
            return self._apply(self.conv.handle({"type": "response.cancel"}))
        if kind.startswith("input_audio_buffer.") or kind == "conversation.item.truncate":
            raise Refused(f"{kind}: not for this model; create items with input_text")
        raise Refused(f"unknown or unsupported event {kind!r}", param="type")

    @staticmethod
    def _limit(value) -> int:
        return NO_LIMIT if value == "inf" else int(value)

    def _update(self, s: dict) -> list[dict]:
        if s.get("output_modalities") and "text" not in s["output_modalities"]:
            raise Refused("this model only writes text", param="session.output_modalities")
        words, options = s.get("instructions"), dict(self.options)
        if words is not None and not isinstance(words, str):
            raise Refused("instructions have to be text", "invalid_value", "session.instructions")
        if words is not None and self.conv and words != self.instructions:
            raise Refused("instructions cannot change once the conversation has begun", param="session.instructions")
        tools = s.get("tools")
        if s.get("tool_choice") not in (None, "auto", "none"):
            raise Refused("tool_choice has to be auto or none", param="session.tool_choice")
        if s.get("tool_choice") == "none":
            tools = []
        if tools and not self.fmt.chat.form:
            raise Refused("this model was not made to call functions", param="session.tools")
        if tools is not None and tools != self.tools:
            if self.conv:
                raise Refused("tools cannot change once the conversation has begun", param="session.tools")
            options["tools"] = [_function(t) for t in tools]
        if s.get("max_output_tokens") is not None:
            options["max_tokens"] = self._limit(s["max_output_tokens"])
        for name, value in ((s.get("sglang") or {}).get("sampling") or {}).items():
            if name not in ("temperature", "top_p"):
                raise Refused(f"unknown setting {name!r}", param=f"session.sglang.sampling.{name}")
            options[name] = float(value)
        Conversation(self.fmt, **options)  # complains about bad values
        self.options, self.tools = options, self.tools if tools is None else tools
        if words is not None:
            self.instructions = words
        if self.conv:
            self.conv.params = replace(self.conv.params, **{k: v for k, v in options.items() if k != "tools"})
        return [event("session.updated", session=self.session())]

    def _begin(self) -> None:
        if not self.conv:
            self.conv = Conversation(self.fmt, self.instructions, policy="queue", respond=False, **self.options)
            self.open(self.conv.preamble)

    def _item(self, m: dict, seen: list) -> list[dict]:
        item, after = m["item"], m.get("previous_item_id")
        if item.get("type") == "function_call_output":
            return self._result(item, after)
        if item.get("type") != "message" or item.get("role") not in ("user", "system"):
            raise Refused("only messages of the user, and of the system before the first of those, can be created", param="item")
        if after is not None and after != self.last:
            raise Refused("items can only be added at the end", param="previous_item_id")
        parts = item["content"]
        if not parts or any(p.get("type") not in ("input_image", "input_audio") and (p.get("type") != "input_text" or not isinstance(p.get("text"), str)) for p in parts):
            raise Refused("content has to be of type input_text, input_image or input_audio", param="item.content")
        if seen and item["role"] == "system":
            raise Refused("only messages of the user can have images or sound", param="item.content")
        marks = iter(seen)
        text = "".join(next(marks).text if p["type"] != "input_text" else p["text"] for p in parts)
        more = []
        if item["role"] == "system":
            if self.conv:
                raise Refused("a system message has to come first", param="item.role")
            self.instructions = "\n".join(filter(None, (self.instructions, text)))
        else:
            self._begin()
            self.edit(self.conv.show([p for s in seen for p in s.pictures]))
            before = self.conv.buffer if self.conv._generating() else self.conv.text
            more = self._apply(self.conv.handle({"type": "input.append", "text": ("\n" if before else "") + text}))
        done = {"id": item.get("id") or new_id("item"), "object": "realtime.item", "type": "message", "role": item["role"], "status": "completed",
                "content": [{k: p[k] for k in ("type", "text") if k in p} for p in parts]}
        previous, self.last = self.last, done["id"]
        return [event(f"conversation.item.{k}", previous_item_id=previous, item=done) for k in ("added", "done")] + more

    def _result(self, item: dict, after) -> list[dict]:
        if not self.conv or after is not None and after != self.last:
            raise Refused("a result can only be added at the end, after the call", param="previous_item_id")
        more = self._apply(self.conv.handle({"type": "tool.result", "call_id": item.get("call_id"), "output": item.get("output")}))
        done = {"id": item.get("id") or new_id("item"), "object": "realtime.item", "type": "function_call_output", "status": "completed",
                "call_id": item["call_id"], "output": item["output"]}
        previous, self.last = self.last, done["id"]
        return [event(f"conversation.item.{k}", previous_item_id=previous, item=done) for k in ("added", "done")] + more

    def _answer(self, r: dict) -> list[dict]:
        if self.reply:
            raise Refused(f"response {self.reply.id} is still in progress", "conversation_already_has_active_response")
        for name in ("instructions", "input", "tools", "audio", "prompt"):
            if r.get(name):
                raise Refused(f"response.create with {name} is not supported", param=f"response.{name}")
        if r.get("conversation", "auto") != "auto" or (r.get("output_modalities") and "text" not in r["output_modalities"]):
            raise Refused("answers are text and belong to the conversation", param="response")
        if not self.conv or not self.conv.text and self.conv.due is None:
            raise Refused("there is no new user message to answer, nor results of all calls", "invalid_value")
        params = self.conv.params
        if r.get("max_output_tokens") is not None:
            self.conv.params = replace(params, max_tokens=self._limit(r["max_output_tokens"]))
        self.metadata = r.get("metadata")
        try:
            return self._apply(self.conv.handle({"type": "input.commit"}))
        finally:
            self.conv.params = params

    def token(self, ev) -> list[dict]:
        return self._apply(self.conv.on_token(ev))

    def _apply(self, result) -> list[dict]:
        edits, messages = result
        self.edit(edits)
        out = []
        for m in messages:
            if m["type"] == "response.created":
                self.reply = Reply(False, self.last, **({"metadata": self.metadata} if self.metadata else {}))
                self.before = self.last
                if not self.tools:
                    self.last = self.reply.item
                out += self.reply.begin(message=not self.tools)
            elif m["type"] == "response.delta":
                out += self.reply.say(m["text"])
            elif m["type"] == "response.tool_call":
                out += self.reply.call(m["call_id"], m["name"], m["arguments"])
            elif m["type"] == "error":
                out.append(failure(m["message"], server=True))
            elif m["type"] == "response.done":
                how = {"stop": ("completed",), "tool_calls": ("completed",), "length": ("incomplete", "max_output_tokens"), "cancelled": ("cancelled", "client_cancelled")}
                status = how.get(m["reason"], ("failed", None, "server_error"))
                out += self.reply.end(*status, tokens=m["tokens"], read=m.get("input_tokens", 0))
                if self.last == self.before:  # or else something was added meanwhile
                    self.last = self.reply.last
                self.reply = None
        return out
