"""Other ways to ask for one answer than OpenAI's completions: its Responses, Anthropic's Messages, and the
native interface of SGLang, which programs that train models use.

The first two are rewritten as chat completions and run like those; what differs is how the answer is told.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import OrderedDict

from aiohttp import web

from .completions import Choice, StopStrings
from .conversation import Detokenizer, plain
from .engine import Edit
from .sampling import SamplingParams
from .wire import drain, dumps

EXTRAS = ("top_k", "min_p", "repetition_penalty", "presence_penalty", "frequency_penalty", "seed", "priority", "ignore_eos", "chat_template_kwargs")
WRONG = (ValueError, TypeError, KeyError, AttributeError)


class Unknown(Exception):
    """Something that was asked for by name does not exist."""


def _function(name, description, parameters) -> dict:
    about = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": {k: v for k, v in about.items() if v is not None}}


def _said(messages: list[dict], text: str = "", call: dict | None = None) -> None:
    """Adds to what the assistant said last, which clients may send in several items."""
    if not messages or messages[-1]["role"] != "assistant":
        messages.append({"role": "assistant", "content": ""})
    messages[-1]["content"] += text
    if call:
        messages[-1].setdefault("tool_calls", []).append(call)


def _call(id: str, name: str, arguments: str) -> dict:
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _text(content, kinds=("text",)) -> str:
    if isinstance(content, list):
        if odd := next((p.get("type") for p in content if p.get("type") not in kinds), None):
            raise ValueError(f"{odd} is not supported in messages, only text and images")
        return "".join(p["text"] for p in content)
    return plain(content)


class Answer:
    """Turns what a Choice emits into events, a block at a time: thoughts, text, or a call. Subclasses say how."""

    def __init__(self):
        self.blocks: list[dict] = []  # kind, text, and for calls id and name
        self.open, self.calls = False, 0

    def add(self, parts: dict) -> list[dict]:
        out = []
        for kind, key in (("thought", "reasoning_content"), ("text", "content")):
            if text := parts.get(key):
                if not self.open or self.blocks[-1]["kind"] != kind:
                    out += self._next({"kind": kind, "text": ""})
                out += self._more(text)
        for piece in parts.get("tool_calls", ()):
            if "id" in piece:
                out += self._next({"kind": "call", "text": "", "id": piece["id"], "name": piece["function"]["name"]})
            if words := piece["function"]["arguments"]:
                out += self._more(words)
        return out

    def _more(self, text: str) -> list[dict]:
        self.blocks[-1]["text"] += text
        return self.delta(len(self.blocks) - 1, self.blocks[-1], text)

    def _next(self, block: dict) -> list[dict]:
        out = self.close()
        self.blocks.append(block)
        self.open = True
        return out + self.start(len(self.blocks) - 1, block)

    def close(self) -> list[dict]:
        if not self.open:
            return []
        self.open = False
        return self.stop(len(self.blocks) - 1, self.blocks[-1])


class Dialect:
    def __init__(self, server):
        self.server, self.completions, self.engine = server, server.completions, server.engine

    async def handle(self, request):
        """Subclasses have: chat (the request as one for chat completions), begin (an Answer), and wrong (an error)."""
        try:
            raw = await self.completions.look(await request.json())
            body = self.chat(raw)
            body["pictures"] = {**body.get("pictures", {}), **raw["pictures"]}
            ids, params, stops, _, split = self.completions._parse(body, True)
            adapter = self.server.adapter(body.get("model"))
        except Unknown as e:
            return web.json_response(self.wrong(str(e), 404), status=404)
        except WRONG as e:
            return web.json_response(self.wrong(f"bad request: {e!r}"), status=400)
        answer = self.begin(raw, body, len(ids), adapter or self.server.model_name)
        pieces: asyncio.Queue = asyncio.Queue()
        choice = Choice(self.completions, answer.id, 0, params, stops, True, pieces.put_nowait, **split())
        stream, res = bool(raw.get("stream")), None
        try:
            choice.start(ids, adapter, body["pictures"].values())
            if stream:
                res = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
                await res.prepare(request)
                await self._send(res, answer.first())
            finish = None
            while not finish:
                out = []
                for _, parts, _, _, finish in await drain(pieces):
                    if parts is None:
                        status = 503 if finish == "overloaded" else 400
                        if not stream:
                            return web.json_response(self.wrong(finish, status), status=status)
                        out += answer.failed(finish, status)
                        break
                    out += answer.add(parts)
                    if finish:
                        out += answer.close() + answer.last(finish, choice)
                if stream:
                    await self._send(res, out)
            return res or web.json_response(answer.whole())
        finally:
            choice.close()

    @staticmethod
    async def _send(res, events: list[dict]) -> None:
        if events:
            await res.write(b"".join(b"event: " + e["type"].encode() + b"\ndata: " + dumps(e) + b"\n\n" for e in events))


# ---- Anthropic's Messages --------------------------------------------------------------------

class Message(Answer):
    BLOCKS = {"thought": ("thinking", "thinking", "thinking_delta"), "text": ("text", "text", "text_delta")}

    def __init__(self, model: str, prompt: int):
        super().__init__()
        self.id, self.model, self.prompt = f"msg_{uuid.uuid4().hex[:24]}", model, prompt
        self.reason, self.found, self.usage = None, None, {"input_tokens": prompt, "output_tokens": 0}

    def _block(self, b: dict, empty: bool = False) -> dict:
        if b["kind"] == "call":
            try:
                given = {} if empty else json.loads(b["text"])
            except ValueError:  # cut short
                given = {}
            return {"type": "tool_use", "id": b["id"], "name": b["name"], "input": given}
        kind, field, _ = self.BLOCKS[b["kind"]]
        return {"type": kind, field: "" if empty else b["text"], **({"signature": ""} if kind == "thinking" else {})}

    def whole(self) -> dict:
        return {"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [self._block(b) for b in self.blocks],
                "stop_reason": self.reason, "stop_sequence": self.found, "usage": self.usage}

    def first(self) -> list[dict]:
        return [{"type": "message_start", "message": self.whole()}]

    def start(self, i, b) -> list[dict]:
        return [{"type": "content_block_start", "index": i, "content_block": self._block(b, True)}]

    def delta(self, i, b, text) -> list[dict]:
        if b["kind"] == "call":
            return [{"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": text}}]
        _, field, kind = self.BLOCKS[b["kind"]]
        return [{"type": "content_block_delta", "index": i, "delta": {"type": kind, field: text}}]

    def stop(self, i, b) -> list[dict]:
        return [{"type": "content_block_stop", "index": i}]

    def last(self, finish: str, choice: Choice) -> list[dict]:
        self.found = choice.stopper.found if choice.stopper else None
        self.reason = "stop_sequence" if self.found and finish == "stop" else {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}.get(finish, "end_turn")
        self.usage = {"input_tokens": self.prompt - choice.cached, "cache_read_input_tokens": choice.cached, "cache_creation_input_tokens": 0, "output_tokens": choice.count}
        return [{"type": "message_delta", "delta": {"stop_reason": self.reason, "stop_sequence": self.found}, "usage": self.usage}, {"type": "message_stop"}]

    def failed(self, why: str, status: int) -> list[dict]:
        return [Messages.wrong(why, status)]


class Messages(Dialect):
    def routes(self) -> list:
        return [web.post("/v1/messages", self.handle), web.post("/v1/messages/count_tokens", self.count)]

    @staticmethod
    def wrong(message: str, status: int = 400) -> dict:
        return {"type": "error", "error": {"type": {404: "not_found_error", 503: "overloaded_error"}.get(status, "invalid_request_error"), "message": message}}

    def begin(self, raw, body, prompt, model) -> Message:
        return Message(model, prompt)

    def chat(self, raw: dict, count: bool = False) -> dict:
        if not count and type(raw.get("max_tokens")) is not int:
            raise ValueError("max_tokens has to be given")
        messages = [{"role": "system", "content": _text(raw["system"])}] if raw.get("system") else []
        for m in raw["messages"]:
            content = m["content"]
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            if m["role"] not in ("user", "assistant"):
                raise ValueError(f"unsupported role {m['role']!r}")
            words = []
            for b in blocks:
                if b["type"] in ("thinking", "redacted_thinking"):  # templates leave out earlier thoughts anyway
                    continue
                if b["type"] == "tool_use" and m["role"] == "assistant":
                    _said(messages, "".join(words), _call(b["id"], b["name"], json.dumps(b["input"], ensure_ascii=False)))
                    words = []
                elif b["type"] == "tool_result" and m["role"] == "user":
                    messages.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": _text(b.get("content"))})
                else:
                    words.append(_text([b]))
            if m["role"] == "assistant":
                _said(messages, "".join(words))
            elif words:
                messages.append({"role": "user", "content": "".join(words)})
        choice = raw.get("tool_choice") or {"type": "auto"}
        choices = {"auto": "auto", "any": "required", "none": "none", "tool": {"type": "function", "function": {"name": choice.get("name")}}}
        tools = []
        for t in raw.get("tools") or []:
            if t.get("type", "custom") != "custom":
                raise ValueError(f"unsupported tool type {t['type']!r}")
            tools.append(_function(t["name"], t.get("description"), t["input_schema"]))
        body = {"messages": messages, "tools": tools, "tool_choice": choices[choice["type"]], "parallel_tool_calls": not choice.get("disable_parallel_tool_use"),
                "model": raw.get("model"), "max_tokens": raw.get("max_tokens") or 1, "stop": raw.get("stop_sequences"),
                "thinking": (raw.get("thinking") or {}).get("type", "disabled") != "disabled"}
        return body | {k: raw[k] for k in ("temperature", "top_p", *EXTRAS) if raw.get(k) is not None}

    async def count(self, request):
        try:
            raw = await self.completions.look(await request.json())
            ids, *_ = self.completions._chat({**self.chat(raw, count=True), "pictures": raw["pictures"]}, None)
        except WRONG as e:
            return web.json_response(self.wrong(f"bad request: {e!r}"), status=400)
        return web.json_response({"input_tokens": len(ids)})


# ---- OpenAI's Responses ----------------------------------------------------------------------

class Response(Answer):
    def __init__(self, raw: dict, model: str, prompt: int, save):
        super().__init__()
        self.id, self.prompt, self.save, self.number = f"resp_{uuid.uuid4().hex}", prompt, save, 0
        self.about = {
            "id": self.id, "object": "response", "created_at": int(time.time()), "status": "in_progress", "background": False, "error": None,
            "incomplete_details": None, "instructions": raw.get("instructions"), "max_output_tokens": raw.get("max_output_tokens"), "model": model,
            "output": [], "parallel_tool_calls": raw.get("parallel_tool_calls") is not False, "previous_response_id": raw.get("previous_response_id"),
            "reasoning": raw.get("reasoning") or {"effort": None, "summary": None}, "store": raw.get("store") is not False,
            "temperature": raw.get("temperature"), "text": raw.get("text") or {"format": {"type": "text"}}, "tool_choice": raw.get("tool_choice") or "auto",
            "tools": raw.get("tools") or [], "top_p": raw.get("top_p"), "truncation": "disabled", "usage": None, "user": raw.get("user"),
            "metadata": raw.get("metadata") or {}}

    def _event(self, kind: str, **rest) -> dict:
        self.number += 1
        return {"type": f"response.{kind}", "sequence_number": self.number - 1, **rest}

    def _item(self, b: dict, status: str) -> dict:
        part = self._part(b) if status != "in_progress" else None
        if b["kind"] == "call":
            return {"type": "function_call", "id": b["item"], "call_id": b["id"], "name": b["name"], "arguments": b["text"], "status": status}
        if b["kind"] == "thought":
            return {"type": "reasoning", "id": b["item"], "summary": [], "content": [part] if part else [], "status": status}
        return {"type": "message", "id": b["item"], "role": "assistant", "content": [part] if part else [], "status": status}

    @staticmethod
    def _part(b: dict) -> dict:
        return {"type": "reasoning_text", "text": b["text"]} if b["kind"] == "thought" else {"type": "output_text", "text": b["text"], "annotations": [], "logprobs": []}

    def whole(self) -> dict:
        return self.about

    def first(self) -> list[dict]:
        return [self._event(k, response=dict(self.about)) for k in ("created", "in_progress")]

    def start(self, i, b) -> list[dict]:
        b["item"] = f"{ {'call': 'fc', 'thought': 'rs', 'text': 'msg'}[b['kind']] }_{uuid.uuid4().hex[:24]}"
        out = [self._event("output_item.added", output_index=i, item=self._item(b, "in_progress"))]
        if b["kind"] != "call":
            out.append(self._event("content_part.added", output_index=i, item_id=b["item"], content_index=0, part=self._part(b)))
        return out

    def _place(self, i, b) -> dict:
        return {"output_index": i, "item_id": b["item"], **({} if b["kind"] == "call" else {"content_index": 0})}

    KINDS = {"call": "function_call_arguments", "thought": "reasoning_text", "text": "output_text"}

    def delta(self, i, b, text) -> list[dict]:
        return [self._event(f"{self.KINDS[b['kind']]}.delta", **self._place(i, b), delta=text, **({"logprobs": []} if b["kind"] == "text" else {}))]

    def stop(self, i, b) -> list[dict]:
        place, item = self._place(i, b), self._item(b, "completed")
        self.about["output"].append(item)
        if b["kind"] == "call":
            out = [self._event("function_call_arguments.done", **place, name=b["name"], arguments=b["text"])]
        else:
            out = [self._event(f"{self.KINDS[b['kind']]}.done", **place, text=b["text"], **({"logprobs": []} if b["kind"] == "text" else {})),
                   self._event("content_part.done", **place, part=self._part(b))]
        return out + [self._event("output_item.done", output_index=i, item=item)]

    def last(self, finish: str, choice: Choice) -> list[dict]:
        fine = finish in ("stop", "tool_calls")
        if not fine and self.about["output"]:
            self.about["output"][-1]["status"] = "incomplete"
        self.about |= {"status": "completed" if fine else "cancelled" if finish == "abort" else "incomplete",
                       "incomplete_details": {"reason": "max_output_tokens"} if finish == "length" else None,
                       "usage": {"input_tokens": self.prompt, "input_tokens_details": {"cached_tokens": choice.cached, "cache_write_tokens": 0},
                                 "output_tokens": choice.count, "output_tokens_details": {"reasoning_tokens": choice.thought}, "total_tokens": self.prompt + choice.count}}
        self.save(self)
        return [self._event("completed" if fine else "incomplete", response=self.about)]

    def failed(self, why: str, status: int) -> list[dict]:
        self.about |= {"status": "failed", "error": {"code": "server_error", "message": why}}
        return [self._event("failed", response=self.about)]


class Responses(Dialect):
    KEPT = 1000  # answers that can be referred to later, in memory
    BYTES = 2**30  # of the images in them

    def __init__(self, server):
        super().__init__(server)
        self.saved: OrderedDict[str, tuple[dict, list[dict], dict]] = OrderedDict()  # id -> the response, the messages up to it, and pictures in them

    def routes(self) -> list:
        return [web.post("/v1/responses", self.handle), web.get("/v1/responses/{id}", self.look), web.delete("/v1/responses/{id}", self.look)]

    @staticmethod
    def wrong(message: str, status: int = 400) -> dict:
        return {"error": {"message": message, "type": "server_error" if status >= 500 else "invalid_request_error", "param": None, "code": None}}

    def begin(self, raw, body, prompt, model) -> Response:
        # Instructions are not carried over to the next response.
        messages = body["messages"][1:] if raw.get("instructions") else body["messages"]

        def save(answer: Response) -> None:
            if raw.get("store") is False:
                return
            said = list(messages)
            for item in answer.about["output"]:
                if item["type"] == "message":
                    _said(said, item["content"][0]["text"])
                elif item["type"] == "function_call":
                    _said(said, call=_call(item["call_id"], item["name"], item["arguments"]))
            self.saved[answer.id] = answer.about, said, body["pictures"]
            while len(self.saved) > self.KEPT or sum(p.pixels.nbytes for *_, seen in self.saved.values() for p in seen.values()) > self.BYTES:
                self.saved.popitem(last=False)

        return Response(raw, model, prompt, save)

    def chat(self, raw: dict) -> dict:
        for name in ("background", "conversation", "prompt", "top_logprobs"):
            if raw.get(name):
                raise ValueError(f"{name} is not supported")
        messages, pictures = [], {}
        if before := raw.get("previous_response_id"):
            if before not in self.saved:
                raise Unknown(f"there is no response {before!r}, or not any more")
            messages, pictures = json.loads(json.dumps(self.saved[before][1])), self.saved[before][2]
        given = raw["input"]
        for item in [{"role": "user", "content": given}] if isinstance(given, str) else given:
            kind = item.get("type", "message")
            if kind == "message":
                text = _text(item["content"], ("input_text", "output_text", "text"))
                if item["role"] == "assistant":
                    _said(messages, text)
                else:
                    messages.append({"role": "system" if item["role"] == "developer" else item["role"], "content": text})
            elif kind == "function_call":
                _said(messages, call=_call(item["call_id"], item["name"], item["arguments"]))
            elif kind == "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": _text(item["output"], ("input_text", "output_text", "text"))})
            elif kind != "reasoning":
                raise ValueError(f"unsupported input of type {kind!r}")
        if raw.get("instructions"):
            messages.insert(0, {"role": "system", "content": raw["instructions"]})
        tools = []
        for t in raw.get("tools") or []:
            if t.get("type") != "function":
                raise ValueError(f"unsupported tool type {t.get('type')!r}")
            tools.append(_function(t["name"], t.get("description"), t.get("parameters")))
        choice, form = raw.get("tool_choice") or "auto", (raw.get("text") or {}).get("format") or {"type": "text"}
        if isinstance(choice, dict):
            if choice.get("type") != "function":
                raise ValueError("unsupported tool_choice")
            choice = {"type": "function", "function": {"name": choice["name"]}}
        if form["type"] == "json_schema":
            form = {"type": "json_schema", "json_schema": {"schema": form["schema"]}}
        body = {"messages": messages, "tools": tools, "tool_choice": choice, "parallel_tool_calls": raw.get("parallel_tool_calls"), "model": raw.get("model"),
                "max_tokens": raw.get("max_output_tokens"), "response_format": form, "stop": raw.get("stop"), "pictures": pictures}
        if (raw.get("reasoning") or {}).get("effort") == "none":
            body["thinking"] = False
        elif (raw.get("reasoning") or {}).get("effort"):
            body["reasoning_effort"] = raw["reasoning"]["effort"]
        return body | {k: raw[k] for k in ("temperature", "top_p", *EXTRAS) if raw.get(k) is not None}

    async def look(self, request):
        id = request.match_info["id"]
        if id not in self.saved:
            return web.json_response(self.wrong(f"there is no response {id!r}, or not any more", 404), status=404)
        if request.method == "DELETE":
            del self.saved[id]
            return web.json_response({"id": id, "object": "response", "deleted": True})
        return web.json_response(self.saved[id][0])


# ---- SGLang's own ----------------------------------------------------------------------------

class Native:
    """/generate: text or tokens in, both out, with the log-probabilities that training needs."""

    def __init__(self, server):
        self.server, self.engine, self.fmt = server, server.engine, server.fmt

    def routes(self) -> list:
        return [web.post("/generate", self.handle)]

    def _params(self, p: dict, body: dict, room: int) -> tuple[SamplingParams, list[str]]:
        known = {"max_new_tokens", "temperature", "top_p", "top_k", "min_p", "stop", "stop_token_ids", "ignore_eos", "repetition_penalty", "presence_penalty",
                 "frequency_penalty", "sampling_seed", "json_schema", "regex", "ebnf", "n", "skip_special_tokens", "spaces_between_special_tokens", "no_stop_trim"}
        if odd := set(p) - known:
            raise ValueError(f"unsupported sampling parameters {sorted(odd)}")
        if p.get("n", 1) != 1:
            raise ValueError("n is not supported; send the input several times")
        stop = p.get("stop") or []
        stop = [stop] if isinstance(stop, str) else list(stop)
        most, top = int(p.get("max_new_tokens", 128)), int(body.get("top_logprobs_num") or 0)
        grammar = next(((k, p[k]) for k in ("json_schema", "regex", "ebnf") if p.get(k)), None)
        return SamplingParams(
            max_tokens=min(most, room), temperature=float(p.get("temperature", 1.0)), top_p=float(p.get("top_p", 1.0)), top_k=max(int(p.get("top_k", -1)), 0),
            min_p=float(p.get("min_p") or 0), seed=p.get("sampling_seed"), repetition_penalty=float(p.get("repetition_penalty") or 1),
            presence_penalty=float(p.get("presence_penalty") or 0), frequency_penalty=float(p.get("frequency_penalty") or 0),
            stop_ids=(*self.fmt.stops, *(p.get("stop_token_ids") or ())), ignore_eos=bool(p.get("ignore_eos")), grammar=grammar,
            priority=int(body.get("priority") or 0), logprobs=top if body.get("return_logprob") else None,
            prompt_logprobs=top if body.get("return_logprob") and body.get("logprob_start_len", -1) >= 0 else None), stop

    async def _read(self, x, images) -> tuple[list[int], list]:
        """The tokens of an input, and its pictures."""
        if not images:
            return self.server.scoring._ids(x), []
        images = [images] if isinstance(images, str) else images
        here = self.server.eyes and self.server.eyes.here
        if not here or not isinstance(x, str) or x.count(here) != len(images):
            raise ValueError(f"image_data needs a model that sees, and a text with as many times {here or 'the token for one'}")
        seen = [await self.server.eyes.open(url if url.startswith(("data:", "http")) else f"data:;base64,{url}") for url in images]
        parts = x.split(here)
        text = parts[0] + "".join(s.bare + rest for s, rest in zip(seen, parts[1:]))
        pictures = [p for s in seen for p in s.pictures]
        return self.fmt.seeing({p.mark: p for p in pictures}).encode(text), pictures

    def _start(self, rid: str, ids: list[int], params: SamplingParams, stop: list[str], body: dict, adapter, emit, pictures):
        """Has ``emit`` called with the answer so far, and whether that is all, or with what went wrong."""
        detok, stopper, begun = Detokenizer(self.fmt.tk), StopStrings(stop), time.perf_counter()
        # As SGLang does, version is that of the weights when the answer was complete.
        out = {"text": "", "output_ids": [], "meta_info": {"id": rid, "finish_reason": None, "prompt_tokens": len(ids), "completion_tokens": 0, "cached_tokens": 0}}
        shown = self.fmt.public(ids)
        info, first = out["meta_info"], max(1, int(body.get("logprob_start_len", -1)))
        if params.logprobs is not None:
            info["output_token_logprobs"] = []
        if params.logprobs:
            info["output_top_logprobs"] = []

        def on_event(ev) -> None:
            finish = {"type": "length", "length": info["completion_tokens"] + 1} if ev.finish == "length" else {"type": "stop", "matched": ev.token} if ev.finish else None
            if ev.token is None:
                if ev.finish != "aborted":
                    return emit(ev.finish, True)
                finish = {"type": "abort", "message": "aborted"}
            else:
                out["output_ids"].append(ev.token)
                info["completion_tokens"] += 1
                if ev.cached is not None:
                    info["cached_tokens"] = ev.cached
                if ev.logprob is not None:
                    info["output_token_logprobs"].append([ev.logprob, ev.token, None])
                    if params.logprobs:
                        info["output_top_logprobs"].append([[v, t, None] for t, v in ev.top])
                if ev.prompt is not None:
                    info["input_token_logprobs"] = [[None, shown[0], None]] * (first == 1) + [[v, t, None] for t, (v, _) in zip(shown[first:], ev.prompt[first - 1:])]
                out["text"] += stopper.push(detok.push(ev.token, flush=bool(ev.finish)), final=bool(ev.finish))
                if stopper.hit:
                    finish = {"type": "stop", "matched": stopper.found}
            if finish:
                info.update(finish_reason=finish, e2e_latency=time.perf_counter() - begun, weight_version=self.server.version)
                self.engine.close(rid)
            emit(out, bool(finish))

        self.engine.open(rid, on_event, Edit(append=ids, generate=params, pictures=pictures), adapter=adapter)

    async def handle(self, request):
        started = []
        try:
            try:
                body = await request.json()
                several = body.get("input_ids") if body.get("input_ids") is not None else body["text"]
                single = isinstance(several, str) or bool(several) and type(several[0]) is int
                several, images = [several] if single else several, body.get("image_data")
                images = [images] if single else images or [None] * len(several)
                if len(images) != len(several):
                    raise ValueError("image_data has to have an entry for each input")
                inputs, pictures = [], []
                for x, some in zip(several, images):
                    ids, seen = await self._read(x, some)
                    inputs.append(ids)
                    pictures.append(seen)
                rids, sampling = body.get("rid"), body.get("sampling_params") or {}
                rids = [rids] if isinstance(rids, str) else rids or [f"gen-{uuid.uuid4().hex}" for _ in inputs]
                sampling = [sampling] * len(inputs) if isinstance(sampling, dict) else sampling
                if not inputs or not len(rids) == len(sampling) == len(inputs) == len(set(rids)):
                    raise ValueError("as many rid and sampling_params are needed as there are inputs, and at least one")
                if any(r in self.engine.handlers for r in rids):
                    raise ValueError("a request with this rid is still running")
                if any(not 0 < len(ids) < self.server.max_len for ids in inputs):
                    raise ValueError(f"inputs may have 1 to {self.server.max_len - 1} tokens")
                params = [self._params(p, body, self.server.max_len - len(ids)) for p, ids in zip(sampling, inputs)]
                adapter = self.server.adapter(body.get("lora_path"))
            except WRONG as e:
                return web.json_response({"error": {"message": f"bad request: {e!r}"}}, status=400)
            pieces: asyncio.Queue = asyncio.Queue()
            for i, (rid, ids, (p, stop)) in enumerate(zip(rids, inputs, params)):
                started.append(rid)
                self._start(rid, ids, p, stop, body, adapter, lambda out, done, i=i: pieces.put_nowait((i, out, done)), pictures[i])
            if body.get("stream"):
                return await self._stream(request, pieces, len(inputs), single)
            whole, left = [None] * len(inputs), len(inputs)
            while left:
                i, out, done = await pieces.get()
                if isinstance(out, str):
                    return web.json_response({"error": {"message": out}}, status=503 if out == "overloaded" else 400)
                whole[i], left = out, left - done
            return web.json_response(whole[0] if single else whole)
        finally:
            for rid in started:
                self.engine.close(rid)

    @staticmethod
    async def _stream(request, pieces, left: int, single: bool):
        """Every event has the whole answer so far."""
        res = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await res.prepare(request)
        while left:
            latest = {}
            for i, out, done in await drain(pieces):
                latest[i], left = out, left - done
            for i, out in latest.items():
                if isinstance(out, str):
                    out, left = {"error": {"message": out}}, 0
                await res.write(b"data: " + dumps(out if single else {**out, "index": i}) + b"\n\n")
        await res.write(b"data: [DONE]\n\n")
        return res
