"""OpenAI-compatible /v1/completions and /v1/chat/completions: one request, one response."""
from __future__ import annotations

import asyncio
import json
import time
import uuid

from aiohttp import web

from .conversation import Detokenizer, plain
from .engine import Edit
from .sampling import SamplingParams
from .tools import THINK, Calls, ChatTemplate, Forced, Reasoning, parse_tools
from .wire import drain, dumps


class StopStrings:
    """Cuts text at the first stop string, holding back text that might be the start of one."""

    def __init__(self, stops: list[str]):
        self.stops, self.held, self.hit = stops, "", False

    def push(self, text: str, final: bool) -> str:
        text = self.held + text
        cut = min((i for i in map(text.find, self.stops) if i >= 0), default=None)
        if cut is not None:
            self.held, self.hit = "", True
            return text[:cut]
        keep = 0 if final else max(
            (n for s in self.stops for n in range(1, len(s)) if text.endswith(s[:n])), default=0)
        self.held = text[len(text) - keep:]
        return text[:len(text) - keep]


def _grammar(body: dict):
    fmt = body.get("response_format") or {}
    kind = fmt.get("type", "text")
    if kind == "json_object":
        return "json", ""
    if kind == "json_schema":
        return "json_schema", json.dumps(fmt["json_schema"]["schema"])
    if kind != "text":
        raise ValueError(f"unsupported response_format {kind!r}")
    for key in ("regex", "ebnf"):
        if body.get(key):
            return key, body[key]
    return None


class Choice:
    """One sampled answer. Turns engine events into (index, parts, tokens so far, logprobs, finish),
    synchronously: at thousands of tokens per second a task switch per token is what hurts. Parts are
    the new text or, for a chat, what is new in each field of the message."""

    def __init__(self, api: "Completions", sid, index, params, stops, chat, emit, reasoning=None, calls=None):
        """reasoning, calls: from tools.py, to take the text apart with."""
        self.engine, self.tk, self.sid, self.index = api.engine, api.fmt.tk, sid, index
        if index:  # siblings of an n > 1 request use different but reproducible seeds
            params = SamplingParams(**{**vars(params), "seed": params.seed and params.seed + index})
        self.params, self.chat, self.emit = params, chat, emit
        # The marks around calls may be special tokens.
        self.detok, self.stopper = Detokenizer(self.tk, params.stop_ids if calls else None), StopStrings(stops) if stops else None
        self.reasoning, self.calls, self.called = reasoning, calls, 0
        self.timer = api.server.metrics.timer("completions")
        self.count, self.open = 0, False

    def start(self, prompt: list[int], adapter: str | None) -> None:
        self.timer.start()
        self.open = True
        self.engine.open(self.sid, self.on_event, Edit(append=prompt, generate=self.params), adapter=adapter)

    def close(self) -> None:
        if self.open:
            self.open = False
            self.engine.close(self.sid)

    def on_event(self, ev) -> None:
        self.timer.token(ev)
        finish = ev.finish
        if ev.token is None:
            self.close()
            self.emit((self.index, None, self.count, None, finish))
            return
        self.count += 1
        text = self.detok.push(ev.token, flush=bool(finish))
        if self.stopper:
            text = self.stopper.push(text, final=bool(finish))
            if self.stopper.hit:
                finish = "stop"
        lp = self._logprobs(ev) if ev.logprob is not None else None
        if finish:
            self.close()
        parts = self._parts(text, bool(finish))
        if finish == "stop" and self.called:
            finish = "tool_calls"
        if parts or finish or lp:
            self.emit((self.index, parts, self.count, lp, finish))

    def _parts(self, text: str, final: bool) -> dict:
        if not self.chat:
            return {"text": text} if text else {}
        thought, calls = "", []
        if self.reasoning:
            thought, text = self.reasoning.push(text, final)
        if self.calls:
            text, calls = self.calls.push(text, final)
            calls = [{"index": self.called + i, **c} for i, c in enumerate(calls)]
            self.called += len(calls)
        return {k: v for k, v in (("reasoning_content", thought), ("content", text), ("tool_calls", calls)) if v}

    def _logprobs(self, ev) -> dict:
        def name(i):
            return self.tk.decode([i], skip_special_tokens=False)

        def entry(i, v):
            return {"token": name(i), "logprob": v, "bytes": list(name(i).encode())}

        if not self.chat:
            return {"tokens": [name(ev.token)], "token_logprobs": [ev.logprob],
                    "top_logprobs": [{name(i): v for i, v in ev.top}]}
        return {"content": [{**entry(ev.token, ev.logprob), "top_logprobs": [entry(*t) for t in ev.top]}]}


class Completions:
    def __init__(self, server):
        self.server, self.fmt, self.engine = server, server.fmt, server.engine
        self.template = ChatTemplate(server.model_dir)

    def _parse(self, body: dict, chat: bool):
        grammar, split = _grammar(body), dict
        if chat:
            ids, grammar, split = self._chat(body, grammar)
        elif isinstance(body["prompt"], str):
            ids = self.fmt.bos + self.fmt.encode(body["prompt"])
        else:
            ids, size = list(body["prompt"]), self.fmt.tk.get_vocab_size()
            if not ids or not all(isinstance(i, int) and 0 <= i < size for i in ids):
                raise ValueError("prompt must be text or a non-empty list of valid token ids")
        room = self.server.max_len - len(ids)
        if room <= 0:
            raise ValueError(f"prompt has {len(ids)} tokens, limit is {self.server.max_len}")
        want = body.get("max_tokens") or body.get("max_completion_tokens") or room
        if chat:
            logprobs = int(body.get("top_logprobs") or 0) if body.get("logprobs") else None
        else:
            logprobs = None if body.get("logprobs") is None else int(body["logprobs"])
        params = SamplingParams(
            max_tokens=min(int(want), room), temperature=float(body.get("temperature", 0.6)),
            top_p=float(body.get("top_p", 0.95)), top_k=max(int(body.get("top_k") or 0), 0),
            min_p=float(body.get("min_p") or 0), seed=body.get("seed"),
            repetition_penalty=float(body.get("repetition_penalty") or 1),
            presence_penalty=float(body.get("presence_penalty") or 0),
            frequency_penalty=float(body.get("frequency_penalty") or 0),
            stop_ids=(self.fmt.eos,), ignore_eos=bool(body.get("ignore_eos")), logprobs=logprobs,
            grammar=grammar, priority=int(body.get("priority") or 0))
        stops = body.get("stop") or []
        stops = [stops] if isinstance(stops, str) else list(stops)
        if not all(isinstance(s, str) and s for s in stops):
            raise ValueError("stop must be a non-empty string or a list of them")
        n = int(body.get("n") or 1)
        if not 1 <= n <= 64:
            raise ValueError("n must be between 1 and 64")
        return ids, params, stops, n, split

    def _chat(self, body: dict, grammar):
        """Returns the prompt, the grammar, and a function that makes what takes an answer apart."""
        tools, known, forced = parse_tools(body)
        if forced:
            if grammar:
                raise ValueError("tool_choice cannot force a call along with another constraint")
            grammar = "call", json.dumps(forced)
        # A constrained answer cannot contain a reasoning section, so skip it.
        options = body.get("chat_template_kwargs") or {}
        thinking = body.get("thinking", options.get("enable_thinking", options.get("thinking", grammar is None)))
        messages = body["messages"]
        if tools or any(m["role"] == "tool" or m.get("tool_calls") for m in messages):
            messages = [{**m, "content": plain(m.get("content"))} for m in messages]
            ids = self.fmt.encode(self.template.render(messages, tools, bool(thinking)))
        else:
            ids = self.fmt.render(messages, thinking)
        split = body.get("separate_reasoning", True) and self.fmt.reasons and not grammar
        started = split and self.fmt.tk.decode(ids[-8:], skip_special_tokens=False).rstrip().endswith(THINK)
        single = 1 if body.get("parallel_tool_calls") is False else None

        def parsers() -> dict:
            return {"reasoning": Reasoning(started) if split else None,
                    "calls": Forced() if forced else Calls(self.template.form, known, single) if tools else None}

        return ids, grammar, parsers

    async def handle(self, request):
        chat = "chat" in request.path
        try:
            body = await request.json()
            ids, params, stops, n, split = self._parse(body, chat)
            adapter = self.server.adapter(body.get("model"))
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            return web.json_response({"error": {"message": f"bad request: {e!r}"}}, status=400)
        rid, stream = f"cmpl-{uuid.uuid4().hex}", bool(body.get("stream"))
        kind = ("chat.completion" + ".chunk" * stream) if chat else "text_completion"
        head = {"id": rid, "object": kind, "created": int(time.time()), "model": adapter or self.server.model_name}
        pieces: asyncio.Queue = asyncio.Queue()
        choices = []
        try:
            for i in range(n):
                choices.append(Choice(self, f"{rid}-{i}", i, params, stops, chat, pieces.put_nowait, **split()))
                choices[i].start(ids, adapter)
            respond = self._stream if stream else self._collect
            return await respond(request, head, pieces, n, len(ids), chat)
        finally:
            for c in choices:
                c.close()

    @staticmethod
    def _usage(prompt: int, counts: dict) -> dict:
        out = sum(counts.values())
        return {"prompt_tokens": prompt, "completion_tokens": out, "total_tokens": prompt + out}

    async def _collect(self, request, head, pieces, n, prompt, chat):
        whole, counts, done = [{} for _ in range(n)], {}, {}
        logprobs: list[dict | None] = [None] * n
        while len(done) < n:
            i, parts, counts[i], lp, finish = await pieces.get()
            if parts is None:
                status = 503 if finish == "overloaded" else 400
                return web.json_response({"error": {"message": finish}}, status=status)
            for k, v in parts.items():
                whole[i][k] = whole[i][k] + v if k in whole[i] else v
            if lp:
                logprobs[i] = lp if logprobs[i] is None else {k: logprobs[i][k] + lp[k] for k in lp}
            if finish:
                done[i] = finish
        return web.json_response({**head, "usage": self._usage(prompt, counts), "choices": [
            {"index": i, **({"message": self._message(whole[i])} if chat else {"text": whole[i].get("text", "")}),
             "logprobs": logprobs[i], "finish_reason": done[i]} for i in range(n)]})

    @staticmethod
    def _message(parts: dict) -> dict:
        calls = [{k: v for k, v in c.items() if k != "index"} for c in parts.get("tool_calls", ())]
        return {"role": "assistant", "content": parts.get("content", None if calls else ""),
                **({"reasoning_content": parts["reasoning_content"]} if "reasoning_content" in parts else {}),
                **({"tool_calls": calls} if calls else {})}

    async def _stream(self, request, head, pieces, n, prompt, chat):
        res = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await res.prepare(request)

        def event(obj) -> bytes:
            return b"data: " + dumps(obj) + b"\n\n"

        counts, left, failed = {}, n, False
        if chat:
            await res.write(b"".join(event({**head, "choices": [
                {"index": i, "delta": {"role": "assistant", "content": ""}, "logprobs": None, "finish_reason": None}]}) for i in range(n)))
        while left and not failed:
            out = []
            for i, parts, counts[i], lp, finish in await drain(pieces):
                if parts is None:
                    out.append(event({"error": {"message": finish}}))
                    failed = True
                    break
                out.append(event({**head, "choices": [
                    {"index": i, **({"delta": parts} if chat else {"text": parts.get("text", "")}),
                     "logprobs": lp, "finish_reason": finish}]}))
                left -= bool(finish)
            if not left and not failed:
                out.append(event({**head, "choices": [], "usage": self._usage(prompt, counts)}))
            if not left or failed:
                out.append(b"data: [DONE]\n\n")
            await res.write(b"".join(out))
        return res
