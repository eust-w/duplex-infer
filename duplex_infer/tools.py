"""What chat models say besides the answer: their reasoning, and calls of the client's functions.

Each family writes calls its own way, which its chat template shows and explains to the model. Text
goes in as it is generated; what is certain to belong to the answer comes out at once.
"""
from __future__ import annotations

import json
import os
import re
import uuid

THINK, THOUGHT = "<think>", "</think>"


def held(text: str, marks) -> int:
    """How many of the last characters might be the start of one of the marks."""
    return max((n for m in marks for n in range(1, len(m)) if text.endswith(m[:n])), default=0)


class Reasoning:
    """Tells the reasoning from the answer. thinking: whether the prompt has started it already."""

    def __init__(self, thinking: bool):
        self.state, self.text, self.fresh = "thinking" if thinking else "start", "", True

    def push(self, text: str, final: bool = False) -> tuple[str, str]:
        """Returns what is certain by now: (more reasoning, more of the answer)."""
        text, self.text = self.text + text, ""
        thought = ""
        if self.state == "start":
            begun = text.lstrip()
            if begun.startswith(THINK):
                self.state, text = "thinking", begun[len(THINK):]
            elif THINK.startswith(begun) and not final:
                self.text = text
                return "", ""
            else:
                self.state = "answer"
        if self.state == "thinking":
            text = text.lstrip("\n") if self.fresh else text
            self.fresh = not text
            thought, end, text = text.partition(THOUGHT)
            if not end:
                keep = 0 if final else held(thought, [THOUGHT])
                self.text = thought[len(thought) - keep:]
                return thought[:len(thought) - keep], ""
            self.state = "gap"
        if self.state == "gap":  # empty lines between the two
            text = text.lstrip("\n")
            if text:
                self.state = "answer"
        return thought, text


def _hermes(text: str, tools: dict):
    if text.lstrip().startswith("<function="):  # Qwen3-Coder
        name, body = re.match(r"\s*<function=([^>\n]+)>(.*?)(?:</function>\s*)?$", text, re.S).groups()
        kinds = (tools.get(name) or {}).get("properties", {})
        arguments = {}
        for key, value in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            if kinds.get(key, {}).get("type", "string") != "string":
                value = json.loads(value)
            arguments[key] = value
        return [(name, arguments)]
    call = json.loads(text)
    return [(call["name"], call.get("arguments", {}))]


def _deepseek(text: str, tools: dict):
    out = []
    for call in re.findall(r"<｜tool▁call▁begin｜>(.*?)<｜tool▁call▁end｜>", text, re.S):
        name, arguments = call.split("<｜tool▁sep｜>", 1)
        fenced = re.fullmatch(r"([^\n]*)\n```(?:json)?\n(.*?)\n?```\s*", arguments, re.S)
        if fenced:  # up to V3-0324: function<sep>name, then the arguments in a block of code
            name, arguments = fenced.groups()
        out.append((name.strip(), json.loads(arguments)))
    if not out:
        raise ValueError("no call")
    return out


def _llama(text: str, tools: dict):
    out, at = [], 0
    while rest := text[at:].lstrip("; \n"):  # several are separated by semicolons
        call, at = json.JSONDecoder().raw_decode(text, len(text) - len(rest))
        out.append((call["name"], call.get("parameters", call.get("arguments", {}))))
    return out


# What calls are written between, and what reads them. Llama's go on to the end, and may lack the mark.
FORMATS = {
    "hermes": (("<tool_call>",), "</tool_call>", _hermes),
    "deepseek": (("<｜tool▁calls▁begin｜>",), "<｜tool▁calls▁end｜>", _deepseek),
    "llama": (("<|python_tag|>",), None, _llama),
}


class Calls:
    """Finds the calls in an answer. A call comes out once it is complete; whatever does not make sense
    is passed on as text. tools: name -> parameters."""

    def __init__(self, form: str, tools: dict, most: int | None = None):
        self.starts, self.end, self.read = FORMATS[form]
        self.tools, self.left = tools, most
        self.text, self.inside, self.begun, self.bare = "", None, False, form == "llama"

    def push(self, text: str, final: bool = False) -> tuple[str, list[dict]]:
        """Returns (more text, more calls)."""
        self.text += text
        out, calls = "", []
        while True:
            if self.inside is None:
                if self.bare and not self.begun:  # a call may also be all there is
                    if not self.text.strip() and not final:
                        return out, calls
                    self.begun = True
                    if self.text.lstrip().startswith("{"):
                        self.inside = ""
                        continue
                at, mark = min(((self.text.find(m), m) for m in self.starts if m in self.text), default=(-1, ""))
                if at < 0:
                    keep = 0 if final else held(self.text, self.starts)
                    if not final:  # empty lines before a call are not part of the answer
                        rest = self.text[:len(self.text) - keep]
                        keep += len(rest) - len(rest.rstrip("\n"))
                    out += self.text[:len(self.text) - keep]
                    self.text = self.text[len(self.text) - keep:]
                    return out, calls
                before = self.text[:at].rstrip("\n")
                out, self.text, self.inside = out + before, self.text[at + len(mark):], self.text[len(before):at] + mark
            stop = self.text.find(self.end) if self.end else -1
            if stop < 0 and not final:
                return out, calls
            body, rest = (self.text, "") if stop < 0 else (self.text[:stop], self.text[stop + len(self.end):])
            try:
                more = [self._call(*c) for c in self.read(body, self.tools)]
            except (ValueError, KeyError, TypeError, AttributeError):  # not a call after all
                out += self.inside + body + (self.end if stop >= 0 else "")
            else:
                rest = rest.lstrip("\n")
                if self.left is not None:
                    more = more[:self.left]
                    self.left -= len(more)
                calls += more
            self.text, self.inside = rest, None

    @staticmethod
    def _call(name: str, arguments) -> dict:
        if not isinstance(name, str) or not name:
            raise ValueError("no name")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {"name": name, "arguments": arguments}}


class Forced(Calls):
    """For answers that a grammar forces to be one call, written as plain JSON."""

    def __init__(self):
        self.text = ""

    def push(self, text: str, final: bool = False) -> tuple[str, list[dict]]:
        self.text += text
        if not final:
            return "", []
        try:
            call = json.loads(self.text)
            return "", [self._call(call["name"], call["arguments"])]
        except (ValueError, KeyError, TypeError):  # cut short
            return self.text, []


def parse_tools(body: dict) -> tuple[list[dict], dict, dict | None]:
    """From a request: the functions to show to the model, name -> parameters, and if it has to call
    one the schema of that."""
    tools, choice = body.get("tools") or [], body.get("tool_choice") or "auto"
    known = {}
    for t in tools:
        if t.get("type", "function") != "function":
            raise ValueError(f"unsupported tool type {t['type']!r}")
        known[t["function"]["name"]] = t["function"].get("parameters") or {"type": "object", "properties": {}}
    if choice == "none" or not tools:
        if choice not in ("none", "auto"):
            raise ValueError("tool_choice needs tools")
        return [], {}, None
    if choice == "auto":
        return tools, known, None
    if choice != "required":
        name = choice["function"]["name"]
        if name not in known:
            raise ValueError(f"tool_choice names {name!r}, which is not among the tools")
        wanted = {name: known[name]}
    else:
        wanted = known
    options = [{"type": "object", "properties": {"name": {"const": name}, "arguments": parameters},
                "required": ["name", "arguments"], "additionalProperties": False} for name, parameters in wanted.items()]
    return tools, known, options[0] if len(options) == 1 else {"anyOf": options}


class ChatTemplate:
    """The Jinja template that comes with a model, which knows how it was told about functions."""

    def __init__(self, model_dir: str):
        config, path = {}, os.path.join(model_dir, "tokenizer_config.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
        source, path = config.get("chat_template"), os.path.join(model_dir, "chat_template.jinja")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                source = f.read()
        if isinstance(source, list):  # several, by name
            source = {t["name"]: t["template"] for t in source}
            source = source.get("tool_use") or source.get("default")
        self.source = source or ""
        self.special = {k: v["content"] if isinstance(v, dict) else v for k, v in config.items()
                        if k in ("bos_token", "eos_token", "pad_token", "unk_token") and v}
        self.form = next((form for form, mark in (("deepseek", "<｜tool▁calls▁begin｜>"), ("hermes", "<tool_call>"), ("llama", '"parameters"'))
                          if mark in self.source and re.search(r"\btools\b", self.source)), None)
        self.template = None

    def _compile(self):
        from jinja2.exceptions import TemplateError
        from jinja2.ext import loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def fail(message):
            raise TemplateError(message)

        def now(form):
            from datetime import datetime
            return datetime.now().strftime(form)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        env.globals |= {"raise_exception": fail, "strftime_now": now}
        return env.from_string(self.source)

    def render(self, messages: list[dict], tools: list[dict], thinking: bool) -> str:
        from jinja2.exceptions import TemplateError

        if not self.form:
            raise ValueError("this model's chat template has no support for tools")
        self.template = self.template or self._compile()
        # Most templates want the arguments of earlier calls as objects, some as the text that clients send.
        for read in (json.loads, lambda x: x):
            turns = []
            for m in messages:
                if m.get("tool_calls"):
                    calls = [{**c, "function": {**c["function"], "arguments": read(c["function"].get("arguments") or "{}")
                                                if isinstance(c["function"].get("arguments"), (str, type(None))) else c["function"]["arguments"]}}
                             for c in m["tool_calls"]]
                    m = {**m, "tool_calls": calls}
                turns.append(m)
            try:
                return self.template.render(messages=turns, tools=tools or None, add_generation_prompt=True,
                                            enable_thinking=thinking, thinking=thinking, **self.special)
            except TypeError as e:
                problem = e
            except TemplateError as e:
                raise ValueError(f"chat template: {e}") from None
        raise ValueError(f"chat template: {problem}")
