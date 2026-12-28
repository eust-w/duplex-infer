"""What chat models say besides the answer: their reasoning, and calls of the client's functions.

Each family writes calls its own way, which its chat template shows and explains to the model. Text
goes in as it is generated; what is certain to belong to the answer comes out at once.
"""
from __future__ import annotations

import hashlib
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


class Channels(Reasoning):
    """The same for gpt-oss, whose messages each name the channel they are on, and calls whom they are for. A call
    comes out as part of the answer, in the format that FORMATS has as harmony, or not at all if there are no tools."""

    def __init__(self, begun: bool, calls: bool):
        """begun: whether the prompt has started the answer itself already."""
        super().__init__(False)
        self.state, self.calls = "answer" if begun else "head", calls

    ENDS = "<|end|>", "<|call|>", "<|return|>", "<|start|>"

    def push(self, text: str, final: bool = False) -> tuple[str, str]:
        self.text += text
        thought = answer = ""
        while True:
            if self.state == "head":
                head, found, rest = self.text.partition("<|message|>")
                if not found:
                    return thought, answer
                self.text = rest
                channel, to = re.search(r"<\|channel\|>\s*(\w+)", head), re.search(r"\bto=functions\.([^\s<]+)", head)
                if to:
                    self.state = "call"
                    answer += f"<|call|>{to[1]}<|message|>" * self.calls
                else:  # calls of tools that the model was not given are of no use to anyone
                    self.state = "thinking" if channel and channel[1] == "analysis" or "to=" in head else "answer"
            at = min((i for i in map(self.text.find, self.ENDS) if i >= 0), default=-1)
            keep = 0 if final or at >= 0 else held(self.text, self.ENDS)
            piece, self.text = self.text[:at if at >= 0 else len(self.text) - keep], self.text[at if at >= 0 else len(self.text) - keep:]
            if self.state == "thinking":
                thought += piece
            elif self.state == "answer" or self.calls:
                answer += piece
            if at < 0:
                return thought, answer
            answer += "<|end|>" * (self.state == "call" and self.calls)
            self.text = self.text[len(next(e for e in self.ENDS if self.text.startswith(e))):]
            self.state = "head"


def _typed(value: str, schema: dict):
    """An argument that was written without quotes."""
    if schema.get("type", "string") != "string":
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _hermes(text: str, tools: dict):
    if text.lstrip().startswith("<function="):  # Qwen3-Coder
        name, body = re.match(r"\s*<function=([^>\n]+)>(.*?)(?:</function>\s*)?$", text, re.S).groups()
        kinds = (tools.get(name) or {}).get("properties", {})
        arguments = {}
        for key, value in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            arguments[key] = _typed(value, kinds.get(key, {}))
        return [(name, arguments)]
    call = json.loads(text)
    return [(call["name"], call.get("arguments", {}))]


def _deepseek(text: str, tools: dict):
    out = []
    for call in re.findall(r"<｜tool▁call▁begin｜>(.*?)<｜tool▁call▁end｜>", text, re.S):
        name, arguments = call.split("<｜tool▁sep｜>", 1)
        fenced = name.strip() == "function" and re.fullmatch(r"([^\n<]+)(?:\n|<｜tool▁sep｜>)\s*(?:```(?:json)?\n)?(.*?)\s*(?:```)?\s*", arguments, re.S)
        if fenced:  # up to V3-0324: function<sep>name, then the arguments in a block of code, which models may forget
            name, arguments = fenced.groups()
        out.append((name.strip(), json.loads(arguments)))
    if not out:
        raise ValueError("no call")
    return out


def _glm(text: str, tools: dict):
    name, body = re.match(r"\s*([^\n<]+)(.*)$", text, re.S).groups()
    kinds, arguments = (tools.get(name.strip()) or {}).get("properties", {}), {}
    for key, value in re.findall(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", body, re.S):
        arguments[key.strip()] = _typed(value, kinds.get(key.strip(), {}))
    return [(name.strip(), arguments)]


def _kimi(text: str, tools: dict):
    out = []
    for name, id, arguments in re.findall(r"<\|tool_call_begin\|>\s*(?:functions\.)?([^<:]+)(:\d+)?\s*<\|tool_call_argument_begin\|>(.*?)<\|tool_call_end\|>", text, re.S):
        out.append((name.strip(), json.loads(arguments)))
    if not out:
        raise ValueError("no call")
    return out


def _minimax(text: str, tools: dict):
    out = []
    for name, body in re.findall(r'<invoke name="([^">\n]+)">(.*?)</invoke>', text, re.S):
        kinds = (tools.get(name) or {}).get("properties", {})
        out.append((name, {key: _typed(value, kinds.get(key, {})) for key, value in
                           re.findall(r'<parameter name="([^">\n]+)">\n?(.*?)\n?</parameter>', body, re.S)}))
    if not out:
        raise ValueError("no call")
    return out


def _harmony(text: str, tools: dict):
    name, _, arguments = text.partition("<|message|>")
    return [(name, json.loads(arguments or "{}"))]


def _mistral(text: str, tools: dict):
    if text.lstrip().startswith("["):  # a list of calls, or in newer models each on its own: name[ARGS]{...}
        return [(c["name"], c.get("arguments", {})) for c in json.JSONDecoder().raw_decode(text.lstrip())[0]]
    out = []
    for call in text.split("[TOOL_CALLS]"):
        name, _, arguments = call.partition("[ARGS]")
        out.append((name.split("[CALL_ID]")[0].strip(), json.loads(arguments)))
    return out


def _llama(text: str, tools: dict):
    out, at = [], 0
    while rest := text[at:].lstrip("; \n"):  # several are separated by semicolons
        call, at = json.JSONDecoder().raw_decode(text, len(text) - len(rest))
        out.append((call["name"], call.get("parameters", call.get("arguments", {}))))
    return out


NEVER = re.compile(r"(?!)")  # calls that come out once they are complete, rather than as they are written
JSON_CALL = r'[;\s]*\{\s*"name"\s*:\s*"([^"\\]+)"\s*,\s*"(?:arguments|parameters)"\s*:\s*(?=\{)'
# What calls are written between, how one starts up to its arguments, and what reads them all once they are
# complete. Llama's go on to the end, and may lack the mark.
FORMATS = {
    "hermes": (("<tool_call>",), "</tool_call>", re.compile(JSON_CALL + r"|\s*<function=([^>\n]+)>"), _hermes),
    "deepseek": (("<｜tool▁calls▁begin｜>",), "<｜tool▁calls▁end｜>", re.compile(
        r"\s*<｜tool▁call▁begin｜>(?:function<｜tool▁sep｜>([^\n<{]+)(?:\n|<｜tool▁sep｜>)\s*(?:```(?:json)?\n\s*)?|([^\n<]+)<｜tool▁sep｜>\s*)(?=\{)"), _deepseek),
    "glm": (("<tool_call>",), "</tool_call>", NEVER, _glm),
    "kimi": (("<|tool_calls_section_begin|>",), "<|tool_calls_section_end|>", re.compile(
        r"\s*<\|tool_call_begin\|>\s*(?:functions\.)?([^\n<:]+)(?::\d+)?\s*<\|tool_call_argument_begin\|>\s*(?=\{)"), _kimi),
    "minimax": (("<minimax:tool_call>",), "</minimax:tool_call>", re.compile(r'\s*<invoke name="([^">\n]+)">'), _minimax),
    "harmony": (("<|call|>",), "<|end|>", re.compile(r"([^\n<]+)<\|message\|>\s*(?=\{)"), _harmony),
    "mistral": (("[TOOL_CALLS]",), None, NEVER, _mistral),
    "llama": (("<|python_tag|>",), None, re.compile(JSON_CALL), _llama),
}
# An argument of a call that is not written as JSON, or the end of the call.
FIELD = re.compile(r"\s*<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>|\s*</function>", re.S)
MINIMAX_FIELD = re.compile(r'\s*<parameter name="([^">\n]+)">\n?(.*?)\n?</parameter>|\s*</invoke>', re.S)


class Calls:
    """Finds the calls in an answer. A call comes out in pieces like those that OpenAI streams: first its name, then
    its arguments as they are written. Whatever does not start like a call is passed on as text. tools: name -> parameters."""

    BETWEEN = re.compile(r"[\s`}]*(?:<｜tool▁call▁end｜>|<\|tool_call_end\|>)?")  # what may follow a call within the marks

    def __init__(self, form: str, tools: dict, most: int | None = None):
        self.starts, self.end, self.head, self.read = FORMATS[form]
        self.field = MINIMAX_FIELD if form == "minimax" else FIELD
        self.tools, self.left = tools, most
        self.text, self.inside, self.begun, self.bare = "", None, False, form == "llama"
        self.count = 0  # calls so far
        self.over = False  # DeepSeek's answers end with their calls, but models may go on and make up the results
        self._enter("")

    def _enter(self, mark: str) -> None:
        """Between the marks. at: how much of the text there is done with."""
        self.mark, self.at, self.state, self.here = mark, 0, "head", 0

    def push(self, text: str, final: bool = False) -> tuple[str, list[dict]]:
        """Returns (more text, more pieces of calls)."""
        self.text += text
        out, calls = "", []
        if self.over:
            return "", []
        while True:
            if self.inside is None:
                if self.bare and not self.begun:  # a call may also be all there is
                    if not self.text.strip() and not final:
                        return out, calls
                    self.begun = True
                    if self.text.lstrip().startswith("{"):
                        self.inside = ""
                        self._enter("")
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
                self._enter(mark)
            calls += self._follow(final)
            # The mark may also be part of an argument.
            stop = self.text.find(self.end, self.at) if self.end and self.state != "json" else -1
            if stop < 0 and not final:
                return out, calls
            body, rest = (self.text, "") if stop < 0 else (self.text[:stop], self.text[stop + len(self.end):])
            if self.state == "xml" and stop >= 0:  # not closed properly
                calls.append(self._more("}" if self.fields else "{}"))
            try:
                every = self.read(body, self.tools) if self.state != "json" else []  # cut short in the middle of one
                more = [self._call(*c) for c in every[self.here:]]
            except (ValueError, KeyError, TypeError, AttributeError):  # not a call after all
                if not self.here:
                    out += self.inside + body + (self.end if stop >= 0 else "")
            else:
                more = more if self.left is None else more[:self.left - self.count]
                calls += [{"index": self.count + i, **c} for i, c in enumerate(more)]
                self.count += len(more)
                if self.count and stop >= 0 and self.read is _deepseek:
                    self.over, self.text, self.inside = True, "", None
                    return out, calls
            if self.here or stop >= 0:
                rest = rest.lstrip("\n")
            self.text, self.inside = rest, None
            self._enter("")

    def _follow(self, final: bool) -> list[dict]:
        """Goes on with the calls between the marks as far as they are written."""
        out = []
        while True:
            if self.state == "head":
                if self.here:
                    self.at = self.BETWEEN.match(self.text, self.at).end()
                m = self.head.match(self.text, self.at)
                if not m or self.left is not None and self.count >= self.left:
                    return out
                name = next(filter(None, m.groups())).strip()
                if name not in self.tools:
                    return out
                self.at, self.state = m.end(), "json" if self.text[m.end():m.end() + 1] == "{" else "xml"
                self.depth, self.quoted, self.fields, self.kinds = 0, False, 0, self.tools[name].get("properties", {})
                out.append({"index": self.count, **self._call(name, "")})
                self.count, self.here = self.count + 1, self.here + 1
            elif self.state == "json":
                if piece := self._value():
                    out.append(self._more(piece))
                if self.state == "json":
                    return out
            else:
                m = self.field.match(self.text, self.at)
                if not m:
                    return out
                self.at = m.end()
                if m[1] is None:
                    out.append(self._more("}" if self.fields else "{}"))
                    self.state = "head"
                else:
                    value = json.dumps(_typed(m[2], self.kinds.get(m[1], {})), ensure_ascii=False)
                    out.append(self._more(("{" if not self.fields else ", ") + json.dumps(m[1], ensure_ascii=False) + ": " + value))
                    self.fields += 1

    def _value(self) -> str:
        """The next part of a JSON object."""
        text, i, begin = self.text, self.at, self.at
        while i < len(text):
            c = text[i]
            if self.quoted:
                if c == "\\":
                    if i + 1 == len(text):
                        break  # see what is escaped first
                    i += 1
                elif c == '"':
                    self.quoted = False
            elif c == '"':
                self.quoted = True
            elif c in "{[":
                self.depth += 1
            elif c in "}]":
                self.depth -= 1
                if not self.depth:
                    i += 1
                    self.state = "head"
                    break
            elif c == "<":  # no JSON: whatever this is, the call is over
                self.state = "head"
                break
            i += 1
        self.at = i
        return text[begin:i]

    def _more(self, arguments: str) -> dict:
        return {"index": self.count - 1, "function": {"arguments": arguments}}

    @staticmethod
    def _call(name: str, arguments) -> dict:
        if not isinstance(name, str) or not name:
            raise ValueError("no name")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {"name": name, "arguments": arguments}}


class Forced(Calls):
    """For answers that a grammar forces to be one call, written as plain JSON."""

    def __init__(self, tools: dict):
        super().__init__("hermes", tools, 1)
        self.end, self.inside = None, ""


def join(pieces: list[dict]) -> list[dict]:
    """Whole calls, or larger pieces, from the pieces that Calls gives."""
    calls: dict[int, dict] = {}
    for p in pieces:
        if p["index"] in calls:
            calls[p["index"]]["function"]["arguments"] += p["function"]["arguments"]
        else:
            calls[p["index"]] = {**p, "function": dict(p["function"])}
    return list(calls.values())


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


# DeepSeek's templates write calls and results, but leave it to the server to tell of the functions. From V3.1 on the
# words are those of the model card; before, those that SGLang uses, as DeepSeek gave none.
TELL = """## Tools
You have access to the following tools:
{tools}
IMPORTANT: ALWAYS adhere to this exact format for tool use:
<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>tool_call_name<｜tool▁sep｜>tool_call_arguments<｜tool▁call▁end｜>{{additional_tool_calls}}<｜tool▁calls▁end｜>

Where:
- `tool_call_name` must be an exact match to one of the available tools
- `tool_call_arguments` must be valid JSON that strictly follows the tool's Parameters Schema
- For multiple tool calls, chain them directly without separators or spaces"""
TELL_FENCED = """You are a helpful assistant with tool calling capabilities. When a tool call is needed, you MUST use the following format to issue the call:
<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>FUNCTION_NAME
```json
{{"param1": "value1", "param2": "value2"}}
```<｜tool▁call▁end｜><｜tool▁calls▁end｜>

Make sure the JSON is valid.

## Tools

### Function

You have the following functions available:

{tools}"""


def _short(id: str) -> str:
    return id if re.fullmatch(r"[a-zA-Z0-9]{9}", id) else hashlib.sha256(id.encode()).hexdigest()[:9]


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
        path = os.path.join(model_dir, "chat_template.json")
        if source is None and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                source = json.load(f).get("chat_template")
        if isinstance(source, list):  # several, by name
            source = {t["name"]: t["template"] for t in source}
            source = source.get("tool_use") or source.get("default")
        self.source = source or ""
        self.special = {k: v["content"] if isinstance(v, dict) else v for k, v in config.items()
                        if k in ("bos_token", "eos_token", "pad_token", "unk_token") and v}
        self.form = next((form for form, mark in (("deepseek", "<｜tool▁calls▁begin｜>"), ("kimi", "<|tool_calls_section_begin|>"), ("minimax", "minimax:tool_call"), ("harmony", "<|channel|>commentary"), ("glm", "<arg_key>"), ("mistral", "[TOOL_CALLS]"), ("hermes", "<tool_call>"), ("llama", '"parameters"'))
                          if mark in self.source and re.search(r"\btools\b", self.source)), None)
        self.tells = None  # how to tell of functions, if the template does not
        if self.form is None and "<｜tool▁calls▁begin｜>" in self.source:
            fenced = "```json" in self.source
            if not (fenced and THINK in self.source):  # the first R1, which knows of no functions
                self.form, self.tells = "deepseek", TELL_FENCED if fenced else TELL
        self.template = None

    @staticmethod
    def _kimi(messages: list[dict]) -> list[dict]:
        """With the ids that Kimi gives calls, as it is these that name the functions."""
        out, ids, n = [], {}, 0
        for m in messages:
            if m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    ids[c.get("id")] = f"functions.{c['function']['name']}:{n}"
                    calls.append({**c, "id": ids[c.get("id")]})
                    n += 1
                m = {**m, "tool_calls": calls}
            elif m["role"] == "tool":  # a name would take the place of the role
                m = {k: v for k, v in m.items() if k != "name"} | {"tool_call_id": ids.get(m.get("tool_call_id"), m.get("tool_call_id"))}
            out.append(m)
        return out

    @staticmethod
    def _harmony(messages: list[dict]) -> list[dict]:
        """One call for each message, followed by its result, which is all that gpt-oss's template can write."""
        out, results = [], {m["tool_call_id"]: m for m in messages if m["role"] == "tool" and m.get("tool_call_id")}
        for m in messages:
            if m["role"] == "tool" and m.get("tool_call_id") in results:
                if results[m["tool_call_id"]] is not None:
                    out.append(m)
                continue
            thought = m.get("reasoning_content") or m.get("reasoning")
            if m["role"] == "assistant" and thought and m.get("tool_calls"):  # the way to the call; other thoughts are left out
                m = {**m, "thinking": f"{thought}\n\n{m['content']}" if m.get("content") else thought, "content": ""}
            calls = m.get("tool_calls") or ()
            if len(calls) < 2:
                out.append({k: v for k, v in m.items() if k != "tool_calls" or v})
                continue
            for i, c in enumerate(calls):
                out.append({**(m if not i else {"role": "assistant", "content": ""}), "tool_calls": [c]})
                if results.get(c.get("id")):
                    out.append(results[c["id"]])
                    results[c["id"]] = None
        return out

    def _tell(self, messages: list[dict], tools: list[dict]) -> list[dict]:
        said = []
        for f in (t["function"] for t in tools):
            if self.tells is TELL_FENCED:
                said.append(f"\n```json\n{json.dumps({'type': 'function', 'function': f}, ensure_ascii=False)}\n```\n")
            else:
                about = f"Description: {f['description']}\n" if f.get("description") else ""
                said.append(f"\n### {f['name']}\n{about}\nParameters: {json.dumps(f.get('parameters') or {'type': 'object', 'properties': {}}, ensure_ascii=False)}\n")
        text = self.tells.format(tools="".join(said))
        if messages and messages[0]["role"] == "system":
            return [{**messages[0], "content": messages[0]["content"] + "\n\n" + text}] + messages[1:]
        return [{"role": "system", "content": text}] + messages

    def _compile(self):
        from jinja2.exceptions import TemplateError
        from jinja2.ext import Extension, loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def fail(message):
            raise TemplateError(message)

        def now(form):
            from datetime import datetime
            return datetime.now().strftime(form)

        class Generation(Extension):
            """Templates may mark what the model writes, for those who train one."""
            tags = {"generation"}

            def parse(self, parser):
                next(parser.stream)
                return parser.parse_statements(["name:endgeneration"], drop_needle=True)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, Generation])
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        env.globals |= {"raise_exception": fail, "strftime_now": now}
        return env.from_string(self.source)

    def render(self, messages: list[dict], tools: list[dict], thinking: bool, answer: bool = True, options: dict | None = None) -> str:
        """answer: up to where the model's next one starts. options: what else the template knows of."""
        from jinja2.exceptions import TemplateError

        if not self.form and (tools or any(m["role"] == "tool" or m.get("tool_calls") for m in messages)):
            raise ValueError("this model's chat template has no support for tools")
        if not self.source:
            raise ValueError("this model comes without a chat template")
        if self.form == "mistral":  # which wants ids of nine characters
            messages = [{**m, **({"tool_call_id": _short(m["tool_call_id"])} if m.get("tool_call_id") else {}),
                         **({"tool_calls": [{**c, "id": _short(c.get("id") or "")} for c in m["tool_calls"]]} if m.get("tool_calls") else {})} for m in messages]
        elif self.form == "kimi":
            messages = self._kimi(messages)
        elif self.form == "harmony":
            messages = self._harmony(messages)
        if not self.template:
            self.template = self._compile()
            try:  # templates of models that see may read messages in parts only
                self.apart = "(probe)" not in self.template.render(messages=[{"role": "user", "content": "(probe)"}], **self.special)
            except (TypeError, TemplateError):
                self.apart = False
        if self.apart:
            messages = [{**m, "content": [{"type": "text", "text": m["content"]}]} if isinstance(m.get("content"), str) else m for m in messages]
        if tools and self.tells:
            messages, tools = self._tell(messages, tools), []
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
                return self.template.render(messages=turns, tools=tools or None, **{
                    "add_generation_prompt": answer, "enable_thinking": thinking, "thinking": thinking, **self.special, **(options or {})})
            except TypeError as e:
                problem = e
            except TemplateError as e:
                raise ValueError(f"chat template: {e}") from None
        raise ValueError(f"chat template: {problem}")
