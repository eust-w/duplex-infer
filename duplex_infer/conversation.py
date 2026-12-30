"""Duplex turn policy for turn-trained chat models (DeepSeek-R1 family).

Pure state machine: client messages and engine tokens go in, engine edits and client messages
come out. No I/O, so every race can be tested deterministically.
"""
from __future__ import annotations

import contextlib
import copy
import itertools
import json
import os
import re
import uuid
from dataclasses import dataclass, field, replace

from tokenizers import Tokenizer

from .engine import Edit, SamplingParams, TokenEvent
from .sound import COUNT
from .tokens import load_tokenizer
from .tools import Calls, Channels, ChatTemplate, join, parse_tools
from .vision import MARK, MARKS, Picture, digest, unfold

POLICIES = ("interrupt", "inject", "queue")


@dataclass(frozen=True)
class Template:
    """How a model family writes a conversation. A turn reads ``user`` + text + ``assistant`` +
    answer + ``eos`` + ``gap``."""
    bos: str
    eos: str
    user: str
    assistant: str
    system: tuple[str, str] = ("", "")
    gap: str = ""
    lead: str = ""  # what answers start with
    starts: tuple[str, str] | None = None  # assistant, with thoughts and without, if read from the model's own template
    more: str = ""  # to be added to what that template writes


def derive(chat: ChatTemplate, marks=()) -> Template:
    """marks: the tokenizer's special tokens. Finds out how a family that is not listed here writes a conversation, by having its own template write one."""
    asked, said, again = "(first question)", "(some answer)", "(second question)"
    turn = {"role": "user", "content": asked}
    whole = chat.render([turn, {"role": "assistant", "content": said}, {"role": "user", "content": again}], [], False)
    if [whole.count(x) for x in (asked, said, again)] != [1, 1, 1]:
        raise ValueError("this model's chat template does not allow for a conversation that goes on")
    before, rest = whole.split(asked)
    assistant, rest = rest.split(said)
    between = rest.split(again)[0]
    # An answer ends with a special token. In GLM's case it is the one that starts the next turn.
    eos = max((m for m in marks if between.lstrip().startswith(m)), key=len, default="")
    if not eos and (end := chat.special.get("eos_token")) in marks:  # some leave it out, though the model writes it: LLaVA's
        eos, between = end, end + between.lstrip()
    if not eos:
        raise ValueError("this model's chat template shows no token that ends an answer")
    starts = tuple(chat.render([turn], [], thinking).split(asked)[1] for thinking in (True, False))
    more = ""
    if starts[0] == starts[1] == assistant.removesuffix("\n") != assistant:  # GLM-4, which leaves it to the model to go to the next line
        starts, more = (assistant, assistant), "\n"
    bos = chat.special.get("bos_token") or ""
    bos = bos if before.startswith(bos) else ""
    return Template(bos, eos, before[len(bos):], assistant, gap=between.lstrip()[len(eos):], starts=starts, more=more)


TEMPLATES = (  # the first one whose special tokens the tokenizer knows is used
    Template("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"),  # DeepSeek V3, R1
    Template("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "User: ", "\n\nAssistant:", ("", "\n\n"),
             lead=" "),  # V2
    Template("", "<|im_end|>", "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n",
             ("<|im_start|>system\n", "<|im_end|>\n"), "\n"),  # Qwen
    Template("<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>user<|end_header_id|>\n\n",
             "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
             ("<|start_header_id|>system<|end_header_id|>\n\n", "<|eot_id|>")),  # Llama 3
)


def plain(content) -> str:
    """The text of a message, which clients may also send in parts."""
    if isinstance(content, list):
        if any(p.get("type") != "text" for p in content):
            raise ValueError("only text and images are supported in messages")
        return "".join(p["text"] for p in content)
    return content or ""


class ChatFormat:
    pictures: dict[str, Picture] = {}  # those that marks in texts stand for

    def __init__(self, model_dir: str):
        self.image_token = None
        if os.path.exists(path := os.path.join(model_dir, "config.json")):
            with open(path, encoding="utf-8") as f:
                config = unfold(json.load(f))
            self.image_token = config.get("image_token_id", config.get("image_token_index"))
        self.tk = load_tokenizer(model_dir)

        def known(t: Template) -> bool:
            marks = re.findall(r"<[|｜].*?[|｜]>", t.bos + t.eos + t.user + t.assistant)
            return all(self.tk.token_to_id(m) is not None for m in marks) and not (
                "<|im_end|>" in marks and self.tk.token_to_id("<|im_sep|>") is not None)  # Phi-4, which has marks of Qwen's

        self.chat = ChatTemplate(model_dir)
        t = next(filter(known, TEMPLATES), None)
        self.derived = t is None
        if self.derived:
            if not self.chat.source:
                raise ValueError("no known chat format fits this tokenizer, and the model comes without a template")
            t = derive(self.chat, [str(a.content) for a in self.tk.get_added_tokens_decoder().values()])
        self.preface = ""  # what the model is told if there are no instructions
        if self.derived and t.gap and t.user.endswith(t.gap) and t.user != t.gap:
            self.preface, t = t.user.removesuffix(t.gap), replace(t, user=t.gap)
        self.template, self.eos = t, self.tk.token_to_id(t.eos)
        if self.eos is None:
            raise ValueError(f"the tokenizer does not know {t.eos}, which ends answers")
        self.before = ""  # goes along with the first word of the user
        if self.derived and t.user.endswith(" ") and t.gap.endswith(" "):
            self.template = t = replace(t, user=t.user[:-1], gap=t.gap[:-1])
            # Some tokenizers put a space in front of whatever they are given.
            self.before = "" if self.tk.encode("a", add_special_tokens=False).tokens[0].startswith("▁") else " "
        self.bos, self.assistant = self.encode(t.bos), self.encode(t.assistant)
        self.user, self.next_user = self.encode(t.user), self.encode(t.gap if self.derived else t.gap + t.user)
        self.stops = (self.eos, *(i for i in self._others(model_dir) if i != self.eos))
        self.reasons = self.tk.token_to_id("<think>") is not None and ("think>" in self.chat.source or not self.derived and not self.chat.source)
        self.opens = False  # whether to add that to what the model's template writes, as that of R1-0528 lacks it
        self.thoughts = "<think>\n", "<think>\n\n</think>\n\n"  # how answers start, with thoughts and without
        if t.user == "<｜User｜>" and self.chat.source:
            if "<｜Assistant｜></think>" in self.chat.source:  # V3.1, which writes this in earlier turns as well
                self.template, self.thoughts = replace(t, lead="</think>"), ("<think>", "</think>")
            elif "<think>" not in self.chat.source and "think>" in self.chat.source and self.reasons:
                self.opens = True
            elif "think>" not in self.chat.source:  # V3, whose tokenizer knows the marks of R1
                self.reasons = False
        # Some templates drop the spaces around what the user says: Qwen3.5's.
        self.trims = bool(self.chat.source) and not self.derived and " (question)" not in self.chat.render(
            [{"role": "user", "content": " (question) "}], [], False)
        self.default = "" if self.derived or not self.chat.source else self._default()
        self.called = self.eos  # what ends an answer that calls functions
        self.channels = self.chat.form == "harmony"  # of gpt-oss
        self.replaced = ()  # tokens that end an answer, but not one that something follows
        if self.channels:
            self.reasons = self.opens = True
            self.stops = tuple(i for i in self.stops if i != self.eos)  # which ends each message, not just the last
            self.thoughts = "", "<|channel|>final<|message|>"
            self.called = self.tk.token_to_id("<|call|>")
            self.replaced = tuple(i for i in map(self.tk.token_to_id, ("<|return|>", "<|endoftext|>")) if i is not None)
        elif self.derived and self.reasons and t.starts[0] == t.starts[1] and t.starts[0].rstrip().endswith("<think>"):
            self.opens, self.thoughts = True, ("", "\n</think>\n\n")  # MiniMax, whose template always starts them
        if self.derived and self.opens:
            self.template = replace(self.template, starts=tuple(a + b for a, b in zip(self.template.starts, self.thoughts)))

    def _default(self) -> str:
        """What the model's own template tells it if there are no instructions, as those of Qwen2.5 do."""
        before, after = self.template.system
        said = {"role": "user", "content": "(question)"}
        with contextlib.suppress(Exception):  # some templates insist on one kind of message or another
            told = self.chat.render([{"role": "system", "content": "(told)"}, said], [], False)
            bare = self.chat.render([said], [], False).removeprefix(self.template.bos)
            if before and after and before + "(told)" + after in told and bare.startswith(before) and after in bare:
                return bare[len(before):].partition(after)[0]
        return ""

    @staticmethod
    def _others(model_dir: str) -> list[int]:
        """All tokens that the model's authors say end an answer."""
        path = os.path.join(model_dir, "generation_config.json")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            ids = json.load(f).get("eos_token_id")
        return ids if isinstance(ids, list) else [] if ids is None else [ids]

    def encode(self, text: str) -> list[int]:
        if not self.pictures:
            return self.tk.encode(text, add_special_tokens=False).ids if text else []
        out, plain, number = [], "", itertools.count(1)
        text = re.sub(COUNT, lambda _: str(next(number)), text)
        for i, part in enumerate(MARKS.split(text)):
            if i % 2 == 0 or part not in self.pictures:
                plain += part
                continue
            out += (self.tk.encode(plain, add_special_tokens=False).ids if plain else []) + self.pictures[part].tokens
            plain = ""
        return out + (self.tk.encode(plain, add_special_tokens=False).ids if plain else [])

    def seeing(self, pictures: dict[str, Picture]) -> "ChatFormat":
        """The same, for texts with marks of these."""
        out = copy.copy(self)
        out.pictures = pictures
        return out

    def public(self, tokens: list[int]) -> list[int]:
        """As the model's own tokenizer would have it: pictures are so many times the same token."""
        def first(*names):
            return next((i for t in names if (i := self.tk.token_to_id(t)) is not None), 0)

        # The model says which it is: its tokenizer may have those of its relatives as well.
        pad = self.image_token if self.image_token is not None else first("<|image_pad|>", "<|IMAGE|>", "<IMG_CONTEXT>", "[IMG]", "<image_soft_token>", "<image>", "<|AUDIO|>")
        sounds = {p.digest for p in self.pictures.values() if p.pixels.ndim == 2}
        return [t if t < MARK else first("<|audio_pad|>", "<|AUDIO|>") if digest(t) in sounds else pad for t in tokens]

    def preamble(self, system: str) -> list[int]:
        before, after = self.template.system
        return self.bos + (self.encode(before + system + after) if system else [])

    def _options(self, thinking: bool, options: dict | None = None) -> dict:
        return {"reasoning_effort": "medium" if thinking else "low", **(options or {})} if self.channels else options or {}

    def begin(self, system: str, thinking: bool = False) -> tuple[list[int], list[int]]:
        """How a conversation starts, and what goes before the first thing the user says."""
        if not self.derived:
            return self.preamble(system or self.default), self.user
        if not system and not self.channels:  # which are told the date
            return self.bos + self.encode(self.preface), self.user
        said = "(what the user says)"
        before = self.chat.render([{"role": "system", "content": system}] * bool(system) + [{"role": "user", "content": said}], [], False, options=self._options(thinking)).partition(said)[0]
        if before.endswith(self.template.user):
            return self.encode(before.removesuffix(self.template.user)), self.user
        return self.encode(before), []  # Gemma has the user say it

    def write(self, messages: list[dict], tools: list[dict], thinking: bool, answer: bool = True, options: dict | None = None,
              plain: bool = False) -> str:
        """By the model's own template. answer: up to where the next one starts. plain: which is to be nothing but text."""
        options = self._options(thinking, options)
        if self.channels:
            thinking = not plain and (thinking or bool(tools))  # calls are on a channel of their own
        return self.chat.render(messages, tools, thinking, answer, options) + self.thoughts[not thinking] * (self.opens and answer)

    def with_tools(self, system: str, tools: list[dict], thinking: bool) -> list[int]:
        """The preamble that tells of functions, taken from the model's own template."""
        said = "(what the user says)"
        text = self.chat.render([{"role": "system", "content": system}] * bool(system) + [{"role": "user", "content": said}], tools, thinking, options=self._options(thinking))
        before, found, _ = text.partition(self.template.user + said)
        if not found:
            raise ValueError("this model's chat template does not allow for tools in a conversation that goes on")
        return self.encode(before)

    def results(self, calls: list[dict], outputs: list[str], tools: list[dict], thinking: bool) -> tuple[list[int], list[int]]:
        """What follows an answer that calls functions: their results, and the start of the next answer."""
        # What templates write before a call can depend on whether anything follows it, so the place is found by the call itself.
        here, eos = uuid.uuid4().hex, self.template.eos
        marked = [{**c, "function": {**c["function"], "arguments": json.dumps({"x": here})}} for c in calls]
        asked = [{"role": "user", "content": "?"}, {"role": "assistant", "content": "", "tool_calls": marked}]
        told = asked + [{"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": out} for c, out in zip(calls, outputs)]
        before, closed, whole = (self.write(m, tools, thinking, answer) for m, answer in ((asked, False), (told, False), (told, True)))
        call, answered = before[before.rfind(here):], closed[closed.rfind(here):]
        call = call[:call.find(eos) + len(eos)] if eos in call else call
        if here not in call or not answered.startswith(call) or not whole.startswith(closed):
            raise ValueError("this model's chat template does not allow for results in a conversation that goes on")
        return self.encode(answered[len(call):]), self.encode(whole[len(closed):])

    def opening(self, thinking: bool, tools: bool = False) -> list[int]:
        """Start of an assistant turn. An empty think block makes reasoning models answer directly."""
        if self.derived:
            return self.encode(self.template.starts[not (thinking or tools and self.channels)])
        if not self.reasons:
            return list(self.assistant)
        return self.assistant + self.encode(self.thoughts[not thinking])

    def render(self, messages: list[dict], thinking: bool = True, options: dict | None = None) -> list[int]:
        if self.derived:
            ids = self.encode(self.write([{**m, "role": "system" if m["role"] == "developer" else m["role"], "content": plain(m.get("content"))}
                                          for m in messages], [], bool(thinking), options=options))
            return ids + self.encode(self.template.more)
        ids, answered = [], False
        if not messages or messages[0]["role"] not in ("system", "developer"):
            ids = self.preamble(self.default)
        for i, m in enumerate(messages):
            text = plain(m.get("content"))
            if m["role"] in ("system", "developer"):
                ids += self.preamble(text) if i == 0 else self.encode("".join(
                    (self.template.system[0], text, self.template.system[1])))
            elif m["role"] == "user":
                ids += (self.next_user if answered else self.user) + self.encode(text.strip() if self.trims else text)
            elif m["role"] == "assistant":
                text = self.template.lead + text.split("</think>")[-1].removeprefix(self.template.lead)
                ids += self.assistant + self.encode(text) + [self.eos]
            else:
                raise ValueError(f"unsupported role {m['role']!r}")
            answered = m["role"] == "assistant"
        return ids + self.opening(thinking)


class Detokenizer:
    """Incremental decoding that never emits half a UTF-8 character."""

    WINDOW = 16  # tokens; a stream that never completes a character is not worth waiting for

    def __init__(self, tk: Tokenizer, hidden: tuple[int, ...] | None = None):
        """hidden: tokens to leave out, if not all special ones."""
        # ids[start:] is decoded together, because the text of a token depends on its left
        # neighbours; ``sent`` characters of that text are out already.
        self.tk, self.ids, self.start, self.sent, self.hidden = tk, [], 0, 0, hidden

    def _decode(self) -> str:
        return self.tk.decode(self.ids[self.start:], skip_special_tokens=self.hidden is None)

    def push(self, tok: int, flush: bool = False) -> str:
        if not self.hidden or tok not in self.hidden:
            self.ids.append(tok)
        text = self._decode()
        if text.endswith("\ufffd") and not flush and len(self.ids) - self.start < self.WINDOW:
            text = text[:-1]
            new, self.sent = text[self.sent:], max(self.sent, len(text))
            return new
        new = text[self.sent:]
        if len(self.ids) - self.start > 4:  # keep some context, drop the rest
            self.start = len(self.ids) - 2
            text = self._decode()
        self.sent = len(text)
        return new


@dataclass
class Response:
    id: str
    detok: Detokenizer
    said: list[int] = field(default_factory=list)  # tokens
    ends: list[int] = field(default_factory=list)  # log position after each output token
    heard: int | None = None  # tokens the client reports as played; None = not reported
    running: bool = True
    parser: Calls | None = None  # finds calls of functions in the text
    pieces: list[dict] = field(default_factory=list)  # of such calls
    channels: Channels | None = None  # of gpt-oss, to tell its thoughts from the text
    thought: str = ""  # since the last message to the client
    informed: bool = False  # follows results of functions, rather than the user's turn


class Conversation:
    def __init__(self, fmt: ChatFormat, instructions: str = "", policy: str = "interrupt",
                 thinking: bool = False, max_tokens: int = 512, temperature: float = 0.6,
                 top_p: float = 0.95, priority: int = 0, tools: list[dict] | None = None, respond: bool = True):
        """tools: functions the model may call, as in chat completions. respond: go on by itself once there are
        results of all calls, rather than upon input.commit."""
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.fmt, self.policy, self.thinking = fmt.seeing(dict(fmt.pictures)), policy, thinking
        self.params = SamplingParams(max_tokens=int(max_tokens), temperature=float(temperature),
                                     top_p=float(top_p), stop_ids=fmt.stops, priority=int(priority))
        self.tools, self.known, _ = parse_tools({"tools": tools})
        start, self.first = (fmt.with_tools(instructions, self.tools, thinking), fmt.user) if tools else fmt.begin(instructions, thinking)
        self.preamble = Edit(append=start)
        self.respond = respond
        self.calls: list[dict] = []  # those whose results are not in the log yet
        self.outputs: dict[str, str] = {}  # call id -> result
        self.header: list[int] = []  # of the user's turn in the log
        self.due: list[int] | None = None  # how the answer to results in the log starts
        self.text: str | None = None  # user turn currently in the log and not yet answered
        self.ids: list[int] = []  # its tokens; kept after commit so the turn can be reopened
        self.asked = ""  # text of the last committed turn
        self.resp: Response | None = None
        self.next: Response | None = None  # spliced in, waiting for its first token
        self.buffer = ""  # input held back while the model keeps talking
        self.buffer_committed = False
        self.cut: tuple[Response, str] | None = None  # the answer that new input interrupted, and what it answers
        self.heard = itertools.count(1)  # numbers of recordings, for models that want them numbered
        self.failed: str | None = None
        self._n = itertools.count(1)

    # ---- client -> engine ------------------------------------------------------------------

    PIXELS = 1 << 28  # in all the pictures of a session, which are kept to be able to compute their keys again

    def show(self, pictures: list[Picture]) -> list[Edit]:
        """Makes their marks known, for use in texts from now on."""
        known = {**self.fmt.pictures, **{p.mark: p for p in pictures}}
        if sum(p.pixels.size for p in known.values()) > 3 * self.PIXELS:
            raise ValueError("too many images for one session")
        self.fmt.pictures = known
        return [Edit(pictures=pictures)] if pictures else []

    def handle(self, m: dict) -> tuple[list[Edit], list[dict]]:
        if self.failed:
            raise ValueError(f"session is unusable: {self.failed}")
        kind = m.get("type")
        if kind in ("input.append", "input.update"):
            if not isinstance(m.get("text"), str):
                raise ValueError(f"{kind} needs a string 'text'")
            if COUNT in m["text"]:
                m = {**m, "text": re.sub(COUNT, lambda _: str(next(self.heard)), m["text"])}
            return self._input(m["text"], replace=kind == "input.update")
        if kind == "tool.result":
            return self._result(m.get("call_id"), m.get("output"))
        if kind == "input.commit":
            return self._commit()
        if kind == "response.resume":
            return self._resume()
        if kind == "response.cancel":
            if not self._speaking():
                return [], []
            edits, out = self._interrupt("cancelled")
            more, created = self._flush()
            return edits + more, out + created
        if kind == "playback":
            r = self.resp
            if r and r.id == m.get("response_id") and not (r.pieces and not r.running):  # a call that was made stays made
                r.heard = max(r.heard or 0, min(int(m["tokens"]), len(r.ends)))
            return [], []
        raise ValueError(f"unknown message type {kind!r}")

    def _generating(self) -> bool:
        return self.next is not None or (self.resp is not None and self.resp.running)

    def _speaking(self) -> bool:
        """Generating, or generated but by the client's account still being played out."""
        r = self.resp
        return self._generating() or (
            r is not None and r.heard is not None and r.heard < len(r.ends))

    def _input(self, text: str, replace: bool):
        if self.policy != "interrupt" and self._generating():
            self.buffer = text if replace else self.buffer + text
            return [], []
        barge_in = self.policy == "interrupt" and self._speaking()
        edits, out = [], []
        if barge_in:
            r = self.next or self.resp
            edits, out = self._interrupt("interrupted")
            self.cut = r, self.asked
        if not replace:
            text = (self.text or "") + text
        return edits + [self._write_user(text)], out

    def _result(self, call_id, output):
        if call_id not in {c["id"] for c in self.calls} or call_id in self.outputs:
            raise ValueError(f"no call {call_id!r} waits for a result")
        if not isinstance(output, str):
            raise ValueError("tool.result needs a string 'output'")
        self.outputs[call_id] = output
        if len(self.outputs) < len(self.calls) or self._generating():
            return [], []
        edits = self._write_results()
        if self.text is not None or not self.respond:
            return edits, []  # the user is speaking, and the answer to that takes the results into account
        start, out = self._commit()
        return edits + start, out

    def _write_results(self) -> list[Edit]:
        """Puts them after the last answer. If the user has begun to speak, that comes behind them."""
        ids, self.due = self.fmt.results(self.calls, [self.outputs[c["id"]] for c in self.calls], self.tools, self.thinking)
        self.calls, self.outputs = [], {}
        if self.text is None:
            return [Edit(close=self.fmt.called, append=ids)]
        header, self.header = self.header, self.fmt.user
        return [Edit(keep=("user", -len(header))), Edit(append=ids + self.fmt.user, mark="user", tail=self.ids)]

    def _write_user(self, text: str) -> Edit:
        """Make the open user turn read ``text``, reusing every token that did not change.

        Retokenizing the whole turn keeps the log identical to a one-shot prompt, and makes a
        revised speech-recognition hypothesis the same operation as an extended one.
        """
        follows = self.resp is not None and self.due is None  # an answer; results end like a turn of the user
        if self.text is None:
            self.header = self.fmt.next_user if follows else self.first
        ids = self.fmt.encode(self.fmt.before * bool(self.header) + text)
        if self.text is None:
            edit = Edit(close=self.fmt.eos if follows else None, instead=self.fmt.replaced, append=self.header, mark="user", tail=ids)
            self.resp = None
        else:
            same = next((i for i, (a, b) in enumerate(zip(ids, self.ids)) if a != b),
                        min(len(ids), len(self.ids)))
            edit = Edit(keep=("user", same), append=ids[same:])
        self.text, self.ids = text, ids
        return edit

    def _resume(self):
        """What interrupted the answer was noise, or no more than an "uh-huh": forget it and carry on from the
        last token that was heard."""
        if not self.cut:
            raise ValueError("no answer was interrupted, or new input has been committed since")
        r, asked = self.cut
        if r.informed and not r.ends:
            self.cut, self.text, self.resp, r.running, r.heard = None, None, r, True, None
            return [Edit(keep=("reply", 0), generate=self.params, tag=r.id)], [{"type": "response.resumed", "response_id": r.id, "tokens": 0}]
        if not r.ends:  # nothing had been heard: answer again
            write = self._write_user(asked)
            edits, out = self._commit()
            return [write] + edits, out
        self.cut, self.text, self.resp = None, None, r
        left = self.params.max_tokens - len(r.ends)
        out = [{"type": "response.resumed", "response_id": r.id, "tokens": len(r.ends)}]
        said, fresh = r.said[:len(r.ends)], self._response(r.id)
        r.detok, r.parser, r.pieces, r.said = fresh.detok, fresh.parser, [], []
        for tok in said:
            self._words(r, tok, False)
        r.thought = ""
        if left < 1:
            return [Edit(keep=r.ends[-1])], out + [self._done(r, "length")]
        r.running, r.heard = True, len(r.ends)
        return [Edit(keep=r.ends[-1], generate=replace(self.params, max_tokens=left), tag=r.id)], out

    def _response(self, id: str) -> Response:
        tools = bool(self.tools)
        return Response(id, Detokenizer(self.fmt.tk, self.params.stop_ids if tools or self.fmt.channels else None),
                        parser=Calls(self.fmt.chat.form, self.known) if tools else None,
                        channels=Channels(not self.thinking and not tools, tools) if self.fmt.channels else None)

    @staticmethod
    def _words(r: Response, token: int, final: bool) -> str:
        """The text that a token adds, without calls."""
        r.said.append(token)
        text = r.detok.push(token, flush=final)
        if r.channels:
            thought, text = r.channels.push(text, final)
            r.thought += thought
        if r.parser:
            text, pieces = r.parser.push(text, final)
            r.pieces += pieces
        return text

    def _start(self) -> tuple[Edit, Response]:
        self.cut, self.first = None, self.fmt.user
        r = self._response(f"resp_{next(self._n)}")
        due, self.due = self.due, None
        if self.text is None:  # nothing new but results
            self.asked, r.informed = "", True
            return Edit(append=due, mark="reply", generate=self.params, tag=r.id), r
        self.asked, self.text = self.text, None
        return Edit(append=self.fmt.opening(self.thinking, bool(self.tools)), generate=self.params, tag=r.id), r

    def _commit(self):
        if self._generating():
            if not self.buffer:
                raise ValueError("nothing to commit")
            if self.policy == "queue" or self.next:
                self.buffer_committed = True
                return [], []
            # Splice: the running answer stays in context and output continues without a stop.
            speaking = self.resp
            write = self._write_user(self.buffer)
            self.buffer = ""
            start, self.next = self._start()
            self.resp = speaking  # drains until the first token of the new response shows up
            return [write, start], []
        if not self.text and (self.text is not None or self.due is None):
            raise ValueError("nothing to commit")
        start, self.resp = self._start()
        return [start], [{"type": "response.created", "response_id": self.resp.id}]

    def _flush(self):
        """Move held-back input into the log once the model has stopped talking."""
        edits = self._write_results() if self.calls and len(self.outputs) == len(self.calls) else []
        if not self.buffer:
            if not edits or self.text is not None or not self.respond:
                return edits, []
            more, out = self._commit()
            return edits + more, out
        edits, commit = edits + [self._write_user((self.text or "") + self.buffer)], self.buffer_committed
        self.buffer, self.buffer_committed = "", False
        if not commit:
            return edits, []
        more, out = self._commit()
        return edits + more, out

    def _interrupt(self, reason: str):
        out = []
        if self.next:  # spliced but silent so far: the interruption hits the new response
            if self.resp.running:
                out.append(self._done(self.resp, "spliced"))
            out.append({"type": "response.created", "response_id": self.next.id})
            self.resp, self.next = self.next, None
        r = self.resp
        heard = len(r.ends) if r.heard is None else r.heard
        if r.running:
            out.append(self._done(r, reason, heard))
        else:
            out.append({"type": "response.truncated", "response_id": r.id, "kept_tokens": heard})
        del r.ends[heard:]
        if heard:
            keep: int | tuple[str, int] = r.ends[-1]
        elif r.informed:
            keep = ("reply", 0)
        else:
            # Nothing was heard, so the turn had not really ended: let the user carry on with it.
            keep = ("user", len(self.ids))
            self.text, self.resp = self.asked, None
        return [Edit(keep=keep, generate=False)], out

    # ---- engine -> client ------------------------------------------------------------------

    def on_token(self, ev: TokenEvent) -> tuple[list[Edit], list[dict]]:
        out: list[dict] = []
        if self.next and ev.tag == self.next.id:
            if self.resp.running:
                out.append(self._done(self.resp, "spliced"))
            self.resp, self.next = self.next, None
            out.append({"type": "response.created", "response_id": self.resp.id})
        r = self.resp
        if ev.token is None:
            if self.failed:
                return [], out  # said already; stopping, below, fails as well if the log is full
            out.append({"type": "error", "message": ev.finish})
            if r and r.running:
                out.append(self._done(r, "error"))
            if ev.finish in ("overloaded", "aborted"):
                return [], out  # the log is intact; only this response was shed
            self.failed = ev.finish
            return [Edit(generate=False)], out
        if not r or not r.running or ev.tag != r.id:
            return [], out  # produced before an interruption took effect; already rolled back
        if ev.finish != "stop":  # the end-of-sentence token itself is never played
            r.ends.append(ev.end)
        text = self._words(r, ev.token, bool(ev.finish))
        if r.thought:
            out.append({"type": "response.thought", "response_id": r.id, "text": r.thought})
            r.thought = ""
        if text:
            out.append({"type": "response.delta", "response_id": r.id, "text": text,
                        "tokens": len(r.ends)})
        edits: list[Edit] = []
        reason = ev.finish
        if r.parser and r.parser.over and not reason and not self.next:
            reason, edits = "stop", [Edit(keep=ev.end, generate=False)]
        if reason:
            if r.pieces and reason == "stop":
                reason, r.heard, calls = "tool_calls", None, join(r.pieces)
                self.calls = [{k: v for k, v in c.items() if k != "index"} for c in calls]
                self.outputs = {}
                out += [{"type": "response.tool_call", "response_id": r.id, "call_id": c["id"], "name": c["function"]["name"],
                         "arguments": c["function"]["arguments"]} for c in self.calls]
            out.append(self._done(r, reason))
            if not self.next:
                more, created = self._flush()
                edits, out = edits + more, out + created
        elif self.policy == "inject" and self.buffer_committed and not self.next:
            self.buffer_committed = False
            edits, _ = self._commit()
        return edits, out

    @staticmethod
    def _done(r: Response, reason: str, kept: int | None = None) -> dict:
        r.running = False
        return {"type": "response.done", "response_id": r.id, "reason": reason,
                "tokens": len(r.ends), "kept_tokens": len(r.ends) if kept is None else kept,
                **({"input_tokens": r.ends[0] - 1} if r.ends else {})}
