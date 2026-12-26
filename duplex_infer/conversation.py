"""Duplex turn policy for turn-trained chat models (DeepSeek-R1 family).

Pure state machine: client messages and engine tokens go in, engine edits and client messages
come out. No I/O, so every race can be tested deterministically.
"""
from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass, field, replace

from tokenizers import Tokenizer

from .engine import Edit, SamplingParams, TokenEvent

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
            raise ValueError("only text is supported in messages")
        return "".join(p["text"] for p in content)
    return content or ""


class ChatFormat:
    def __init__(self, model_dir: str):
        self.tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

        def known(t: Template) -> bool:
            marks = re.findall(r"<[|｜].*?[|｜]>", t.bos + t.eos + t.user + t.assistant)
            return all(self.tk.token_to_id(m) is not None for m in marks)

        self.template = t = next(filter(known, TEMPLATES), None)
        if t is None:
            raise ValueError("no known chat format fits this tokenizer")
        self.eos = self.tk.token_to_id(t.eos)
        self.bos, self.assistant = self.encode(t.bos), self.encode(t.assistant)
        self.user, self.next_user = self.encode(t.user), self.encode(t.gap + t.user)
        self.reasons = self.tk.token_to_id("<think>") is not None

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids if text else []

    def preamble(self, system: str) -> list[int]:
        before, after = self.template.system
        return self.bos + (self.encode(before + system + after) if system else [])

    def opening(self, thinking: bool) -> list[int]:
        """Start of an assistant turn. An empty think block makes reasoning models answer directly."""
        if not self.reasons:
            return list(self.assistant)
        return self.assistant + self.encode("<think>\n" if thinking else "<think>\n\n</think>\n\n")

    def render(self, messages: list[dict], thinking: bool = True) -> list[int]:
        ids, answered = [], False
        if not messages or messages[0]["role"] not in ("system", "developer"):
            ids = self.preamble("")
        for i, m in enumerate(messages):
            text = plain(m.get("content"))
            if m["role"] in ("system", "developer"):
                ids += self.preamble(text) if i == 0 else self.encode("".join(
                    (self.template.system[0], text, self.template.system[1])))
            elif m["role"] == "user":
                ids += (self.next_user if answered else self.user) + self.encode(text)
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
    ends: list[int] = field(default_factory=list)  # log position after each output token
    heard: int | None = None  # tokens the client reports as played; None = not reported
    running: bool = True


class Conversation:
    def __init__(self, fmt: ChatFormat, instructions: str = "", policy: str = "interrupt",
                 thinking: bool = False, max_tokens: int = 512, temperature: float = 0.6,
                 top_p: float = 0.95, priority: int = 0):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.fmt, self.policy, self.thinking = fmt, policy, thinking
        self.params = SamplingParams(max_tokens=int(max_tokens), temperature=float(temperature),
                                     top_p=float(top_p), stop_ids=(fmt.eos,), priority=int(priority))
        self.preamble = Edit(append=fmt.preamble(instructions))
        self.text: str | None = None  # user turn currently in the log and not yet answered
        self.ids: list[int] = []  # its tokens; kept after commit so the turn can be reopened
        self.asked = ""  # text of the last committed turn
        self.resp: Response | None = None
        self.next: Response | None = None  # spliced in, waiting for its first token
        self.buffer = ""  # input held back while the model keeps talking
        self.buffer_committed = False
        self.cut: tuple[Response, str] | None = None  # the answer that new input interrupted, and what it answers
        self.failed: str | None = None
        self._n = itertools.count(1)

    # ---- client -> engine ------------------------------------------------------------------

    def handle(self, m: dict) -> tuple[list[Edit], list[dict]]:
        if self.failed:
            raise ValueError(f"session is unusable: {self.failed}")
        kind = m.get("type")
        if kind in ("input.append", "input.update"):
            if not isinstance(m.get("text"), str):
                raise ValueError(f"{kind} needs a string 'text'")
            return self._input(m["text"], replace=kind == "input.update")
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
            if r and r.id == m.get("response_id"):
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

    def _write_user(self, text: str) -> Edit:
        """Make the open user turn read ``text``, reusing every token that did not change.

        Retokenizing the whole turn keeps the log identical to a one-shot prompt, and makes a
        revised speech-recognition hypothesis the same operation as an extended one.
        """
        ids = self.fmt.encode(text)
        if self.text is None:
            close = self.fmt.eos if self.resp else None
            edit = Edit(close=close, append=self.fmt.next_user if self.resp else self.fmt.user, mark="user", tail=ids)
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
        if not r.ends:  # nothing had been heard: answer again
            write = self._write_user(asked)
            edits, out = self._commit()
            return [write] + edits, out
        self.cut, self.text, self.resp = None, None, r
        left = self.params.max_tokens - len(r.ends)
        out = [{"type": "response.resumed", "response_id": r.id, "tokens": len(r.ends)}]
        said, r.detok = r.detok.ids[:len(r.ends)], Detokenizer(self.fmt.tk)
        for tok in said:
            r.detok.push(tok)
        if left < 1:
            return [Edit(keep=r.ends[-1])], out + [self._done(r, "length")]
        r.running, r.heard = True, len(r.ends)
        return [Edit(keep=r.ends[-1], generate=replace(self.params, max_tokens=left), tag=r.id)], out

    def _start(self) -> tuple[Edit, Response]:
        self.cut = None
        r = Response(f"resp_{next(self._n)}", Detokenizer(self.fmt.tk))
        self.asked, self.text = self.text, None
        return Edit(append=self.fmt.opening(self.thinking), generate=self.params, tag=r.id), r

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
        if not self.text:
            raise ValueError("nothing to commit")
        start, self.resp = self._start()
        return [start], [{"type": "response.created", "response_id": self.resp.id}]

    def _flush(self):
        """Move held-back input into the log once the model has stopped talking."""
        if not self.buffer:
            return [], []
        edits, commit = [self._write_user((self.text or "") + self.buffer)], self.buffer_committed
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
            out.append({"type": "error", "message": ev.finish})
            if r and r.running:
                out.append(self._done(r, "error"))
            if ev.finish == "overloaded":
                return [], out  # the log is intact; only this response was shed
            self.failed = ev.finish
            return [Edit(generate=False)], out
        if not r or not r.running or ev.tag != r.id:
            return [], out  # produced before an interruption took effect; already rolled back
        if ev.finish != "stop":  # the end-of-sentence token itself is never played
            r.ends.append(ev.end)
        text = r.detok.push(ev.token, flush=bool(ev.finish))
        if text:
            out.append({"type": "response.delta", "response_id": r.id, "text": text,
                        "tokens": len(r.ends)})
        edits: list[Edit] = []
        if ev.finish:
            out.append(self._done(r, ev.finish))
            if not self.next:
                edits, created = self._flush()
                out += created
        elif self.policy == "inject" and self.buffer_committed and not self.next:
            self.buffer_committed = False
            edits, _ = self._commit()
        return edits, out

    @staticmethod
    def _done(r: Response, reason: str, kept: int | None = None) -> dict:
        r.running = False
        return {"type": "response.done", "response_id": r.id, "reason": reason,
                "tokens": len(r.ends), "kept_tokens": len(r.ends) if kept is None else kept}
