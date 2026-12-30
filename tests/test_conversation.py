import pytest

from duplex_infer import Engine, EngineConfig
from duplex_infer.conversation import ChatFormat, Conversation, Detokenizer
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class Rig:
    """Conversation wired to a real engine, stepped by hand."""

    def __init__(self, model_dir, **kw):
        self.engine = Engine.load(model_dir, EngineConfig(max_len=1024, num_blocks=200, device="cpu",
                                                          dtype=torch.float32))
        self.fmt = ChatFormat(model_dir)
        self.conv = Conversation(self.fmt, temperature=0, **{"max_tokens": 200, **kw})
        self.conv.params.ignore_eos = True
        self.engine.open("s")
        self.engine.edit("s", self.conv.preamble)
        self.out = []

    def apply(self, result):
        edits, out = result
        self.out += out
        landed = [ev for e in edits for ev in self.engine.edit("s", e)]
        for ev in landed:  # reach the client after the message that caused the edit
            self.apply(self.conv.on_token(ev))

    def send(self, kind, **kw):
        self.apply(self.conv.handle({"type": kind, **kw}))

    def step(self, n=1):
        """Run until n more tokens are out, or nothing is left to do."""
        for _ in range(n):
            events = []
            while not events and self.engine.has_work:
                events = self.engine.step()
            for ev in events:
                self.apply(self.conv.on_token(ev))

    @property
    def log(self):
        return self.engine.sessions["s"].tokens

    def turn(self, text):
        return self.fmt.user + self.fmt.encode(text)

    def kinds(self):
        return [(m["type"], m.get("reason")) for m in self.out if m["type"] != "response.delta"]


def test_streamed_and_revised_input_equals_one_shot_prompt(model_dir):
    r = Rig(model_dir, instructions="hello")
    for part in ("hel", "lo wor", "ld, how"):
        r.send("input.append", text=part)
        r.step()
    r.send("input.update", text="hello weather")
    r.step()
    assert r.engine.sessions["s"].pending <= 1  # prefilled before the commit; a lone token waits
    r.send("input.commit")
    want = r.fmt.bos + r.fmt.encode("hello") + r.turn("hello weather") + r.fmt.opening(False)
    assert r.log == want


def test_barge_in_keeps_only_what_was_heard(model_dir):
    r = Rig(model_dir)
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.step(12)
    spoken = r.log[-12:]
    base = r.log[:-12]
    r.send("playback", response_id="resp_1", tokens=5)
    r.send("input.append", text="how")
    assert r.log == base + spoken[:5] + [r.fmt.eos] + r.turn("how")
    assert ("response.done", "interrupted") in r.kinds()
    r.step(3)
    assert len(r.out) and r.out[-1]["type"] == "response.done"  # nothing leaks after the stop


def test_barge_in_after_generation_finished_but_still_playing(model_dir):
    r = Rig(model_dir, max_tokens=8)
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.step(8)
    assert ("response.done", "length") in r.kinds()
    r.send("playback", response_id="resp_1", tokens=3)
    base = len(r.log) - 8
    r.send("input.append", text="how")
    assert r.log[base + 3:] == [r.fmt.eos] + r.turn("how")
    assert r.out[-1] == {"type": "response.truncated", "response_id": "resp_1", "kept_tokens": 3}


def test_answer_resumes_after_a_false_interruption(model_dir):
    calm = Rig(model_dir, max_tokens=20)
    r = Rig(model_dir, max_tokens=20)
    for x in (calm, r):
        x.send("input.append", text="hello")
        x.send("input.commit")
    calm.step(20)
    r.step(12)
    for heard, revise in ((5, False), (9, True)):  # it can happen again
        r.send("playback", response_id="resp_1", tokens=heard)
        r.send("input.append", text="how")
        if revise:
            r.send("input.update", text="hello")
        r.step(2)
        r.send("response.resume")
        assert r.out[-1] == {"type": "response.resumed", "response_id": "resp_1", "tokens": heard}
        r.step(4)
    r.step(20)
    assert r.log == calm.log  # as if nothing had happened
    assert r.out[-1]["type"] == "response.done" and r.out[-1]["tokens"] == 20 and r.out[-1]["reason"] == "length"
    text, at = "", 0
    whole = "".join(m["text"] for m in calm.out if m["type"] == "response.delta")
    for m in r.out:  # what was sent after resuming continues the text of the tokens that were kept
        if m["type"] == "response.resumed":
            text, at = r.fmt.tk.decode(r.log[-20:][:m["tokens"]]), m["tokens"]
        elif m["type"] == "response.delta":
            text += m["text"]
    assert at == 9 and text == whole
    r.send("playback", response_id="resp_1", tokens=20)
    r.send("input.append", text="how")
    with pytest.raises(ValueError):
        r.send("response.resume")  # that one had been heard to the end


def test_nothing_heard_resumes_with_a_new_answer(model_dir):
    r = Rig(model_dir, max_tokens=8)
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.step(3)
    r.send("playback", response_id="resp_1", tokens=0)
    r.send("input.append", text="how")
    r.send("response.resume")
    assert r.log[:-1] == r.fmt.bos + r.turn("hello") + r.fmt.opening(False) or r.log == r.fmt.bos + r.turn("hello") + r.fmt.opening(False)
    r.step(8)
    assert r.kinds()[-2:] == [("response.created", None), ("response.done", "length")]
    r.send("input.append", text="how")
    r.send("input.commit")
    with pytest.raises(ValueError):
        r.send("response.resume")


def test_premature_commit_reopens_the_user_turn(model_dir):
    r = Rig(model_dir)
    r.send("input.append", text="hello wor")
    r.send("input.commit")
    r.step(3)
    r.send("playback", response_id="resp_1", tokens=0)
    r.send("input.append", text="ld")
    assert r.log == r.fmt.bos + r.turn("hello world")


def test_inject_does_not_stop_the_model(model_dir):
    r = Rig(model_dir, policy="inject")
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.step(5)
    r.send("input.append", text="how")
    r.step(3)  # still talking while the user talks
    before = list(r.log)
    r.send("input.commit")
    assert r.log[:len(before)] == before  # one more token was on its way
    assert r.log[len(before) + 1:] == [r.fmt.eos] + r.turn("how") + r.fmt.opening(False)
    r.step()
    assert r.kinds() == [("response.created", None), ("response.done", "spliced"),
                         ("response.created", None)]
    r.step(4)
    assert len(r.conv.resp.ends) == 5


def test_two_injections_in_one_step_are_both_seen(model_dir):
    r = Rig(model_dir, policy="inject")
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.step(2)
    for text in ("how", "there"):
        r.send("input.append", text=text)
        r.send("input.commit")
    r.step(4)
    assert r.kinds().count(("response.created", None)) == 3
    assert r.log.count(r.fmt.user[0]) == 3


def test_queue_answers_after_the_current_response(model_dir):
    r = Rig(model_dir, policy="queue", max_tokens=6)
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.step(2)
    r.send("input.append", text="how")
    r.send("input.commit")
    r.step(12)
    assert r.kinds() == [("response.created", None), ("response.done", "length"),
                         ("response.created", None), ("response.done", "length")]


@pytest.mark.parametrize("policy", ["inject", "queue"])
def test_cancel_flushes_held_back_input(model_dir, policy):
    r = Rig(model_dir, policy=policy)
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.step(4)
    r.send("input.append", text="how")
    r.send("response.cancel")
    assert r.log[-len(r.turn("how")):] == r.turn("how") and not r.engine.sessions["s"].params


def test_full_context_fails_the_session_cleanly(model_dir):
    r = Rig(model_dir)
    r.send("input.append", text="hello")
    edits, _ = r.conv.handle({"type": "input.append", "text": " how" * 2000})
    for e in edits:
        for ev in r.engine.edit("s", e):
            r.apply(r.conv.on_token(ev))
    assert r.out[-1]["type"] == "error"
    with pytest.raises(ValueError, match="context is full"):
        r.send("input.commit")


def test_detokenizer_never_splits_characters(model_dir):
    fmt = ChatFormat(model_dir)
    text = "hello 全双工 🤖 world"
    d = Detokenizer(fmt.tk)
    parts = [d.push(t) for t in fmt.encode(text)]
    assert "".join(parts) == text and not any("\ufffd" in p for p in parts)


def test_detokenizer_does_not_wait_forever_for_broken_text(model_dir):
    tk = ChatFormat(model_dir).tk
    half = tk.encode("全", add_special_tokens=False).ids[0]
    assert tk.decode([half]) == "\ufffd"
    d = Detokenizer(tk)
    out = [d.push(half) for _ in range(200)]
    assert len("".join(out)) >= 190 and len(d.ids) - d.start <= d.WINDOW


@pytest.mark.parametrize("marks,want", [
    ("<｜begin▁of▁sentence｜> <｜end▁of▁sentence｜>",
     "<｜begin▁of▁sentence｜>Hi.\n\nUser: a\n\nAssistant: b<｜end▁of▁sentence｜>User: c\n\nAssistant:"),
    ("<|im_start|> <|im_end|>",
     "<|im_start|>system\nHi.<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n"
     "<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n"),
    ("<|begin_of_text|> <|eot_id|> <|start_header_id|> <|end_header_id|>",
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nHi.<|eot_id|>"
     "<|start_header_id|>user<|end_header_id|>\n\na<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nb<|eot_id|>"
     "<|start_header_id|>user<|end_header_id|>\n\nc<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
])
def test_other_chat_formats(marks, want, tmp_path):
    """Expected strings are what the models' own templates produce."""
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(["a b"], trainers.BpeTrainer(
        vocab_size=300, special_tokens=marks.split(), initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk.save(str(tmp_path / "tokenizer.json"))
    fmt = ChatFormat(str(tmp_path))
    ids = fmt.render([{"role": "system", "content": "Hi."}, {"role": "user", "content": "a"},
                      {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}])
    assert tk.decode(ids, skip_special_tokens=False) == want
    # Spaces around what the user says go if the model's own template drops them.
    for trim in ("", " | trim"):
        (tmp_path / "chat_template.jinja").write_text("{% for m in messages %}<" + "{{ m.content" + trim + " }}>{% endfor %}")
        got = ChatFormat(str(tmp_path)).render([{"role": "user", "content": " a "}, {"role": "assistant", "content": "b"}])
        assert (" a " in tk.decode(got, skip_special_tokens=False)) == (not trim)


def test_instructions_that_the_template_brings(tmp_path):
    """Qwen2.5 is told who it is unless there are other instructions, even empty ones."""
    marks = ["<|im_start|>", "<|im_end|>"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(["a b"], trainers.BpeTrainer(vocab_size=300, special_tokens=marks, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk.save(str(tmp_path / "tokenizer.json"))
    rest = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    ask, told = [{"role": "user", "content": "a"}], "<|im_start|>system\nBe kind.<|im_end|>\n"
    for first, want in (("", ""), ("{% if messages[0].role != 'system' %}" + told + "{% endif %}", told)):
        (tmp_path / "chat_template.jinja").write_text(first + rest)
        fmt = ChatFormat(str(tmp_path))
        assert tk.decode(fmt.render(ask, False), skip_special_tokens=False).startswith(want + "<|im_start|>user\na<|im_end|>")
        assert tk.decode(fmt.begin("")[0], skip_special_tokens=False) == want
        assert "Be kind" not in tk.decode(fmt.render([{"role": "system", "content": ""}, *ask], False), skip_special_tokens=False)


def test_a_full_context_is_reported_once(model_dir):
    r = Rig(model_dir, max_tokens=2000)
    r.send("input.append", text="hello")
    r.send("input.commit")
    r.step(1100)
    assert ("response.done", "length") in r.kinds() and len(r.log) == 1024
    r.send("input.append", text="how")
    assert [m for m in r.out if m["type"] == "error"] == [{"type": "error", "message": "error: context is full"}]
    with pytest.raises(ValueError, match="unusable"):
        r.send("input.commit")
