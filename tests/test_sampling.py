import json
import math
import re

import pytest
import torch

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams
from duplex_infer.completions import StopStrings
from duplex_infer.sampling import SampleState, ladder, nth, nucleus, sample, tally
from duplex_infer.sampling import draw as draw_index

PROBS = [0.5, 0.3, 0.15, 0.05]


def draw(n=400, tokens=(), counts=(), **kw):
    p = SamplingParams(**kw)
    rows = []
    for i in range(n):
        state = SampleState(SamplingParams(**{**kw, "seed": i}))
        state.counts.update(counts)
        rows.append((p, state, list(tokens), 0))
    return sample(torch.log(torch.tensor([PROBS] * n)), rows)


@pytest.mark.parametrize("kw,allowed", [
    (dict(top_p=0.6), {0, 1}), (dict(top_k=1), {0}), (dict(top_k=3), {0, 1, 2}),
    (dict(min_p=0.4), {0, 1}), (dict(top_p=0.6, top_k=1), {0}), ({}, {0, 1, 2, 3})])
def test_truncation(kw, allowed):
    assert set(draw(temperature=1.0, **kw)[0].tolist()) == allowed


@pytest.mark.parametrize("scale", [0.0, 1e-3, 1.0, 10.0])
def test_nucleus_matches_sorting(scale):
    torch.manual_seed(0)
    logits = (torch.randn(8, 5000) * scale + 0.0).bfloat16()  # no negative zeros
    probs = torch.softmax(logits.float(), -1)
    top_p = torch.tensor([1e-6, 0.01, 0.1, 0.5, 0.9, 0.95, 0.99, 1.0])[:, None]
    ordered = probs.double().sort(-1, descending=True)[0]
    n = (ordered.cumsum(-1) - ordered < top_p).sum(-1, keepdim=True)
    want = probs >= ordered.gather(1, n - 1).float()
    value = ladder(logits.device)[1]
    mass = tally(logits) * torch.exp((value - logits.amax(-1, keepdim=True).float()).clamp(max=0))
    got = logits.float() >= value[nucleus(mass, top_p)]
    # Sums are taken in another order, so rounding may move the cut past a sliver of probability.
    # Equally likely tokens stay together, so without a scale everything is kept.
    assert got.all() if scale == 0 else ((got != want) * probs).sum(-1).max() < 1e-3
    assert (got * probs).sum(-1).ge(top_p[:, 0] - 1e-4).all()


def test_tally_counts_every_value():
    torch.manual_seed(0)
    logits = (torch.randn(5, 3000) * 4).bfloat16()
    logits[:, 7] = -torch.inf
    counts, (bits, value) = tally(logits), ladder(logits.device)
    assert (value[1:-0x80] >= value[:-0x81]).all() and value.isfinite().sum() == 2 * 0x7F80
    for row, n in zip(logits, counts):
        ids, want = row.view(torch.int16).unique(return_counts=True)
        assert {b: c for b, c in zip(bits.tolist(), n.tolist()) if c} == dict(zip(ids.tolist(), want.tolist()))


def test_nth_finds_every_set_entry():
    torch.manual_seed(0)
    mask = torch.rand(1, 1300) < 0.05
    want = mask[0].nonzero()[:, 0]
    got = nth(mask.expand(len(want), -1), torch.arange(len(want), dtype=torch.int32)[:, None])
    assert (got[:, 0] == want).all()


def test_equal_logits_are_equally_likely():
    p = SamplingParams(temperature=1.0, top_p=0.9)
    logits = torch.zeros(6000, 2000)
    logits[:, 1500:] = -20.0
    ids = sample(logits, [(p, SampleState(SamplingParams(seed=i)), [], 0) for i in range(6000)])[0]
    assert ids.max() < 1500 and (ids.bincount(minlength=1500).view(3, 500).sum(1) - 2000).abs().max() < 200


def test_draw_inverts_the_cdf():
    torch.manual_seed(0)
    w = torch.rand(300, 5000).double() * (torch.rand(300, 5000) < 0.01)
    u = torch.rand(300, 1).double()
    u[0], u[1] = 0, 1 - 1e-16
    want = torch.searchsorted(w.cumsum(1), u * w.sum(1, keepdim=True), right=True).clamp(max=4999)
    got = draw_index(w, u)
    assert (got[2:] == want[2:]).all() and (w.gather(1, got) > 0).all()


def test_frequencies_follow_the_distribution():
    freq = draw(4000, temperature=1.0)[0].bincount(minlength=4) / 4000
    assert torch.allclose(freq, torch.tensor(PROBS), atol=0.03)


def test_penalties():
    assert draw(1, temperature=0)[0].item() == 0
    assert draw(1, temperature=0, presence_penalty=1.0, counts=[0])[0].item() == 1
    assert draw(1, temperature=0, frequency_penalty=0.3, counts=[0])[0].item() == 0
    assert draw(1, temperature=0, frequency_penalty=0.3, counts=[0, 0])[0].item() == 1
    assert draw(1, temperature=0, repetition_penalty=2.0, tokens=[0])[0].item() == 1


def test_logprobs_describe_the_unmodified_distribution():
    pick, (chosen, top, ids) = draw(1, temperature=0, presence_penalty=5.0, counts=[0], logprobs=2)
    assert pick.item() == 1 and math.isclose(chosen.item(), math.log(0.3), rel_tol=1e-4)
    assert ids.tolist() == [[0, 1]]


@pytest.mark.parametrize("bad", [dict(top_p=0), dict(temperature=-1), dict(max_tokens=0), dict(logprobs=99),
                                 dict(grammar=("json", ""), ignore_eos=True)])
def test_bad_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)


def test_stop_strings_across_chunks():
    s = StopStrings(["END", "\n\n"])
    assert [s.push(t, False) for t in ("abE", "Nx", "y\n", "z", "E", "N", "Dtail")] == \
        ["ab", "ENx", "y", "\nz", "", "", ""]
    assert s.hit
    assert StopStrings(["END"]).push("abE", True) == "abE"


@pytest.fixture
def engine(model_dir):
    return Engine.load(model_dir, EngineConfig(max_len=1024, num_blocks=200, device="cpu", dtype=torch.float32))


def run(e, sid="s", prompt=(5, 6, 7), **kw):
    e.open(sid)
    e.edit(sid, Edit(append=list(prompt), generate=SamplingParams(**kw)))
    out = []
    while e.has_work:
        out += e.step()
    e.close(sid)
    return [ev.token for ev in out], out[-1].finish


def test_seed_is_reproducible_in_any_batch(engine):
    alone, _ = run(engine, temperature=1.0, seed=7, max_tokens=12)
    for i in range(3):
        engine.open(f"other{i}")
        engine.edit(f"other{i}", Edit(append=[9, i], generate=SamplingParams(temperature=1.0, max_tokens=30)))
    engine.open("again")
    engine.edit("again", Edit(append=[5, 6, 7], generate=SamplingParams(temperature=1.0, seed=7, max_tokens=12)))
    got = []
    while engine.has_work:
        got += [ev.token for ev in engine.step() if ev.sid == "again"]
    assert got == alone


SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}, "kind": {"enum": ["a", "b"]}},
          "required": ["ok", "kind"], "additionalProperties": False}


@pytest.mark.parametrize("seed", range(4))
def test_random_model_still_emits_valid_structured_output(engine, model_dir, seed):
    from duplex_infer.conversation import ChatFormat
    fmt = ChatFormat(model_dir)
    kw = dict(temperature=1.0, seed=seed, max_tokens=400, stop_ids=(fmt.eos,))
    ids, finish = run(engine, grammar=("regex", r"[a-c]{3}-\d{2}"), **kw)
    assert finish == "stop" and re.fullmatch(r"[a-c]{3}-\d{2}", fmt.tk.decode(ids))
    ids, finish = run(engine, grammar=("json_schema", json.dumps(SCHEMA)), **kw)
    if finish == "stop":  # a random model may pad with whitespace until the limit
        obj = json.loads(fmt.tk.decode(ids))
        assert set(obj) == {"ok", "kind"} and obj["kind"] in "ab" and isinstance(obj["ok"], bool)


def test_invalid_grammar_leaves_the_session_untouched(engine):
    engine.open("s")
    engine.edit("s", Edit(append=[1, 2]))
    with pytest.raises(ValueError, match="invalid json_schema"):
        engine.edit("s", Edit(append=[3], generate=SamplingParams(grammar=("json_schema", "{not json"))))
    assert engine.sessions["s"].tokens == [1, 2]
