"""EAGLE-3 drafting, against a plain implementation on top of transformers."""
import itertools
import json
import random

import pytest
import torch
from safetensors.torch import save_file
from test_engine import KW, MLA, V, hf_greedy
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM, LlamaConfig, Qwen2Config, Qwen2ForCausalLM
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams
from duplex_infer.eagle import Pace

SMALL = 70  # the draft's vocabulary


@pytest.fixture(scope="module", params=["qwen2", "deepseek-v3"])
def models(tmp_path_factory, request):
    """With latent attention, no layer of the main model is shaped like the draft's, and the experts vary."""
    torch.manual_seed(5)
    if request.param == "qwen2":
        c = Qwen2Config(**{**KW, "num_hidden_layers": 7})
        hf, own = Qwen2ForCausalLM(c).double().eval(), {}
    else:
        c = DeepseekV3Config(**{**MLA, "num_hidden_layers": 7}, q_lora_rank=20, norm_topk_prob=True, routed_scaling_factor=2.5)
        hf, own = DeepseekV3ForCausalLM(c).double().eval(), {"num_attention_heads": 2, "num_key_value_heads": 2, "rope_theta": 500.0}
        hf.config._experts_implementation = "eager"
        for p in hf.parameters():
            if not p.data.any():
                p.data.normal_(0, 0.05)
    main, d = tmp_path_factory.mktemp("main"), tmp_path_factory.mktemp("draft")
    hf.save_pretrained(main)
    shape = {k: getattr(c, k) for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "rms_norm_eps")} | own
    H, D = c.hidden_size, c.hidden_size // shape["num_attention_heads"]
    theta = shape.pop("rope_theta", None) or json.loads((main / "config.json").read_text()).get("rope_theta", 10000.0)
    rope = LlamaConfig(**shape, attn_implementation="eager", rope_parameters={"rope_type": "default", "rope_theta": theta})
    layer = LlamaDecoderLayer(rope, 0).double()
    layer.rope = [LlamaRotaryEmbedding(rope).double()]  # in a list, so as not to be among its weights
    for name in ("q", "k", "v"):
        heads = shape["num_attention_heads" if name == "q" else "num_key_value_heads"]
        setattr(layer.self_attn, name + "_proj", torch.nn.Linear(2 * H, heads * D, bias=False).double())
    for p in layer.parameters():
        p.data = torch.rand_like(p) if p.dim() == 1 else torch.randn_like(p) / 5
    w = {"layers.0." + k: v for k, v in layer.state_dict().items()}
    w |= {"layers.0.hidden_norm.weight": torch.rand(H).double(), "norm.weight": torch.rand(H).double(),
          "fc.weight": torch.randn(H, 3 * H).double() / 5, "lm_head.weight": torch.randn(SMALL, H).double(),
          "d2t": torch.randperm(V)[:SMALL].sort()[0] - torch.arange(SMALL)}
    save_file({k: v.contiguous() for k, v in w.items()}, d / "model.safetensors")
    (d / "config.json").write_text(json.dumps({
        **{k: shape[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads")}, "rope_theta": theta,
        "num_hidden_layers": 1, "draft_vocab_size": SMALL}))
    return hf, layer, w, str(main), str(d)


def reference(hf, layer, w, text, depth):
    """What the draft model expects after text."""
    def norm(x, name):
        return x / (x.pow(2).mean(-1, keepdim=True) + hf.config.rms_norm_eps).sqrt() * w[name + ".weight"]

    with torch.no_grad():
        seen = hf(torch.tensor([text[:-1]]), output_hidden_states=True).hidden_states
        features, text = torch.cat([seen[i] for i in (2, 3, 4)], -1) @ w["fc.weight"].T, list(text)
        for _ in range(depth):
            n = features.shape[1]
            e = hf.model.embed_tokens(torch.tensor([text[1:]]))
            h = torch.cat((layer.input_layernorm(e), norm(features, "layers.0.hidden_norm")), -1)
            h = features + layer.self_attn(
                h, position_embeddings=layer.rope[0](h, torch.arange(n)[None]),
                attention_mask=torch.full((n, n), -torch.inf, dtype=h.dtype).triu(1)[None, None])[0]
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            best = (norm(h[0, -1], "norm") @ w["lm_head.weight"].T).argmax()
            text.append((best + w["d2t"][best]).item())
            features = torch.cat((features, h[:, -1:]), 1)
    return text[-depth:]


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("right", [0, 0.8])
@pytest.mark.parametrize("resting", [False, True])
def test_drafts(models, ranks, right, resting):
    hf, layer, w, main, draft = models
    e = Engine.load(main, EngineConfig(max_len=512, num_blocks=200, block_size=8, device="cpu", dtype=torch.float64,
                                       prefill_budget=16, speculative=3, draft_model=draft, tensor_parallel=ranks))
    rng, drafts, look_ahead, steps = random.Random(1), [], e._look_ahead, itertools.count()
    prompts = {f"s{i}": [(i * 37 + j * j) % V for j in range(11 * i + 3)] for i in range(4)}
    answers = {sid: hf_greedy(hf, p, 25) for sid, p in prompts.items()}

    def spy(batch, protected):
        batch = look_ahead(batch, protected)
        for s, n in batch:
            if s.guess:
                assert n == 1 + len(s.guess)
                drafts.append((tuple(s.tokens), [e.guesses[-1 - g].item() for g in s.guess]))
                truth = (prompts[s.sid] + answers[s.sid])[len(s.tokens):]
                with torch.inference_mode():
                    for g, t in zip(s.guess, truth):  # make some come true
                        if rng.random() < right:
                            e.guesses[-1 - g] = t
        return batch

    e._look_ahead, e.pace.depth = spy, lambda sessions: 0 if resting and next(steps) // 5 % 2 == 0 else 3
    try:
        for sid, p in prompts.items():
            e.open(sid)
            e.edit(sid, Edit(append=p, generate=SamplingParams(max_tokens=25)))
        out = {sid: [] for sid in prompts}
        while e.has_work:
            for ev in e.step():
                out[ev.sid].append(ev.token)
        assert out == answers
        assert len(drafts) > (20 if right else 80) / (1 + 2 * resting) and max(len(d) for _, d in drafts) == 3
        if right:
            assert e.stats["confirmed_tokens"] > (10 if resting else 30)
        for text, guess in drafts[::3]:
            assert guess == reference(hf, layer, w, text, len(guess))
        # Interrupted, cut short and continued: nothing of the old text is left behind.
        s = e.sessions["s2"]
        e.edit("s2", Edit(keep=len(prompts["s2"]) + 5, append=[7, 8, 9], generate=SamplingParams(max_tokens=6)))
        prompts["s2"], drafts[:], right = list(s.tokens), [], 0
        answers["s2"] = hf_greedy(hf, prompts["s2"], 6)
        got = []
        while e.has_work:
            got += [ev.token for ev in e.step()]
        assert got == answers["s2"]
        # The draft's key of the last token kept was made with the token that used to follow. That may
        # cost a guess, but never changes the output.
        assert sum(guess == reference(hf, layer, w, text, len(guess)) for text, guess in drafts) >= len(drafts) - 1
    finally:
        if ranks > 1:
            e.runner.close()


@pytest.mark.parametrize("right,cost", [(0.9, 0.05), (0.42, 0.25), (0.1, 0.3), (0.5, 0.2)])
def test_pace(right, cost):
    """Guesses as far as pays off, given what a guess adds to the length of a step."""
    pace, rng, used = Pace(3), random.Random(3), []
    for _ in range(3000):
        d = pace.depth(50)
        used.append(d)
        pace.took(50, d, (1 + cost * d) * rng.choice([1, 1, 1.02, 1.5]))
        for i in range(d):
            ok = rng.random() < right
            pace.guessed(i, ok)
            if not ok:
                break
    speed = [sum(right ** i for i in range(d + 1)) / (1 + cost * d) for d in range(4)]
    assert sum(speed[d] for d in used[-1000:]) > 0.98 * 1000 * max(speed)


def test_unsuitable_draft_is_refused(models, tmp_path):
    main, draft = models[3:]
    c = json.load(open(f"{draft}/config.json"))
    for change in ({"hidden_size": 64}, {"num_hidden_layers": 2}, {"fc_norm": True}):
        (tmp_path / "config.json").write_text(json.dumps(c | change))
        with pytest.raises(ValueError):
            Engine.load(main, EngineConfig(max_len=64, num_blocks=20, device="cpu", speculative=2, draft_model=str(tmp_path)))
