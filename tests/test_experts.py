"""Copies of experts, and moving them to where they balance the load."""
import random

import pytest
import torch
from test_engine import V, drain, hf_greedy, make

from duplex_infer import Edit, SamplingParams
from duplex_infer.model import Model
from duplex_infer.experts import CLASSES, imbalance, place, spread, table


@pytest.mark.parametrize("world,spare", [(2, 0), (4, 0), (4, 2), (8, 5)])
def test_placement(world, spare):
    rng, E = random.Random(world + spare), 64
    placement = spread(E, world, spare)
    for _ in range(5):
        load = [rng.paretovariate(1.2) for _ in range(E)]
        load[rng.randrange(E)] = 0.0
        after = place(load, placement)
        assert imbalance(load, after) <= imbalance(load, placement) + 1e-9
        fair = max(1.0, max(load) / (min(world, CLASSES) if spare else 1) * world / sum(load))
        assert imbalance(load, after) < 1.15 * fair
        for old, new in zip(placement, after):
            held = [e for e in new if e is not None]
            assert len(new) == E // world + spare and len(set(held)) == len(held)
            for slot, e in enumerate(old):  # whoever stays does not move
                assert e is None or e not in new or new[slot] == e
        # Whichever its place in the batch, a token's expert is computed by exactly one GPU, that has it.
        tables = torch.stack([table(after, r, E) for r in range(world)])
        assert ((tables < E // world + spare).sum(0) == 1).all()
        for r, c, e in (tables < E // world + spare).nonzero().tolist():
            assert after[r][tables[r, c, e]] == e
        placement = after


@pytest.mark.parametrize("family,ranks,spare", [("deepseek-v3", 2, 0), ("deepseek-v3", 2, 2), ("deepseek-v3", 4, 1), ("qwen3-moe", 2, 1)])
def test_moving_experts_changes_nothing(family, ranks, spare):
    hf, e = make(family, tensor_parallel=ranks, expert_parallel=True, spare_experts=spare, balance_every=8)
    model = e.runner.model
    before = {i: p for i, p in model.placements.items()}
    try:
        for turn in range(4):
            prompts = {f"{turn}-{i}": [(i * 37 + j * j + turn) % V for j in range(9 * i + 3)] for i in range(4)}
            for sid, p in prompts.items():
                e.open(sid)
                e.edit(sid, Edit(append=p, generate=SamplingParams(max_tokens=12)))
            out = drain(e)
            for sid, p in prompts.items():
                assert out[sid] == hf_greedy(hf, p, 12)
        assert model.placements != before
        for i, placement in model.placements.items():
            for slot, expert in enumerate(placement[0]):
                if expert is not None:
                    want = hf.model.layers[i].mlp.experts.down_proj[expert].T
                    assert torch.equal(model.layers[i]["experts_down"][slot], want)
    finally:
        e.runner.close()


@pytest.mark.parametrize("family,by_expert", [("deepseek-v3", True), ("deepseek-v3", False), ("qwen3-moe", True)])
def test_large_steps_share_the_choice_of_experts(family, by_expert):
    """One step reads more than Model.SHARED tokens, and not a multiple of the ranks."""
    prompts = [[(i * 7 + j * j) % V for j in range(403 - (i == 0))] for i in range(4)]
    assert sum(map(len, prompts)) > Model.SHARED
    hf, e = make(family, tensor_parallel=2, expert_parallel=by_expert, prefill_budget=4096, num_blocks=300)
    try:
        run, sizes = e.runner.run, []
        e.runner.run = lambda inputs, *args: sizes.append(len(inputs[0])) or run(inputs, *args)
        for i, p in enumerate(prompts):
            e.open(str(i))
            e.edit(str(i), Edit(append=p, generate=SamplingParams(max_tokens=6)))
        out = drain(e)
        assert max(sizes) == sum(map(len, prompts))
        for i, p in enumerate(prompts):
            assert out[str(i)] == hf_greedy(hf, p, 6)
    finally:
        e.runner.close()
