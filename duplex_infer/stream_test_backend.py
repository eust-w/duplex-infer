"""No model at all: a backend to try the protocol and to test the scheduler with. It only runs when asked for by name."""
from __future__ import annotations

import time

import numpy as np

from .stream import Backend, Capabilities, Result, StreamConfig, WorkUnit

PATCHES, DIM = 4, 8


class DeterministicTestBackend(Backend):
    """The latent of a block is the mean brightness of its frames plus half the latent of the block before, so that it
    shows what a session remembers. The dimensions count up from there."""

    name = model = "DeterministicTestBackend"
    revision = "1"
    capabilities = Capabilities(streaming=True, temporal_cache=True, latent_prediction=True, action_conditioned_rollout=True,
                                image_input=True, video_input=True, variable_horizon=True, tasks=("brightness",))
    frames_per_block = 2

    def __init__(self, cfg: StreamConfig, delay: float = 0.0):
        self.max_window, self.num_blocks = cfg.max_window // 2, cfg.num_blocks or 4096
        self.memory, self.delay, self.batch = np.zeros(self.num_blocks), delay, 64
        self.batches: list[list[WorkUnit]] = []  # everything that ran, for tests to look at
        self.fail = None  # called with each batch; may raise

    def plan(self, held, fresh, window):
        return ("step", fresh), min(window, len(held) + fresh)

    def limit(self, key):
        return self.batch

    def _run(self, units):
        self.batches.append(units)
        if self.fail:
            self.fail(units)
        time.sleep(self.delay)

    def _result(self, u, values, **info):
        x = np.asarray(values, np.float32)[..., None, None] + np.arange(DIM, dtype=np.float32) * np.ones((PATCHES, 1), np.float32)
        return Result(None if u.output == "none" else x if u.output == "full" else x.mean(-2), info)

    def encode(self, units):
        self._run(units)
        out = []
        for u in units:
            new = u.blocks[-u.fresh:]
            before = self.memory[u.blocks[-u.fresh - 1]] if len(u.blocks) > u.fresh else 0.0
            for i, b in enumerate(new):
                before = self.memory[b] = np.mean(u.frames[2 * i:2 * i + 2]) + before / 2
            out.append(self._result(u, self.memory[new]))
        return out

    def request_key(self, unit):
        return unit.kind, unit.horizon, unit.task

    def request(self, units):
        self._run(units)
        out = []
        for u in units:
            last = self.memory[u.blocks[-1]]
            if u.kind == "task":
                out.append(Result(info={"brightness": float(last)}))
            elif u.kind == "predict":
                out.append(self._result(u, last + 1 + np.arange(u.horizon)))
            else:
                ends = last + np.cumsum(np.sum(np.asarray(u.actions, np.float64), -1), -1)
                far = {} if u.goal is None else {"goal_distance": np.abs(ends - self.memory[u.goal]).tolist()}
                out.append(self._result(u, ends, **far))
        return out

    def check(self, unit):
        if unit.kind == "rollout":
            a = unit.actions = np.asarray(unit.actions, np.float32)
            if a.ndim != 3 or not a.size:
                raise ValueError("actions have to be numbers [candidates, steps, size]")
            unit.horizon = a.shape[1]
