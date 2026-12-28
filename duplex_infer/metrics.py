"""Prometheus text metrics, without a client library."""
from __future__ import annotations

import time
from bisect import bisect_left
from collections import Counter, defaultdict

BUCKETS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10)


class Metrics:
    def __init__(self):
        self.hist = defaultdict(lambda: [[0] * (len(BUCKETS) + 1), 0.0])
        self.finished: Counter = Counter()

    def timer(self, api: str) -> "Timer":
        return Timer(self, api)

    def observe(self, name: str, api: str, seconds: float) -> None:
        h = self.hist[name, api]
        h[0][bisect_left(BUCKETS, seconds)] += 1
        h[1] += seconds

    def render(self, engine: dict) -> str:
        out = []
        for k, v in sorted(engine.items()):
            gauge = k == "sessions" or k.startswith("kv_")
            name = f"duplex_{k}" + ("" if gauge else "_total")
            out += [f"# TYPE {name} {'gauge' if gauge else 'counter'}", f"{name} {v}"]
        for name in sorted({n for n, _ in self.hist}):
            out.append(f"# TYPE duplex_{name}_seconds histogram")
            for (n, api), (counts, total) in sorted(self.hist.items()):
                if n != name:
                    continue
                running = 0
                for le, c in zip((*BUCKETS, "+Inf"), counts):
                    running += c
                    out.append(f'duplex_{n}_seconds_bucket{{api="{api}",le="{le}"}} {running}')
                out += [f'duplex_{n}_seconds_sum{{api="{api}"}} {total}',
                        f'duplex_{n}_seconds_count{{api="{api}"}} {running}']
        out.append("# TYPE duplex_responses_total counter")
        for (api, reason), n in sorted(self.finished.items()):
            out.append(f'duplex_responses_total{{api="{api}",reason="{reason}"}} {n}')
        return "\n".join(out) + "\n"


class Timer:
    """Follows one stream of responses. ``start`` marks when the user began waiting."""

    def __init__(self, metrics: Metrics, api: str):
        self.m, self.api, self.waiting, self.last = metrics, api, None, None

    def start(self) -> None:
        self.waiting = time.perf_counter()

    def token(self, ev) -> None:
        now = time.perf_counter()
        if ev.token is not None:
            if self.waiting is not None:
                self.m.observe("time_to_first_token", self.api, now - self.waiting)
                self.waiting = None
            elif self.last is not None:
                self.m.observe("inter_token_latency", self.api, now - self.last)
            self.last = now
        if ev.finish:
            self.m.finished[self.api, ev.finish.split(":")[0]] += 1
            self.last = None
