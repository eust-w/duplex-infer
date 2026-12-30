"""Engine-only step timing on random weights: no server, no tokenizer, no download."""
import argparse
import json
import time

import torch

from duplex_infer import Edit, Engine, EngineConfig, SamplingParams


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config_dir")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--eager", action="store_true", help="also time without CUDA graphs")
    a = p.parse_args()

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    def run(e, B, ctx, steps=60):
        for sid in list(e.sessions):
            e.close(sid)
        for i in range(B):
            e.open(str(i))
            e.edit(str(i), Edit(append=[(i * 7919 + j * 31 + ctx) % 90000 for j in range(ctx)],
                                generate=SamplingParams(max_tokens=10_000)))
        t = sync()
        while any(s.pending > 1 or not s.produced for s in e.sessions.values()):
            e.step()
        prefill = sync() - t
        for _ in range(5):
            e.step()
        t = sync()
        for _ in range(steps):
            e.step()
        ms = (sync() - t) / steps * 1000
        # Same step with the GPU work removed: what Python costs.
        fwd, e._forward = e._forward, lambda b, *_: torch.zeros(len(b), e.runner.model.cfg.vocab_size, device="cuda")
        t = sync()
        for _ in range(20):
            e.step()
        host = (sync() - t) / 20 * 1000
        e._forward = fwd
        print("RESULT", json.dumps({"tp": a.tp, "graphs": local.graphs is not None, "B": B, "ctx": ctx, "step_ms": round(ms, 2),
                                    "tok_s": round(B / ms * 1000), "host_ms": round(host, 2),
                                    "prefill_tok_s": round(B * ctx / prefill)}), flush=True)

    t0 = time.perf_counter()
    e = Engine.load(a.config_dir, EngineConfig(kv_memory_gb=8, prefill_budget=4096, random_weights=True,
                                                tensor_parallel=a.tp))
    print("RESULT loaded in", round(time.perf_counter() - t0, 1), "s", flush=True)
    local = getattr(e.runner, "local", e.runner)
    captured = local.graphs
    for local.graphs in ((None, captured) if a.eager and a.tp == 1 else (captured,)):
        for B, ctx in ((1, 512), (16, 512), (64, 512), (64, 2048)):
            run(e, B, ctx)
    if captured and a.tp == 1:  # answering while others talk: 32 decoders, plus new words every step
        run(e, 32, 512, steps=1)
        for i in range(64):
            e.open(f"talk{i}")
        for words in (2, 8):
            t = sync()
            for n in range(40):
                for i in range(words):
                    e.edit(f"talk{(n * words + i) % 64}", Edit(append=[n * 100 + j for j in range(27)]))
                e.step()
            print("RESULT mixed step with", words * 27, "new tokens:", round((sync() - t) / 40 * 1000, 2), "ms", flush=True)
    if a.profile:
        from torch.profiler import ProfilerActivity, profile

        local.graphs = None
        run(e, 64, 512)
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            for _ in range(5):
                e.step()
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=14, max_name_column_width=40))


if __name__ == "__main__":  # tensor-parallel workers re-import this module
    main()
