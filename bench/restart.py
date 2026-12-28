"""Time to the first token of long prompts: cold, from GPU memory, and after a restart from disk or a store.

    python bench/restart.py MODEL_DIR KV_DIR [--prompt 8000] [--n 8] [--server sglang] [-- more server options]

KV_DIR may also be the HOST:PORT of a duplex_infer.store. Then --only first on one machine and --only restarted
on another show what a server gains from what another one has read.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.request

PORT = 8150
URL = f"http://127.0.0.1:{PORT}"


def get(path, body=None):
    req = urllib.request.Request(URL + path, body and json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read().decode()


def serve(a, extra):
    if a.server == "sglang":
        command = ["python3", "-m", "sglang.launch_server", "--model-path", a.model, "--mem-fraction-static", "0.6", "--enable-hierarchical-cache",
                   "--hicache-size", "16", "--hicache-write-policy", "write_through", "--hicache-storage-backend", "file"]
    else:
        command = [sys.executable, "-m", "duplex_infer.server", a.model, "--host-kv-gb", "16", "--kv-memory-gb", "8",
                   "--disk-kv" if os.sep in a.kv else "--shared-kv", a.kv]
    p = subprocess.Popen([*command, "--port", str(PORT), *extra], env={**os.environ, "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": a.kv})
    for _ in range(600):
        try:
            get("/health")
            return p
        except OSError:
            if p.poll() is not None:
                break
            time.sleep(1)
    p.kill()
    sys.exit("FAILED to start the server")


def ask(prompts):
    """One token of each, one after another: (milliseconds, the token)."""
    out = []
    for p in prompts:
        t = time.perf_counter()
        r = json.loads(get("/generate", {"input_ids": p, "sampling_params": {"max_new_tokens": 1, "temperature": 0}}))
        out.append(((time.perf_counter() - t) * 1000, r["text"]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("kv")
    p.add_argument("--prompt", type=int, default=8000)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--server", default="duplex-infer", choices=("duplex-infer", "sglang"))
    p.add_argument("--only", choices=("first", "restarted"))
    a, extra = p.parse_known_args()
    rng = random.Random(0)
    prompts, warm = ([[rng.randrange(100, 90000) for _ in range(a.prompt)] for _ in range(a.n)] for _ in range(2))
    results = {}
    for start in (a.only,) if a.only else ("first", "restarted"):
        server = serve(a, [x for x in extra if x != "--"])
        try:
            ask([[rng.randrange(100, 90000) for _ in range(a.prompt)] for _ in range(2)])  # not measured: compiles, allocates
            if start == "first":
                results["cold"], results["gpu"] = ask(prompts), ask(prompts)
                time.sleep(20)  # the writer works in the background
            else:
                results["cold_restarted"], results["disk"] = ask(warm), ask(prompts)
            if a.server == "duplex-infer":
                print("\n".join(x for x in get("/metrics").splitlines() if "disk" in x and x[0] != "#"), flush=True)
        finally:
            server.terminate()
            server.wait()
    print("RESULT", json.dumps({"server": a.server, "prompt": a.prompt, "n": a.n,
                                **{k: round(statistics.median(t for t, _ in v), 1) for k, v in results.items()},
                                **({} if a.only else {"same_token": sum(x[1] == y[1] for x, y in zip(results["cold"], results["disk"]))}),
                                "tokens": [t for _, t in results.get("disk") or results["gpu"]]}))


if __name__ == "__main__":
    main()
