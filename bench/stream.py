"""Load for a server of V-JEPA 2: cameras that send frames at a steady rate.
Usage: stream.py <url> --sessions 16 32 64 [--fps 4] [--window 16] [--chunk 2] [--horizon 0] [--seconds 20]

Prints for each number of sessions how long after its last frame a chunk's latents arrived at the client, and how many
came later than the next chunk was due."""
import argparse
import asyncio
import json
import multiprocessing as mp
import os
import sys
import time

import aiohttp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from duplex_infer.stream_server import pack, unpack  # noqa: E402


async def camera(http, a, i, begin, out):
    options = {"window_frames": a.window, "chunk_frames": a.chunk, "horizon_frames": a.horizon, "output": a.output}
    async with http.post(a.url + "/v1/sessions", json=options) as r:
        assert r.status == 201, await r.text()
        sid = (await r.json())["session_id"]
    noise = np.random.default_rng(i).integers(0, 256, (64, 64, 3), np.uint8).repeat(5, 0).repeat(5, 1)
    period, sent = a.chunk / a.fps, {}
    async with http.ws_connect(f"{a.url}/v1/sessions/{sid}/stream", max_msg_size=0) as ws:
        async def send():
            start = begin + period * (i * 0.618 % 1)  # not all at the same moment
            n = 0
            while (due := start + n * period) < begin + a.warmup + a.seconds:
                await asyncio.sleep(max(0, due - time.time()))
                frames = np.stack([noise[(n * a.chunk + t) % 50:][:256, 10:266] for t in range(a.chunk)])
                sent[n] = time.time()
                await ws.send_bytes(pack({"type": "observation", "sequence_id": n, "timestamp": int(due * 1e6)}, frames))
                n += 1
            await asyncio.sleep(1.5)
            await ws.close()

        sending = asyncio.create_task(send())
        async for m in ws:
            h = unpack(m.data)[0] if m.type == aiohttp.WSMsgType.BINARY else json.loads(m.data)
            now = time.time()
            if h["type"] in ("latent_update", "prediction") and sent[h["sequence_id"]] > begin + a.warmup:
                out.append((h["type"], now - sent[h["sequence_id"]], h["latency"]["batch"], h["latency"]["run_ms"], period))
            elif h["type"] in ("observation_dropped", "worker_error", "error"):
                out.append((h["type"], 0, 0, 0, period))
        await sending
    await http.delete(f"{a.url}/v1/sessions/{sid}")


def worker(a, mine, begin, queue):
    async def main():
        out = []
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as http:
            await asyncio.gather(*(camera(http, a, i, begin, out) for i in mine))
        queue.put(out)

    asyncio.run(main())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--sessions", type=int, nargs="+", default=[1, 16])
    p.add_argument("--fps", type=float, default=4)
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--output", default="pooled")
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--warmup", type=float, default=6, help="seconds until windows are full, not measured")
    p.add_argument("--processes", type=int, default=6)
    a = p.parse_args()
    for n in a.sessions:
        queue, begin, k = mp.Queue(), time.time() + 1.5, min(n, a.processes)
        procs = [mp.Process(target=worker, args=(a, range(j, n, k), begin, queue)) for j in range(k)]
        [q.start() for q in procs]
        rows = [r for _ in procs for r in queue.get(timeout=a.warmup + a.seconds + 60)]
        [q.join() for q in procs]
        r = {"sessions": n, "fps": a.fps, "window": a.window, "chunk": a.chunk}
        for kind in ("latent_update", "prediction"):
            x = [x for x in rows if x[0] == kind]
            if x:
                ms = np.array([v[1] for v in x]) * 1000
                r[kind] = {"n": len(x), "p50_ms": round(float(np.percentile(ms, 50)), 1), "p99_ms": round(float(np.percentile(ms, 99)), 1),
                           "late_pct": round(float((ms > x[0][4] * 1000).mean() * 100), 2), "batch": round(float(np.mean([v[2] for v in x])), 1),
                           "run_ms": round(float(np.median([v[3] for v in x])), 1)}
        r["lost"] = sum(x[0] in ("observation_dropped", "worker_error", "error") for x in rows)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
