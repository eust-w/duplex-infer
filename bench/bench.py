"""Client-side benchmark. The same token streams go to every server.

half    one-shot /v1/completions requests: TTFT, time per output token, throughput.
duplex  conversations where the user's words arrive over time and the user talks over the
        model. DuplexInfer is driven over /v1/duplex; other servers through /v1/completions,
        resending the history at end of turn (their prefix cache makes that cheap). With
        --warm the baseline also sends a 1-token request per chunk to warm that cache.
"""
import argparse
import asyncio
import json
import random
import sys
import time

import aiohttp

sys.path.insert(0, __file__.rsplit("/bench/", 1)[0])
from duplex_infer.client import DuplexClient  # noqa: E402
from duplex_infer.conversation import ChatFormat  # noqa: E402

WORDS = ("river market engine garden silver window planet coffee signal bridge winter paper "
         "music travel stone kitchen orange letter forest camera doctor island copper story").split()
now = time.perf_counter


def pct(xs, *ps):
    xs = sorted(xs)
    return {f"p{p}": round(xs[min(len(xs) - 1, int(len(xs) * p / 100))] * 1000, 1) for p in ps}


async def complete(http, a, ids, n, stop_after=None, gaps=None):
    """Returns (ttft, seconds from first to last token, text). Aborts after ``stop_after`` chunks."""
    body = {"model": a.model_name, "prompt": ids, "max_tokens": n, "temperature": a.temperature, "top_p": a.top_p,
            "ignore_eos": True, "stream": True, "skip_special_tokens": False}
    t0, first, last, text, chunks = now(), None, None, "", 0
    async with http.post(a.url + "/v1/completions", json=body) as r:
        if r.status != 200:
            raise RuntimeError(await r.text())
        async for line in r.content:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            m = json.loads(line[6:])
            if "error" in m:
                raise RuntimeError(m)
            if not m["choices"]:
                continue
            t = now()
            if gaps is not None and last:
                gaps.append(t - last)
            first, last = first or t, t
            text, chunks = text + (m["choices"][0].get("text") or ""), chunks + 1
            if stop_after and chunks >= stop_after:
                break
    return first - t0, last - first, text


FACTS = """The ferry leaves the harbour at seven and returns after dark.|A narrow path climbs from the old mill to the chapel.
Most of the orchard was planted before the war.|Every spring the river floods the lower meadow.|The baker closes on Mondays and in August.
Two bridges cross the canal, one of them only for walkers.|Rain is expected in the valley by the weekend.
The library keeps its maps in the cellar.|Nobody remembers who painted the station blue.|Goats graze behind the school in summer."""


def quote(rng, fmt):
    """Asks for a text to be repeated, which is what guessing from earlier text is good at."""
    facts = FACTS.replace("\n", "|").split("|")
    text = " ".join(rng.sample(facts, len(facts)))
    return fmt.render([{"role": "user", "content": f"Repeat this text exactly, and nothing else:\n\n{text}"}], False)


TOPICS = """how a bicycle stays upright|why the sea is salty|how to bake bread at home|what causes the seasons
how a refrigerator works|the history of the printing press|how vaccines work|why leaves change colour
how to learn a language|what inflation is|how bridges carry load|why cats purr|how the internet routes data
what makes music sad|how to plan a small garden|why ice floats"""


def ask(rng, fmt):
    """An ordinary question, whose answer repeats little."""
    topic = rng.choice(TOPICS.replace("\n", "|").split("|"))
    return fmt.render([{"role": "user", "content": f"Explain {topic}, in about {rng.randrange(150, 400)} words."}], False)


async def half(a, http, conc, prompt=None):
    rng = random.Random(conc + a.seed)
    prompts = [prompt(rng) if prompt else [rng.randrange(1000, 90000) for _ in range(a.input)]
               for _ in range(conc * a.rounds)]
    ttft, tpot, gaps, todo = [], [], [], iter(prompts)

    async def worker():
        for ids in todo:
            f, span, _ = await complete(http, a, ids, a.output, gaps=gaps)
            ttft.append(f)
            tpot.append(span / (a.output - 1))

    t0 = now()
    await asyncio.gather(*(worker() for _ in range(conc)))
    wall = now() - t0
    return {"ttft_ms": pct(ttft, 50, 99), "tpot_ms": pct(tpot, 50, 99), "gap_ms": pct(gaps, 99, 100),
            "output_tok_s": round(len(prompts) * a.output / wall)}


def script(seed, a):
    rng = random.Random(seed)
    return [[" ".join(rng.choices(WORDS, k=a.words)) + " " for _ in range(a.chunks)]
            for _ in range(a.turns)]


async def duplex_native(a, seed, ttft, stop):
    async with DuplexClient(a.url.replace("http", "ws") + "/v1/duplex", instructions=a.system,
                            temperature=0, max_tokens=1000) as c:
        talking = False
        for chunks in script(seed, a):
            for i, text in enumerate(chunks):
                t = now()
                await c.append(text)
                if talking and i == 0:  # talking over the previous answer
                    while (await c.recv())["type"] != "response.done":
                        pass
                    stop.append(now() - t)
                await asyncio.sleep(max(0, a.interval - (now() - t)))
            t = now()
            await c.commit()
            seen, talking = 0, True
            while seen < a.reply and talking:
                m = await c.recv()
                talking = m["type"] != "response.done"  # real models may have little to say
                if m["type"] == "error":
                    raise RuntimeError(m)
                if m["type"] == "response.delta":
                    if not seen:
                        ttft.append(now() - t)
                    seen += 1


async def duplex_baseline(a, seed, ttft, http, fmt):
    history = [{"role": "system", "content": a.system}]
    for chunks in script(seed, a):
        said, warm = "", []
        for text in chunks:
            t = now()
            said += text
            if a.warm:
                ids = fmt.render(history + [{"role": "user", "content": said}], thinking=False)
                warm.append(asyncio.create_task(complete(http, a, ids, 1)))
            await asyncio.sleep(max(0, a.interval - (now() - t)))
        history.append({"role": "user", "content": said})
        # Rendering is charged to neither side; HTTP and server time are.
        f, _, text = await complete(http, a, fmt.render(history, thinking=False), 1000,
                                    stop_after=a.reply)
        ttft.append(f)
        history.append({"role": "assistant", "content": text})
        await asyncio.gather(*warm, return_exceptions=True)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["half", "quote", "ask", "duplex", "sample"])
    p.add_argument("--name", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8100")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--model", help="name to request, such as a LoRA adapter")
    p.add_argument("--native", action="store_true")
    p.add_argument("--warm", action="store_true")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 16, 64])
    p.add_argument("--input", type=int, default=512)
    p.add_argument("--output", type=int, default=128)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="other prompts for half")
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--chunks", type=int, default=20)
    p.add_argument("--words", type=int, default=20)
    p.add_argument("--interval", type=float, default=0.1)
    p.add_argument("--reply", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--top-p", type=float, default=1)
    a = p.parse_args()
    a.system = "You are a concise voice assistant."
    fmt = ChatFormat(a.model_dir)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as http:
        async with http.get(a.url + "/v1/models") as r:
            a.model_name = a.model or (await r.json())["data"][0]["id"]
        if a.mode == "sample":
            for q in ("What is 17 * 23?", "用一句话解释什么是全双工通信。", "Name three primary colors."):
                _, _, text = await complete(http, a, fmt.render([{"role": "user", "content": q}], False), 48)
                print("RESULT", json.dumps({"name": a.name, "q": q, "text": text}, ensure_ascii=False))
            return
        await complete(http, a, list(range(1000, 1100)), 16)
        for conc in a.concurrency:
            if a.mode in ("half", "quote", "ask"):
                make = {"quote": quote, "ask": ask}.get(a.mode)
                res = await half(a, http, conc, make and (lambda rng: make(rng, fmt)))
            else:
                ttft, stop = [], []
                await asyncio.gather(*(
                    duplex_native(a, 1000 * conc + i, ttft, stop) if a.native
                    else duplex_baseline(a, 1000 * conc + i, ttft, http, fmt) for i in range(conc)))
                res = {"ttft_after_commit_ms": pct(ttft, 50, 99)}
                if stop:
                    res["barge_in_stop_ms"] = pct(stop, 50, 99)
            print("RESULT", json.dumps({"name": a.name, "mode": a.mode, "conc": conc, **res}), flush=True)


asyncio.run(main())
