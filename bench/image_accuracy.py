"""Accuracy on MMStar, 1500 questions about images with four options each, asked over /v1/chat/completions of any server.

    python bench/image_accuracy.py --url http://127.0.0.1:8100 --data /tmp/MMStar.tsv [--limit 300] [--out answers.json]

Fetches the questions to --data if they are not there. Answers are greedy. --out keeps them, to compare servers one by one:
    python bench/image_accuracy.py --compare a.json b.json"""
import argparse
import asyncio
import base64
import collections
import csv
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SOURCE = "https://www.modelscope.cn/datasets/evalscope/MMStar/resolve/master/MMStar.tsv"
ASK = "\nAnswer with the letter of the correct option only."


def fetch(path: str, part: int = 1 << 20) -> None:
    def ask(start, end):
        for attempt in range(30):
            try:
                with urllib.request.urlopen(urllib.request.Request(SOURCE, headers={"User-Agent": "curl/8", "Range": f"bytes={start}-{end - 1}"}), timeout=30) as r:
                    data, size = r.read(), int(r.headers["Content-Range"].rsplit("/")[-1])
                if len(data) == min(end, size) - start:
                    return data, size
            except (OSError, TypeError):
                time.sleep(attempt)
        sys.exit("cannot fetch the questions")

    size = ask(0, 1)[1]
    with ThreadPoolExecutor(32) as pool:
        parts = list(pool.map(lambda i: ask(i, min(i + part, size))[0], range(0, size, part)))
    with open(path + ".new", "wb") as f:
        f.writelines(parts)
    os.replace(path + ".new", path)


def letter(text: str) -> str | None:
    """The option that an answer names, also if it reasons first."""
    text = re.sub(r"(?s).*</think>", "", text).strip()
    if m := re.match(r"\(?([A-D])\b", text):
        return m[1]
    found = re.findall(r"(?:answer is|option|answer:)\s*\**\(?([A-D])\b", text, re.I) or re.findall(r"\b([A-D])\b", text)
    return found[-1].upper() if found else None


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8100")
    p.add_argument("--model")
    p.add_argument("--data", default="/tmp/MMStar.tsv")
    p.add_argument("--limit", type=int, default=1500, help="that many, spread evenly over the kinds of questions")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--extra", default="{}", help="more fields of requests, as JSON")
    p.add_argument("--name", default="server")
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2)
    a = p.parse_args()
    if a.compare:
        x, y = (json.load(open(f)) for f in a.compare)
        same = [q for q in x if q in y]
        print("RESULT", json.dumps({"questions": len(same), "same_letter": round(sum(x[q][0] == y[q][0] for q in same) / len(same), 4),
                                    "same_text": round(sum(x[q][1] == y[q][1] for q in same) / len(same), 4)}))
        return
    import aiohttp

    if not os.path.exists(a.data):
        fetch(a.data)
    csv.field_size_limit(1 << 30)
    with open(a.data, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    rows = rows[::max(1, len(rows) // a.limit)][:a.limit]
    done, slots = {}, asyncio.Semaphore(a.concurrency)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1200), connector=aiohttp.TCPConnector(limit=0)) as http:
        if not a.model:
            async with http.get(f"{a.url}/v1/models") as r:
                a.model = (await r.json())["data"][0]["id"]

        async def one(row):
            kind = {b"\x89PN": "png", b"\xff\xd8\xff": "jpeg", b"RIF": "webp", b"GIF": "gif"}.get(base64.b64decode(row["image"][:8])[:3], "png")
            content = [{"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{row['image']}"}}, {"type": "text", "text": row["question"] + ASK}]
            async with slots, http.post(f"{a.url}/v1/chat/completions", json={"model": a.model, "temperature": 0, "max_tokens": a.max_tokens,
                                                                              "messages": [{"role": "user", "content": content}], **json.loads(a.extra)}) as r:
                answer = await r.json()
                if r.status != 200:
                    raise RuntimeError(f"question {row['index']}: {str(answer)[:300]}")
            text = answer["choices"][0]["message"]["content"] or ""
            done[row["index"]] = letter(text), text, row["answer"], row["category"], answer["usage"]["prompt_tokens"]

        start = time.perf_counter()
        problems = [e for e in await asyncio.gather(*map(one, rows), return_exceptions=True) if e]
        took = time.perf_counter() - start
    kinds = collections.defaultdict(list)
    for got, _, want, kind, _ in done.values():
        kinds[kind].append(got == want)
    right = [x for xs in kinds.values() for x in xs]
    print("RESULT", json.dumps({"name": a.name, "questions": len(rows), "failed": len(problems), "accuracy": round(sum(right) / max(1, len(right)), 4),
                                "unclear": sum(d[0] is None for d in done.values()), "seconds": round(took, 1), "prompt_tokens": sum(d[4] for d in done.values()),
                                "by_kind": {k: round(sum(v) / len(v), 3) for k, v in sorted(kinds.items())}}), flush=True)
    for e in problems[:3]:
        print("  ", repr(e)[:400])
    if a.out:
        json.dump(done, open(a.out, "w"))


if __name__ == "__main__":
    asyncio.run(main())
