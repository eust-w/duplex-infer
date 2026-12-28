"""Faster JSON and event loop where installed (``pip install duplex-infer[fast]``)."""
from __future__ import annotations

import asyncio
import json

try:
    import orjson
except ImportError:
    def dumps(obj) -> bytes:
        return json.dumps(obj, ensure_ascii=False).encode()
else:
    def dumps(obj) -> bytes:
        return orjson.dumps(obj)


def new_event_loop() -> asyncio.AbstractEventLoop:
    try:
        import uvloop
    except ImportError:
        return asyncio.new_event_loop()
    return uvloop.new_event_loop()


async def drain(queue: asyncio.Queue) -> list:
    """Everything queued, waiting for at least one item. When tokens arrive faster than a client
    is served they leave in one write, so per-token cost falls as load rises."""
    items = [await queue.get()]
    while not queue.empty():
        items.append(queue.get_nowait())
    return items
