"""Requests that want numbers rather than text: /v1/embeddings, /v1/score, /v1/rerank and the like."""
from __future__ import annotations

import asyncio
import base64
import math
import struct
import time
import uuid

from aiohttp import web

from .conversation import plain
from .engine import Edit
from .sampling import SamplingParams

JUDGE = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
TASK = "Given a web search query, retrieve relevant passages that answer the query"  # both as Qwen3-Reranker was trained


class Failed(Exception):
    pass


def guarded(handler):
    """Turns what is wrong with a request into an answer that says so."""
    async def handle(self, request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("expected an object")
            return web.json_response(await handler(self, body))
        except Failed as e:
            return web.json_response({"error": {"message": str(e)}}, status=503 if str(e) in ("overloaded", "aborted") else 400)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            return web.json_response({"error": {"message": f"bad request: {e!r}"}}, status=400)
    return handle


class Scoring:
    def __init__(self, server):
        self.server, self.fmt, self.engine, self.tk = server, server.fmt, server.engine, server.fmt.tk

    def routes(self) -> list:
        return [web.post(path, getattr(self, name)) for path, name in (
            ("/v1/embeddings", "embeddings"), ("/v1/score", "score"), ("/v1/rerank", "rerank"), ("/v1/classify", "classify"), ("/classify", "judge"),
            ("/tokenize", "tokenize"), ("/v1/tokenize", "tokenize"), ("/detokenize", "detokenize"), ("/v1/detokenize", "detokenize"))]

    def _ids(self, x, special: bool = True) -> list[int]:
        """x: text, or tokens already. special: with what the tokenizer puts around a text by itself."""
        if isinstance(x, str):
            ids = self.tk.encode(x, add_special_tokens=special).ids
        else:
            ids, size = list(x), self.tk.get_vocab_size()
            if not all(type(i) is int and 0 <= i < size for i in ids):
                raise ValueError("expected text or valid token ids")
        return ids

    async def _read(self, prompts: list[list[int]], params: SamplingParams, adapter=None) -> list[list[float]]:
        """What the engine has to say about each prompt."""
        for ids in prompts:
            if not 0 < len(ids) < self.server.max_len:
                raise ValueError(f"an input has {len(ids)} tokens; the limits are 1 and {self.server.max_len - 1}")
        base, loop = f"read-{uuid.uuid4().hex}", asyncio.get_running_loop()
        waiting = [loop.create_future() for _ in prompts]

        def listener(future):
            def on_event(ev) -> None:
                if not future.done():
                    future.set_exception(Failed(ev.finish)) if ev.token is None else future.set_result(ev.values)
            return on_event

        try:
            for i, (ids, future) in enumerate(zip(prompts, waiting)):
                self.engine.open(f"{base}-{i}", listener(future), Edit(append=ids, generate=params), adapter=adapter)
            return await asyncio.gather(*waiting)
        finally:
            for i, future in enumerate(waiting):
                future.cancel()
                self.engine.close(f"{base}-{i}")

    @staticmethod
    def _usage(prompts) -> dict:
        n = sum(map(len, prompts))
        return {"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}

    def _several(self, x) -> list:
        """One input or a list of them, each of which is text or a list of tokens."""
        if isinstance(x, str) or isinstance(x, list) and x and type(x[0]) is int:
            x = [x]
        if not isinstance(x, list) or not x or not all(isinstance(t, (str, list)) and t for t in x):
            raise ValueError("expected text, tokens, or a non-empty list of either")
        return x

    @guarded
    async def embeddings(self, body):
        """The last token's hidden state, scaled to length 1, which is what models such as Qwen3-Embedding are trained for."""
        kind, size = body.get("encoding_format") or "float", body.get("dimensions")
        if kind not in ("float", "base64") or size is not None and (type(size) is not int or size < 1):
            raise ValueError("encoding_format has to be float or base64, and dimensions a positive number")
        prompts = [self._ids(x) for x in self._several(body["input"])]
        vectors = await self._read(prompts, SamplingParams(max_tokens=1, embed=True, priority=int(body.get("priority") or 0)),
                                   self.server.adapter(body.get("model")))
        data = []
        for i, v in enumerate(vectors):
            if size and size > len(v):
                raise ValueError(f"dimensions: the model has only {len(v)}")
            v = v[:size]
            length = math.sqrt(sum(x * x for x in v)) or 1.0
            v = [x / length for x in v]
            data.append({"object": "embedding", "index": i, "embedding": v if kind == "float" else base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode()})
        return {"object": "list", "data": data, "model": body.get("model") or self.server.model_name, "usage": self._usage(prompts)}

    async def _scores(self, prompts, body) -> list[list[float]]:
        return await self._read(prompts, SamplingParams(max_tokens=1, classify=True, priority=int(body.get("priority") or 0)), self.server.adapter(body.get("model")))

    def _asked(self, body, *names) -> list[list[int]]:
        """Inputs as texts, tokens or conversations, for models that judge these."""
        if body.get("messages") is not None:
            several = body["messages"] if isinstance(body["messages"][0], list) else [body["messages"]]
            return [self.fmt.encode(self.fmt.write([{**m, "content": plain(m.get("content"))} for m in messages], [], False, answer=False)) for messages in several]
        return [self._ids(x) for x in self._several(next(body[n] for n in names if body.get(n) is not None))]

    @guarded
    async def classify(self, body):
        """Which class each input belongs to. A reward model has one, whose score as it is stands in ``scores``."""
        prompts, labels = self._asked(body, "input"), self.server.labels
        data = []
        for i, row in enumerate(await self._scores(prompts, body)):
            most = max(row)
            weights = [math.exp(x - most) for x in row]
            probs = [w / sum(weights) for w in weights] if len(row) > 1 else [1 / (1 + math.exp(-max(-700.0, row[0])))]
            data.append({"index": i, "label": labels[row.index(most)], "probs": probs, "scores": row, "num_classes": len(row)})
        return {"id": f"classify-{uuid.uuid4().hex}", "object": "list", "created": int(time.time()), "model": body.get("model") or self.server.model_name,
                "data": data, "usage": self._usage(prompts)}

    @guarded
    async def judge(self, body):
        """The same as SGLang tells it, which is how programs that train models ask for rewards."""
        prompts = self._asked(body, "text", "input_ids")
        out = [{"embedding": row, "meta_info": {"prompt_tokens": len(ids), "completion_tokens": 0}} for ids, row in zip(prompts, await self._scores(prompts, body))]
        given = body.get("text") if body.get("text") is not None else body.get("input_ids")
        return out[0] if isinstance(given, str) or given and type(given[0]) is int else out

    async def _chances(self, prompts, labels, scale: bool, temperature: float = 1.0, adapter=None, priority: int = 0) -> list[list[float]]:
        """How likely each label is to come next. scale: among the labels only."""
        out = await self._read(prompts, SamplingParams(max_tokens=1, labels=tuple(labels), priority=priority), adapter)
        if not scale:
            return [[math.exp(x) for x in row] for row in out]
        for r, row in enumerate(out):
            most = max(row)
            weights = [math.exp((x - most) / temperature) for x in row]
            out[r] = [w / sum(weights) for w in weights]
        return out

    @guarded
    async def score(self, body):
        labels, query, items = self._ids(body["label_token_ids"]), body["query"], self._several(body["items"])
        temperature = float(body.get("temperature") or 1)
        if not labels or temperature <= 0:
            raise ValueError("label_token_ids has to name some tokens, and temperature has to be positive")
        if any(isinstance(x, str) != isinstance(query, str) for x in items):
            raise ValueError("query and items have to be both text or both tokens")
        prompts = [self._ids(item + query if body.get("item_first") else query + item) for item in items]
        scores = await self._chances(prompts, labels, bool(body.get("apply_softmax")), temperature,
                                     self.server.adapter(body.get("model")), int(body.get("priority") or 0))
        return {"object": "scoring", "scores": scores, "model": body.get("model") or self.server.model_name, "usage": self._usage(prompts)}

    @guarded
    async def rerank(self, body):
        """How likely the model is to call each document relevant, the best first; for Qwen3-Reranker and models tuned like it."""
        query, documents, top = body["query"], body["documents"], body.get("top_n")
        if not isinstance(query, str) or not isinstance(documents, list) or not documents or not all(isinstance(d, str) for d in documents):
            raise ValueError("query has to be text, and documents a non-empty list of texts")
        if top is not None and (type(top) is not int or top < 1):
            raise ValueError("top_n has to be a positive number")
        words = [self._ids(x, False) for x in ("yes", "no")]
        if any(len(w) != 1 for w in words):
            raise ValueError("this model cannot rank: its tokenizer has no single tokens for yes and no")
        before, after = self.fmt.preamble(JUDGE) + self.fmt.user, self.fmt.opening(False)
        task = body.get("instruct") or TASK
        prompts = [before + self._ids(f"<Instruct>: {task}\n<Query>: {query}\n<Document>: {d}", False) + after for d in documents]
        chances = await self._chances(prompts, [w[0] for w in words], True, adapter=self.server.adapter(body.get("model")))
        order = sorted(range(len(documents)), key=lambda i: -chances[i][0])[:top]
        with_text = body.get("return_documents", True)
        # Clients differ in the name they look for: "relevance_score" is Cohere's and Jina's, "score" SGLang's.
        return {"object": "rerank", "model": body.get("model") or self.server.model_name, "usage": self._usage(prompts), "results": [
            {"index": i, "relevance_score": chances[i][0], "score": chances[i][0], **({"document": documents[i]} if with_text else {})} for i in order]}

    @guarded
    async def tokenize(self, body):
        if body.get("messages") is not None:
            ids = self.server.fmt.public(self.server.completions._chat(await self.server.completions.look(body), None)[0])
        elif isinstance(body["prompt"], str):
            ids = self._ids(body["prompt"], body.get("add_special_tokens", True))
        else:
            ids = [self._ids(p, body.get("add_special_tokens", True)) for p in self._several(body["prompt"])]
            return {"tokens": ids, "count": [len(x) for x in ids], "max_model_len": self.server.max_len}
        return {"tokens": ids, "count": len(ids), "max_model_len": self.server.max_len}

    @guarded
    async def detokenize(self, body):
        def text(ids) -> str:
            return self.tk.decode(self._ids(ids), skip_special_tokens=body.get("skip_special_tokens", True))

        tokens = body["tokens"]
        if not isinstance(tokens, list):
            raise ValueError("tokens has to be a list")
        return {"text": [text(t) for t in tokens] if tokens and isinstance(tokens[0], list) else text(tokens)}
