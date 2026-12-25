"""Async client for /v1/duplex. Sending and receiving are independent."""
from __future__ import annotations

import aiohttp


class DuplexClient:
    def __init__(self, url: str = "ws://127.0.0.1:8100/v1/duplex", **session):
        self.url, self.options = url, session

    async def __aenter__(self) -> "DuplexClient":
        self._http = aiohttp.ClientSession()
        try:
            self._ws = await self._http.ws_connect(self.url)
            await self._send("session.create", **self.options)
            first = await self._ws.receive_json()
            if first["type"] != "session.created":
                raise RuntimeError(first.get("message", first))
        except BaseException:
            await self._http.close()
            raise
        return self

    async def __aexit__(self, *_) -> None:
        await self._ws.close()
        await self._http.close()

    async def _send(self, kind: str, **fields) -> None:
        await self._ws.send_json({"type": kind, **fields})

    async def append(self, text: str) -> None:
        """Add words to the current user turn. They are prefilled right away."""
        await self._send("input.append", text=text)

    async def update(self, text: str) -> None:
        """Replace the current user turn, e.g. with a revised speech-recognition hypothesis."""
        await self._send("input.update", text=text)

    async def commit(self) -> None:
        await self._send("input.commit")

    async def cancel(self) -> None:
        await self._send("response.cancel")

    async def played(self, response_id: str, tokens: int) -> None:
        """Report playback progress, so an interruption keeps only what the user heard."""
        await self._send("playback", response_id=response_id, tokens=tokens)

    async def recv(self) -> dict:
        msg = await self._ws.receive()
        if msg.type != aiohttp.WSMsgType.TEXT:
            raise ConnectionError(f"duplex socket closed ({msg.type.name})")
        return msg.json()

    async def __aiter__(self):
        while True:
            try:
                yield await self.recv()
            except ConnectionError:
                return


class VoiceClient:
    """Async client for /v1/voice, for models that listen and speak at once. Sound is 16-bit mono at 24 kHz.
    Options: temperature, top_k, text_temperature, text_top_k, seed."""

    def __init__(self, url: str = "ws://127.0.0.1:8100/v1/voice", **options):
        self.url, self.options = url, options

    async def __aenter__(self) -> "VoiceClient":
        self._http = aiohttp.ClientSession()
        try:
            self._ws = await self._http.ws_connect(self.url, max_msg_size=0)
            await self._ws.send_json({"type": "session.create", **self.options})
            first = await self._ws.receive_json()
            if first["type"] != "session.created":
                raise RuntimeError(first.get("message", first))
            self.lag = first["lag_frames"]  # the first speech comes after this many frames of sound, plus one
        except BaseException:
            await self._http.close()
            raise
        return self

    async def __aexit__(self, *_) -> None:
        await self._ws.close()
        await self._http.close()

    async def hear(self, sound: bytes) -> None:
        """Sends what the microphone picked up, in pieces of any size, silence included: time passes with it."""
        await self._ws.send_bytes(sound)

    async def recv(self) -> bytes | dict:
        """80 ms of speech, or {"type": "text", "text", "frame"}, or an error."""
        msg = await self._ws.receive()
        if msg.type == aiohttp.WSMsgType.BINARY:
            return msg.data
        if msg.type == aiohttp.WSMsgType.TEXT:
            return msg.json()
        raise ConnectionError(f"voice socket closed ({msg.type.name})")
