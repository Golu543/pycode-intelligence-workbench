"""ASGI middleware that bounds HTTP request bodies before they are decoded.

``SafeASTParser`` checks ``MAX_CODE_LENGTH_BYTES`` only after FastAPI has
buffered the whole request, decoded the JSON and built ``AnalyzeRequest``.
This middleware enforces a byte limit at the ASGI boundary instead:

1. If the request declares a ``Content-Length`` larger than the limit, it is
   rejected with 413 without reading any of the body.
2. Otherwise (no ``Content-Length``, e.g. chunked transfer encoding, or a
   declared length that understates the real body) the streamed
   ``http.request`` chunks are counted as they arrive, and the request is
   rejected with 413 as soon as the running total passes the limit. Reading
   stops there, so the remainder of an oversized body is never consumed and
   the application never sees a partial body.

Bodies within the limit are buffered (at most ``max_body_bytes``) as the
original chunks and replayed to the application chunk by chunk, preserving
``more_body`` semantics. The chunks are never concatenated into a second copy,
and each is released by this middleware as soon as it has been delivered.
The parser's source-size and line limits stay in place as defence in depth.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any, Awaitable, Callable, MutableMapping

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class RequestBodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        if max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be a positive integer")
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared_length = _declared_content_length(scope)
        if declared_length is _INVALID:
            await _send_error(send, 400, "Invalid Content-Length header.")
            return
        if declared_length is not None and declared_length > self.max_body_bytes:
            await self._reject_too_large(send)
            return

        # Count the streamed body even when Content-Length was acceptable:
        # the header may be missing (chunked) or understate the real body.
        chunks: list[bytes] = []
        received = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                # Client went away before finishing the body; nothing to answer.
                return
            if message["type"] != "http.request":
                continue
            body = message.get("body", b"")
            received += len(body)
            if received > self.max_body_bytes:
                await self._reject_too_large(send)
                return
            if body:
                chunks.append(body)
            if not message.get("more_body", False):
                break

        # Replay the captured chunks one message at a time instead of joining
        # them into a second full copy. Each chunk is popped as it is handed to
        # the application, so this middleware stops referencing it once the
        # application has received it, and peak buffering here stays at the
        # captured body (never body + joined copy).
        pending = deque(chunks)
        del chunks
        body_sent = False

        async def replay_receive() -> Message:
            nonlocal body_sent
            if pending:
                chunk = pending.popleft()
                if not pending:
                    body_sent = True
                return {"type": "http.request", "body": chunk, "more_body": bool(pending)}
            if not body_sent:
                # Empty body: still deliver exactly one terminating message.
                body_sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
            # After the body, defer to the server (e.g. for http.disconnect).
            return await receive()

        await self.app(scope, replay_receive, send)

    async def _reject_too_large(self, send: Send) -> None:
        await _send_error(
            send,
            413,
            f"Request body exceeds the maximum allowed size ({self.max_body_bytes} bytes).",
        )


_INVALID = object()


def _declared_content_length(scope: Scope) -> Any:
    values = [
        value for name, value in scope.get("headers", []) if name.lower() == b"content-length"
    ]
    if not values:
        return None
    try:
        lengths = {int(value.decode("latin-1").strip()) for value in values}
    except ValueError:
        return _INVALID
    # Conflicting duplicate headers or negative values are malformed.
    if len(lengths) != 1:
        return _INVALID
    (length,) = lengths
    if length < 0:
        return _INVALID
    return length


async def _send_error(send: Send, status_code: int, detail: str) -> None:
    payload = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
                (b"connection", b"close"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload, "more_body": False})
