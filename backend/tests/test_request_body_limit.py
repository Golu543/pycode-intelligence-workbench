"""Regression tests for the HTTP request-body size limit (issue #174).

The limit is enforced by an ASGI middleware before FastAPI buffers and
decodes the JSON body. The raw-ASGI tests drive the middleware directly so
they can control Content-Length, chunking and message order exactly and
prove the downstream application is never invoked for oversized bodies.
The TestClient tests exercise the real application stack.
"""

import asyncio
import json

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.core.body_size_limit import RequestBodySizeLimitMiddleware
from app.core.config import Settings, settings
from app.main import app as real_app

LIMIT = 64


class RecordingApp:
    """Downstream ASGI app that records whether it ran and what body it saw."""

    def __init__(self):
        self.calls = 0
        self.body = None

    async def __call__(self, scope, receive, send):
        self.calls += 1
        chunks = []
        while True:
            message = await receive()
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        self.body = b"".join(chunks)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


def _scope(content_length=None, extra_headers=()):
    headers = [(b"content-type", b"application/json"), *extra_headers]
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode()))
    return {"type": "http", "method": "POST", "path": "/api/analyze", "headers": headers}


def _run(middleware, scope, chunks):
    """Drive one request; return (status, body, receive_calls, sent_messages)."""
    messages = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ] or [{"type": "http.request", "body": b"", "more_body": False}]
    receive_calls = 0
    sent = []

    async def receive():
        nonlocal receive_calls
        receive_calls += 1
        if receive_calls <= len(messages):
            return messages[receive_calls - 1]
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    status = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, body, receive_calls, sent


# --- Raw ASGI: Content-Length path -------------------------------------------------


def test_declared_length_at_limit_is_passed_through_unchanged():
    downstream = RecordingApp()
    payload = b"a" * LIMIT
    status, _, _, _ = _run(
        RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(LIMIT), [payload]
    )
    assert status == 200
    assert downstream.calls == 1
    assert downstream.body == payload


def test_declared_length_just_below_limit_is_accepted():
    downstream = RecordingApp()
    status, _, _, _ = _run(
        RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(LIMIT - 1), [b"a" * (LIMIT - 1)]
    )
    assert status == 200
    assert downstream.body == b"a" * (LIMIT - 1)


def test_declared_length_just_above_limit_is_rejected_without_reading_body():
    downstream = RecordingApp()
    status, body, receive_calls, _ = _run(
        RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(LIMIT + 1), [b"a" * (LIMIT + 1)]
    )
    assert status == 413
    assert json.loads(body) == {
        "detail": f"Request body exceeds the maximum allowed size ({LIMIT} bytes)."
    }
    assert downstream.calls == 0
    assert receive_calls == 0


@pytest.mark.parametrize("bad_value", [b"abc", b"-1", b"1.5", b""])
def test_malformed_content_length_is_rejected(bad_value):
    downstream = RecordingApp()
    scope = _scope(extra_headers=[(b"content-length", bad_value)])
    status, _, _, _ = _run(RequestBodySizeLimitMiddleware(downstream, LIMIT), scope, [b"{}"])
    assert status == 400
    assert downstream.calls == 0


def test_conflicting_duplicate_content_length_is_rejected():
    downstream = RecordingApp()
    scope = _scope(extra_headers=[(b"content-length", b"2"), (b"content-length", b"3")])
    status, _, _, _ = _run(RequestBodySizeLimitMiddleware(downstream, LIMIT), scope, [b"{}"])
    assert status == 400
    assert downstream.calls == 0


# --- Raw ASGI: streamed / chunked path ---------------------------------------------


def test_chunked_body_at_limit_is_reassembled_for_the_app():
    downstream = RecordingApp()
    chunks = [b"a" * 16] * (LIMIT // 16)
    status, _, _, _ = _run(RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(), chunks)
    assert status == 200
    assert downstream.body == b"".join(chunks)


class MessageRecordingApp:
    """Downstream app that records every receive() message it is given."""

    def __init__(self, extra_receives=0):
        self.messages = []
        self.extra = []
        self.extra_receives = extra_receives

    async def __call__(self, scope, receive, send):
        while True:
            message = await receive()
            self.messages.append(message)
            if not message.get("more_body", False):
                break
        for _ in range(self.extra_receives):
            self.extra.append(await receive())
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


def test_chunked_body_is_replayed_chunk_by_chunk_with_more_body():
    downstream = MessageRecordingApp()
    chunks = [b"a" * 10, b"b" * 20, b"c" * 5]
    status, _, _, _ = _run(RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(), chunks)
    assert status == 200
    # Same chunks, same order, not concatenated into one message.
    assert [m["body"] for m in downstream.messages] == chunks
    assert [m["more_body"] for m in downstream.messages] == [True, True, False]
    assert all(m["type"] == "http.request" for m in downstream.messages)


def test_replayed_chunks_are_the_captured_objects_not_a_joined_copy():
    downstream = MessageRecordingApp()
    chunks = [b"x" * 30, b"y" * 30]
    _run(RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(), chunks)
    for sent, received in zip(chunks, downstream.messages):
        assert received["body"] is sent


def test_body_is_delivered_exactly_once_then_defers_to_server():
    downstream = MessageRecordingApp(extra_receives=1)
    chunks = [b"a" * 8, b"b" * 8]
    _run(RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(), chunks)
    assert b"".join(m["body"] for m in downstream.messages) == b"".join(chunks)
    # After the final chunk the wrapper must not replay the body again.
    assert downstream.extra == [{"type": "http.disconnect"}]


def test_empty_body_is_delivered_as_single_terminating_message():
    downstream = MessageRecordingApp(extra_receives=1)
    status, _, _, _ = _run(RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(0), [])
    assert status == 200
    assert downstream.messages == [{"type": "http.request", "body": b"", "more_body": False}]
    assert downstream.extra == [{"type": "http.disconnect"}]


def test_chunked_body_over_limit_is_rejected_mid_stream():
    downstream = RecordingApp()
    chunks = [b"a" * 16] * 10  # 160 bytes, limit 64: the 5th chunk crosses it
    status, _, receive_calls, _ = _run(
        RequestBodySizeLimitMiddleware(downstream, LIMIT), _scope(), chunks
    )
    assert status == 413
    assert downstream.calls == 0
    # Reading stops at the chunk that crosses the limit; the rest is never consumed.
    assert receive_calls == 5


def test_understated_content_length_is_still_bounded_by_streamed_count():
    downstream = RecordingApp()
    status, _, _, _ = _run(
        RequestBodySizeLimitMiddleware(downstream, LIMIT),
        _scope(content_length=10),
        [b"a" * 10, b"a" * LIMIT],
    )
    assert status == 413
    assert downstream.calls == 0


def test_client_disconnect_before_body_completes_skips_app():
    downstream = RecordingApp()
    sent = []
    calls = iter(
        [
            {"type": "http.request", "body": b"a" * 8, "more_body": True},
            {"type": "http.disconnect"},
        ]
    )

    async def receive():
        return next(calls)

    async def send(message):
        sent.append(message)

    asyncio.run(RequestBodySizeLimitMiddleware(downstream, LIMIT)(_scope(), receive, send))
    assert downstream.calls == 0
    assert sent == []


def test_concurrent_oversized_requests_are_all_rejected():
    downstream = RecordingApp()
    middleware = RequestBodySizeLimitMiddleware(downstream, LIMIT)

    async def one_request(index):
        sent = []
        scope = _scope() if index % 2 else _scope(LIMIT * 4)
        chunks = iter(
            [{"type": "http.request", "body": b"a" * 32, "more_body": True}] * 8
        )

        async def receive():
            await asyncio.sleep(0)  # yield so the requests interleave
            return next(chunks)

        async def send(message):
            sent.append(message)

        await middleware(scope, receive, send)
        return sent[0]["status"]

    async def main():
        return await asyncio.gather(*(one_request(i) for i in range(20)))

    assert asyncio.run(main()) == [413] * 20
    assert downstream.calls == 0


def test_non_http_scopes_pass_through():
    seen = []

    async def downstream(scope, receive, send):
        seen.append(scope["type"])

    async def noop():
        return {"type": "lifespan.startup"}

    async def drop(message):
        pass

    middleware = RequestBodySizeLimitMiddleware(downstream, LIMIT)
    asyncio.run(middleware({"type": "lifespan"}, noop, drop))
    asyncio.run(middleware({"type": "websocket", "headers": []}, noop, drop))
    assert seen == ["lifespan", "websocket"]


def test_limit_must_be_positive():
    with pytest.raises(ValueError):
        RequestBodySizeLimitMiddleware(RecordingApp(), 0)


# --- FastAPI stack ------------------------------------------------------------------


def test_route_is_not_invoked_for_oversized_body():
    calls = []
    small_app = FastAPI()
    small_app.add_middleware(RequestBodySizeLimitMiddleware, max_body_bytes=LIMIT)

    @small_app.post("/echo")
    async def echo(request: Request):
        calls.append(1)
        return {"size": len(await request.body())}

    with TestClient(small_app) as client:
        assert client.post("/echo", content=b"a" * LIMIT).json() == {"size": LIMIT}
        assert client.post("/echo", content=b"a" * (LIMIT + 1)).status_code == 413
        chunked = client.post("/echo", content=iter([b"a" * 40, b"a" * 40]))
        assert chunked.status_code == 413

    assert calls == [1]


def _analyze_body(total_size: int) -> bytes:
    prefix, suffix = b'{"code": "', b'"}'
    body = prefix + b"x" * (total_size - len(prefix) - len(suffix)) + suffix
    assert len(body) == total_size
    return body


def test_settings_default_and_env_override(monkeypatch):
    assert settings.MAX_REQUEST_BODY_BYTES == 1_048_576
    assert settings.MAX_REQUEST_BODY_BYTES > settings.MAX_CODE_LENGTH_BYTES
    monkeypatch.setenv("MAX_REQUEST_BODY_BYTES", "2048")
    assert Settings().MAX_REQUEST_BODY_BYTES == 2048


def test_analyze_body_just_above_limit_returns_413(client):
    limit = settings.MAX_REQUEST_BODY_BYTES
    response = client.post(
        "/api/analyze",
        content=_analyze_body(limit + 1),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json()["detail"] == (
        f"Request body exceeds the maximum allowed size ({limit} bytes)."
    )


def test_analyze_chunked_body_above_limit_returns_413(client):
    body = _analyze_body(settings.MAX_REQUEST_BODY_BYTES + 1)
    chunks = [body[i : i + 65_536] for i in range(0, len(body), 65_536)]
    response = client.post(
        "/api/analyze", content=iter(chunks), headers={"content-type": "application/json"}
    )
    assert response.status_code == 413


def test_analyze_body_just_below_limit_reaches_parser_source_check(client):
    # Passes the HTTP limit, but the code field is still over
    # MAX_CODE_LENGTH_BYTES, so the existing parser guard rejects it.
    response = client.post(
        "/api/analyze",
        content=_analyze_body(settings.MAX_REQUEST_BODY_BYTES - 1),
        headers={"content-type": "application/json"},
    )
    assert response.status_code != 413
    assert "exceeds maximum allowed size" in response.text


def test_normal_analyze_request_is_unaffected(client):
    response = client.post("/api/analyze", json={"code": "def f(n):\n    return n\n"})
    assert response.status_code == 200
    assert response.json()["success"] is True


def test_413_response_keeps_cors_headers(client):
    response = client.post(
        "/api/analyze",
        content=_analyze_body(settings.MAX_REQUEST_BODY_BYTES + 1),
        headers={"content-type": "application/json", "origin": "http://localhost:3000"},
    )
    assert response.status_code == 413
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_real_app_registers_body_limit_middleware():
    assert any(m.cls is RequestBodySizeLimitMiddleware for m in real_app.user_middleware)
