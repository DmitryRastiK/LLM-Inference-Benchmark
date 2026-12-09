import asyncio
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from llm_bench.client import ChatClient
from llm_bench.config import BenchConfig, load_config
from llm_bench.metrics import Attempt, TokenUsage

ROLE = b'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
TEXT = 'data: {"choices":[{"delta":{"content":"Привет"},"finish_reason":null}]}\n\n'.encode()
FINISH = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
DONE = b"data: [DONE]\n\n"
TOKEN = "test-api-key"
PROMPT = "test-private-prompt"


class Body(httpx.AsyncByteStream):
    def __init__(self, chunks: AsyncGenerator[bytes, None]) -> None:
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True
        await self.chunks.aclose()


def sse(data: Iterable[bytes]) -> httpx.Response:
    async def chunks() -> AsyncGenerator[bytes, None]:
        for chunk in data:
            yield chunk

    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream; charset=utf-8"},
        stream=Body(chunks()),
    )


@pytest.fixture
def config(tmp_path: Path) -> Callable[..., BenchConfig]:
    (tmp_path / "prompts.txt").write_text(PROMPT, encoding="utf-8")
    path = tmp_path / "benchmark.toml"

    def build(
        *, stream: bool = True, include_usage: bool = False, key: str | None = None
    ) -> BenchConfig:
        path.write_text(
            '[target]\nbase_url = "http://localhost:8000/proxy/v1/"\nmodel = "test-model"\n'
            '[load]\nmax_in_flight = 2\n[workload]\nprompts_file = "prompts.txt"\n'
            "[generation]\nmax_tokens = 7\ntemperature = 0.25\n"
            f"stream = {str(stream).lower()}\ninclude_usage = {str(include_usage).lower()}\n",
            encoding="utf-8",
        )
        return load_config(path, {"BENCH_API_KEY": key} if key else {})

    return build


def complete(
    config: BenchConfig, handler: Callable[[httpx.Request], httpx.Response]
) -> Attempt:
    async def run() -> Attempt:
        async with ChatClient(config, transport=httpx.MockTransport(handler)) as client:
            now = asyncio.get_running_loop().time()
            return await client.complete(PROMPT, now + 1, now)

    return asyncio.run(run())


@pytest.mark.parametrize("usage_in_finish", [True, False], ids=["inline", "late"])
def test_sse_usage_positions(
    config: Callable[..., BenchConfig], usage_in_finish: bool
) -> None:
    usage = b'{"prompt_tokens":3,"completion_tokens":0}'
    if usage_in_finish:
        terminal = FINISH.removesuffix(b"}\n\n") + b',"usage":' + usage + b"}\n\n"
    else:
        terminal = FINISH + b'data: {"choices":[],"usage":' + usage + b"}\n\n"

    async def run() -> None:
        loop = asyncio.get_running_loop()
        before_text = after_text = 0.0

        async def chunks() -> AsyncGenerator[bytes, None]:
            nonlocal before_text, after_text
            yield b": keepalive\r\n\r\n"
            yield ROLE
            yield b'data: {"choices":[{"delta":{"content":""}}]}\n\n'
            split = TEXT.index("П".encode()) + 1
            yield TEXT[:split]
            await asyncio.sleep(0.01)
            before_text = loop.time()
            yield TEXT[split:] + terminal[:5]
            after_text = loop.time()
            yield terminal[5:] + DONE

        body = Body(chunks())

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path == "/proxy/v1/chat/completions"
            assert request.headers["Authorization"] == f"Bearer {TOKEN}"
            assert request.headers["Accept"] == "text/event-stream"
            assert json.loads(request.content) == {
                "model": "test-model",
                "messages": [{"role": "user", "content": PROMPT}],
                "stream": True,
                "max_tokens": 7,
                "temperature": 0.25,
                "stream_options": {"include_usage": True},
            }
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=body
            )

        async with ChatClient(
            config(include_usage=True, key=TOKEN),
            transport=httpx.MockTransport(handler),
        ) as client:
            started_at = loop.time()
            result = await client.complete(PROMPT, started_at + 1, started_at)
            assert body.closed

        assert result.status == "ok"
        assert result.error_kind is None
        assert result.http_status == 200
        assert result.finish_reason == "stop"
        assert result.usage == TokenUsage(prompt_tokens=3, completion_tokens=0)
        assert result.started_at == started_at
        assert result.first_text_at is not None
        assert before_text <= result.first_text_at <= after_text
        assert result.ttft_s == result.first_text_at - started_at
        assert result.ended_at >= after_text
        assert result.latency_s == result.ended_at - started_at

    asyncio.run(run())


def test_json_completion(config: Callable[..., BenchConfig]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        assert request.headers["Accept"] == "application/json"
        payload = json.loads(request.content)
        assert payload["stream"] is False
        assert "stream_options" not in payload
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "reply"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 7,
                    "total_tokens": 11,
                },
            },
        )

    result = complete(config(stream=False, include_usage=True), handler)
    assert result.status == "ok"
    assert result.http_status == 200
    assert result.finish_reason == "length"
    assert result.usage == TokenUsage(prompt_tokens=4, completion_tokens=7)
    assert result.ttft_s is None


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (None, None),
        ({"prompt_tokens": True, "completion_tokens": "4"}, None),
        ({"prompt_tokens": -1, "completion_tokens": 2}, TokenUsage(None, 2)),
        ({"prompt_tokens": 0, "completion_tokens": 1.5}, TokenUsage(0, None)),
    ],
)
def test_missing_and_invalid_usage(
    config: Callable[..., BenchConfig], usage: object, expected: TokenUsage | None
) -> None:
    payload = {
        "choices": [{"delta": {}, "finish_reason": "backend-private-value"}],
        "usage": usage,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        assert "stream_options" not in json.loads(request.content)
        return sse([b"data: " + json.dumps(payload).encode() + b"\n\n", DONE])

    result = complete(config(), handler)
    assert result.status == "ok"
    assert result.finish_reason == "other"
    assert result.ttft_s is None
    assert result.usage == expected


@pytest.mark.parametrize(
    "tail",
    [
        (),
        (FINISH,),
        (DONE,),
        (FINISH, TEXT, DONE),
        (b"data: oops\n\n", DONE),
        (b'data: {"choices":[],"extra":NaN}\n\n', FINISH, DONE),
        (
            b'event: error\ndata: {"message":"private server response"}\n\n',
            FINISH,
            DONE,
        ),
        (b'data: {"error":{"message":"private server response"}}\n\n', FINISH, DONE),
        (b'data: {"choices":[{"delta":{"content":[]}}]}\n\n', FINISH, DONE),
    ],
    ids=[
        "eof",
        "missing-done",
        "missing-finish",
        "content-after-finish",
        "broken-json",
        "nonstandard-constant",
        "sse-error",
        "api-error",
        "bad-delta",
    ],
)
def test_stream_cut_after_text_is_error(
    config: Callable[..., BenchConfig], tail: tuple[bytes, ...]
) -> None:
    result = complete(config(), lambda request: sse((TEXT, *tail)))
    assert (result.status, result.error_kind, result.http_status) == (
        "error",
        "protocol",
        200,
    )
    assert result.first_text_at is not None
    assert result.started_at is not None
    assert result.started_at <= result.first_text_at <= result.ended_at


@pytest.mark.parametrize(
    ("stream", "content_type", "body"),
    [
        (True, "application/json", b'{"error":{}}'),
        (True, "text/event-stream-extra", FINISH + DONE),
        (False, "text/event-stream", FINISH + DONE),
        (False, "application/json", b"{"),
        (False, "application/json", b'{"choices":[]}'),
        (
            False,
            "application/json",
            b'{"choices":[{"message":{"content":"reply"},"finish_reason":"stop"}],'
            b'"extra":Infinity}',
        ),
        (
            False,
            "application/json",
            b'{"choices":[{"message":{},"finish_reason":"stop"}]}',
        ),
    ],
)
def test_unexpected_response_is_protocol_error(
    config: Callable[..., BenchConfig], stream: bool, content_type: str, body: bytes
) -> None:
    result = complete(
        config(stream=stream),
        lambda request: httpx.Response(
            200, headers={"content-type": content_type}, content=body
        ),
    )
    assert (result.status, result.error_kind, result.http_status) == (
        "error",
        "protocol",
        200,
    )


@pytest.mark.parametrize("http_status", [307, 400, 429, 500])
def test_http_error_is_not_retried_and_hides_response(
    config: Callable[..., BenchConfig],
    caplog: pytest.LogCaptureFixture,
    http_status: int,
) -> None:
    calls = 0
    private = f"{TOKEN} {PROMPT} private-response"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        logging.getLogger("httpcore.http11").debug("Response headers: %s", private)
        return httpx.Response(
            http_status,
            headers={"location": "/elsewhere"},
            text=private,
            extensions={"reason_phrase": private.encode()},
        )

    with caplog.at_level(logging.DEBUG):
        result = complete(config(key=TOKEN, include_usage=True), handler)
    assert calls == 1
    assert (result.status, result.error_kind, result.http_status) == (
        "error",
        "http",
        http_status,
    )
    for value in (TOKEN, PROMPT, "private-response"):
        assert value not in caplog.text
        assert value not in repr(result)


def test_transport_error(config: Callable[..., BenchConfig]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private transport detail", request=request)

    result = complete(config(), handler)
    assert (result.status, result.error_kind, result.http_status) == (
        "error",
        "transport",
        None,
    )


def test_client_uses_total_deadline(
    config: Callable[..., BenchConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async def ongoing() -> AsyncGenerator[bytes, None]:
            yield TEXT
            while True:
                await asyncio.sleep(0.005)
                yield ROLE

        body = Body(ongoing())

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.extensions["timeout"] == dict.fromkeys(
                ("connect", "read", "write", "pool")
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=body
            )

        original = httpx.AsyncClient

        def make_http_client(**kwargs: object) -> httpx.AsyncClient:
            assert kwargs["trust_env"] is False
            assert kwargs["limits"] == httpx.Limits(
                max_connections=2, max_keepalive_connections=2
            )
            return original(**kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", make_http_client)
        async with ChatClient(
            config(), transport=httpx.MockTransport(handler)
        ) as client:
            start = asyncio.get_running_loop().time()
            result = await asyncio.wait_for(
                client.complete(PROMPT, start + 0.05, start), 1
            )
            assert body.closed

        assert (result.status, result.error_kind, result.http_status) == (
            "timeout",
            None,
            200,
        )
        assert result.first_text_at is not None
        assert result.ended_at >= start + 0.05

    asyncio.run(run())


def test_expired_deadline_does_not_send_request(
    config: Callable[..., BenchConfig],
) -> None:
    async def run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            pytest.fail("request sent after deadline")

        async with ChatClient(
            config(), transport=httpx.MockTransport(handler)
        ) as client:
            now = asyncio.get_running_loop().time()
            result = await client.complete(PROMPT, now, now - 1)
        assert result.status == "timeout"
        assert result.http_status is None

    asyncio.run(run())


def test_cancel_closes_stream(config: Callable[..., BenchConfig]) -> None:
    async def run() -> None:
        reading = asyncio.Event()

        async def chunks() -> AsyncGenerator[bytes, None]:
            yield TEXT
            reading.set()
            await asyncio.Future()

        body = Body(chunks())

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=body
            )

        async with ChatClient(
            config(), transport=httpx.MockTransport(handler)
        ) as client:
            start = asyncio.get_running_loop().time()
            task = asyncio.create_task(client.complete(PROMPT, start + 10, start))
            await asyncio.wait_for(reading.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert body.closed

    asyncio.run(run())


@pytest.mark.parametrize(
    ("http_status", "payload", "status", "error_kind"),
    [
        (200, FINISH + DONE, "ok", None),
        (200, b"data: invalid\n\n", "error", "protocol"),
        (503, b"", "error", "http"),
    ],
)
def test_slow_close_preserves_outcome_and_end_time(
    config: Callable[..., BenchConfig],
    http_status: int,
    payload: bytes,
    status: str,
    error_kind: str | None,
) -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 0.05

        class SlowClose(Body):
            async def aclose(self) -> None:
                await asyncio.sleep(0.06)
                await super().aclose()

        async def chunks() -> AsyncGenerator[bytes, None]:
            yield payload

        body = SlowClose(chunks())

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                http_status, headers={"content-type": "text/event-stream"}, stream=body
            )

        async with ChatClient(
            config(), transport=httpx.MockTransport(handler)
        ) as client:
            start = loop.time()
            result = await client.complete(PROMPT, deadline, start)
            assert body.closed

        assert (result.status, result.error_kind, result.http_status) == (
            status,
            error_kind,
            http_status,
        )
        assert start <= result.ended_at < deadline <= loop.time()

    asyncio.run(run())


def test_cancel_during_close_finishes_cleanup(
    config: Callable[..., BenchConfig],
) -> None:
    async def run() -> None:
        closing = asyncio.Event()
        finish_close = asyncio.Event()

        class WaitingClose(Body):
            async def aclose(self) -> None:
                closing.set()
                await finish_close.wait()
                await super().aclose()

        async def chunks() -> AsyncGenerator[bytes, None]:
            yield FINISH + DONE

        body = WaitingClose(chunks())

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=body
            )

        async with ChatClient(
            config(), transport=httpx.MockTransport(handler)
        ) as client:
            start = asyncio.get_running_loop().time()
            pending = asyncio.create_task(client.complete(PROMPT, start + 1, start))
            await asyncio.wait_for(closing.wait(), 1)
            pending.cancel()
            await asyncio.sleep(0)
            finish_close.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(pending, 1)
            assert body.closed

    asyncio.run(run())


@pytest.mark.parametrize("stream", [True, False])
def test_responses_completion(config: Callable[..., BenchConfig], stream: bool) -> None:
    scenario = config(stream=stream, include_usage=True)
    scenario = replace(scenario, target=replace(scenario.target, endpoint="responses"))

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/proxy/v1/responses"
        assert json.loads(request.content) == {
            "model": "test-model",
            "input": PROMPT,
            "stream": stream,
            "max_output_tokens": 15,
            "temperature": 0.25,
            "store": False,
        }
        terminal = {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 3, "output_tokens": 15},
        }
        if not stream:
            return httpx.Response(200, json=terminal)
        payload = {"type": "response.incomplete", "response": terminal}
        return sse(
            [
                b'data: {"type":"response.created","response":{"status":"in_progress"}}\n\n',
                b'data: {"type":"response.output_text.delta","delta":"first"}\n\n',
                b"data: " + json.dumps(payload).encode() + b"\n\n",
            ]
        )

    async def run_responses() -> Attempt:
        async with ChatClient(
            scenario, transport=httpx.MockTransport(handler)
        ) as client:
            start = asyncio.get_running_loop().time()
            return await client.complete(PROMPT, start + 1, start, 15)

    attempt = asyncio.run(run_responses())
    assert attempt.status == "ok"
    assert attempt.finish_reason == "length"
    assert attempt.usage == TokenUsage(prompt_tokens=3, completion_tokens=15)
    assert (attempt.ttft_s is not None) is stream
    assert attempt.tpot_s is None


def test_fastapi_stream_times(config: Callable[..., BenchConfig]) -> None:
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from starlette.types import Message

    app = FastAPI()

    async def chunks() -> AsyncIterator[bytes]:
        yield ROLE
        await asyncio.sleep(0.06)
        yield TEXT
        await asyncio.sleep(0.04)
        yield TEXT
        await asyncio.sleep(0.03)
        yield FINISH
        yield b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
        yield DONE

    @app.post("/proxy/v1/chat/completions")
    async def endpoint() -> StreamingResponse:
        return StreamingResponse(chunks(), media_type="text/event-stream")

    async def run_mock() -> Attempt:
        async with asyncio.TaskGroup() as server:

            async def handle(request: httpx.Request) -> httpx.Response:
                messages: asyncio.Queue[Message] = asyncio.Queue()

                async def receive() -> Message:
                    return {"type": "http.request", "body": request.content}

                async def send(message: Message) -> None:
                    messages.put_nowait(message)

                async def body() -> AsyncIterator[bytes]:
                    # ASGITransport buffers the response, so relay each ASGI chunk as sent.
                    while (message := await messages.get())[
                        "type"
                    ] == "http.response.body":
                        if message["body"]:
                            yield message["body"]
                        if not message.get("more_body"):
                            break

                server.create_task(
                    app(
                        {
                            "type": "http",
                            "asgi": {"spec_version": "2.4"},
                            "method": request.method,
                            "path": request.url.path,
                            "query_string": request.url.query,
                            "headers": request.headers.raw,
                        },
                        receive,
                        send,
                    )
                )
                start = await messages.get()
                assert start["type"] == "http.response.start"
                return httpx.Response(
                    start["status"], headers=start["headers"], stream=Body(body())
                )

            async with ChatClient(
                config(include_usage=True), transport=httpx.MockTransport(handle)
            ) as client:
                now = asyncio.get_running_loop().time()
                return await client.complete(PROMPT, now + 2, now)

    attempt = asyncio.run(run_mock())
    assert attempt.status == "ok"
    assert attempt.ttft_s is not None and attempt.ttft_s >= 0.06
    assert attempt.tpot_s is not None and attempt.tpot_s >= 0.03
    assert attempt.latency_s is not None
    assert attempt.latency_s - attempt.ttft_s - attempt.tpot_s >= 0.02
