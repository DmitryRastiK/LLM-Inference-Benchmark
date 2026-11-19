"""Execute one OpenAI-compatible chat completion with a shared HTTP pool."""

import asyncio
import json
import logging
from contextlib import aclosing
from dataclasses import dataclass
from types import TracebackType
from typing import Never, Self

import httpx
from httpx_sse import EventSource, SSEError

from llm_bench.config import BenchConfig
from llm_bench.metrics import (
    Attempt,
    AttemptCancelled,
    AttemptStatus,
    ErrorKind,
    FinishReason,
    TokenUsage,
)


class _ProtocolError(Exception):
    pass


@dataclass
class _Completion:
    first_text_at: float | None = None
    finish_reason: FinishReason | None = None
    usage: TokenUsage | None = None


class ChatClient:
    """Share one connection pool across the attempts of a run."""

    def __init__(
        self, config: BenchConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        # Dependency traces can include raw response headers and reason phrases.
        for name in ("httpx", "httpcore"):
            logger = logging.getLogger(name)
            logger.setLevel(max(logger.level, logging.WARNING))
        self._model = config.target.model
        self._generation = config.generation
        max_connections = config.load.max_in_flight
        headers = {
            "Accept": "text/event-stream"
            if config.generation.stream
            else "application/json"
        }
        if config.api_key is not None:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._http = httpx.AsyncClient(
            base_url=config.target.base_url,
            headers=headers,
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_connections,
            ),
            timeout=None,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        await self._http.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._http.__aexit__(exc_type, exc_value, traceback)

    async def complete(
        self, prompt: str, deadline: float, started_at: float
    ) -> Attempt:
        """Measure a completion against an absolute event-loop deadline."""
        loop = asyncio.get_running_loop()
        completion = _Completion()
        response = None
        http_status = None
        cancelled_at = None
        status: AttemptStatus = "ok"
        error_kind: ErrorKind | None = None
        try:
            async with asyncio.timeout_at(deadline):
                if loop.time() >= deadline:
                    raise TimeoutError
                request = self._http.build_request(
                    "POST", "chat/completions", json=self._payload(prompt)
                )
                response = await self._http.send(request, stream=True)
                http_status = response.status_code
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").partition(";")[
                    0
                ]
                if self._generation.stream:
                    if content_type.strip().lower() != "text/event-stream":
                        raise _ProtocolError
                    # httpx-sse checks the MIME type case-sensitively.
                    response.headers["content-type"] = "text/event-stream"
                    response.encoding = "utf-8-sig"
                    await _read_sse(response, completion, loop, deadline)
                else:
                    if content_type.strip().lower() != "application/json":
                        raise _ProtocolError
                    _read_json(await response.aread(), completion)
        except asyncio.CancelledError:
            cancelled_at = loop.time()
        except (TimeoutError, httpx.TimeoutException):
            status = "timeout"
        except httpx.HTTPStatusError:
            status, error_kind = "error", "http"
        except (_ProtocolError, SSEError, httpx.DecodingError):
            status, error_kind = "error", "protocol"
        except (httpx.RequestError, httpx.InvalidURL):
            status, error_kind = "error", "transport"
        finally:
            ended_at = loop.time()
            if response is not None and not response.is_closed:
                close_task = asyncio.create_task(response.aclose())
                try:
                    await asyncio.shield(close_task)
                except asyncio.CancelledError:
                    if cancelled_at is None:
                        cancelled_at = loop.time()
                    await close_task

        if cancelled_at is not None:
            status, ended_at, error_kind = "cancelled", cancelled_at, None
        elif ended_at >= deadline:
            status, error_kind = "timeout", None

        attempt = Attempt(
            started_at=started_at,
            ended_at=ended_at,
            status=status,
            first_text_at=completion.first_text_at,
            error_kind=error_kind,
            http_status=http_status,
            finish_reason=completion.finish_reason,
            usage=completion.usage,
        )
        if status == "cancelled":
            raise AttemptCancelled(attempt)
        return attempt

    def _payload(self, prompt: str) -> dict[str, object]:
        generation = self._generation
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": generation.stream,
            "max_tokens": generation.max_tokens,
            "temperature": generation.temperature,
        }
        if generation.stream and generation.include_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload


async def _read_sse(
    response: httpx.Response,
    completion: _Completion,
    loop: asyncio.AbstractEventLoop,
    deadline: float,
) -> None:
    async with aclosing(EventSource(response).aiter_sse()) as events:
        async for event in events:
            received_at = loop.time()
            if received_at >= deadline:
                raise TimeoutError
            if event.event == "error":
                raise _ProtocolError
            if not event.data:
                continue
            if event.data.strip() == "[DONE]":
                if completion.finish_reason is not None:
                    return
                raise _ProtocolError

            payload = _decode_object(event.data)
            choices = _choices(payload)
            if choices:
                if completion.finish_reason is not None:
                    raise _ProtocolError
                choice = _first_choice(choices)
                reason = _finish_reason(choice.get("finish_reason"))
                delta = choice.get("delta")
                if delta is None and reason is not None:
                    delta = {}
                if not isinstance(delta, dict):
                    raise _ProtocolError
                text = delta.get("content")
                if text is not None and not isinstance(text, str):
                    raise _ProtocolError
                if text and completion.first_text_at is None:
                    completion.first_text_at = received_at
                if reason is not None:
                    completion.finish_reason = reason
            completion.usage = _read_usage(payload.get("usage"), completion.usage)
    raise _ProtocolError


def _read_json(body: bytes, completion: _Completion) -> None:
    payload = _decode_object(body)
    choice = _first_choice(_choices(payload))
    message = choice.get("message")
    reason = _finish_reason(choice.get("finish_reason"))
    if not isinstance(message, dict) or reason is None:
        raise _ProtocolError
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise _ProtocolError
    if (
        "content" not in message
        and not isinstance(message.get("tool_calls"), list)
        and not isinstance(message.get("function_call"), dict)
        and not isinstance(message.get("refusal"), str)
    ):
        raise _ProtocolError
    completion.finish_reason = reason
    completion.usage = _read_usage(payload.get("usage"), None)


def _decode_object(data: bytes | str) -> dict[str, object]:
    try:
        payload = json.loads(data, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        raise _ProtocolError from None
    if not isinstance(payload, dict) or "error" in payload:
        raise _ProtocolError
    return payload


def _reject_json_constant(_: str) -> Never:
    raise _ProtocolError


def _choices(payload: dict[str, object]) -> list[object]:
    choices = payload.get("choices")
    if not isinstance(choices, list):
        raise _ProtocolError
    return choices


def _first_choice(choices: list[object]) -> dict[str, object]:
    if not choices or not isinstance(choices[0], dict):
        raise _ProtocolError
    return choices[0]


def _finish_reason(value: object) -> FinishReason | None:
    match value:
        case None:
            return None
        case "stop" | "length" | "content_filter" | "tool_calls" | "function_call":
            return value
        case str() if value:
            return "other"
        case _:
            raise _ProtocolError


def _read_usage(value: object, previous: TokenUsage | None) -> TokenUsage | None:
    if not isinstance(value, dict):
        return previous
    prompt = _token_count(value.get("prompt_tokens"))
    completion = _token_count(value.get("completion_tokens"))
    if previous is not None:
        if prompt is None:
            prompt = previous.prompt_tokens
        if completion is None:
            completion = previous.completion_tokens
    if prompt is None and completion is None:
        return None
    return TokenUsage(prompt, completion)


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None
