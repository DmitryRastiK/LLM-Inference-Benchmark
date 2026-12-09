"""Execute one OpenAI-compatible generation request with a shared HTTP pool."""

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
    valid_token_count,
)


class _ProtocolError(Exception):
    pass


@dataclass
class _Completion:
    first_text_at: float | None = None
    last_text_at: float | None = None
    finish_reason: FinishReason | None = None
    usage: TokenUsage | None = None

    def record_text(self, text: object, received_at: float) -> None:
        if text is not None and not isinstance(text, str):
            raise _ProtocolError
        if text:
            if self.first_text_at is None:
                self.first_text_at = received_at
            self.last_text_at = received_at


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
        self._endpoint = config.target.endpoint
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
        self,
        prompt: str,
        deadline: float,
        started_at: float,
        max_tokens: int | None = None,
    ) -> Attempt:
        """Measure a completion against an absolute event-loop deadline."""
        loop = asyncio.get_running_loop()
        completion = _Completion()
        responses = self._endpoint == "responses"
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
                    "POST", self._endpoint, json=self._payload(prompt, max_tokens)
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
                    await _read_sse(
                        response, completion, loop, deadline, responses=responses
                    )
                else:
                    if content_type.strip().lower() != "application/json":
                        raise _ProtocolError
                    payload = _decode_object(await response.aread())
                    if responses:
                        _read_responses(payload, completion)
                    else:
                        _read_json(payload, completion)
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
            last_text_at=completion.last_text_at,
            error_kind=error_kind,
            http_status=http_status,
            finish_reason=completion.finish_reason,
            usage=completion.usage,
        )
        if status == "cancelled":
            raise AttemptCancelled(attempt)
        return attempt

    def _payload(self, prompt: str, max_tokens: int | None) -> dict[str, object]:
        generation = self._generation
        limit = generation.max_tokens if max_tokens is None else max_tokens
        payload: dict[str, object] = {
            "model": self._model,
            "stream": generation.stream,
            "temperature": generation.temperature,
        }
        if self._endpoint == "responses":
            payload.update(input=prompt, max_output_tokens=limit, store=False)
        else:
            payload["messages"] = [{"role": "user", "content": prompt}]
            payload["max_tokens"] = limit
            if generation.stream and generation.include_usage:
                payload["stream_options"] = {"include_usage": True}
        return payload


async def _read_sse(
    response: httpx.Response,
    completion: _Completion,
    loop: asyncio.AbstractEventLoop,
    deadline: float,
    *,
    responses: bool,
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
            if responses:
                if completion.finish_reason is not None:
                    raise _ProtocolError
                _read_responses_event(payload, completion, received_at)
                continue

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
                completion.record_text(delta.get("content"), received_at)
                if reason is not None:
                    completion.finish_reason = reason
            completion.usage = _read_usage(payload.get("usage"), completion.usage)
    if not responses or completion.finish_reason is None:
        raise _ProtocolError


def _read_responses_event(
    payload: dict[str, object], completion: _Completion, received_at: float
) -> None:
    match payload.get("type"):
        case "response.output_text.delta":
            delta = payload.get("delta")
            if not isinstance(delta, str):
                raise _ProtocolError
            completion.record_text(delta, received_at)
        case "response.completed" | "response.incomplete":
            response = payload.get("response")
            if not isinstance(response, dict):
                raise _ProtocolError
            _read_responses(response, completion)
        case "error" | "response.failed":
            raise _ProtocolError
        case str():
            pass
        case _:
            raise _ProtocolError


def _read_responses(payload: dict[str, object], completion: _Completion) -> None:
    if payload.get("error") is not None:
        raise _ProtocolError
    match payload.get("status"):
        case "completed":
            completion.finish_reason = "stop"
        case "incomplete":
            detail = payload.get("incomplete_details")
            reason = detail.get("reason") if isinstance(detail, dict) else None
            if reason == "max_output_tokens":
                completion.finish_reason = "length"
            elif reason == "content_filter":
                completion.finish_reason = "content_filter"
            else:
                completion.finish_reason = "other"
        case _:
            raise _ProtocolError
    completion.usage = _read_usage(payload.get("usage"), None, responses=True)


def _read_json(payload: dict[str, object], completion: _Completion) -> None:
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
    if not isinstance(payload, dict) or payload.get("error") is not None:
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


def _read_usage(
    value: object, previous: TokenUsage | None, *, responses: bool = False
) -> TokenUsage | None:
    if not isinstance(value, dict):
        return previous
    prompt = valid_token_count(
        value.get("input_tokens" if responses else "prompt_tokens")
    )
    completion = valid_token_count(
        value.get("output_tokens" if responses else "completion_tokens")
    )
    if previous is not None:
        if prompt is None:
            prompt = previous.prompt_tokens
        if completion is None:
            completion = previous.completion_tokens
    if prompt is None and completion is None:
        return None
    return TokenUsage(prompt, completion)
