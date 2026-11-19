"""Measurements and outcome of an individual HTTP attempt."""

from dataclasses import dataclass
from typing import Literal

AttemptStatus = Literal["ok", "error", "timeout", "cancelled"]
ErrorKind = Literal["http", "transport", "protocol"]
FinishReason = Literal[
    "stop", "length", "content_filter", "tool_calls", "function_call", "other"
]


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None
    completion_tokens: int | None
    source: Literal["api"] = "api"


@dataclass(frozen=True)
class Attempt:
    started_at: float | None
    ended_at: float
    status: AttemptStatus
    first_text_at: float | None = None
    error_kind: ErrorKind | None = None
    http_status: int | None = None
    finish_reason: FinishReason | None = None
    usage: TokenUsage | None = None

    @property
    def latency_s(self) -> float | None:
        return None if self.started_at is None else self.ended_at - self.started_at

    @property
    def ttft_s(self) -> float | None:
        if self.started_at is None or self.first_text_at is None:
            return None
        return self.first_text_at - self.started_at
