"""Measurements and events recorded by the benchmark."""

from asyncio import CancelledError
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

Phase = Literal["warmup", "measurement"]
PartialReason = Literal["interrupted", "record_limit"]
DropStatus = Literal["dropped_capacity", "dropped_scheduler"]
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


class AttemptCancelled(CancelledError):
    """Cancellation with the measurements collected before response cleanup."""

    def __init__(self, attempt: Attempt) -> None:
        super().__init__()
        self.attempt = attempt


@dataclass(frozen=True)
class RequestRecord:
    phase: Phase
    index: int
    prompt_id: int
    outcome: Attempt | DropStatus
    client_id: int | None = None
    scheduled_at: float | None = None

    @property
    def request_id(self) -> str:
        return (
            str(self.index)
            if self.client_id is None
            else f"{self.client_id}:{self.index}"
        )

    @property
    def attempt(self) -> Attempt | None:
        return self.outcome if isinstance(self.outcome, Attempt) else None

    @property
    def status(self) -> AttemptStatus | DropStatus:
        return (
            self.outcome.status if isinstance(self.outcome, Attempt) else self.outcome
        )

    @property
    def scheduler_lag_s(self) -> float | None:
        attempt = self.attempt
        if self.scheduled_at is None or attempt is None or attempt.started_at is None:
            return None
        return attempt.started_at - self.scheduled_at


@dataclass(frozen=True)
class RunTrace:
    mode: str
    started_at_utc: datetime
    warmup_s: float
    duration_s: float
    warmup_started_at: float | None
    measurement_started_at: float | None
    records: tuple[RequestRecord, ...]
    partial_reason: PartialReason | None = None
