"""Measurements and events recorded by the benchmark."""

from asyncio import CancelledError
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from math import ceil
from typing import Literal

import numpy as np

Phase = Literal["warmup", "measurement"]
PartialReason = Literal["interrupted", "record_limit"]
DropStatus = Literal["dropped_capacity", "dropped_scheduler"]
AttemptStatus = Literal["ok", "error", "timeout", "cancelled"]
RequestStatus = AttemptStatus | DropStatus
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
    last_text_at: float | None = None

    @property
    def latency_s(self) -> float | None:
        return None if self.started_at is None else self.ended_at - self.started_at

    @property
    def ttft_s(self) -> float | None:
        if self.started_at is None or self.first_text_at is None:
            return None
        return self.first_text_at - self.started_at

    @property
    def tpot_s(self) -> float | None:
        count = valid_token_count(self.usage.completion_tokens) if self.usage else None
        if (
            self.status != "ok"
            or self.first_text_at is None
            or self.last_text_at is None
            or self.last_text_at <= self.first_text_at
            or count is None
            or count < 2
        ):
            return None
        span, scale = (self.last_text_at - self.first_text_at).as_integer_ratio()
        return span / (scale * (count - 1))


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
    def status(self) -> RequestStatus:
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


@dataclass(frozen=True)
class Percentiles:
    n: int
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None


@dataclass(frozen=True)
class TokenMedian:
    n: int
    p50: int | None = None


@dataclass(frozen=True)
class PromptCounts:
    accepted: int
    successful: int


@dataclass(frozen=True)
class RunSummary:
    counts: dict[RequestStatus, int]
    warmup_counts: dict[RequestStatus, int]
    by_prompt: dict[int, PromptCounts]
    finish_reasons: dict[FinishReason, int]
    partial_reason: PartialReason | None
    measurement_duration_s: float | None
    drain_s: float | None
    completed_rps: float | None
    successful_rps: float | None
    offered_rps: float | None
    error_rate: float | None
    timeout_rate: float | None
    generated_tokens_per_s: float | None
    usage_coverage: float | None
    latency_s: Percentiles
    ttft_s: Percentiles
    prompt_tokens: TokenMedian
    completion_tokens: TokenMedian
    tpot_s: Percentiles = field(default_factory=lambda: Percentiles(n=0))

    @property
    def warmup_residual_load_unknown(self) -> bool:
        return self.warmup_counts["timeout"] > 0


def nearest_rank(values: Sequence[float], p: float) -> float | None:
    """Return the nearest-rank percentile for 0 < p <= 1."""
    if not 0 < p <= 1:
        raise ValueError("percentile must be in (0, 1]")
    return _rank(sorted(values), p)


def valid_token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def summarize(trace: RunTrace) -> RunSummary:
    """Aggregate an immutable trace using only the measurement phase for metrics."""
    counts = _empty_counts()
    warmup_counts = _empty_counts()
    accepted: Counter[int] = Counter()
    successful: Counter[int] = Counter()
    finish_reasons: Counter[FinishReason] = Counter()
    latencies: list[float] = []
    ttfts: list[float] = []
    tpots: list[float] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    phase_start = trace.measurement_started_at
    last_end = phase_start

    for record in trace.records:
        if record.phase == "warmup":
            warmup_counts[record.status] += 1
            continue

        counts[record.status] += 1
        attempt = record.attempt
        if attempt is None:
            accepted.setdefault(record.prompt_id, 0)
            continue

        accepted[record.prompt_id] += 1
        if last_end is not None and attempt.started_at is not None:
            last_end = max(last_end, attempt.ended_at)
        if attempt.finish_reason is not None:
            finish_reasons[attempt.finish_reason] += 1
        if attempt.status != "ok":
            continue

        successful[record.prompt_id] += 1
        if (latency := attempt.latency_s) is not None:
            latencies.append(latency)
        if (ttft := attempt.ttft_s) is not None:
            ttfts.append(ttft)
        if (tpot := attempt.tpot_s) is not None:
            tpots.append(tpot)
        if attempt.usage is not None:
            if (
                prompt_count := valid_token_count(attempt.usage.prompt_tokens)
            ) is not None:
                prompt_tokens.append(prompt_count)
            if (
                completion_count := valid_token_count(attempt.usage.completion_tokens)
            ) is not None:
                completion_tokens.append(completion_count)

    publish = trace.partial_reason is None
    duration = None
    if publish:
        elapsed = (
            last_end - phase_start
            if last_end is not None and phase_start is not None
            else 0.0
        )
        duration = max(trace.duration_s, elapsed)

    ok = counts["ok"]
    errors = counts["error"] + counts["timeout"]
    completed = ok + errors
    return RunSummary(
        counts=counts,
        warmup_counts=warmup_counts,
        by_prompt={
            prompt_id: PromptCounts(count, successful[prompt_id])
            for prompt_id, count in accepted.items()
        },
        finish_reasons=dict(finish_reasons),
        partial_reason=trace.partial_reason,
        measurement_duration_s=duration,
        drain_s=duration - trace.duration_s if duration is not None else None,
        completed_rps=_per_second(completed, duration),
        successful_rps=_per_second(ok, duration),
        offered_rps=_per_second(sum(counts.values()), trace.duration_s)
        if publish and trace.mode == "open-loop"
        else None,
        error_rate=errors / completed if publish and completed else None,
        timeout_rate=counts["timeout"] / completed if publish and completed else None,
        generated_tokens_per_s=_per_second(sum(completion_tokens), duration)
        if publish and ok and len(completion_tokens) == ok
        else None,
        usage_coverage=len(completion_tokens) / ok if publish and ok else None,
        latency_s=_percentiles(latencies, publish),
        ttft_s=_percentiles(ttfts, publish),
        tpot_s=_percentiles(tpots, publish),
        prompt_tokens=TokenMedian(
            n=len(prompt_tokens),
            p50=_rank(sorted(prompt_tokens), 0.50) if publish else None,
        ),
        completion_tokens=TokenMedian(
            n=len(completion_tokens),
            p50=_rank(sorted(completion_tokens), 0.50) if publish else None,
        ),
    )


def _empty_counts() -> dict[RequestStatus, int]:
    return {
        "ok": 0,
        "error": 0,
        "timeout": 0,
        "cancelled": 0,
        "dropped_capacity": 0,
        "dropped_scheduler": 0,
    }


def _rank[N: (int, float)](ordered: Sequence[N], p: float) -> N | None:
    return ordered[_rank_index(p, len(ordered))] if ordered else None


def _rank_index(p: float, n: int) -> int:
    # Use the decimal probability so rounding cannot promote an exact rank.
    return ceil(Fraction(str(p)) * n) - 1


def _percentiles(values: list[float], publish: bool) -> Percentiles:
    n = len(values)
    if not publish or not n:
        return Percentiles(n=n)
    positions = [_rank_index(p, n) for p in (0.50, 0.95, 0.99)]
    partitioned = np.partition(values, positions)
    p50, p95, p99 = (float(partitioned[index]) for index in positions)
    return Percentiles(n=n, p50=p50, p95=p95, p99=p99)


def _per_second(count: int, seconds: float | None) -> float | None:
    if seconds is None:
        return None
    # Keep token counts exact until the division, which may fit even for a large integer.
    numerator, denominator = seconds.as_integer_ratio()
    try:
        return (count * denominator) / numerator
    except OverflowError:
        return None
