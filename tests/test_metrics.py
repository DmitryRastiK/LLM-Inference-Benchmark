from datetime import UTC, datetime

import pytest

from llm_bench.metrics import (
    Attempt,
    AttemptStatus,
    DropStatus,
    PartialReason,
    Percentiles,
    Phase,
    PromptCounts,
    RequestRecord,
    RunTrace,
    TokenMedian,
    TokenUsage,
    nearest_rank,
    summarize,
)

START = 100.0


def row(
    index: int,
    outcome: Attempt | DropStatus,
    *,
    prompt_id: int = 0,
    phase: Phase = "measurement",
) -> RequestRecord:
    return RequestRecord(phase, index, prompt_id, outcome)


def trace(
    *records: RequestRecord,
    mode: str = "open-loop",
    duration_s: float = 10,
    partial_reason: PartialReason | None = None,
    start: float | None = START,
) -> RunTrace:
    has_warmup = any(record.phase == "warmup" for record in records)
    return RunTrace(
        mode=mode,
        started_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        warmup_s=5 if has_warmup else 0,
        duration_s=duration_s,
        warmup_started_at=START - 5 if has_warmup else None,
        measurement_started_at=start,
        records=records,
        partial_reason=partial_reason,
    )


def test_summary_includes_drain_excludes_warmup() -> None:
    summary = summarize(
        trace(
            row(
                0, Attempt(95, 99, "ok", 98, usage=TokenUsage(100, 200)), phase="warmup"
            ),
            row(1, Attempt(96, 99, "timeout"), phase="warmup"),
            row(1, Attempt(107, 112, "ok", 107.75, usage=TokenUsage(9, 20))),
            row(0, Attempt(100, 103, "ok", 100.25, usage=TokenUsage(5, 10))),
            row(2, Attempt(102, 109, "error", 106, error_kind="protocol")),
            row(3, Attempt(101, 111, "timeout")),
            row(4, "dropped_capacity"),
            row(5, "dropped_scheduler"),
        )
    )

    assert summary.counts == {
        "ok": 2,
        "error": 1,
        "timeout": 1,
        "cancelled": 0,
        "dropped_capacity": 1,
        "dropped_scheduler": 1,
    }
    assert summary.warmup_counts["ok"] == summary.warmup_counts["timeout"] == 1
    assert sum(summary.warmup_counts.values()) == 2
    assert summary.warmup_residual_load_unknown
    assert summary.measurement_duration_s == 12
    assert summary.drain_s == 2
    assert summary.completed_rps == pytest.approx(4 / 12)
    assert summary.successful_rps == pytest.approx(2 / 12)
    assert summary.offered_rps == pytest.approx(6 / 10)
    assert summary.error_rate == 0.5
    assert summary.timeout_rate == 0.25
    assert summary.generated_tokens_per_s == 2.5
    assert summary.usage_coverage == 1
    assert summary.latency_s == Percentiles(n=2, p50=3, p95=5, p99=5)
    assert summary.ttft_s == Percentiles(n=2, p50=0.25, p95=0.75, p99=0.75)
    assert summary.prompt_tokens == TokenMedian(n=2, p50=5)
    assert summary.completion_tokens == TokenMedian(n=2, p50=10)


def test_summary_describes_realized_workload() -> None:
    summary = summarize(
        trace(
            row(
                0,
                Attempt(
                    100, 101, "ok", finish_reason="stop", usage=TokenUsage(5, None)
                ),
            ),
            row(
                1,
                Attempt(
                    101,
                    103,
                    "ok",
                    102,
                    finish_reason="length",
                    usage=TokenUsage(None, 21),
                ),
                prompt_id=1,
            ),
            row(2, Attempt(102, 104, "error", error_kind="protocol"), prompt_id=1),
            row(3, "dropped_scheduler", prompt_id=2),
            row(
                0,
                Attempt(95, 96, "ok", finish_reason="tool_calls"),
                prompt_id=3,
                phase="warmup",
            ),
        )
    )

    assert summary.by_prompt == {
        0: PromptCounts(accepted=1, successful=1),
        1: PromptCounts(accepted=2, successful=1),
        2: PromptCounts(accepted=0, successful=0),
    }
    assert summary.finish_reasons == {"stop": 1, "length": 1}
    assert summary.latency_s.n == 2
    assert summary.ttft_s.n == 1
    assert summary.prompt_tokens == TokenMedian(n=1, p50=5)
    assert summary.completion_tokens == TokenMedian(n=1, p50=21)
    assert summary.usage_coverage == 0.5
    assert summary.generated_tokens_per_s is None
    assert not summary.warmup_residual_load_unknown


@pytest.mark.parametrize(
    ("p", "expected"), [(0.07, 7), (0.50, 50), (0.95, 95), (0.99, 99), (1, 100)]
)
def test_nearest_rank_does_not_interpolate(p: float, expected: int) -> None:
    values = list(range(100, 0, -1))
    assert nearest_rank(values, p) == expected
    assert values == list(range(100, 0, -1))
    assert nearest_rank([], p) is None
    assert nearest_rank([0], p) == 0


@pytest.mark.parametrize("p", [0, -0.5, 1.5, float("nan")])
def test_nearest_rank_rejects_out_of_range_percentile(p: float) -> None:
    with pytest.raises(ValueError, match="percentile"):
        nearest_rank([1], p)


def test_cancelled_and_dropped_are_outside_completion_rates() -> None:
    summary = summarize(
        trace(
            row(0, Attempt(100, 101, "ok", usage=TokenUsage(0, 0))),
            row(1, Attempt(101, 102, "error", 101.5, error_kind="http")),
            row(2, Attempt(102, 103, "timeout")),
            row(3, Attempt(103, 104, "cancelled", 103.125)),
            row(4, Attempt(None, 125, "cancelled")),
            row(5, "dropped_capacity"),
        )
    )

    assert summary.counts["cancelled"] == 2
    assert summary.by_prompt[0] == PromptCounts(accepted=5, successful=1)
    assert summary.measurement_duration_s == 10
    assert summary.completed_rps == pytest.approx(3 / 10)
    assert summary.successful_rps == pytest.approx(1 / 10)
    assert summary.error_rate == pytest.approx(2 / 3)
    assert summary.timeout_rate == pytest.approx(1 / 3)
    assert summary.offered_rps == pytest.approx(6 / 10)
    assert summary.ttft_s == Percentiles(n=0)
    assert summary.usage_coverage == 1
    assert summary.generated_tokens_per_s == 0
    assert summary.completion_tokens == TokenMedian(n=1, p50=0)


def test_closed_loop_empty_has_no_offered_rate() -> None:
    summary = summarize(trace(mode="closed-loop"))

    assert sum(summary.counts.values()) == sum(summary.warmup_counts.values()) == 0
    assert summary.measurement_duration_s == 10
    assert summary.drain_s == 0
    assert summary.completed_rps == summary.successful_rps == 0
    assert summary.offered_rps is None
    assert summary.error_rate is None
    assert summary.timeout_rate is None
    assert summary.usage_coverage is None
    assert summary.generated_tokens_per_s is None
    assert summary.latency_s == summary.ttft_s == Percentiles(n=0)
    assert summary.prompt_tokens == summary.completion_tokens == TokenMedian(n=0)


def test_failed_attempts_contribute_no_latency_or_tokens() -> None:
    summary = summarize(
        trace(
            row(
                0,
                Attempt(
                    100,
                    101,
                    "error",
                    100.5,
                    error_kind="protocol",
                    usage=TokenUsage(2, 3),
                ),
            ),
            row(1, Attempt(109, 112, "timeout")),
        )
    )

    assert summary.completed_rps == pytest.approx(2 / 12)
    assert summary.successful_rps == 0
    assert summary.error_rate == 1
    assert summary.timeout_rate == 0.5
    assert summary.usage_coverage is None
    assert summary.generated_tokens_per_s is None
    assert summary.latency_s == summary.ttft_s == Percentiles(n=0)
    assert summary.prompt_tokens == summary.completion_tokens == TokenMedian(n=0)


@pytest.mark.parametrize("reason", ["interrupted", "record_limit"])
def test_partial_summary_retains_counts_and_suppresses_metrics(
    reason: PartialReason,
) -> None:
    summary = summarize(
        trace(
            row(
                0,
                Attempt(
                    100, 103, "ok", 101, finish_reason="stop", usage=TokenUsage(3, 4)
                ),
            ),
            row(1, Attempt(101, 104, "timeout")),
            row(2, Attempt(None, 104, "cancelled")),
            partial_reason=reason,
        )
    )

    assert summary.partial_reason == reason
    assert (
        summary.counts["ok"]
        == summary.counts["timeout"]
        == summary.counts["cancelled"]
        == 1
    )
    assert summary.by_prompt == {0: PromptCounts(accepted=3, successful=1)}
    assert summary.finish_reasons == {"stop": 1}
    assert summary.latency_s == summary.ttft_s == Percentiles(n=1)
    assert summary.prompt_tokens == summary.completion_tokens == TokenMedian(n=1)
    for value in (
        summary.measurement_duration_s,
        summary.drain_s,
        summary.completed_rps,
        summary.successful_rps,
        summary.offered_rps,
        summary.error_rate,
        summary.timeout_rate,
        summary.usage_coverage,
        summary.generated_tokens_per_s,
    ):
        assert value is None


def test_interruption_in_warmup_keeps_warmup_counts() -> None:
    summary = summarize(
        trace(
            row(0, Attempt(95, 96, "timeout"), phase="warmup"),
            row(1, Attempt(96, 97, "cancelled"), phase="warmup"),
            partial_reason="interrupted",
            start=None,
        )
    )
    assert summary.warmup_counts["timeout"] == summary.warmup_counts["cancelled"] == 1
    assert summary.warmup_residual_load_unknown
    assert sum(summary.counts.values()) == 0
    assert summary.measurement_duration_s is None
    assert summary.offered_rps is None


@pytest.mark.parametrize("invalid", [True, -1, "4", 1.5])
def test_only_nonnegative_integer_token_counts_are_valid(invalid: object) -> None:
    summary = summarize(
        trace(
            row(0, Attempt(100, 101, "ok", usage=TokenUsage(invalid, invalid))),  # type: ignore[arg-type]
            row(1, Attempt(101, 102, "ok", usage=TokenUsage(0, 1))),
        )
    )

    assert summary.prompt_tokens == TokenMedian(n=1, p50=0)
    assert summary.completion_tokens == TokenMedian(n=1, p50=1)
    assert summary.usage_coverage == 0.5
    assert summary.generated_tokens_per_s is None


@pytest.mark.parametrize(("duration_s", "expected"), [(1e30, 1e290), (10, None)])
def test_very_large_token_counts_keep_exact_median(
    duration_s: float, expected: float | None
) -> None:
    tokens = 10**320
    summary = summarize(
        trace(
            row(0, Attempt(100, 101, "ok", usage=TokenUsage(None, tokens))),
            duration_s=duration_s,
        )
    )
    assert summary.completion_tokens == TokenMedian(n=1, p50=tokens)
    assert type(summary.completion_tokens.p50) is int
    assert summary.usage_coverage == 1
    if expected is None:
        assert summary.generated_tokens_per_s is None
    else:
        assert summary.generated_tokens_per_s == pytest.approx(expected)


@pytest.mark.parametrize(
    ("status", "last_text", "output_tokens", "expected"),
    [
        ("ok", 11.5, 3, 0.25),
        ("ok", 11.0, 3, None),
        ("ok", 11.5, 1, None),
        ("ok", 11.5, None, None),
        ("ok", None, 3, None),
        ("timeout", 11.5, 3, None),
    ],
)
def test_tpot_uses_visible_text_window(
    status: AttemptStatus,
    last_text: float | None,
    output_tokens: int | None,
    expected: float | None,
) -> None:
    attempt = Attempt(
        10.0,
        15.0,
        status,
        first_text_at=11.0,
        last_text_at=last_text,
        usage=TokenUsage(13, output_tokens),
    )
    assert attempt.tpot_s == expected
    percentiles = summarize(trace(row(0, attempt))).tpot_s
    assert percentiles.p50 == expected
    assert percentiles.n == (0 if expected is None else 1)
