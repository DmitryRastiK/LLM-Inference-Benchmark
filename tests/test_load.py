import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import replace
from datetime import UTC
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest

from llm_bench import load
from llm_bench.client import ChatClient
from llm_bench.config import BenchConfig, ConfigError, load_config
from llm_bench.load import run_load
from llm_bench.metrics import Attempt, RunTrace

T = TypeVar("T")
START = 100.0


class ClockLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        super().__init__()
        self.now = START

    def time(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def _run_once(self) -> None:
        if not self._ready:
            wakeups = [
                timer.when() for timer in self._scheduled if not timer.cancelled()
            ]
            self.now = max(self.now, min(wakeups, default=self.now))
        super()._run_once()


def run(scenario: Coroutine[Any, Any, T]) -> T:
    with asyncio.Runner(loop_factory=ClockLoop) as runner:
        return runner.run(asyncio.wait_for(scenario, 100))


@pytest.fixture
def profile(tmp_path: Path) -> Callable[..., BenchConfig]:
    (tmp_path / "prompts.txt").write_text(
        "".join(f"prompt-{i}\n" for i in range(16)), encoding="utf-8"
    )
    path = tmp_path / "bench.toml"

    def build(settings: str, seed: int = 17) -> BenchConfig:
        path.write_text(
            '[target]\nbase_url = "http://localhost:8000/v1"\nmodel = "test-model"\n'
            '[workload]\nprompts_file = "prompts.txt"\n'
            f"seed = {seed}\n[load]\n{settings}",
            encoding="utf-8",
        )
        return load_config(path, {})

    return build


async def succeeds(prompt: str, deadline: float, started_at: float) -> Attempt:
    return Attempt(started_at, asyncio.get_running_loop().time(), "ok")


def test_closed_loop_think_time(profile: Callable[..., BenchConfig]) -> None:
    config = profile(
        "duration_s = 2.25\nwarmup_s = 0\ntimeout_s = 3\n"
        "concurrency = 2\nmax_in_flight = 2\nthink_time_s = 0.5"
    )
    inflight = peak = 0

    async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
        nonlocal inflight, peak
        assert deadline == started_at + 3
        inflight += 1
        peak = max(peak, inflight)
        await asyncio.sleep(0.25)
        inflight -= 1
        return await succeeds(prompt, deadline, started_at)

    trace = run(run_load(config, complete))

    assert trace.mode == "closed-loop"
    assert trace.started_at_utc.tzinfo == UTC
    assert trace.warmup_started_at is None
    assert trace.measurement_started_at == START
    assert trace.duration_s == 2.25
    assert trace.warmup_s == 0
    assert trace.partial_reason is None
    assert peak == 2
    for client_id in range(2):
        records = [record for record in trace.records if record.client_id == client_id]
        assert [record.request_id for record in records] == [
            f"{client_id}:{index}" for index in range(3)
        ]
        assert [record.attempt.started_at for record in records] == [100, 100.75, 101.5]
        assert all(
            record.phase == "measurement" and record.status == "ok"
            for record in records
        )
        assert all(record.scheduler_lag_s is None for record in records)


def test_open_loop_skips_stale_slots(profile: Callable[..., BenchConfig]) -> None:
    config = profile('mode = "open-loop"\nduration_s = 2\nwarmup_s = 0\ntarget_rps = 2')

    async def scenario() -> RunTrace:
        loop = asyncio.get_running_loop()
        assert isinstance(loop, ClockLoop)
        loop.call_later(0.25, loop.advance, 1)
        return await run_load(config, succeeds)

    trace = run(scenario())
    rows = sorted(trace.records, key=lambda record: record.index)
    assert [row.request_id for row in rows] == ["0", "1", "2", "3"]
    assert [row.status for row in rows] == ["ok", "dropped_scheduler", "ok", "ok"]
    assert [row.scheduled_at for row in rows] == [100, 100.5, 101, 101.5]
    assert [row.scheduler_lag_s for row in rows] == [0, None, 0.25, 0]
    assert rows[1].attempt is None


def test_open_loop_drops_on_capacity(
    profile: Callable[..., BenchConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(load, "MAX_RECORDS_PER_PHASE", 4)
    config = profile(
        'mode = "open-loop"\nduration_s = 2\nwarmup_s = 0\n'
        "target_rps = 2\nmax_in_flight = 1\ntimeout_s = 2.5"
    )
    requests = 0

    class HangingBody(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            await asyncio.Future()

        async def aclose(self) -> None:
            self.closed = True

    body = HangingBody()

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body
        )

    async def scenario() -> RunTrace:
        async with ChatClient(config, transport=httpx.MockTransport(respond)) as client:
            trace = await run_load(config, client.complete)
            assert body.closed
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return trace

    trace = run(scenario())
    assert requests == 1
    assert trace.partial_reason is None
    rows = sorted(trace.records, key=lambda record: record.index)
    assert [row.status for row in rows] == ["timeout", *(["dropped_capacity"] * 3)]
    assert rows[0].attempt.started_at == START
    assert rows[0].attempt.ended_at == 102.5
    assert all(row.attempt is None for row in rows[1:])


@pytest.mark.parametrize("open_loop", [False, True], ids=["closed-loop", "open-loop"])
def test_no_dispatch_after_phase_deadline(
    profile: Callable[..., BenchConfig], open_loop: bool
) -> None:
    mode = 'mode = "open-loop"\ntarget_rps = 2\n' if open_loop else ""
    config = profile(mode + "duration_s = 1\nwarmup_s = 0")

    async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
        pytest.fail("attempt started after the phase ended")

    async def scenario() -> RunTrace:
        loop = asyncio.get_running_loop()
        assert isinstance(loop, ClockLoop)
        loop.call_soon(loop.advance, 1)
        return await run_load(config, complete)

    trace = run(scenario())
    assert [row.status for row in trace.records] == (
        ["dropped_scheduler"] * 2 if open_loop else []
    )
    assert trace.partial_reason is None


def test_open_loop_rechecks_admitted_slot_before_http(
    profile: Callable[..., BenchConfig],
) -> None:
    config = profile('mode = "open-loop"\nduration_s = 1\nwarmup_s = 0\ntarget_rps = 2')

    async def scenario() -> RunTrace:
        loop = asyncio.get_running_loop()
        assert isinstance(loop, ClockLoop)
        loop.call_soon(loop.advance, 0.75)
        return await run_load(config, succeeds)

    trace = run(scenario())
    rows = sorted(trace.records, key=lambda record: record.index)
    assert [row.status for row in rows] == ["dropped_scheduler", "ok"]
    assert rows[1].scheduler_lag_s == 0.25


def test_open_loop_counts_slot_rounded_to_phase_end(
    profile: Callable[..., BenchConfig],
) -> None:
    config = profile(
        'mode = "open-loop"\nduration_s = 1\nwarmup_s = 0\ntarget_rps = 1.000000000000001'
    )

    trace = run(run_load(config, succeeds))

    rows = sorted(trace.records, key=lambda record: record.index)
    assert [row.status for row in rows] == ["ok", "dropped_scheduler"]


def test_open_loop_prompt_choices_survive_dropped_slots(
    profile: Callable[..., BenchConfig],
) -> None:
    config = profile('mode = "open-loop"\nduration_s = 2\nwarmup_s = 0\ntarget_rps = 2')

    async def scenario(stall: bool) -> RunTrace:
        loop = asyncio.get_running_loop()
        assert isinstance(loop, ClockLoop)
        if stall:
            loop.call_later(0.25, loop.advance, 1)
        return await run_load(config, succeeds)

    full = run(scenario(False))
    delayed = run(scenario(True))
    assert {row.index: row.prompt_id for row in full.records} == {
        row.index: row.prompt_id for row in delayed.records
    }
    assert len({row.prompt_id for row in full.records}) > 1


def test_closed_loop_prompt_choices_are_stable_per_client(
    profile: Callable[..., BenchConfig],
) -> None:
    settings = "duration_s = 2\nwarmup_s = 0\nconcurrency = 2\nmax_in_flight = 2\nthink_time_s = 0.5"

    def mapping(seed: int, slow_client: int) -> dict[str, int]:
        config = profile(settings, seed=seed)
        clients: dict[asyncio.Task[object], int] = {}
        received: dict[int, list[int]] = {0: [], 1: []}

        async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
            task = asyncio.current_task()
            assert task is not None
            client = clients.setdefault(task, len(clients))
            received[client].append(config.workload.prompts.index(prompt))
            if client == slow_client:
                await asyncio.sleep(0.125)
            return await succeeds(prompt, deadline, started_at)

        trace = run(run_load(config, complete))
        assert len(trace.records) == 8
        for client in range(2):
            assert received[client] == [
                row.prompt_id for row in trace.records if row.client_id == client
            ]
        return {row.request_id: row.prompt_id for row in trace.records}

    assert mapping(-17, 0) == mapping(-17, 1)
    assert mapping(-17, 0) != mapping(17, 0)


@pytest.mark.parametrize("open_loop", [False, True], ids=["closed-loop", "open-loop"])
def test_warmup_waits_for_active_requests(
    profile: Callable[..., BenchConfig],
    open_loop: bool,
) -> None:
    mode = 'mode = "open-loop"\ntarget_rps = 1\n' if open_loop else ""
    config = profile(mode + "duration_s = 1\nwarmup_s = 1\ntimeout_s = 3")
    starts = []

    async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
        starts.append(started_at)
        await asyncio.sleep(1.5)
        return await succeeds(prompt, deadline, started_at)

    trace = run(run_load(config, complete))

    assert trace.warmup_started_at == START
    assert trace.measurement_started_at == 101.5
    assert starts == [START, 101.5]
    assert [row.phase for row in trace.records] == ["warmup", "measurement"]


def test_cancel_open_loop_before_http_preserves_admission(
    profile: Callable[..., BenchConfig],
) -> None:
    config = profile('mode = "open-loop"\nduration_s = 4\nwarmup_s = 0\ntarget_rps = 1')

    async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
        pytest.fail("attempt started after cancellation")

    async def scenario() -> RunTrace:
        pending = asyncio.create_task(run_load(config, complete))
        asyncio.get_running_loop().call_soon(pending.cancel)
        return await pending

    trace = run(scenario())
    assert trace.partial_reason == "interrupted"
    (record,) = trace.records
    assert record.status == "cancelled"
    assert record.scheduled_at == START
    assert record.attempt.started_at is None
    assert record.scheduler_lag_s is None


@pytest.mark.parametrize("open_loop", [False, True], ids=["closed-loop", "open-loop"])
def test_cancel_during_warmup_waits_for_cleanup(
    profile: Callable[..., BenchConfig],
    open_loop: bool,
) -> None:
    mode = 'mode = "open-loop"\ntarget_rps = 1\n' if open_loop else ""
    config = profile(mode + "duration_s = 2\nwarmup_s = 2")

    async def scenario() -> RunTrace:
        started = asyncio.Event()
        closed = asyncio.Event()

        async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
            started.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0.125)
                closed.set()
            pytest.fail("the attempt was not cancelled")

        pending = asyncio.create_task(run_load(config, complete))
        await started.wait()
        pending.cancel()
        trace = await pending
        assert closed.is_set()
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return trace

    trace = run(scenario())
    assert trace.partial_reason == "interrupted"
    assert trace.measurement_started_at is None
    (record,) = trace.records
    assert record.phase == "warmup"
    assert record.status == "cancelled"
    assert record.attempt.started_at == START


@pytest.mark.parametrize(
    "cancel_during_close", [False, True], ids=["while-reading", "while-closing"]
)
def test_cancelled_http_attempt_keeps_partial_timings(
    profile: Callable[..., BenchConfig],
    cancel_during_close: bool,
) -> None:
    config = profile("duration_s = 2\nwarmup_s = 0")

    async def scenario() -> RunTrace:
        ready_to_cancel = asyncio.Event()
        closed = asyncio.Event()

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                await asyncio.sleep(0.25)
                yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                if cancel_during_close:
                    yield b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                else:
                    ready_to_cancel.set()
                    await asyncio.Future()

            async def aclose(self) -> None:
                if cancel_during_close:
                    ready_to_cancel.set()
                await asyncio.sleep(0.75)
                closed.set()

        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=Body()
            )

        async with ChatClient(config, transport=httpx.MockTransport(respond)) as client:
            pending = asyncio.create_task(run_load(config, client.complete))
            await ready_to_cancel.wait()
            pending.cancel()
            trace = await pending
            assert closed.is_set()
            assert asyncio.get_running_loop().time() == 101
            return trace

    trace = run(scenario())

    assert trace.partial_reason == "interrupted"
    (record,) = trace.records
    assert record.status == "cancelled"
    assert record.attempt is not None
    assert record.attempt.http_status == 200
    assert record.attempt.ended_at == 100.25
    assert record.attempt.ttft_s == 0.25


@pytest.mark.parametrize("warmup", [0, 3])
def test_open_loop_record_limit_is_checked_before_requests(
    profile: Callable[..., BenchConfig],
    monkeypatch: pytest.MonkeyPatch,
    warmup: int,
) -> None:
    monkeypatch.setattr(load, "MAX_RECORDS_PER_PHASE", 4)
    config = profile(
        f'mode = "open-loop"\nduration_s = {2 if warmup else 3}\n'
        f"warmup_s = {warmup}\ntarget_rps = 2"
    )

    async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
        pytest.fail("request sent before both phase sizes were validated")

    with pytest.raises(ConfigError, match="slots"):
        run(run_load(config, complete))


def test_record_limit_counts_active_attempts(
    profile: Callable[..., BenchConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(load, "MAX_RECORDS_PER_PHASE", 3)
    config = profile(
        "duration_s = 10\nwarmup_s = 0\nconcurrency = 3\nmax_in_flight = 3"
    )
    attempts = 0

    async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.25 if attempts == 1 else 0.75)
        return await succeeds(prompt, deadline, started_at)

    async def scenario() -> RunTrace:
        trace = await run_load(config, complete)
        assert asyncio.get_running_loop().time() == 100.75
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return trace

    trace = run(scenario())
    assert trace.partial_reason == "record_limit"
    assert attempts == len(trace.records) == 3
    assert [row.attempt.ended_at for row in trace.records] == [100.25, 100.75, 100.75]
    assert all(row.status == "ok" for row in trace.records)


def test_record_limit_does_not_mark_completed_phase_partial(
    profile: Callable[..., BenchConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(load, "MAX_RECORDS_PER_PHASE", 1)
    config = profile("duration_s = 1\nwarmup_s = 0")

    async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
        await asyncio.sleep(1.25)
        return await succeeds(prompt, deadline, started_at)

    trace = run(run_load(config, complete))
    assert trace.partial_reason is None
    assert len(trace.records) == 1


def test_poisson_arrivals_use_seeded_exponential_intervals(
    profile: Callable[..., BenchConfig],
) -> None:
    config = profile(
        'mode = "open-loop"\narrival = "poisson"\nduration_s = 2\n'
        "warmup_s = 0\ntarget_rps = 3",
        seed=17,
    )
    trace = run(run_load(config, succeeds))
    repeated = run(run_load(config, succeeds))
    records = sorted(trace.records, key=lambda record: record.index)
    arrivals = [record.scheduled_at for record in records]
    assert arrivals == [
        record.scheduled_at
        for record in sorted(repeated.records, key=lambda record: record.index)
    ]
    assert arrivals == pytest.approx(
        [
            100.27248236348105,
            100.2799953045173,
            100.56650729764225,
            100.8688959207971,
            101.50067739439747,
        ]
    )
    assert all(record.status == "ok" for record in records)


def test_open_loop_poisson_rejects_excess_slots_before_measurement(
    profile: Callable[..., BenchConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(load, "MAX_RECORDS_PER_PHASE", 4)
    config = profile(
        'mode = "open-loop"\narrival = "poisson"\nduration_s = 1.25\n'
        "warmup_s = 0.25\ntarget_rps = 3",
        seed=5,
    )

    async def complete(prompt: str, deadline: float, started_at: float) -> Attempt:
        pytest.fail("request sent before both phase sizes were validated")

    with pytest.raises(ConfigError, match="slots"):
        run(run_load(config, complete))


def test_scheduler_passes_per_prompt_output_cap(
    profile: Callable[..., BenchConfig],
) -> None:
    config = profile("duration_s = 1\nwarmup_s = 0\nthink_time_s = 0.3")
    caps = tuple(range(10, 10 + len(config.workload.prompts)))
    config = replace(
        config, workload=replace(config.workload, max_tokens_by_prompt=caps)
    )
    observed = []

    async def complete(
        prompt: str, deadline: float, started_at: float, max_tokens: int | None = None
    ) -> Attempt:
        observed.append(max_tokens)
        return await succeeds(prompt, deadline, started_at)

    trace = run(run_load(config, complete))
    assert observed == [caps[record.prompt_id] for record in trace.records]


def test_close_poisson_arrivals_remain_independent_with_scheduler_jitter(
    profile: Callable[..., BenchConfig],
) -> None:
    config = profile(
        'mode = "open-loop"\narrival = "poisson"\nduration_s = 0.5\n'
        "warmup_s = 0\ntarget_rps = 3\nmax_in_flight = 2",
        seed=17,
    )

    async def scenario() -> RunTrace:
        loop = asyncio.get_running_loop()
        assert isinstance(loop, ClockLoop)
        loop.call_later(0.25, loop.advance, 0.04)
        return await run_load(config, succeeds)

    records = sorted(run(scenario()).records, key=lambda record: record.index)
    assert [record.status for record in records] == ["ok", "ok"]
    assert [record.scheduler_lag_s for record in records] == pytest.approx(
        [0.01751763651895, 0.0100046954827]
    )
