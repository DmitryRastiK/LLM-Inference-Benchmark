"""Schedule a benchmark run and collect per-request results."""

import asyncio
import hashlib
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from llm_bench.config import BenchConfig, ConfigError
from llm_bench.metrics import (
    Attempt,
    AttemptCancelled,
    DropStatus,
    PartialReason,
    Phase,
    RequestRecord,
    RunTrace,
)

Complete = Callable[[str, float, float], Awaitable[Attempt]]
MAX_RECORDS_PER_PHASE = 100_000


async def run_load(config: BenchConfig, complete: Complete) -> RunTrace:
    """Run warmup and measurement in order, draining each phase before the next."""
    profile = config.load
    durations: tuple[tuple[Phase, float], ...] = (
        ("warmup", profile.warmup_s),
        ("measurement", profile.duration_s),
    )
    rate = profile.target_rps
    if rate is not None:
        # The first slot beyond the record limit must be outside each phase.
        first_excess_slot = MAX_RECORDS_PER_PHASE / rate
        for name, duration in durations:
            if first_excess_slot < duration:
                raise ConfigError(
                    f"{name} exceeds {MAX_RECORDS_PER_PHASE} open-loop slots"
                )

    started_at_utc = datetime.now(UTC)
    loop = asyncio.get_running_loop()
    records: list[RequestRecord] = []
    starts: dict[Phase, float] = {}
    partial_reason: PartialReason | None = None
    for name, duration in durations:
        if duration == 0:
            continue
        start = starts[name] = loop.time()
        phase = _Phase(config, complete, name, start, duration, records)
        try:
            if rate is not None:
                await phase.open_loop(rate)
            elif await phase.closed_loop():
                partial_reason = "record_limit"
        except asyncio.CancelledError:
            partial_reason = "interrupted"
        if partial_reason is not None:
            break

    return RunTrace(
        mode=profile.mode,
        started_at_utc=started_at_utc,
        warmup_s=profile.warmup_s,
        duration_s=profile.duration_s,
        warmup_started_at=starts.get("warmup"),
        measurement_started_at=starts.get("measurement"),
        records=tuple(records),
        partial_reason=partial_reason,
    )


@dataclass
class _Phase:
    config: BenchConfig
    complete: Complete
    name: Phase
    start: float
    duration: float
    records: list[RequestRecord]
    loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.get_running_loop)

    async def open_loop(self, rate: float) -> None:
        end = self.start + self.duration
        pending: dict[int, tuple[int, float]] = {}
        workload = self.config.workload
        prompt_rng = _prompt_rng(workload.seed, self.name)
        owner = asyncio.current_task()
        assert owner is not None
        initial_cancellations = owner.cancelling()

        async def dispatch(index: int, window_end: float) -> None:
            prompt_id, scheduled_at = pending[index]
            try:
                started_at = self.loop.time()
                outcome: Attempt | DropStatus
                if owner.cancelling() > initial_cancellations:
                    outcome = Attempt(None, started_at, "cancelled")
                elif started_at >= window_end:
                    outcome = "dropped_scheduler"
                else:
                    outcome = await self.attempt(prompt_id, started_at)
                self.records.append(
                    RequestRecord(
                        self.name, index, prompt_id, outcome, scheduled_at=scheduled_at
                    )
                )
            finally:
                del pending[index]

        try:
            async with asyncio.TaskGroup() as group:
                for index in range(MAX_RECORDS_PER_PHASE):
                    offset = index / rate
                    if offset >= self.duration:
                        break
                    scheduled_at = self.start + offset
                    prompt_id = prompt_rng.randrange(len(workload.prompts))
                    await self.sleep_until(scheduled_at)
                    window_end = min(self.start + (index + 1) / rate, end)
                    if self.loop.time() >= window_end:
                        self.records.append(
                            RequestRecord(
                                self.name,
                                index,
                                prompt_id,
                                "dropped_scheduler",
                                scheduled_at=scheduled_at,
                            )
                        )
                        await asyncio.sleep(0)
                    elif len(pending) >= self.config.load.max_in_flight:
                        self.records.append(
                            RequestRecord(
                                self.name,
                                index,
                                prompt_id,
                                "dropped_capacity",
                                scheduled_at=scheduled_at,
                            )
                        )
                    else:
                        pending[index] = (prompt_id, scheduled_at)
                        group.create_task(dispatch(index, window_end))
                await self.sleep_until(end)
        finally:
            # A task cancelled before its coroutine starts cannot record its admission.
            for index, (prompt_id, scheduled_at) in pending.items():
                self.records.append(
                    RequestRecord(
                        self.name,
                        index,
                        prompt_id,
                        Attempt(None, self.loop.time(), "cancelled"),
                        scheduled_at=scheduled_at,
                    )
                )

    async def closed_loop(self) -> bool:
        end = self.start + self.duration
        profile = self.config.load
        assert profile.concurrency is not None and profile.think_time_s is not None
        workload = self.config.workload
        think_time = profile.think_time_s
        stopped = asyncio.Event()
        admitted = 0
        owner = asyncio.current_task()
        assert owner is not None
        initial_cancellations = owner.cancelling()

        async def worker(client_id: int) -> None:
            nonlocal admitted
            prompt_rng = _prompt_rng(workload.seed, self.name, client_id)
            index = 0
            while not stopped.is_set() and owner.cancelling() == initial_cancellations:
                prompt_id = prompt_rng.randrange(len(workload.prompts))
                started_at = self.loop.time()
                if started_at >= end:
                    return
                if admitted == MAX_RECORDS_PER_PHASE:
                    stopped.set()
                    return
                admitted += 1
                attempt = await self.attempt(prompt_id, started_at)
                self.records.append(
                    RequestRecord(
                        self.name, index, prompt_id, attempt, client_id=client_id
                    )
                )
                if attempt.status == "cancelled":
                    return
                index += 1
                if think_time:
                    await self.sleep_until(
                        min(self.loop.time() + think_time, end), stopped
                    )
                else:
                    await asyncio.sleep(0)

        async with asyncio.TaskGroup() as group:
            for client_id in range(profile.concurrency):
                group.create_task(worker(client_id))
        return stopped.is_set()

    async def sleep_until(
        self, when: float, stopped: asyncio.Event | None = None
    ) -> None:
        while (remaining := when - self.loop.time()) > 0:
            if stopped is None:
                await asyncio.sleep(remaining)
            elif stopped.is_set():
                return
            else:
                try:
                    async with asyncio.timeout_at(when):
                        await stopped.wait()
                except TimeoutError:
                    continue
                return

    async def attempt(self, prompt_id: int, started_at: float) -> Attempt:
        try:
            return await self.complete(
                self.config.workload.prompts[prompt_id],
                started_at + self.config.load.timeout_s,
                started_at,
            )
        except AttemptCancelled as cancellation:
            return cancellation.attempt
        except asyncio.CancelledError:
            return Attempt(started_at, self.loop.time(), "cancelled")


def _prompt_rng(seed: int, phase: Phase, client_id: int | None = None) -> random.Random:
    key = f"{seed}:{phase}" if client_id is None else f"{seed}:{phase}:{client_id}"
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()))
