import os
from time import sleep

from llm_bench.telemetry import collect_system


def test_collect_process_samples_and_stop_on_exit() -> None:
    with collect_system(os.getpid(), None, 0.01) as samples:
        for _ in range(200):
            if len(samples) >= 2:
                break
            sleep(0.01)

    sample_count = len(samples)
    assert sample_count >= 2
    assert samples[0].rss_bytes > 0
    assert samples[0].cpu_percent is None
    assert samples[1].cpu_percent is not None
    assert samples[1].gpu_percent is None
    sleep(0.03)
    assert len(samples) == sample_count


def test_monitoring_disabled_by_default() -> None:
    with collect_system(None, None) as samples:
        assert samples == []


def test_unavailable_process_stays_unavailable() -> None:
    with collect_system(2**30, None) as samples:
        for _ in range(200):
            if samples:
                break
            sleep(0.01)
    assert samples and samples[0].rss_bytes is None
