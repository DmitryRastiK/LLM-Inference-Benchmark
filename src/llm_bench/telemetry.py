"""Sample inference-server resources in a background thread."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic

import psutil  # type: ignore[import-untyped]
import pynvml  # type: ignore[import-untyped]


@dataclass(frozen=True)
class SystemSample:
    timestamp: float
    cpu_percent: float | None = None
    rss_bytes: int | None = None
    gpu_percent: float | None = None
    gpu_used_bytes: int | None = None


@contextmanager
def collect_system(
    pid: int | None, gpu_index: int | None, interval_s: float = 1.0
) -> Iterator[list[SystemSample]]:
    samples: list[SystemSample] = []
    if pid is None and gpu_index is None:
        yield samples
        return

    stop = Event()
    thread = Thread(
        target=_collect,
        args=(pid, gpu_index, interval_s, stop, samples),
        name="bench-system",
        daemon=True,
    )
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()


def _collect(
    pid: int | None,
    gpu_index: int | None,
    interval_s: float,
    stop: Event,
    samples: list[SystemSample],
) -> None:
    root = None
    if pid is not None:
        with suppress(psutil.Error):
            root = psutil.Process(pid)
    previous: dict[int, psutil.Process] = {}

    with ExitStack() as devices:
        gpu = None
        if gpu_index is not None:
            with suppress(pynvml.NVMLError):
                pynvml.nvmlInit()
                devices.callback(_close_nvml)
                gpu = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)

        while not stop.is_set():
            start = monotonic()
            cpu_percent = rss_bytes = gpu_percent = gpu_used_bytes = None
            if root is not None:
                with suppress(psutil.Error):
                    processes = [root, *root.children(recursive=True)]
                    active: dict[int, psutil.Process] = {}
                    cpu_values: list[float] = []
                    rss_values: list[int] = []
                    for process in processes:
                        prior = previous.get(process.pid)
                        same_process = prior is not None and prior == process
                        current = (
                            prior if prior is not None and same_process else process
                        )
                        with suppress(psutil.Error):
                            active[process.pid] = current
                            cpu = current.cpu_percent()
                            if same_process:
                                cpu_values.append(cpu)
                            rss_values.append(current.memory_info().rss)
                    previous = active
                    if cpu_values:
                        cpu_percent = sum(cpu_values)
                    if rss_values:
                        rss_bytes = sum(rss_values)
            if gpu is not None:
                with suppress(pynvml.NVMLError):
                    gpu_percent = float(pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu)
                with suppress(pynvml.NVMLError):
                    gpu_used_bytes = int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
            samples.append(
                SystemSample(start, cpu_percent, rss_bytes, gpu_percent, gpu_used_bytes)
            )
            stop.wait(max(0, interval_s - (monotonic() - start)))


def _close_nvml() -> None:
    with suppress(pynvml.NVMLError):
        pynvml.nvmlShutdown()
