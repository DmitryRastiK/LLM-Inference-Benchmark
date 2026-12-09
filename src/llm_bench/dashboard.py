"""Compare saved benchmark and TensorBoard runs in Streamlit."""

import subprocess
import sys
from pathlib import Path

import streamlit as st
from tensorboard.backend.event_processing.event_accumulator import (  # type: ignore[import-untyped]
    EventAccumulator,
)

from llm_bench.report import ReportError, ReportRun, build_charts, read_run

_METRICS = (
    ("latency_s.p50", "Задержка p50, с"),
    ("latency_s.p95", "Задержка p95, с"),
    ("latency_s.p99", "Задержка p99, с"),
    ("ttft_s.p95", "TTFT p95, с"),
    ("tpot_s.p95", "TPOT p95, с"),
    ("generated_tokens_per_s", "Токенов/с"),
    ("successful_rps", "Успешные запросы/с"),
    ("error_rate", "Доля ошибок"),
    ("counts.dropped_capacity", "Пропуски по лимиту"),
    ("counts.dropped_scheduler", "Пропуски планировщика"),
)


def run_dashboard(root: Path) -> int:
    return subprocess.call(
        (
            sys.executable,
            "-m",
            "streamlit",
            "run",
            __file__,
            "--server.address=127.0.0.1",
            "--browser.gatherUsageStats=false",
            "--",
            str(root.resolve()),
        )
    )


def main(root: Path) -> None:
    st.set_page_config(page_title="LLM Inference Benchmark", layout="wide")
    st.title("Сравнение прогонов")
    runs = []
    invalid = 0
    for manifest in root.rglob("manifest.json"):
        try:
            runs.append(read_run(manifest.parent))
        except ReportError:
            invalid += 1
    if invalid:
        st.warning(f"Каталогов с недоступными результатами — {invalid}.")
    if not runs:
        st.warning(f"В каталоге {root} нет сохранённых прогонов.")
        return

    runs.sort(key=lambda run: str(run.manifest.get("started_at_utc")), reverse=True)
    by_label = {_label(run): run for run in runs}
    labels = list(by_label)
    selected = st.multiselect("Прогоны", labels, default=labels[:4])
    if not selected:
        return
    chosen = [by_label[label] for label in selected]

    st.dataframe([_row(run) for run in chosen], hide_index=True)
    environments = sorted(
        {str(run.target.get("compute") or "unknown") for run in chosen}
    )
    for environment in environments:
        st.subheader({"cpu": "CPU", "gpu": "GPU"}.get(environment, "Неизвестная среда"))
        group = [
            run
            for run in chosen
            if str(run.target.get("compute") or "unknown") == environment
        ]
        try:
            for figure in build_charts(group):
                st.plotly_chart(figure)
        except ReportError as error:
            st.warning(str(error))


def _label(run: ReportRun) -> str:
    fields = (
        *[run.target.get(key) for key in ("backend", "model", "quantization")],
        run.directory.name,
    )
    return " · ".join(str(value) for value in fields if value)


def _row(run: ReportRun) -> dict[str, object]:
    from_events: dict[str, float] = {}
    events = run.directory / "events.out.tfevents"
    if events.is_file():
        try:
            accumulator = EventAccumulator(str(events), size_guidance={"scalars": 1})
            accumulator.Reload()
            available = set(accumulator.Tags()["scalars"])
            from_events = {
                name: accumulator.Scalars(name)[-1].value
                for name, _ in _METRICS
                if name in available
            }
        except (OSError, ValueError, IndexError):
            pass

    row = {
        "Прогон": _label(run),
        "Статус": run.manifest.get("status"),
        "Режим": run.load.get("mode"),
        "Клиенты": run.load.get("concurrency"),
        "Целевой RPS": run.load.get("target_rps"),
        "Источник метрик": "TensorBoard" if from_events else "summary.json",
    }
    for name, title in _METRICS:
        section, _, key = name.rpartition(".")
        if section == "counts":
            counts = run.result.get("counts")
            fallback = counts.get(key) if isinstance(counts, dict) else None
        else:
            fallback = run.metric(key, section)
        row[title] = from_events.get(name, fallback)
    return row


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs"))
