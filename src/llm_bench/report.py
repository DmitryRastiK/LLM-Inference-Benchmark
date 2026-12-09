"""Build an offline benchmark report from local schema-versioned artifacts."""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import plotly.graph_objects as go  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from plotly.offline import get_plotlyjs  # type: ignore[import-untyped]
from plotly.subplots import make_subplots  # type: ignore[import-untyped]

from llm_bench.storage import SCHEMA_VERSION

type Document = dict[str, object]

_GROUPS = {"cpu": "CPU", "gpu": "GPU", "unknown": "Неизвестная среда"}
_STATUS = {
    "complete": "Завершён",
    "partial": "Частичный прогон",
    "no_success": "Без успешных измерений",
}
_REASONS = {
    "interrupted": "Прерван пользователем",
    "record_limit": "Достигнут лимит записей",
}
_COUNTS = {
    "ok": "Успешно",
    "error": "Ошибки",
    "timeout": "Таймауты",
    "cancelled": "Отмены",
    "dropped_capacity": "Пропущено по лимиту",
    "dropped_scheduler": "Пропущено планировщиком",
}
_METADATA = {
    "target": {
        "server_hardware": "Оборудование сервера",
        "server_os": "ОС сервера",
        "network": "Сеть",
        "backend": "Backend",
        "backend_version": "Версия backend",
        "model": "Модель",
        "endpoint": "API",
        "model_revision": "Ревизия модели",
        "weights_digest": "Хеш весов",
        "model_format": "Формат модели",
        "quantization": "Квантизация",
        "chat_template": "Шаблон чата",
        "runtime_settings": "Настройки рантайма",
        "generation_defaults": "Параметры генерации сервера",
    },
    "client": {
        "platform": "Платформа клиента",
        "architecture": "Архитектура клиента",
        "os": "ОС клиента",
        "python_version": "Python",
    },
    "load": {
        "mode": "Режим нагрузки",
        "arrival": "Распределение интервалов",
        "duration_s": "Период измерения, с",
        "warmup_s": "Прогрев, с",
        "timeout_s": "Таймаут, с",
        "max_in_flight": "Лимит активных запросов",
        "target_rps": "Целевой RPS",
        "concurrency": "Клиенты",
        "think_time_s": "Think time, с",
    },
    "generation": {
        "stream": "Streaming",
        "include_usage": "Запрос usage",
        "max_tokens": "Лимит токенов",
        "temperature": "Температура",
    },
    "workload": {
        "seed": "Seed",
        "dataset": "Набор запросов",
        "fingerprint": "Версия набора запросов",
        "prompt_count": "Число промптов",
        "prompts_sha256": "SHA-256 промптов",
    },
}
_RATES = {
    "completed_rps": "Completed RPS",
    "successful_rps": "Successful RPS",
    "offered_rps": "Offered RPS",
    "generated_tokens_per_s": "Токенов/с",
    "error_rate": "Доля ошибок",
    "timeout_rate": "Доля таймаутов",
    "usage_coverage": "Покрытие usage",
    "measurement_duration_s": "Измерение с хвостом, с",
    "drain_s": "Хвост, с",
}
_PERCENTAGES = {"error_rate", "timeout_rate", "usage_coverage"}
_SAMPLES = {
    "latency_s": "Задержка",
    "ttft_s": "TTFT",
    "tpot_s": "TPOT",
    "prompt_tokens": "Входные токены",
    "completion_tokens": "Выходные токены",
}
_CHARTS = (
    ("latency_s", "p95", "Задержка p95, с"),
    ("ttft_s", "p95", "TTFT p95, с"),
    ("", "completed_rps", "Completed RPS"),
    ("", "successful_rps", "Successful RPS"),
    ("", "generated_tokens_per_s", "Токенов/с"),
)
_MISSING = '<span class="missing">—</span>'
_UNKNOWN = '<span class="missing">неизвестно</span>'
_CSS = """
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #142535; background: #f3f6f9; }
body { margin: 0; }
main { max-width: 1160px; margin: auto; padding: clamp(1rem, 4vw, 2.75rem); }
h1, h2, h3 { line-height: 1.2; margin: 0 0 .65rem; }
h1 { font-size: clamp(1.8rem, 5vw, 2.8rem); }
p { margin: .4rem 0 1rem; color: #405466; }
nav { display: flex; flex-wrap: wrap; gap: .6rem; margin: 1rem 0 1.5rem; }
a { color: #075e79; }
nav a { padding: .35rem .75rem; background: #e3eff4; border-radius: .35rem; }
section { background: white; border: 1px solid #dce5eb; border-radius: .65rem;
  padding: clamp(.85rem, 3vw, 1.55rem); margin: 1rem 0; min-width: 0; }
.table-wrap { overflow: auto; margin: .65rem 0 1.25rem; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: .42rem .65rem; border-bottom: 1px solid #e3ebf1; text-align: left;
  vertical-align: top; overflow-wrap: anywhere; }
th { min-width: 8rem; }
thead { background: #eaf1f6; }
tbody tr:nth-child(even) { background: #f7fafb; }
.different { background: #fff1cc; color: #624100; }
.missing { color: #536879; }
.notice { border-left: .24rem solid #9a5f00; padding: .35rem .7rem; background: #fff6df; color: #5c3e06; }
ul.notice { padding-inline-start: 1.55rem; }
.charts, .details { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 17rem), 1fr)); gap: .75rem; }
figure, article { margin: 0; padding: .8rem; border: 1px solid #dde6ec; border-radius: .5rem; min-width: 0; }
figcaption, summary { font-weight: 650; }
.chart-row { margin-top: .65rem; }
.chart-value { display: flex; gap: .7rem; justify-content: space-between; overflow-wrap: anywhere; }
.track { display: block; height: .45rem; margin-top: .25rem; background: #e3eef3; border-radius: .35rem; }
.bar { display: block; height: 100%; width: var(--bar); background: #087590; border-radius: inherit; }
details { margin-top: 1rem; }
summary { cursor: pointer; margin-bottom: .4rem; }
code { overflow-wrap: anywhere; }
ol, ul { margin-top: .4rem; padding-left: 1.3rem; }
"""


class ReportError(ValueError):
    """Invalid or unsupported local run artifacts."""


@dataclass(frozen=True)
class ReportRun:
    directory: Path
    manifest: Document
    result: Document

    @property
    def target(self) -> Document:
        return _object(self.manifest, "target")

    @property
    def load(self) -> Document:
        return _object(self.manifest, "load")

    def metric(self, key: str, section: str = "") -> object:
        if self.manifest.get("status") == "partial" or self.result.get(
            "partial_reason"
        ):
            return None
        values = _object(self.result, section) if section else self.result
        return values.get(key)


def write_report(run_dirs: Sequence[Path], output: Path) -> None:
    """Write a standalone HTML comparison without contacting MLflow."""
    if not run_dirs:
        raise ReportError("Укажите хотя бы один каталог прогона")
    groups: dict[str, list[ReportRun]] = {name: [] for name in _GROUPS}
    destination = output.resolve()
    for folder in run_dirs:
        for artifact in (
            "manifest.json",
            "summary.json",
            "requests.jsonl",
            "requests.parquet",
            "system.parquet",
            "events.out.tfevents",
        ):
            if destination == (folder / artifact).resolve():
                raise ReportError(f"Выходной файл совпадает с артефактом {artifact}")
        run = read_run(folder)
        compute = run.target.get("compute")
        group = (
            compute if isinstance(compute, str) and compute in _GROUPS else "unknown"
        )
        groups[group].append(run)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(_render(groups))
            except UnicodeEncodeError:
                raise ReportError(
                    "Данные прогона содержат некорректный Unicode"
                ) from None
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_run(folder: Path) -> ReportRun:
    manifest = _read(folder / "manifest.json", _METADATA)
    summary_path = folder / "summary.json"
    result = _read(
        summary_path,
        (
            "latency_s",
            "ttft_s",
            "prompt_tokens",
            "completion_tokens",
            "counts",
            "warmup_counts",
            "by_prompt",
            "finish_reasons",
        ),
    )
    _validate_measurements(result, summary_path)
    return ReportRun(folder, manifest, result)


def _read(path: Path, sections: Iterable[str]) -> Document:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError, RecursionError):
        raise ReportError(f"Не удалось прочитать {path}") from None
    if not isinstance(value, dict):
        raise ReportError(f"{path}: ожидался JSON-объект")
    version = value.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ReportError(
            f"{path}: неподдерживаемый schema_version, ожидается {SCHEMA_VERSION}"
        )
    for section in sections:
        if not isinstance(value.get(section), dict):
            raise ReportError(f"{path}: {section} должен быть JSON-объектом")
    return value


def _object(data: Document, key: str) -> Document:
    value = data.get(key)
    return value if isinstance(value, dict) else {}


def _validate_measurements(data: Document, path: Path) -> None:
    def count(value: object, field: str) -> None:
        if type(value) is not int or value < 0:
            raise ReportError(
                f"{path}: {field} должен быть целым неотрицательным числом"
            )

    def measurement(value: object, field: str) -> None:
        if value is None:
            return
        number = _number(value)
        if number is None or (field in _PERCENTAGES and number > 1):
            raise ReportError(f"{path}: недопустимое значение {field}")

    for field in _RATES:
        measurement(data.get(field), field)
    for section in ("counts", "warmup_counts"):
        for status in _COUNTS:
            count(_object(data, section).get(status), f"{section}.{status}")
    for section in _SAMPLES:
        if section == "tpot_s" and section not in data:
            continue
        sample = _object(data, section)
        count(sample.get("n"), f"{section}.n")
        if section in {"latency_s", "ttft_s", "tpot_s"}:
            for rank in ("p50", "p95", "p99"):
                measurement(sample.get(rank), f"{section}.{rank}")
        elif sample.get("p50") is not None:
            count(sample["p50"], f"{section}.p50")
    for prompt in _object(data, "by_prompt").values():
        if not isinstance(prompt, dict):
            raise ReportError(f"{path}: by_prompt содержит недопустимую запись")
        for field in ("accepted", "successful"):
            count(prompt.get(field), f"by_prompt.{field}")
    for value in _object(data, "finish_reasons").values():
        count(value, "finish_reasons")


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if isfinite(number) and number >= 0 else None


def _display(
    value: object,
    *,
    missing: str = _MISSING,
    percent: bool = False,
    precise: bool = False,
) -> str:
    if percent:
        number = _number(value)
        if number is None or number > 1:
            return missing
        shown = f"{number:.1%}"
        if shown == "0.0%" and number > 0:
            return "&lt;0.1%"
        if shown == "100.0%" and number < 1:
            return "&gt;99.9%"
        return shown.replace(".0%", "%")
    if isinstance(value, str) and value.strip():
        return escape(value)
    if type(value) is bool:
        return "да" if value else "нет"
    if type(value) is int:
        return str(value)
    if isinstance(value, float) and isfinite(value):
        return str(value) if precise else f"{value:.4g}"
    return missing


def _table(
    headers: Sequence[str],
    rows: Iterable[tuple[str, Iterable[str], bool]],
    caption: str,
) -> str:
    head = "".join(f'<th scope="col">{header}</th>' for header in headers)
    contents = []
    for label, cells, different in rows:
        marked = ' class="different"' if different else ""
        body = "".join(f"<td>{cell}</td>" for cell in cells)
        contents.append(f'<tr><th{marked} scope="row">{escape(label)}</th>{body}</tr>')
    return (
        f'<div class="table-wrap"><table aria-label="{escape(caption)}">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(contents)}</tbody></table></div>"
    )


def _render(groups: dict[str, list[ReportRun]]) -> str:
    links = "".join(
        f'<a href="#{key}">{_GROUPS[key]}</a>' for key, runs in groups.items() if runs
    )
    figures = {key: build_charts(runs) for key, runs in groups.items() if runs}
    sections = "".join(
        _group(key, runs, figures[key]) for key, runs in groups.items() if runs
    )
    plotly = f"<script>{get_plotlyjs()}</script>" if any(figures.values()) else ""
    return (
        '<!doctype html><html lang="ru"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Отчёт бенчмарка</title>"
        f"<style>{_CSS}</style>{plotly}</head><body><main><h1>Отчёт бенчмарка</h1>"
        "<p>Группы CPU, GPU и неизвестной среды сравниваются отдельно. "
        "«—» означает, что значение отсутствует.</p>"
        f'<nav aria-label="Группы оборудования">{links}</nav>{sections}</main></body></html>'
    )


def _group(key: str, runs: Sequence[ReportRun], figures: Sequence[go.Figure]) -> str:
    labels = [f"Прогон {number}" for number in range(1, len(runs) + 1)]
    comparison = []
    metadata = []
    for section, fields in _METADATA.items():
        for field, label in fields.items():
            cells = [
                _display(
                    _object(run.manifest, section).get(field),
                    missing=_UNKNOWN,
                    precise=True,
                )
                for run in runs
            ]
            if field in {"target_rps", "concurrency", "think_time_s"} and all(
                cell == _UNKNOWN for cell in cells
            ):
                continue
            metadata.append((label, cells, len(set(cells)) > 1))
    if any(different for _, _, different in metadata):
        comparison.append(
            '<p class="notice">Выделенные строки показывают, где условия отличаются.</p>'
        )
    if len({_display(_object(run.manifest, "load").get("mode")) for run in runs}) > 1:
        comparison.append(
            '<p class="notice">Режимы нагрузки различаются. Сравнение зависит от профиля нагрузки.</p>'
        )
    if key == "unknown" or any(
        _UNKNOWN in cells
        for label, cells, _ in metadata
        if label in {"Оборудование сервера", "Сеть"}
    ):
        comparison.append(
            '<p class="notice">Часть сведений об оборудовании или сети неизвестна.</p>'
        )

    rows: list[tuple[str, Iterable[str], bool]] = [
        (
            label,
            [
                _display(run.metric(field), percent=field in _PERCENTAGES)
                for run in runs
            ],
            False,
        )
        for field, label in _RATES.items()
    ]
    for field, label in _SAMPLES.items():
        rows.append(
            (
                label,
                [
                    f"N = {_display(_object(run.result, field).get('n'))}"
                    for run in runs
                ],
                False,
            )
        )
        ranks = (
            ("p50", "p95", "p99")
            if field in {"latency_s", "ttft_s", "tpot_s"}
            else ("p50",)
        )
        rows.extend(
            (
                f"{label} {rank}" + (", с" if len(ranks) > 1 else ""),
                [_display(run.metric(rank, field)) for run in runs],
                False,
            )
            for rank in ranks
        )

    interactive = "".join(
        f'<div role="group" aria-label="{escape(str(figure.layout.title.text))}">'
        f"{figure.to_html(full_html=False, include_plotlyjs=False)}</div>"
        for figure in figures
    )
    warnings = "".join(
        _run_notes(label, run) for label, run in zip(labels, runs, strict=True)
    )
    charts = "".join(
        _chart(section, field, label, labels, runs) for section, field, label in _CHARTS
    )
    details = "".join(
        _details(label, run) for label, run in zip(labels, runs, strict=True)
    )
    return (
        f'<section id="{key}"><h2>{_GROUPS[key]}</h2>'
        f"{''.join(comparison)}{warnings}<h3>Измерения</h3>"
        f"{_table(['Метрика', *labels], rows, 'Измерения')}"
        "<h3>Графики</h3><p>На линейных графиках показана медиана повторов на каждом уровне нагрузки.</p>"
        f'<div class="charts">{charts}</div>{interactive}'
        "<details open><summary>Условия прогонов</summary>"
        f"{_table(['Параметр', *labels], metadata, 'Условия прогонов')}</details>"
        f'<h3>Состав нагрузки</h3><div class="details">{details}</div></section>'
    )


def _load_curves(
    runs: Sequence[ReportRun], mode: str, x_key: str
) -> list[list[tuple[float, ReportRun]]]:
    groups: dict[str, list[tuple[float, ReportRun]]] = {}
    for run in runs:
        x = _number(run.load.get(x_key))
        if run.load.get("mode") != mode or x is None:
            continue
        ignored = {x_key, "duration_s"}
        if mode == "closed-loop":
            ignored.add("max_in_flight")
        condition = {
            field: _object(run.manifest, field)
            for field in ("target", "workload", "generation")
        }
        condition["load"] = {
            key: value for key, value in run.load.items() if key not in ignored
        }
        group = json.dumps(condition, sort_keys=True)
        groups.setdefault(group, []).append((x, run))
    return [sorted(points, key=lambda point: point[0]) for points in groups.values()]


def _ttft_samples(run: ReportRun) -> list[float]:
    if run.manifest.get("status") != "complete" or run.result.get("partial_reason"):
        return []
    parquet = run.directory / "requests.parquet"
    legacy = run.directory / "requests.jsonl"
    columns = ["phase", "status", "ttft_s"]
    try:
        if parquet.is_file():
            rows = pq.ParquetFile(parquet).iter_batches(columns=columns)
            return [
                value
                for batch in rows
                for row in batch.to_pylist()
                if (value := _valid_ttft(row)) is not None
            ]
        if legacy.is_file():
            with legacy.open(encoding="utf-8") as stream:
                return [
                    value
                    for line in stream
                    if (value := _valid_ttft(json.loads(line))) is not None
                ]
    except (OSError, ValueError, RecursionError):
        raise ReportError(f"Не удалось прочитать замеры в {run.directory}") from None
    return []


def _valid_ttft(row: object) -> float | None:
    if (
        isinstance(row, dict)
        and row.get("phase") == "measurement"
        and row.get("status") == "ok"
    ):
        return _number(row.get("ttft_s"))
    return None


def build_charts(runs: Sequence[ReportRun]) -> list[go.Figure]:
    figures = []
    latency = go.Figure()
    throughput = make_subplots(specs=[[{"secondary_y": True}]])
    hist = go.Figure()

    labels = {
        str(run.directory): (
            f"Прогон {index} · "
            + " · ".join(
                escape(str(value))
                for field in ("backend", "model", "quantization")
                if isinstance(value := run.target.get(field), str)
            )
        )
        for index, run in enumerate(runs, 1)
    }
    for points in _load_curves(runs, "open-loop", "target_rps"):
        name = labels[str(points[0][1].directory)]
        for rank in ("p50", "p95", "p99"):
            _add_curve(latency, points, f"{name} · {rank}", rank, section="latency_s")
    if latency.data:
        latency.update_layout(
            title="Задержка от интенсивности нагрузки",
            xaxis_title="Целевой RPS",
            yaxis_title="Задержка, с",
        )
        figures.append(latency)

    for points in _load_curves(runs, "closed-loop", "concurrency"):
        name = labels[str(points[0][1].directory)]
        _add_curve(
            throughput,
            points,
            f"{name} · запросы/с",
            "successful_rps",
            secondary_y=False,
        )
        _add_curve(
            throughput,
            points,
            f"{name} · токены/с",
            "generated_tokens_per_s",
            secondary_y=True,
        )
    if throughput.data:
        throughput.update_layout(
            title="Пропускная способность от числа клиентов",
            xaxis_title="Виртуальные клиенты",
        )
        throughput.update_yaxes(title_text="Успешные запросы/с", secondary_y=False)
        throughput.update_yaxes(title_text="Выходные токены/с", secondary_y=True)
        figures.append(throughput)

    distributions = [
        (labels[str(run.directory)], samples)
        for run in runs
        if (samples := _ttft_samples(run))
    ]
    if distributions:
        lower = min(min(samples) for _, samples in distributions)
        upper = max(max(samples) for _, samples in distributions)
        edges = np.linspace(lower, upper if upper > lower else lower + 0.001, 25)
        for name, samples in distributions:
            counts, _ = np.histogram(samples, bins=edges)
            hist.add_trace(
                go.Bar(
                    name=f"{name} · N = {len(samples)}",
                    x=((edges[1:] + edges[:-1]) / 2).tolist(),
                    y=(counts / len(samples) * 100).tolist(),
                    width=np.diff(edges).tolist(),
                    opacity=0.55,
                )
            )
        hist.update_layout(
            title="Распределение TTFT",
            barmode="overlay",
            xaxis_title="TTFT, с",
            yaxis_title="Доля ответов, %",
        )
        figures.append(hist)
    for figure in figures:
        figure.update_layout(
            template="plotly_white",
            margin=dict(l=60, r=60, b=55, t=55),
            legend=dict(orientation="h", y=-0.2),
        )
    return figures


def _add_curve(
    figure: go.Figure,
    points: Sequence[tuple[float, ReportRun]],
    name: str,
    metric: str,
    *,
    section: str = "",
    secondary_y: bool | None = None,
) -> None:
    by_load: dict[float, list[float]] = {}
    durations: dict[float, set[float]] = {}
    for load, run in points:
        if (value := _number(run.metric(metric, section))) is not None:
            by_load.setdefault(load, []).append(value)
            if (duration := _number(run.load.get("duration_s"))) is not None:
                durations.setdefault(load, set()).add(duration)
    if by_load:
        trace = go.Scatter(
            name=name,
            x=list(by_load),
            y=[float(np.median(values)) for values in by_load.values()],
            customdata=[
                (
                    len(values),
                    ", ".join(f"{n:g}" for n in sorted(durations.get(load, ()))) or "—",
                )
                for load, values in by_load.items()
            ],
            hovertemplate="Нагрузка %{x}<br>%{y:.4g}<br>Прогонов %{customdata[0]}"
            "<br>Длительность, с: %{customdata[1]}",
            mode="lines+markers",
        )
        if secondary_y is None:
            figure.add_trace(trace)
        else:
            figure.add_trace(trace, row=1, col=1, secondary_y=secondary_y)


def _run_notes(label: str, run: ReportRun) -> str:
    status = _STATUS.get(str(run.manifest.get("status")), "Статус неизвестен")
    reason = _REASONS.get(
        str(run.manifest.get("partial_reason") or run.result.get("partial_reason"))
    )
    notes = [reason] if reason else []
    if run.manifest.get("demo") is True:
        notes.append("Демонстрационный прогон")
    if _object(run.manifest, "load").get("warmup_s") == 0:
        notes.append("Без прогрева")
    if (
        run.result.get("warmup_residual_load_unknown") is True
        or (_number(_object(run.result, "warmup_counts").get("timeout")) or 0) > 0
    ):
        notes.append(
            "После таймаута прогрева остаточная нагрузка на сервере неизвестна"
        )

    for section in ("ttft_s", "latency_s"):
        n = _object(run.result, section).get("n")
        if type(n) is not int or n <= 0:
            continue
        for rank, limit in (("p95", 100), ("p99", 500)):
            if n < limit and _number(run.metric(rank, section)) is not None:
                notes.append(
                    f"Малая выборка — {_SAMPLES[section]} {rank} (N = {n}, {rank} при N < {limit})"
                )
    warnings = ""
    if notes:
        warnings = (
            '<ul class="notice">'
            + "".join(f"<li>{escape(note)}</li>" for note in notes)
            + "</ul>"
        )
    return (
        f"<p><strong>{label}</strong> <code>{_display(run.manifest.get('run_id'))}</code> "
        f"· {_display(run.manifest.get('started_at_utc'))} · {status}</p>{warnings}"
    )


def _chart(
    section: str,
    field: str,
    title: str,
    labels: Sequence[str],
    runs: Sequence[ReportRun],
) -> str:
    values = [_number(run.metric(field, section)) for run in runs]
    largest = max((value for value in values if value is not None), default=0)
    bars = []
    for label, value in zip(labels, values, strict=True):
        bar = ""
        if value is not None:
            width = 100 * (value / largest) if largest else 0
            bar = f'<span class="track" aria-hidden="true"><span class="bar" style="--bar:{width:.4g}%"></span></span>'
        bars.append(
            f'<div class="chart-row"><div class="chart-value"><span>{label}</span>'
            f"<strong>{_display(value)}</strong></div>{bar}</div>"
        )
    return f"<figure><figcaption>{escape(title)}</figcaption>{''.join(bars)}</figure>"


def _details(label: str, run: ReportRun) -> str:
    counts = _object(run.result, "counts")
    warmup = _object(run.result, "warmup_counts")
    totals = [
        (text, (_display(counts.get(key)), _display(warmup.get(key))), False)
        for key, text in _COUNTS.items()
    ]
    prompts = []
    for prompt_id in sorted(
        _object(run.result, "by_prompt"), key=lambda key: (len(key), key)
    ):
        values = _object(_object(run.result, "by_prompt"), prompt_id)
        prompts.append(
            (
                prompt_id,
                (_display(values.get("accepted")), _display(values.get("successful"))),
                False,
            )
        )
    reasons = [
        (reason, (_display(count),), False)
        for reason, count in sorted(_object(run.result, "finish_reasons").items())
    ]
    return (
        f"<article><h3>{label}</h3>"
        f"{_table(['Статус', 'Измерение', 'Прогрев'], totals, 'Статусы запросов')}"
        "<details><summary>Промпты</summary>"
        f"{_table(['ID', 'Принято', 'Успешно'], prompts, 'Промпты') if prompts else '<p>Нет записей.</p>'}</details>"
        "<details><summary>Причины завершения</summary>"
        f"{_table(['Причина', 'Запросы'], reasons, 'Причины завершения') if reasons else '<p>Нет записей.</p>'}</details>"
        "</article>"
    )
