"""Build an offline benchmark report from local schema-versioned artifacts."""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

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
class _Run:
    manifest: Document
    result: Document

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
    groups: dict[str, list[_Run]] = {name: [] for name in _GROUPS}
    destination = output.resolve()
    for folder in run_dirs:
        for artifact in ("manifest.json", "summary.json", "requests.jsonl"):
            if destination == (folder / artifact).resolve():
                raise ReportError(f"Выходной файл совпадает с артефактом {artifact}")
        manifest = _read(folder / "manifest.json", _METADATA)
        summary_path = folder / "summary.json"
        result = _read(
            summary_path,
            (*_SAMPLES, "counts", "warmup_counts", "by_prompt", "finish_reasons"),
        )
        _validate_measurements(result, summary_path)
        compute = _object(manifest, "target").get("compute")
        group = (
            compute if isinstance(compute, str) and compute in _GROUPS else "unknown"
        )
        groups[group].append(_Run(manifest, result))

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
        sample = _object(data, section)
        count(sample.get("n"), f"{section}.n")
        if section in {"latency_s", "ttft_s"}:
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


def _render(groups: dict[str, list[_Run]]) -> str:
    links = "".join(
        f'<a href="#{key}">{_GROUPS[key]}</a>' for key, runs in groups.items() if runs
    )
    sections = "".join(_group(key, runs) for key, runs in groups.items() if runs)
    return (
        '<!doctype html><html lang="ru"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Отчёт бенчмарка</title>"
        f"<style>{_CSS}</style></head><body><main><h1>Отчёт бенчмарка</h1>"
        "<p>Группы CPU, GPU и неизвестной среды сравниваются отдельно. "
        "«—» означает, что значение отсутствует.</p>"
        f'<nav aria-label="Группы оборудования">{links}</nav>{sections}</main></body></html>'
    )


def _group(key: str, runs: Sequence[_Run]) -> str:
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
        ranks = ("p50", "p95", "p99") if field in {"latency_s", "ttft_s"} else ("p50",)
        rows.extend(
            (
                f"{label} {rank}" + (", с" if len(ranks) > 1 else ""),
                [_display(run.metric(rank, field)) for run in runs],
                False,
            )
            for rank in ranks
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
        "<h3>Графики</h3><p>Шкала каждого графика идёт от нуля до максимума в группе.</p>"
        f'<div class="charts">{charts}</div>'
        "<details open><summary>Условия прогонов</summary>"
        f"{_table(['Параметр', *labels], metadata, 'Условия прогонов')}</details>"
        f'<h3>Состав нагрузки</h3><div class="details">{details}</div></section>'
    )


def _run_notes(label: str, run: _Run) -> str:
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
    section: str, field: str, title: str, labels: Sequence[str], runs: Sequence[_Run]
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


def _details(label: str, run: _Run) -> str:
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
