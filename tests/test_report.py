import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile

import pytest

from llm_bench.cli import main
from llm_bench.config import load_config
from llm_bench.metrics import (
    Attempt,
    Percentiles,
    RequestRecord,
    RunTrace,
    TokenUsage,
    summarize,
)
from llm_bench.report import ReportError, build_charts, read_run, write_report
from llm_bench.storage import write_run


@pytest.fixture
def saved_run(tmp_path: Path) -> Path:
    (tmp_path / "prompts.txt").write_text("fixture\n", encoding="utf-8")
    settings = tmp_path / "run.toml"
    settings.write_text(
        '[target]\nbase_url = "http://localhost:8080/v1"\nmodel = "fixture-model"\n'
        'compute = "cpu"\nnetwork = "loopback"\nserver_hardware = "CPU fixture"\n'
        'backend = "fixture-runtime"\n[workload]\nprompts_file = "prompts.txt"\n'
        f"[storage]\noutput_dir = {json.dumps(str(tmp_path / 'runs'))}\n",
        encoding="utf-8",
    )
    trace = RunTrace(
        mode="closed-loop",
        started_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
        warmup_s=5,
        duration_s=30,
        warmup_started_at=10,
        measurement_started_at=15,
        records=(
            RequestRecord("warmup", 0, 0, Attempt(10, 13, "timeout")),
            RequestRecord(
                "measurement",
                0,
                0,
                Attempt(
                    15, 16, "ok", 15.5, finish_reason="stop", usage=TokenUsage(0, 10)
                ),
            ),
            RequestRecord(
                "measurement", 1, 1, Attempt(16, 19, "ok", 16.5, finish_reason="length")
            ),
        ),
    )
    summary = replace(
        summarize(trace),
        latency_s=Percentiles(n=499, p50=1, p95=2, p99=3),
        ttft_s=Percentiles(n=99, p50=0.25, p95=0.5, p99=0.75),
    )
    return write_run(load_config(settings, {}), trace, summary)


def change(path: Path, **updates: object) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    document.update(updates)
    path.write_text(json.dumps(document), encoding="utf-8")


def variant(
    source: Path,
    name: str,
    *,
    target: dict[str, str] | None = None,
    mode: str = "closed-loop",
    status: str = "complete",
    demo: bool = False,
) -> Path:
    folder = source.parent / name
    folder.mkdir()
    for filename in ("manifest.json", "summary.json"):
        copyfile(source / filename, folder / filename)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    change(
        folder / "manifest.json",
        target={**manifest["target"], **(target or {})},
        load={**manifest["load"], "mode": mode},
        run_id=name,
        status=status,
        partial_reason="interrupted" if status == "partial" else None,
        demo=demo,
    )
    if status == "partial":
        change(
            folder / "summary.json",
            partial_reason="interrupted",
            completed_rps=None,
            successful_rps=None,
            latency_s={"n": 4, "p50": None, "p95": None, "p99": None},
        )
    return folder


def test_report_groups_hardware_and_marks_differences(
    saved_run: Path, tmp_path: Path
) -> None:
    second = variant(
        saved_run,
        "second-cpu",
        target={"network": "LAN", "server_hardware": "different CPU"},
        mode="open-loop",
    )
    gpu = variant(saved_run, "gpu-run", target={"compute": "gpu"}, demo=True)
    unknown = variant(
        saved_run,
        "unknown-run",
        target={"compute": "unknown", "server_hardware": ""},
        status="partial",
    )
    output = tmp_path / "reports" / "comparison.html"

    write_report([gpu, saved_run, unknown, second], output)

    html = output.read_text(encoding="utf-8")
    cpu_group, tail = html.split('<section id="cpu">')[1].split('<section id="gpu">')
    gpu_group, unknown_group = tail.split('<section id="unknown">')
    assert "second-cpu" in cpu_group
    assert "gpu-run" in gpu_group and "gpu-run" not in cpu_group
    assert "unknown-run" in unknown_group
    for label in ("Сеть", "Оборудование сервера", "Режим нагрузки"):
        assert f'class="different" scope="row">{label}' in cpu_group
    assert "loopback" in cpu_group and "LAN" in cpu_group
    assert "closed-loop" in cpu_group and "open-loop" in cpu_group
    assert "условия отличаются" in cpu_group
    assert "Демонстрационный прогон" in gpu_group
    assert (
        "Частичный прогон" in unknown_group and "Прерван пользователем" in unknown_group
    )
    assert "неизвестно" in unknown_group
    assert '<span class="missing">—</span>' in unknown_group
    assert "<figure" in cpu_group and 'style="--bar:' in cpu_group


def test_report_marks_small_config_differences_without_rounding(
    saved_run: Path, tmp_path: Path
) -> None:
    second = variant(saved_run, "second")
    for folder, temperature in ((saved_run, 0.12341), (second, 0.12342)):
        manifest = folder / "manifest.json"
        generation = json.loads(manifest.read_text(encoding="utf-8"))["generation"]
        change(manifest, generation={**generation, "temperature": temperature})

    output = tmp_path / "comparison.html"
    write_report([saved_run, second], output)

    html = output.read_text(encoding="utf-8")
    assert 'class="different" scope="row">Температура' in html
    assert "<td>0.12341</td><td>0.12342</td>" in html


def test_report_single_run_displays_samples_workload_and_null(
    saved_run: Path, tmp_path: Path
) -> None:
    output = tmp_path / "report.html"
    write_report([saved_run], output)
    html = output.read_text(encoding="utf-8")

    for label in (
        "Покрытие usage",
        "50%",
        "N = 99",
        "N = 499",
        "TTFT p95",
        "TTFT p99",
        "Задержка p99",
        "остаточная нагрузка на сервере неизвестна",
        "Состав нагрузки",
        "Причины завершения",
        "stop",
        "length",
        "Входные токены p50",
        "Выходные токены p50",
        "Принято",
        "Успешно",
        "Токенов/с",
    ):
        assert label in html
    assert "p95 при N &lt; 100" in html
    assert "p99 при N &lt; 500" in html
    assert "Задержка p95 (N = 499)" not in html
    assert "<td>0</td>" in html  # valid zero-token median
    assert '<span class="missing">—</span>' in html
    assert "Plotly.newPlot" in html
    assert (
        "Распределение TTFT" in html
        and "Пропускная способность от числа клиентов" in html
    )
    assert '<script src="https://cdn.plot.ly' not in html
    assert "localhost:8080" not in html


def test_report_escapes_metadata(saved_run: Path, tmp_path: Path) -> None:
    value = '<script>alert("fixture")</script><img src=x onerror=alert(1)>'
    unsafe = variant(saved_run, 'test<"&>', target={"model": value, "network": value})
    change(
        unsafe / "summary.json",
        finish_reasons={value: 2},
        by_prompt={value: {"accepted": 1, "successful": 1}},
    )
    output = tmp_path / "report.html"
    write_report([unsafe], output)
    html = output.read_text(encoding="utf-8")

    assert value not in html
    assert "&lt;script&gt;alert(&quot;fixture&quot;)" in html
    assert "test&lt;&quot;&amp;&gt;" in html
    assert "onerror=alert(1)&gt;" in html


@pytest.mark.parametrize(
    ("filename", "version"),
    [
        ("manifest.json", 2),
        ("summary.json", 2),
        ("summary.json", True),
        ("manifest.json", "1"),
    ],
)
def test_report_rejects_unknown_schema(
    saved_run: Path, tmp_path: Path, filename: str, version: object
) -> None:
    change(saved_run / filename, schema_version=version)
    output = tmp_path / "report.html"
    output.write_text("previous report", encoding="utf-8")

    with pytest.raises(ReportError, match=filename + ".*schema_version"):
        write_report([saved_run], output)

    assert output.read_text(encoding="utf-8") == "previous report"


def test_report_rejects_invalid_json_and_missing_files(
    saved_run: Path, tmp_path: Path
) -> None:
    output = tmp_path / "report.html"
    (saved_run / "summary.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ReportError, match="summary.json"):
        write_report([saved_run], output)
    with pytest.raises(ReportError, match="manifest.json"):
        write_report([tmp_path / "missing"], output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("filename", "field"), [("manifest.json", "target"), ("summary.json", "counts")]
)
def test_report_rejects_invalid_section(
    saved_run: Path, tmp_path: Path, filename: str, field: str
) -> None:
    change(saved_run / filename, **{field: []})
    with pytest.raises(ReportError, match=filename + ".*" + field):
        write_report([saved_run], tmp_path / "report.html")


def test_report_never_overwrites_run_artifacts(saved_run: Path) -> None:
    output = saved_run / "requests.jsonl"
    original = output.read_bytes()
    with pytest.raises(ReportError, match="requests.jsonl"):
        write_report([saved_run], output)
    assert output.read_bytes() == original


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("completed_rps", "ok"),
        ("latency_s", {"n": "50", "p95": 0.2}),
        ("by_prompt", {"0": []}),
        ("usage_coverage", 1.1),
    ],
)
def test_report_rejects_malformed_measurements(
    saved_run: Path, tmp_path: Path, field: str, value: object
) -> None:
    change(saved_run / "summary.json", **{field: value})
    with pytest.raises(ReportError, match="summary.json.*" + field):
        write_report([saved_run], tmp_path / "report.html")


def test_report_preserves_inexact_percentage_endpoints(
    saved_run: Path, tmp_path: Path
) -> None:
    change(saved_run / "summary.json", timeout_rate=0.0001, usage_coverage=0.9999)
    output = tmp_path / "report.html"
    write_report([saved_run], output)
    html = output.read_text(encoding="utf-8")
    assert "&lt;0.1%" in html
    assert "&gt;99.9%" in html


def test_invalid_unicode_preserves_previous_report(
    saved_run: Path, tmp_path: Path
) -> None:
    change(saved_run / "manifest.json", run_id="\ud800")
    output = tmp_path / "report.html"
    output.write_text("previous report", encoding="utf-8")
    with pytest.raises(ReportError, match="Unicode"):
        write_report([saved_run], output)
    assert output.read_text(encoding="utf-8") == "previous report"


def test_report_cli_reports_path_or_error(
    saved_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "report.html"
    args = ["report", str(saved_run), "--output", str(output)]

    assert main(args) == 0
    result = capsys.readouterr()
    assert result.out.strip() == str(output)
    assert "Отчёт бенчмарка" in output.read_text(encoding="utf-8")

    change(saved_run / "summary.json", schema_version=100)
    assert main(args) == 2
    failure = capsys.readouterr()
    assert not failure.out
    assert "summary.json" in json.loads(failure.err)["message"]


def test_report_cli_handles_output_failure(
    saved_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["report", str(saved_run), "--output", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().err)["event"] == "report_write_failed"


def test_plotly_escapes_untrusted_plot_labels(saved_run: Path, tmp_path: Path) -> None:
    value = "</script><img src=x onerror=alert(1)>"
    manifest = saved_run / "manifest.json"
    target = json.loads(manifest.read_text(encoding="utf-8"))["target"]
    change(manifest, target={**target, "model": value})
    output = tmp_path / "report.html"
    write_report([saved_run], output)
    html = output.read_text(encoding="utf-8")
    assert "Plotly.newPlot" in html
    assert value not in html


def test_latency_sweep_medians_and_legacy_ttft(saved_run: Path) -> None:
    runs = []
    for name, target_rps, duration, p95 in (
        ("slow", 4, 15, 3),
        ("fast", 1, 25, 0.1),
        ("repeat", 4, 15, 5),
    ):
        folder = variant(saved_run, name, mode="open-loop")
        manifest = folder / "manifest.json"
        load = json.loads(manifest.read_text(encoding="utf-8"))["load"]
        change(
            manifest, load={**load, "target_rps": target_rps, "duration_s": duration}
        )
        summary = folder / "summary.json"
        result = json.loads(summary.read_text(encoding="utf-8"))
        result.pop("tpot_s", None)
        result["latency_s"]["p95"] = p95
        summary.write_text(json.dumps(result), encoding="utf-8")
        (folder / "requests.jsonl").write_text(
            "\n".join(
                json.dumps({"phase": phase, "status": status, "ttft_s": ttft})
                for phase, status, ttft in (
                    ("warmup", "ok", 42),
                    ("measurement", "error", 42),
                    ("measurement", "ok", 0.25),
                )
            ),
            encoding="utf-8",
        )
        runs.append(read_run(folder))

    latency, histogram = build_charts(runs)
    p95_curve = next(trace for trace in latency.data if trace.name.endswith("p95"))
    assert list(p95_curve.x) == [1, 4]
    assert list(p95_curve.y) == pytest.approx([0.1, 4])
    assert [list(point) for point in p95_curve.customdata] == [[1, "25"], [2, "15"]]
    assert all(max(trace.x) < 1 and sum(trace.y) == 100 for trace in histogram.data)
