import asyncio
import json
import logging
import signal
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import FrameType
from uuid import UUID

import httpx
import pytest

from llm_bench import cli, load
from llm_bench.client import ChatClient
from llm_bench.config import BenchConfig
from llm_bench.metrics import RunSummary, RunTrace
from llm_bench.storage import TrackingError
from llm_bench.telemetry import SystemSample

BASE_URL = "http://private-inference.example/v1"
TRACKING_URI = "sqlite:///private-tracking.db"
API_KEY = "private-api-key"
PROMPT = "private prompt text"
RESPONSE = "private response text"
MLFLOW_RUN_ID = "a" * 32
ARTIFACTS = {
    "manifest.json",
    "requests.jsonl",
    "requests.parquet",
    "summary.json",
    "events.out.tfevents",
}


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("BENCH_BASE_URL", raising=False)
    monkeypatch.delenv("BENCH_MODEL", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("BENCH_API_KEY", API_KEY)
    path = tmp_path / "run.toml"
    path.write_text(
        f"""\
[target]
base_url = "{BASE_URL}"
model = "mock-model"

[workload]
prompts_file = "prompts.txt"

[generation]
stream = false

[load]
duration_s = 0.2
warmup_s = 0
think_time_s = 1

[storage]
output_dir = "{tmp_path / "runs"}"
tracking_uri = "{TRACKING_URI}"
""",
        encoding="utf-8",
    )
    (tmp_path / "prompts.txt").write_text(f"{PROMPT}\n", encoding="utf-8")
    return path


def mock_http(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]],
) -> None:
    def make_client(config: BenchConfig) -> ChatClient:
        return ChatClient(config, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(cli, "ChatClient", make_client)


def successful_completion(request: httpx.Request) -> httpx.Response:
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert json.loads(request.content)["messages"] == [
        {"role": "user", "content": PROMPT}
    ]
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": RESPONSE}, "finish_reason": "stop"}]},
    )


def publish_saved_artifacts(run_dir: Path, tracking_uri: str) -> str:
    assert {path.name for path in run_dir.iterdir()} == ARTIFACTS
    assert tracking_uri == TRACKING_URI
    return MLFLOW_RUN_ID


def run_cli(settings: Path) -> int:
    return cli.main(["run", "--config", str(settings)])


def check_logs(stderr: str) -> list[dict[str, str]]:
    events = [json.loads(line) for line in stderr.splitlines()]
    assert events
    assert all(event["level"] in {"INFO", "ERROR", "WARNING"} for event in events)
    assert all(event["event"] for event in events)
    for private_value in (BASE_URL, TRACKING_URI, API_KEY, PROMPT, RESPONSE):
        assert private_value not in stderr
    return events


def check_saved_output(settings: Path, stdout: str, mlflow_run_id: str | None) -> Path:
    assert len(stdout.splitlines()) == 1
    output = json.loads(stdout)
    assert set(output) == {"run_dir", "run_id", "mlflow_run_id"}
    run_dir = Path(output["run_dir"])
    assert run_dir.parent == settings.parent / "runs"
    assert output["run_id"] == run_dir.name == str(UUID(run_dir.name))
    assert output["mlflow_run_id"] == mlflow_run_id
    assert {path.name for path in run_dir.iterdir()} == ARTIFACTS
    for private_value in (BASE_URL, TRACKING_URI, API_KEY, PROMPT, RESPONSE):
        assert private_value not in stdout
    return run_dir


def test_run_reports_saved_success(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_http(monkeypatch, successful_completion)
    monkeypatch.setattr(cli, "publish_run", publish_saved_artifacts)
    logger = logging.getLogger(cli.__name__)
    initial_logger_state = logger.level, logger.propagate, logger.handlers.copy()

    assert run_cli(settings) == 0

    captured = capsys.readouterr()
    run_dir = check_saved_output(settings, captured.out, MLFLOW_RUN_ID)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    events = check_logs(captured.err)
    assert [event["event"] for event in events] == ["run_started", "run_finished"]
    assert (logger.level, logger.propagate, logger.handlers) == initial_logger_state


def test_run_with_transport_failure_saves_diagnostics(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"{BASE_URL} {PROMPT} {API_KEY}", request=request)

    mock_http(monkeypatch, unreachable)
    monkeypatch.setattr(cli, "publish_run", publish_saved_artifacts)

    assert run_cli(settings) == 1

    captured = capsys.readouterr()
    run_dir = check_saved_output(settings, captured.out, MLFLOW_RUN_ID)
    request = json.loads((run_dir / "requests.jsonl").read_text(encoding="utf-8"))
    assert (request["status"], request["error_kind"]) == ("error", "transport")
    assert "ConnectError" not in captured.err
    check_logs(captured.err)


@pytest.mark.parametrize("started_run_id", [None, MLFLOW_RUN_ID])
def test_tracking_failure_keeps_local_result(
    settings: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    started_run_id: str | None,
) -> None:
    def tracking_fails(run_dir: Path, tracking_uri: str) -> str:
        publish_saved_artifacts(run_dir, tracking_uri)
        try:
            raise OSError(f"Cannot connect to {tracking_uri} using {API_KEY}")
        except OSError as error:
            raise TrackingError(started_run_id) from error

    mock_http(monkeypatch, successful_completion)
    monkeypatch.setattr(cli, "publish_run", tracking_fails)

    assert run_cli(settings) == 1

    captured = capsys.readouterr()
    check_saved_output(settings, captured.out, started_run_id)
    assert any(
        event["event"] == "tracking_failed" for event in check_logs(captured.err)
    )


def test_record_limit_yields_partial_result(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings.write_text(
        settings.read_text(encoding="utf-8").replace(
            "think_time_s = 1", "think_time_s = 0"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(load, "MAX_RECORDS_PER_PHASE", 1)
    mock_http(monkeypatch, successful_completion)
    monkeypatch.setattr(cli, "publish_run", publish_saved_artifacts)

    assert run_cli(settings) == 1

    captured = capsys.readouterr()
    run_dir = check_saved_output(settings, captured.out, MLFLOW_RUN_ID)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["partial_reason"] == "record_limit"
    check_logs(captured.err)


def test_sigint_during_measurement_saves_partial_result_even_if_tracking_fails(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def interrupt(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        signal.raise_signal(signal.SIGINT)
        await asyncio.sleep(0)
        pytest.fail("SIGINT should cancel the active HTTP attempt")

    def tracking_fails(run_dir: Path, tracking_uri: str) -> str:
        publish_saved_artifacts(run_dir, tracking_uri)
        raise TrackingError()

    mock_http(monkeypatch, interrupt)
    monkeypatch.setattr(cli, "publish_run", tracking_fails)

    assert run_cli(settings) == 130

    captured = capsys.readouterr()
    run_dir = check_saved_output(settings, captured.out, None)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["cancelled"] == 1
    assert summary["partial_reason"] == "interrupted"
    check_logs(captured.err)


def test_interrupt_during_publication_keeps_saved_path(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt(run_dir: Path, tracking_uri: str) -> str:
        publish_saved_artifacts(run_dir, tracking_uri)
        raise KeyboardInterrupt

    mock_http(monkeypatch, successful_completion)
    monkeypatch.setattr(cli, "publish_run", interrupt)

    assert run_cli(settings) == 130

    captured = capsys.readouterr()
    run_dir = check_saved_output(settings, captured.out, None)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    check_logs(captured.err)


def inject_sigint_during_write(monkeypatch: pytest.MonkeyPatch) -> None:
    write_run = cli.write_run

    def interrupt(
        config: BenchConfig,
        trace: RunTrace,
        summary: RunSummary,
        *,
        demo: bool = False,
        system: list[SystemSample] | None = None,
    ) -> Path:
        signal.raise_signal(signal.SIGINT)
        return write_run(config, trace, summary, demo=demo, system=system)

    monkeypatch.setattr(cli, "write_run", interrupt)


def test_sigint_during_pool_shutdown_keeps_completed_measurements(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    closed = False

    class InterruptingTransport(httpx.MockTransport):
        async def aclose(self) -> None:
            nonlocal closed
            signal.raise_signal(signal.SIGINT)
            await asyncio.sleep(0)
            closed = True

    def make_client(config: BenchConfig) -> ChatClient:
        return ChatClient(
            config, transport=InterruptingTransport(successful_completion)
        )

    def unexpected_tracking(run_dir: Path, tracking_uri: str) -> str:
        pytest.fail("An interruption during shutdown should skip publication")

    monkeypatch.setattr(cli, "ChatClient", make_client)
    monkeypatch.setattr(cli, "publish_run", unexpected_tracking)

    assert run_cli(settings) == 130

    captured = capsys.readouterr()
    run_dir = check_saved_output(settings, captured.out, None)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["partial_reason"] is None
    assert closed
    check_logs(captured.err)


def test_sigint_during_local_write_keeps_saved_path(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected_tracking(run_dir: Path, tracking_uri: str) -> str:
        pytest.fail("An interruption during local saving should skip publication")

    mock_http(monkeypatch, successful_completion)
    inject_sigint_during_write(monkeypatch)
    monkeypatch.setattr(cli, "publish_run", unexpected_tracking)
    previous_handler = signal.getsignal(signal.SIGINT)

    assert run_cli(settings) == 130
    assert signal.getsignal(signal.SIGINT) is previous_handler

    captured = capsys.readouterr()
    run_dir = check_saved_output(settings, captured.out, None)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["partial_reason"] is None
    check_logs(captured.err)


def test_sigint_during_event_loop_shutdown_keeps_saved_path(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shutdown = asyncio.BaseEventLoop.shutdown_default_executor

    async def interrupt(
        loop: asyncio.BaseEventLoop, timeout: float | None = None
    ) -> None:
        signal.raise_signal(signal.SIGINT)
        await shutdown(loop, timeout)

    def unexpected_tracking(run_dir: Path, tracking_uri: str) -> str:
        pytest.fail(
            "An interruption during event loop shutdown should skip publication"
        )

    mock_http(monkeypatch, successful_completion)
    monkeypatch.setattr(asyncio.BaseEventLoop, "shutdown_default_executor", interrupt)
    monkeypatch.setattr(cli, "publish_run", unexpected_tracking)

    assert run_cli(settings) == 130

    captured = capsys.readouterr()
    run_dir = check_saved_output(settings, captured.out, None)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["ok"] == 1
    assert summary["partial_reason"] is None
    check_logs(captured.err)


def test_custom_sigint_handler_is_preserved_during_local_write(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    received: list[int] = []

    def capture(signum: int, frame: FrameType | None) -> None:
        received.append(signum)

    mock_http(monkeypatch, successful_completion)
    inject_sigint_during_write(monkeypatch)
    monkeypatch.setattr(cli, "publish_run", publish_saved_artifacts)
    previous_handler = signal.signal(signal.SIGINT, capture)
    try:
        assert run_cli(settings) == 0
        assert signal.getsignal(signal.SIGINT) is capture
        assert received == [signal.SIGINT]
    finally:
        signal.signal(signal.SIGINT, previous_handler)

    captured = capsys.readouterr()
    check_saved_output(settings, captured.out, MLFLOW_RUN_ID)
    check_logs(captured.err)


def test_open_loop_excess_slots_is_input_error(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings.write_text(
        settings.read_text(encoding="utf-8").replace(
            "think_time_s = 1", 'mode = "open-loop"\ntarget_rps = 1000000'
        ),
        encoding="utf-8",
    )

    def unexpected_http(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid load configuration must fail before HTTP requests")

    mock_http(monkeypatch, unexpected_http)
    with pytest.raises(SystemExit) as error:
        run_cli(settings)

    captured = capsys.readouterr()
    assert error.value.code == 2
    assert not captured.out
    assert not (settings.parent / "runs").exists()
    check_logs(captured.err)
    assert "open-loop slots" in captured.err


@pytest.mark.parametrize(
    "invalid_url",
    [
        "http://user:private-password@private-inference.example/v1",
        "http://999.999.999.999/v1",
    ],
)
def test_invalid_base_url_is_reported_as_safe_json(
    settings: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    invalid_url: str,
) -> None:
    monkeypatch.setenv("BENCH_BASE_URL", invalid_url)

    with pytest.raises(SystemExit) as error:
        run_cli(settings)

    captured = capsys.readouterr()
    assert error.value.code == 2
    assert not captured.out
    assert "base_url" in captured.err
    assert invalid_url not in captured.err
    assert "private-password" not in captured.err
    check_logs(captured.err)


def test_config_diagnostics_omit_unrecognized_key_values(
    settings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with settings.open("a", encoding="utf-8") as stream:
        print(f'"{API_KEY}" = "{PROMPT}"', file=stream)

    with pytest.raises(SystemExit) as error:
        run_cli(settings)

    captured = capsys.readouterr()
    assert error.value.code == 2
    assert not captured.out
    assert "Unknown or inapplicable keys in storage" in captured.err
    check_logs(captured.err)


def test_local_write_error_has_no_result_path(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (settings.parent / "runs").touch()
    mock_http(monkeypatch, successful_completion)
    monkeypatch.setattr(cli, "publish_run", publish_saved_artifacts)

    assert run_cli(settings) == 1

    captured = capsys.readouterr()
    assert not captured.out
    assert "FileExistsError" not in captured.err
    check_logs(captured.err)


def test_sweep_limits_p95_using_complete_successful_points(
    settings: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    yaml_path = settings.with_suffix(".yaml")
    yaml_path.write_text(
        f"""
target:
  base_url: {BASE_URL}
  model: mock-model
workload:
  prompts_file: prompts.txt
load:
  mode: open-loop
  max_in_flight: 8
grid:
  load.target_rps: [1, 2, 4, 8]
""",
        encoding="utf-8",
    )
    outcomes = {
        1: (1.3, {"ok": 15, "error": 0}),
        2: (1.8, {"ok": 25, "error": 0}),
        4: (1.0, {"ok": 30, "dropped_capacity": 1}),
        8: (2.1, {"ok": 50, "error": 0}),
    }

    def run(config: BenchConfig) -> cli.SavedRun:
        rps = config.load.target_rps
        assert rps is not None
        p95, counts = outcomes[rps]
        run_dir = settings.parent / str(rps)
        run_dir.mkdir()
        (run_dir / "summary.json").write_text(
            json.dumps({"counts": counts, "latency_s": {"p95": p95}}),
            encoding="utf-8",
        )
        return cli.SavedRun(run_dir, run_dir.name, None, 0)

    monkeypatch.setattr(cli, "run_benchmark", run)
    assert cli.main(["sweep", "--config", str(yaml_path), "--p95-limit", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5
    assert json.loads(lines[-1]) == {"max_tested_rps_under_p95": 2, "p95_limit_s": 2}
