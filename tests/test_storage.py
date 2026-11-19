import hashlib
import json
import logging
import os
import warnings
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote
from uuid import UUID

import pytest

from llm_bench.config import BenchConfig, load_config
from llm_bench.metrics import (
    Attempt,
    PartialReason,
    RequestRecord,
    RunTrace,
    TokenUsage,
    summarize,
)
from llm_bench.storage import (
    TrackingError,
    _tracking_uri_for_cwd,
    publish_run,
    write_run,
)

ARTIFACTS = {"manifest.json", "requests.jsonl", "summary.json"}


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BenchConfig:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "private-prompts.txt").write_text(
        "Первый приватный запрос\nSecond private prompt\n", encoding="utf-8"
    )
    settings = tmp_path / "run.toml"
    settings.write_text(
        """\
[target]
base_url = "https://inference-secret.test/v1"
model = "example-model"
model_revision = "revision-1"
backend = "example-backend"
compute = "cpu"
server_hardware = "тестовый сервер"
network = "local"

[load]
mode = "open-loop"
duration_s = 2.0
warmup_s = 1.0
target_rps = 2.0

[workload]
prompts_file = "private-prompts.txt"
seed = 17
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("BENCH_ARBITRARY_METADATA", "unexported-env-value")
    return load_config(
        settings,
        {
            "BENCH_API_KEY": "inference-api-secret",
            "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'tracking-private.db'}",
        },
    )


@pytest.fixture
def trace() -> RunTrace:
    return RunTrace(
        mode="open-loop",
        started_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        warmup_s=1.0,
        duration_s=2.0,
        warmup_started_at=4000.0,
        measurement_started_at=5000.0,
        records=(
            RequestRecord(
                "warmup",
                0,
                1,
                Attempt(4000.125, 4001.25, "timeout"),
                scheduled_at=4000.0,
            ),
            RequestRecord(
                "measurement",
                0,
                0,
                Attempt(
                    5000.125,
                    5001.0,
                    "ok",
                    first_text_at=5000.25,
                    http_status=200,
                    finish_reason="stop",
                    usage=TokenUsage(10**400, None),
                ),
                scheduled_at=5000.0,
            ),
            RequestRecord("measurement", 1, 1, "dropped_capacity", scheduled_at=5000.5),
            RequestRecord(
                "measurement",
                2,
                1,
                Attempt(5001.0, 5001.25, "error", error_kind="http", http_status=503),
                scheduled_at=5001.0,
            ),
        ),
    )


def test_local_artifacts_use_safe_json_and_phase_relative_times(
    config: BenchConfig, trace: RunTrace
) -> None:
    run_dir = write_run(config, trace, summarize(trace))

    assert run_dir.parent == config.storage.output_dir
    assert str(UUID(run_dir.name)) == run_dir.name
    assert {file.name for file in run_dir.iterdir()} == ARTIFACTS
    documents = {
        file.name: file.read_text(encoding="utf-8") for file in run_dir.iterdir()
    }
    raw = "\n".join(documents.values())
    assert "тестовый сервер" in raw
    for secret in (
        "inference-api-secret",
        "inference-secret.test",
        "tracking-private.db",
        "private-prompts.txt",
        "Первый приватный запрос",
        "Second private prompt",
        "unexported-env-value",
        "4000.125",
        "5000.125",
    ):
        assert secret not in raw

    manifest = json.loads(documents["manifest.json"])
    assert manifest["schema_version"] == 1
    assert manifest["run_id"] == run_dir.name
    assert manifest["started_at_utc"] == "2026-01-01T00:00:00+00:00"
    assert manifest["status"] == "complete"
    assert manifest["partial_reason"] is None
    assert manifest["target"]["model_revision"] == "revision-1"
    assert "base_url" not in manifest["target"]
    assert manifest["load"]["duration_s"] == 2.0
    assert manifest["generation"]["stream"] is True
    for key in ("platform", "architecture", "os", "python_version"):
        assert manifest["client"][key]

    summary = json.loads(documents["summary.json"])
    assert summary["schema_version"] == manifest["schema_version"]
    assert summary["counts"]["ok"] == 1
    assert summary["warmup_counts"]["timeout"] == 1
    assert summary["warmup_residual_load_unknown"] is True
    assert summary["generated_tokens_per_s"] is None
    assert summary["prompt_tokens"]["p50"] == 10**400
    assert '"generated_tokens_per_s": null' in documents["summary.json"]

    warmup, success, dropped, failed = map(
        json.loads, documents["requests.jsonl"].splitlines()
    )
    assert warmup["phase"] == "warmup"
    assert warmup["started_offset_s"] == 0.125
    assert warmup["ended_offset_s"] == 1.25
    assert warmup["first_text_offset_s"] is None
    assert success == {
        "phase": "measurement",
        "request_id": "0",
        "prompt_id": 0,
        "scheduled_offset_s": 0.0,
        "started_offset_s": 0.125,
        "first_text_offset_s": 0.25,
        "ended_offset_s": 1.0,
        "status": "ok",
        "error_kind": None,
        "http_status": 200,
        "finish_reason": "stop",
        "latency_s": 0.875,
        "ttft_s": 0.125,
        "usage": {"source": "api", "prompt_tokens": 10**400, "completion_tokens": None},
        "scheduler_lag_s": 0.125,
    }
    assert dropped["status"] == "dropped_capacity"
    assert dropped["scheduled_offset_s"] == 0.5
    for key in (
        "started_offset_s",
        "ended_offset_s",
        "scheduler_lag_s",
        "latency_s",
        "ttft_s",
        "usage",
    ):
        assert dropped[key] is None
    assert failed["error_kind"] == "http"
    assert failed["http_status"] == 503


def test_workload_hash_uses_ordered_compact_utf8(
    config: BenchConfig, trace: RunTrace
) -> None:
    summary = summarize(trace)

    def workload(prompts: tuple[str, ...]) -> dict[str, object]:
        changed = replace(config, workload=replace(config.workload, prompts=prompts))
        folder = write_run(changed, trace, summary)
        return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))[
            "workload"
        ]

    prompts = config.workload.prompts
    original = workload(prompts)
    assert original == {
        "seed": 17,
        "prompt_count": 2,
        "prompts_sha256": hashlib.sha256(
            '["Первый приватный запрос","Second private prompt"]'.encode()
        ).hexdigest(),
    }
    assert workload(prompts) == original
    assert workload(prompts[::-1])["prompts_sha256"] != original["prompts_sha256"]
    assert (
        workload((prompts[0], "changed"))["prompts_sha256"]
        != original["prompts_sha256"]
    )


def test_failed_local_write_cleans_staging_and_preserves_existing_run(
    config: BenchConfig, trace: RunTrace
) -> None:
    summary = summarize(trace)
    previous = write_run(config, trace, summary)

    with pytest.raises(ValueError, match="Out of range float values"):
        write_run(config, trace, replace(summary, successful_rps=float("nan")))

    assert list(config.storage.output_dir.iterdir()) == [previous]
    assert {file.name for file in previous.iterdir()} == ARTIFACTS


def test_sqlite_logs_run_and_artifacts(
    config: BenchConfig,
    trace: RunTrace,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from mlflow import MlflowClient

    run_dir = write_run(config, trace, summarize(trace))
    (run_dir / "private.txt").write_text("private file", encoding="utf-8")
    logging_threshold = logging.root.manager.disable
    with caplog.at_level(logging.DEBUG):
        run_id = publish_run(run_dir, config.storage.tracking_uri)
    assert not caplog.records
    assert logging.root.manager.disable == logging_threshold

    client = MlflowClient(tracking_uri=config.storage.tracking_uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.info.experiment_id == "0"
    assert run.data.tags["local_run_id"] == run_dir.name
    assert run.data.tags["benchmark_status"] == "complete"
    assert run.data.params["duration_s"] == "2.0"
    assert run.data.params["target_rps"] == "2.0"
    assert run.data.params["model"] == "example-model"
    assert run.data.params["compute"] == "cpu"
    assert run.data.metrics["successful_rps"] == pytest.approx(0.5)
    assert "generated_tokens_per_s" not in run.data.metrics
    assert "prompt_tokens.p50" not in run.data.metrics
    assert {item.path for item in client.list_artifacts(run_id)} == ARTIFACTS
    for artifact in ARTIFACTS:
        download = Path(client.download_artifacts(run_id, artifact, str(tmp_path)))
        assert download.read_bytes() == (run_dir / artifact).read_bytes()


@pytest.mark.parametrize(
    "uri",
    [
        "sqlite:///same%20name.db?timeout=3",
        "sqlite:///file:same%2520name.db%23fragment?uri=true&timeout=3",
    ],
)
def test_relative_sqlite_database_is_resolved_per_working_directory(
    config: BenchConfig,
    trace: RunTrace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    uri: str,
) -> None:
    from mlflow import MlflowClient

    published = []
    for name in ("first", "second?check%23" if os.name != "nt" else "second"):
        workdir = tmp_path / name
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        run_dir = write_run(config, trace, summarize(trace))
        run_id = publish_run(run_dir, uri)
        published.append((workdir / "same name.db", run_dir.name, run_id))

    for database, local_id, tracking_id in published:
        assert database.is_file()
        encoded = quote(database.as_posix(), safe="/:")
        client = MlflowClient(tracking_uri=f"sqlite:///{encoded}?timeout=3")
        (run,) = client.search_runs(["0"])
        assert run.info.run_id == tracking_id
        assert run.data.tags["local_run_id"] == local_id


def test_native_sqlite_uri_keeps_read_only_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.exc import OperationalError

    monkeypatch.chdir(tmp_path)
    uri = _tracking_uri_for_cwd("sqlite:///file:missing%3Fmode=ro?uri=true")
    engine = create_engine(uri)
    try:
        with pytest.raises(OperationalError), engine.connect():
            pytest.fail("read-only mode created a missing database")
    finally:
        engine.dispose()

    assert not tuple(tmp_path.iterdir())


@pytest.mark.parametrize("override", [None, "false"])
def test_tracking_diagnostics_keep_application_logs_and_telemetry_preference(
    config: BenchConfig,
    trace: RunTrace,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    override: str | None,
) -> None:
    from mlflow import MlflowClient

    name = "MLFLOW_DISABLE_TELEMETRY"
    if override is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, override)
    folder = write_run(config, trace, summarize(trace))
    sdk_logger = logging.getLogger("mlflow.test")
    telemetry_values = []
    with caplog.at_level(logging.INFO, logger=sdk_logger.name):

        def reject(*args: object, **kwargs: object) -> None:
            logging.getLogger("independent.application").warning("application event")
            sdk_logger.error("private tracking diagnostic")
            telemetry_values.append(os.environ.get(name))
            raise RuntimeError("tracking unavailable")

        monkeypatch.setattr(MlflowClient, "create_run", reject)
        with pytest.raises(TrackingError):
            publish_run(folder, config.storage.tracking_uri)
        assert sdk_logger.level == logging.INFO

    assert "application event" in caplog.text
    assert "private tracking diagnostic" not in caplog.text
    assert telemetry_values == [override or "true"]
    assert os.environ.get(name) == override


@pytest.mark.parametrize(
    ("reason", "manifest_status", "tracking_status"),
    [
        (None, "no_success", "FAILED"),
        ("record_limit", "partial", "FAILED"),
        ("interrupted", "partial", "KILLED"),
    ],
)
def test_sqlite_records_incomplete_and_unproductive_runs(
    config: BenchConfig,
    trace: RunTrace,
    reason: PartialReason | None,
    manifest_status: str,
    tracking_status: str,
) -> None:
    from mlflow import MlflowClient

    incomplete = replace(trace, partial_reason=reason, records=())
    folder = write_run(config, incomplete, summarize(incomplete))
    assert (
        json.loads((folder / "manifest.json").read_text(encoding="utf-8"))[
            "partial_reason"
        ]
        == reason
    )
    run_id = publish_run(folder, config.storage.tracking_uri)
    run = MlflowClient(tracking_uri=config.storage.tracking_uri).get_run(run_id)
    assert run.data.tags["benchmark_status"] == manifest_status
    assert run.info.status == tracking_status


@pytest.mark.parametrize(
    "error", [RuntimeError("tracking-private-error"), KeyboardInterrupt()]
)
def test_local_artifacts_survive_tracking_failure(
    config: BenchConfig,
    trace: RunTrace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    recwarn: pytest.WarningsRecorder,
    error: BaseException,
) -> None:
    from mlflow import MlflowClient

    folder = write_run(config, trace, summarize(trace))
    upload = MlflowClient.log_artifact

    def fail_last_artifact(client: MlflowClient, run_id: str, local_path: str) -> None:
        if len(client.list_artifacts(run_id)) == 2:
            logging.getLogger("mlflow.test").error("tracking-private-error")
            warnings.warn("tracking-private-warning", stacklevel=1)
            raise error
        upload(client, run_id, local_path)

    with monkeypatch.context() as patch:
        patch.setattr(MlflowClient, "log_artifact", fail_last_artifact)
        logging_threshold = logging.root.manager.disable
        expected = (
            KeyboardInterrupt if isinstance(error, KeyboardInterrupt) else TrackingError
        )
        with pytest.raises(expected) as raised:
            publish_run(folder, config.storage.tracking_uri)

    assert "tracking-private-error" not in caplog.text
    assert all("tracking-private-warning" not in str(item.message) for item in recwarn)
    assert logging.root.manager.disable == logging_threshold
    assert {file.name for file in folder.iterdir()} == ARTIFACTS
    client = MlflowClient(tracking_uri=config.storage.tracking_uri)
    (run,) = client.search_runs(["0"])
    assert run.data.tags["local_run_id"] == folder.name
    if isinstance(raised.value, TrackingError):
        assert raised.value.run_id == run.info.run_id
        assert raised.value.__suppress_context__
        assert str(raised.value) == "MLflow publication failed"
        assert run.info.status == "FAILED"
    else:
        assert raised.value is error
        assert run.info.status == "KILLED"
