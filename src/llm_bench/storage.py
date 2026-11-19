"""Write benchmark artifacts locally and publish them to MLflow."""

import hashlib
import json
import logging
import math
import os
import platform
import time
import warnings
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from urllib.parse import parse_qs, quote, unquote
from uuid import uuid4

from llm_bench.config import BenchConfig
from llm_bench.metrics import RequestRecord, RunSummary, RunTrace

_ARTIFACTS = ("manifest.json", "requests.jsonl", "summary.json")
SCHEMA_VERSION = 1
_PUBLISH_LOCK = RLock()
_TRACKING_LOGGERS = (
    "mlflow",
    "sqlalchemy",
    "alembic",
    "requests",
    "urllib3",
    "databricks",
    "huey",
    "opentelemetry",
)
_TARGET_FIELDS = (
    "model",
    "backend",
    "backend_version",
    "model_revision",
    "weights_digest",
    "model_format",
    "quantization",
    "compute",
    "server_hardware",
    "server_os",
    "network",
    "chat_template",
    "runtime_settings",
    "generation_defaults",
)


class TrackingError(Exception):
    """A failed publication, with the run ID if it was created."""

    def __init__(self, run_id: str | None = None) -> None:
        self.run_id = run_id
        super().__init__("MLflow publication failed")


def write_run(
    config: BenchConfig, trace: RunTrace, summary: RunSummary, *, demo: bool = False
) -> Path:
    """Write all three artifacts before exposing the final run directory."""
    output_dir = config.storage.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / str(uuid4())
    prompts = json.dumps(
        config.workload.prompts, ensure_ascii=False, separators=(",", ":")
    )
    if trace.partial_reason is not None:
        status = "partial"
    else:
        status = "complete" if summary.counts["ok"] else "no_success"
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "started_at_utc": trace.started_at_utc.astimezone(UTC).isoformat(),
        "status": status,
        "partial_reason": trace.partial_reason,
        "target": {field: getattr(config.target, field) for field in _TARGET_FIELDS},
        "load": asdict(config.load),
        "generation": asdict(config.generation),
        "workload": {
            "seed": config.workload.seed,
            "prompt_count": len(config.workload.prompts),
            "prompts_sha256": hashlib.sha256(prompts.encode("utf-8")).hexdigest(),
        },
        "client": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "os": platform.system(),
            "python_version": platform.python_version(),
        },
    }
    if demo:
        manifest["demo"] = True
    with TemporaryDirectory(prefix=".run-", dir=output_dir) as directory:
        staging = Path(directory)
        _write_json(staging / "manifest.json", manifest)
        with (staging / "requests.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as stream:
            for record in trace.records:
                phase_start = (
                    trace.warmup_started_at
                    if record.phase == "warmup"
                    else trace.measurement_started_at
                )
                stream.write(
                    json.dumps(
                        _request_row(record, phase_start),
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
        _write_json(
            staging / "summary.json",
            {
                "schema_version": SCHEMA_VERSION,
                **asdict(summary),
                "warmup_residual_load_unknown": summary.warmup_residual_load_unknown,
            },
        )
        staging.rename(run_dir)
    return run_dir


def _write_json(path: Path, data: dict[str, object]) -> None:
    document = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    path.write_text(document + "\n", encoding="utf-8", newline="\n")


def _request_row(record: RequestRecord, phase_start: float | None) -> dict[str, object]:
    def offset(timestamp: float | None) -> float | None:
        if phase_start is None or timestamp is None:
            return None
        return timestamp - phase_start

    attempt = record.attempt
    return {
        "phase": record.phase,
        "request_id": record.request_id,
        "prompt_id": record.prompt_id,
        "scheduled_offset_s": offset(record.scheduled_at),
        "started_offset_s": offset(attempt.started_at) if attempt else None,
        "first_text_offset_s": offset(attempt.first_text_at) if attempt else None,
        "ended_offset_s": offset(attempt.ended_at) if attempt else None,
        "status": record.status,
        "error_kind": attempt.error_kind if attempt else None,
        "http_status": attempt.http_status if attempt else None,
        "finish_reason": attempt.finish_reason if attempt else None,
        "latency_s": attempt.latency_s if attempt else None,
        "ttft_s": attempt.ttft_s if attempt else None,
        "usage": asdict(attempt.usage)
        if attempt and attempt.usage is not None
        else None,
        "scheduler_lag_s": record.scheduler_lag_s,
    }


def publish_run(run_dir: Path, tracking_uri: str) -> str:
    """Publish the finalized files and return the MLflow run ID."""
    with _PUBLISH_LOCK, warnings.catch_warnings():
        loggers = [logging.getLogger(name) for name in _TRACKING_LOGGERS]
        loggers.extend(
            logger
            for name, logger in logging.root.manager.loggerDict.copy().items()
            if isinstance(logger, logging.Logger)
            and name.startswith(tuple(f"{prefix}." for prefix in _TRACKING_LOGGERS))
        )
        levels = {logger: logger.level for logger in loggers}
        settings = {
            "MLFLOW_CONFIGURE_LOGGING": "false",
            "MLFLOW_DISABLE_TELEMETRY": os.environ.get(
                "MLFLOW_DISABLE_TELEMETRY", "true"
            ),
        }
        previous_env = {name: os.environ.get(name) for name in settings}
        try:
            # SDK diagnostics can contain credentials and connection details.
            for logger, level in levels.items():
                logger.setLevel(max(level, logging.CRITICAL + 1))
            os.environ.update(settings)
            warnings.simplefilter("ignore")
            return _publish_run(run_dir, tracking_uri)
        finally:
            for name, value in previous_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            for logger, level in levels.items():
                logger.setLevel(level)


def _tracking_uri_for_cwd(uri: str) -> str:
    scheme, separator, location = uri.partition(":///")
    if not separator or scheme.partition("+")[0] != "sqlite":
        return uri

    database, query_marker, query = location.partition("?")
    database = unquote(database)
    if database in {"", ":memory:"}:
        return uri

    options = parse_qs(query) if database.startswith("file:") else {}
    native_uri = options.get("uri", [""])[-1].strip().lower() in {
        "true",
        "yes",
        "on",
        "y",
        "t",
        "1",
    }
    suffix = ""
    if native_uri:
        native = database.removeprefix("file:")
        encoded_filename = native.partition("?")[0].partition("#")[0]
        filename = unquote(encoded_filename)
        suffix = native[len(encoded_filename) :]
        native_options = parse_qs(suffix.partition("#")[0].removeprefix("?"))
        if (
            filename in {"", ":memory:"}
            or options.get("mode") == ["memory"]
            or native_options.get("mode") == ["memory"]
        ):
            return uri
        path = Path(filename)
    else:
        path = Path(database)
    if path.is_absolute():
        return uri

    # MLflow caches SQLAlchemy engines by URI across calls in the same process.
    absolute = path.absolute()
    location = absolute.as_uri() + suffix if native_uri else absolute.as_posix()
    return f"{scheme}:///{quote(location, safe='/:')}{query_marker}{query}"


def _publish_run(run_dir: Path, tracking_uri: str) -> str:
    run_id: str | None = None
    client = None
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        demo = manifest.get("demo") is True
        if demo:
            os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

        from mlflow import MlflowClient
        from mlflow.entities import Metric, Param

        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        status = manifest["status"]
        client = MlflowClient(tracking_uri=_tracking_uri_for_cwd(tracking_uri))
        experiment_id = "0"
        if demo:
            experiment = client.get_experiment_by_name("bench-demo")
            if experiment is None:
                artifacts = (run_dir.parent.parent / "mlflow-artifacts").resolve()
                experiment_id = client.create_experiment(
                    "bench-demo", artifact_location=artifacts.as_uri()
                )
            else:
                experiment_id = experiment.experiment_id
        run = client.create_run(
            experiment_id=experiment_id,
            tags={"local_run_id": manifest["run_id"], "benchmark_status": status},
        )
        run_id = run.info.run_id
        param_values = {
            **manifest["load"],
            **manifest["generation"],
            **manifest["target"],
            **manifest["workload"],
            **{f"client.{key}": value for key, value in manifest["client"].items()},
        }
        params = [
            Param(key, str(value))
            for key, value in param_values.items()
            if value is not None
        ]
        metric_values = {
            key: value for key, value in summary.items() if key != "schema_version"
        }
        for section in (
            "counts",
            "warmup_counts",
            "finish_reasons",
            "latency_s",
            "ttft_s",
            "prompt_tokens",
            "completion_tokens",
        ):
            metric_values.update(
                (f"{section}.{key}", value) for key, value in summary[section].items()
            )
        timestamp = time.time_ns() // 1_000_000
        metrics = []
        for key, raw in metric_values.items():
            if type(raw) not in (int, float):
                continue
            try:
                value = float(raw)
            except OverflowError:
                continue
            if math.isfinite(value):
                metrics.append(Metric(key, value, timestamp, step=0))
        client.log_batch(run_id, metrics=metrics, params=params, synchronous=True)
        for filename in _ARTIFACTS:
            client.log_artifact(run_id, str(run_dir / filename))

        if manifest["partial_reason"] == "interrupted":
            tracking_status = "KILLED"
        else:
            tracking_status = "FINISHED" if status == "complete" else "FAILED"
        client.set_terminated(run_id, status=tracking_status)
        return run_id
    except KeyboardInterrupt:
        if client is not None and run_id is not None:
            with suppress(Exception, KeyboardInterrupt):
                client.set_terminated(run_id, status="KILLED")
        raise
    except Exception:
        if client is not None and run_id is not None:
            with suppress(Exception):
                client.set_terminated(run_id, status="FAILED")
        raise TrackingError(run_id) from None
