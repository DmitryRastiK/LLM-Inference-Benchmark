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
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from urllib.parse import parse_qs, quote, unquote
from uuid import uuid4

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from llm_bench.config import BenchConfig, WorkloadConfig
from llm_bench.metrics import RequestRecord, RunSummary, RunTrace
from llm_bench.telemetry import SystemSample

_ARTIFACTS = ("manifest.json", "requests.jsonl", "summary.json")
_EXTRA_ARTIFACTS = ("requests.parquet", "system.parquet", "events.out.tfevents")
_REQUEST_SCHEMA = pa.schema(
    [
        ("phase", pa.string()),
        ("request_id", pa.string()),
        ("prompt_id", pa.int64()),
        ("planned_input_tokens", pa.int64()),
        ("max_output_tokens", pa.int64()),
        ("scheduled_offset_s", pa.float64()),
        ("started_offset_s", pa.float64()),
        ("first_text_offset_s", pa.float64()),
        ("last_text_offset_s", pa.float64()),
        ("ended_offset_s", pa.float64()),
        ("status", pa.string()),
        ("error_kind", pa.string()),
        ("http_status", pa.int32()),
        ("finish_reason", pa.string()),
        ("latency_s", pa.float64()),
        ("ttft_s", pa.float64()),
        ("tpot_s", pa.float64()),
        (
            "usage",
            pa.struct(
                [
                    ("prompt_tokens", pa.int64()),
                    ("completion_tokens", pa.int64()),
                    ("source", pa.string()),
                    ("prompt_tokens_overflow", pa.string()),
                    ("completion_tokens_overflow", pa.string()),
                ]
            ),
        ),
        ("scheduler_lag_s", pa.float64()),
    ]
)
_SYSTEM_SCHEMA = pa.schema(
    [
        ("phase", pa.string()),
        ("offset_s", pa.float64()),
        ("cpu_percent", pa.float64()),
        ("rss_bytes", pa.int64()),
        ("gpu_percent", pa.float64()),
        ("gpu_used_bytes", pa.int64()),
    ]
)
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
    "endpoint",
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
    config: BenchConfig,
    trace: RunTrace,
    summary: RunSummary,
    *,
    demo: bool = False,
    system: list[SystemSample] | None = None,
) -> Path:
    """Write all requested artifacts before exposing the final run directory."""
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
            "dataset": config.workload.dataset,
            "fingerprint": config.workload.fingerprint,
            "prompts_sha256": hashlib.sha256(prompts.encode("utf-8")).hexdigest(),
        },
        "client": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "os": platform.system(),
            "python_version": platform.python_version(),
        },
    }
    system_rows = _system_rows(trace, system or [])
    if system_rows or config.server_pid is not None or config.gpu_index is not None:
        manifest["telemetry"] = {
            "sample_interval_s": config.sample_interval_s,
            "process_tree": config.server_pid is not None,
            "gpu_index": config.gpu_index,
            "sample_count": len(system_rows),
        }
    if demo:
        manifest["demo"] = True
    with TemporaryDirectory(prefix=".run-", dir=output_dir) as directory:
        staging = Path(directory)
        _write_json(staging / "manifest.json", manifest)
        _write_requests(staging, trace, config.workload)
        result = {
            "schema_version": SCHEMA_VERSION,
            **asdict(summary),
            "warmup_residual_load_unknown": summary.warmup_residual_load_unknown,
        }
        _write_json(staging / "summary.json", result)
        if system_rows:
            pq.write_table(
                pa.Table.from_pylist(system_rows, schema=_SYSTEM_SCHEMA),
                staging / "system.parquet",
            )
        _write_tensorboard(staging, trace, result, system_rows)
        staging.rename(run_dir)
    return run_dir


def _write_requests(directory: Path, trace: RunTrace, workload: WorkloadConfig) -> None:
    with (
        (directory / "requests.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as stream,
        pq.ParquetWriter(directory / "requests.parquet", _REQUEST_SCHEMA) as parquet,
    ):
        for records in batched(trace.records, 4096):
            rows = []
            for record in records:
                start = (
                    trace.warmup_started_at
                    if record.phase == "warmup"
                    else trace.measurement_started_at
                )
                row = _request_row(record, start, workload)
                stream.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                )
                usage = row["usage"]
                if isinstance(usage, dict):
                    for key in ("prompt_tokens", "completion_tokens"):
                        count = usage[key]
                        if type(count) is int and count >= 2**63:
                            usage[f"{key}_overflow"] = str(count)
                            usage[key] = None
                rows.append(row)
            parquet.write_table(pa.Table.from_pylist(rows, schema=_REQUEST_SCHEMA))


def _system_rows(
    trace: RunTrace, samples: list[SystemSample]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    measurement_start = trace.measurement_started_at
    for sample in samples:
        measuring = (
            measurement_start is not None and sample.timestamp >= measurement_start
        )
        phase_start = measurement_start if measuring else trace.warmup_started_at
        if phase_start is not None and sample.timestamp >= phase_start:
            row = asdict(sample)
            del row["timestamp"]
            rows.append(
                {
                    **row,
                    "phase": "measurement" if measuring else "warmup",
                    "offset_s": sample.timestamp - phase_start,
                }
            )
    return rows


def _scalar_metrics(summary: dict[str, object]) -> dict[str, float]:
    values = {key: value for key, value in summary.items() if key != "schema_version"}
    for section in (
        "counts",
        "warmup_counts",
        "finish_reasons",
        "latency_s",
        "ttft_s",
        "tpot_s",
        "prompt_tokens",
        "completion_tokens",
    ):
        members = summary.get(section)
        if isinstance(members, dict):
            values.update((f"{section}.{key}", value) for key, value in members.items())
    metrics = {}
    for key, raw in values.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        try:
            value = float(raw)
        except OverflowError:
            continue
        if math.isfinite(value):
            metrics[key] = value
    return metrics


def _write_tensorboard(
    directory: Path,
    trace: RunTrace,
    summary: dict[str, object],
    system_rows: list[dict[str, object]],
) -> None:
    from tensorboard.compat.proto.event_pb2 import Event  # type: ignore[import-untyped]
    from tensorboard.compat.proto.summary_pb2 import Summary  # type: ignore[import-untyped]
    from tensorboard.summary.writer.record_writer import RecordWriter  # type: ignore[import-untyped]

    def values(metrics: dict[str, float]) -> list[Summary.Value]:
        return [
            Summary.Value(tag=tag, simple_value=value)
            for tag, value in metrics.items()
            if abs(value) <= 3.402823466e38
        ]

    wall_time = trace.started_at_utc.timestamp()
    measurement_offset = (
        trace.measurement_started_at - trace.warmup_started_at
        if trace.measurement_started_at is not None
        and trace.warmup_started_at is not None
        else 0
    )
    with (directory / "events.out.tfevents").open("wb") as stream:
        writer = RecordWriter(stream)
        writer.write(
            Event(wall_time=wall_time, file_version="brain.Event:2").SerializeToString()
        )
        writer.write(
            Event(
                wall_time=wall_time,
                step=0,
                summary=Summary(value=values(_scalar_metrics(summary))),
            ).SerializeToString()
        )
        for row in system_rows:
            offset = row["offset_s"]
            assert isinstance(offset, float)
            phase = row["phase"]
            metrics = {
                f"system/{phase}/{key}": float(value)
                for key, value in row.items()
                if key != "offset_s" and isinstance(value, (int, float))
            }
            writer.write(
                Event(
                    wall_time=(
                        wall_time + offset + measurement_offset
                        if phase == "measurement"
                        else wall_time + offset
                    ),
                    step=round(offset * 1000),
                    summary=Summary(value=values(metrics)),
                ).SerializeToString()
            )


def _write_json(path: Path, data: dict[str, object]) -> None:
    document = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    path.write_text(document + "\n", encoding="utf-8", newline="\n")


def _request_row(
    record: RequestRecord, phase_start: float | None, workload: WorkloadConfig
) -> dict[str, object]:
    def offset(timestamp: float | None) -> float | None:
        if phase_start is None or timestamp is None:
            return None
        return timestamp - phase_start

    attempt = record.attempt
    planned_inputs = workload.input_tokens_by_prompt
    planned_outputs = workload.max_tokens_by_prompt
    return {
        "phase": record.phase,
        "request_id": record.request_id,
        "prompt_id": record.prompt_id,
        "planned_input_tokens": planned_inputs[record.prompt_id]
        if planned_inputs
        else None,
        "max_output_tokens": planned_outputs[record.prompt_id]
        if planned_outputs
        else None,
        "scheduled_offset_s": offset(record.scheduled_at),
        "started_offset_s": offset(attempt.started_at) if attempt else None,
        "first_text_offset_s": offset(attempt.first_text_at) if attempt else None,
        "last_text_offset_s": offset(attempt.last_text_at) if attempt else None,
        "ended_offset_s": offset(attempt.ended_at) if attempt else None,
        "status": record.status,
        "error_kind": attempt.error_kind if attempt else None,
        "http_status": attempt.http_status if attempt else None,
        "finish_reason": attempt.finish_reason if attempt else None,
        "latency_s": attempt.latency_s if attempt else None,
        "ttft_s": attempt.ttft_s if attempt else None,
        "tpot_s": attempt.tpot_s if attempt else None,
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
        timestamp = time.time_ns() // 1_000_000
        metrics = [
            Metric(key, value, timestamp, step=0)
            for key, value in _scalar_metrics(summary).items()
        ]
        client.log_batch(run_id, metrics=metrics, params=params, synchronous=True)
        for filename in _ARTIFACTS:
            client.log_artifact(run_id, str(run_dir / filename))
        for filename in _EXTRA_ARTIFACTS:
            path = run_dir / filename
            if path.is_file():
                client.log_artifact(run_id, str(path))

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
