"""Command-line entry point for the benchmark."""

import argparse
import asyncio
import json
import logging
import os
import signal
from collections.abc import Callable, Iterator, Sequence
from contextlib import AsyncExitStack, ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import current_thread, main_thread
from types import FrameType

from httpx import InvalidURL

from llm_bench.client import ChatClient
from llm_bench.config import BenchConfig, ConfigError, load_config, load_sweep
from llm_bench.load import run_load
from llm_bench.metrics import RunTrace, summarize
from llm_bench.report import ReportError, write_report
from llm_bench.storage import TrackingError, publish_run, write_run
from llm_bench.telemetry import collect_system

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SavedRun:
    run_dir: Path
    run_id: str
    mlflow_run_id: str | None
    exit_code: int


async def _measure(config: BenchConfig) -> tuple[RunTrace, bool]:
    try:
        client = ChatClient(config)
    except InvalidURL:
        raise ConfigError("base_url is not supported by the HTTP client") from None
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(client)
        trace = await run_load(config, client.complete)
        close_task = asyncio.create_task(stack.aclose())
        try:
            await asyncio.shield(close_task)
        except asyncio.CancelledError:
            await close_task
            return trace, True
    return trace, False


@contextmanager
def _defer_sigint() -> Iterator[Callable[[], bool]]:
    """Let local persistence complete after the first terminal interrupt."""
    interrupted = False

    def defer(signum: int, frame: FrameType | None) -> None:
        nonlocal interrupted
        if interrupted:
            raise KeyboardInterrupt
        interrupted = True

    use_handler = (
        current_thread() is main_thread()
        and signal.getsignal(signal.SIGINT) is signal.default_int_handler
    )
    if use_handler:
        signal.signal(signal.SIGINT, defer)
    try:
        yield lambda: interrupted
    finally:
        if use_handler:
            signal.signal(signal.SIGINT, signal.default_int_handler)


def run_benchmark(config: BenchConfig, *, demo: bool = False) -> SavedRun:
    """Measure, save locally, and publish a benchmark run."""
    with ExitStack() as finalization:
        with asyncio.Runner() as runner:
            with collect_system(
                config.server_pid, config.gpu_index, config.sample_interval_s
            ) as samples:
                trace, shutdown_interrupted = runner.run(_measure(config))
                interrupted = finalization.enter_context(_defer_sigint())
        summary = summarize(trace)
        run_dir = write_run(config, trace, summary, demo=demo, system=samples)

    if shutdown_interrupted or interrupted():
        phase = "pool_shutdown" if shutdown_interrupted else "local_finalization"
        _event("run_interrupted", logging.WARNING, phase=phase)
        return SavedRun(run_dir, run_dir.name, None, 130)

    if trace.partial_reason is not None:
        _event("run_partial", logging.WARNING, reason=trace.partial_reason)
        exit_code = 130 if trace.partial_reason == "interrupted" else 1
    elif summary.counts["ok"] == 0:
        _event("no_successful_measurements", logging.WARNING)
        exit_code = 1
    else:
        exit_code = 0

    mlflow_run_id: str | None = None
    if not config.storage.publish_mlflow:
        return SavedRun(run_dir, run_dir.name, None, exit_code)

    try:
        mlflow_run_id = publish_run(run_dir, config.storage.tracking_uri)
    except TrackingError as error:
        _event("tracking_failed", logging.ERROR)
        mlflow_run_id = error.run_id
        if exit_code != 130:
            exit_code = 1
    except KeyboardInterrupt:
        _event("tracking_interrupted", logging.WARNING)
        exit_code = 130

    return SavedRun(run_dir, run_dir.name, mlflow_run_id, exit_code)


def _event(event: str, level: int = logging.INFO, **details: str | int) -> None:
    _LOG.log(
        level,
        json.dumps({"event": event, "level": logging.getLevelName(level), **details}),
    )


@contextmanager
def _cli_logging() -> Iterator[None]:
    handler = logging.StreamHandler()
    previous_handlers, previous_level, previous_propagation = (
        _LOG.handlers,
        _LOG.level,
        _LOG.propagate,
    )
    _LOG.handlers = [handler]
    _LOG.setLevel(logging.INFO)
    _LOG.propagate = False
    try:
        yield
    finally:
        _LOG.handlers = previous_handlers
        _LOG.setLevel(previous_level)
        _LOG.propagate = previous_propagation
        handler.close()


def _run(
    config_path: Path, *, sweep: bool = False, p95_limit: float | None = None
) -> int:
    with _cli_logging():
        try:
            configs = (
                load_sweep(config_path, os.environ)
                if sweep
                else (load_config(config_path, os.environ),)
            )
            if p95_limit is not None:
                from math import isfinite

                baseline = replace(
                    configs[0], load=replace(configs[0].load, target_rps=None)
                )
                if (
                    not isfinite(p95_limit)
                    or p95_limit <= 0
                    or any(
                        config.load.target_rps is None
                        or replace(config, load=replace(config.load, target_rps=None))
                        != baseline
                        for config in configs
                    )
                ):
                    raise ConfigError(
                        "--p95-limit requires a positive limit and a target_rps-only grid"
                    )

            maximum_rps = None
            exit_code = 0
            for config in configs:
                _event("run_started")
                saved = run_benchmark(config)
                print(
                    json.dumps(
                        {
                            "run_dir": str(saved.run_dir),
                            "run_id": saved.run_id,
                            "mlflow_run_id": saved.mlflow_run_id,
                        }
                    ),
                    flush=True,
                )
                _event("run_finished", run_id=saved.run_id, exit_code=saved.exit_code)
                if saved.exit_code == 130:
                    return 130
                exit_code = max(exit_code, saved.exit_code)
                rps = config.load.target_rps
                if p95_limit is not None and rps is not None and saved.exit_code == 0:
                    summary = json.loads(
                        (saved.run_dir / "summary.json").read_text(encoding="utf-8")
                    )
                    p95 = summary["latency_s"]["p95"]
                    counts = summary["counts"]
                    if (
                        p95 is not None
                        and p95 < p95_limit
                        and counts["ok"] >= 20
                        and all(
                            count == 0
                            for status, count in counts.items()
                            if status != "ok"
                        )
                    ):
                        maximum_rps = max(maximum_rps or 0.0, rps)
            if p95_limit is not None:
                print(
                    json.dumps(
                        {
                            "max_tested_rps_under_p95": maximum_rps,
                            "p95_limit_s": p95_limit,
                        }
                    )
                )
            return exit_code
        except ConfigError as error:
            message = str(error)
            if message.startswith("Unknown or inapplicable keys in "):
                message = message.split(":", maxsplit=1)[0]
            _event("configuration_error", logging.ERROR, message=message)
            raise SystemExit(2) from None
        except KeyboardInterrupt:
            _event("run_interrupted", logging.WARNING)
            return 130
        except Exception:
            _event("run_failed", logging.ERROR)
            return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench", description="Benchmark an inference server."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="Run a benchmark using a TOML or YAML configuration."
    )
    run.add_argument("--config", required=True, type=Path, metavar="FILE")
    sweep = commands.add_parser(
        "sweep", help="Run the Cartesian grid of a YAML scenario."
    )
    sweep.add_argument("--config", required=True, type=Path, metavar="FILE")
    sweep.add_argument(
        "--p95-limit",
        type=float,
        metavar="SECONDS",
        help="Find the highest tested open-loop RPS below this latency p95.",
    )
    dashboard = commands.add_parser(
        "dashboard", help="Compare saved runs in Streamlit."
    )
    dashboard.add_argument("root", nargs="?", type=Path, default=Path("runs"))
    report = commands.add_parser("report", help="Build an HTML report from saved runs.")
    report.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
    report.add_argument("--output", required=True, type=Path, metavar="FILE")
    commands.add_parser("demo", help="Run a local demonstration without a model.")

    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args.config)
    if args.command == "sweep":
        return _run(args.config, sweep=True, p95_limit=args.p95_limit)
    if args.command == "dashboard":
        from llm_bench.dashboard import run_dashboard

        return run_dashboard(args.root)
    if args.command == "report":
        with _cli_logging():
            try:
                write_report(args.run_dirs, args.output)
            except ReportError as error:
                _event("report_input_error", logging.ERROR, message=str(error))
                return 2
            except OSError:
                _event(
                    "report_write_failed",
                    logging.ERROR,
                    message="Не удалось записать HTML-отчёт",
                )
                return 1
        print(args.output)
        return 0

    from llm_bench.demo import run_demo

    with _cli_logging():
        return run_demo()
