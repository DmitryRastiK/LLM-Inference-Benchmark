"""Command-line entry point for the benchmark."""

import argparse
import asyncio
import json
import logging
import os
import signal
from collections.abc import Callable, Iterator, Sequence
from contextlib import AsyncExitStack, ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import current_thread, main_thread
from types import FrameType

from httpx import InvalidURL

from llm_bench.client import ChatClient
from llm_bench.config import BenchConfig, ConfigError, load_config
from llm_bench.load import run_load
from llm_bench.metrics import RunTrace, summarize
from llm_bench.report import ReportError, write_report
from llm_bench.storage import TrackingError, publish_run, write_run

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
            trace, shutdown_interrupted = runner.run(_measure(config))
            interrupted = finalization.enter_context(_defer_sigint())
        summary = summarize(trace)
        run_dir = write_run(config, trace, summary, demo=demo)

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


def _run(config_path: Path) -> int:
    with _cli_logging():
        try:
            config = load_config(config_path, os.environ)
            _event("run_started")
            saved = run_benchmark(config)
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

        print(
            json.dumps(
                {
                    "run_dir": str(saved.run_dir),
                    "run_id": saved.run_id,
                    "mlflow_run_id": saved.mlflow_run_id,
                }
            )
        )
        _event("run_finished", run_id=saved.run_id, exit_code=saved.exit_code)
        return saved.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench", description="Benchmark an inference server."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run a benchmark using a TOML configuration.")
    run.add_argument("--config", required=True, type=Path, metavar="FILE")
    report = commands.add_parser("report", help="Build an HTML report from saved runs.")
    report.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
    report.add_argument("--output", required=True, type=Path, metavar="FILE")
    commands.add_parser("demo", help="Run a local demonstration without a model.")

    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args.config)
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
