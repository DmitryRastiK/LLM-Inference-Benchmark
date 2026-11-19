"""Run two local benchmarks against a deterministic streaming endpoint."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import TCPServer
from threading import Thread
from time import sleep
from urllib.parse import quote
from uuid import uuid4

from llm_bench import cli
from llm_bench.config import (
    BenchConfig,
    GenerationConfig,
    LoadConfig,
    StorageConfig,
    TargetConfig,
    WorkloadConfig,
)
from llm_bench.report import write_report

_ROLE = b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
_TEXT = b'data: {"choices":[{"index":0,"delta":{"content":"demo response"}}]}\n\n'
_END = (
    b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}\n\n'
    b"data: [DONE]\n\n"
)


class _DemoHandler(BaseHTTPRequestHandler):
    timeout = 1.0

    def do_POST(self) -> None:
        try:
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            raw_length = self.headers.get("Content-Length", "")
            if not raw_length.isdecimal() or len(raw_length) > 4:
                self.send_error(400)
                return
            length = int(raw_length)
            if not 0 < length <= 8192 or len(self.rfile.read(length)) != length:
                self.send_error(400)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(_ROLE)
            sleep(0.02)
            self.wfile.write(_TEXT)
            sleep(0.02)
            self.wfile.write(_END)
        except OSError:
            return

    def log_message(self, format: str, *args: object) -> None:
        pass


@contextmanager
def _serve() -> Iterator[int]:
    with TCPServer(("127.0.0.1", 0), _DemoHandler) as server:
        thread = Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.01},
            name="bench-demo-http",
        )
        try:
            with cli._defer_sigint() as startup_interrupted:
                thread.start()
            if startup_interrupted():
                raise KeyboardInterrupt
            yield server.server_address[1]
        finally:
            if thread.ident is not None:
                with cli._defer_sigint() as shutdown_interrupted:
                    server.shutdown()
                    thread.join()
                if shutdown_interrupted():
                    raise KeyboardInterrupt


def _demo_config(port: int, directory: Path) -> BenchConfig:
    database = quote((directory / "tracking.db").as_posix(), safe="/:")
    return BenchConfig(
        target=TargetConfig(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="demo-sse",
            backend="demo-http",
            backend_version=None,
            model_revision=None,
            weights_digest=None,
            model_format=None,
            quantization=None,
            compute="cpu",
            server_hardware=None,
            server_os=None,
            network="loopback",
            chat_template=None,
            runtime_settings=None,
            generation_defaults=None,
        ),
        load=LoadConfig(
            mode="closed-loop",
            duration_s=0.5,
            warmup_s=0.25,
            timeout_s=2,
            max_in_flight=1,
            concurrency=1,
            think_time_s=0.02,
        ),
        workload=WorkloadConfig(seed=0, prompts=("demo prompt",)),
        generation=GenerationConfig(
            stream=True, max_tokens=8, temperature=0, include_usage=True
        ),
        storage=StorageConfig(directory / "runs", f"sqlite:///{database}"),
        api_key=None,
    )


def run_demo() -> int:
    """Save two measured runs and their comparison in a unique demo directory."""
    try:
        cli._event("demo_started")
        directory = Path("runs").resolve() / f"demo-{uuid4()}"
        directory.mkdir(parents=True)
        runs: list[cli.SavedRun] = []
        with _serve() as port:
            closed_loop = _demo_config(port, directory)
            open_loop = replace(
                closed_loop,
                load=replace(
                    closed_loop.load,
                    mode="open-loop",
                    concurrency=None,
                    think_time_s=None,
                    target_rps=8,
                ),
            )
            for config in (closed_loop, open_loop):
                saved = cli.run_benchmark(config, demo=True)
                if saved.exit_code == 130:
                    raise KeyboardInterrupt
                if saved.exit_code:
                    cli._event("demo_failed", logging.ERROR, mode=config.load.mode)
                    return 1
                runs.append(saved)

        report = directory / "report.html"
        write_report([saved.run_dir for saved in runs], report)
        print(
            json.dumps(
                {
                    "demo_dir": str(directory),
                    "report": str(report),
                    "runs": [
                        {"run_id": saved.run_id, "mlflow_run_id": saved.mlflow_run_id}
                        for saved in runs
                    ],
                }
            )
        )
        cli._event("demo_finished")
    except KeyboardInterrupt:
        cli._event("demo_interrupted", logging.WARNING)
        return 130
    except Exception:
        cli._event("demo_failed", logging.ERROR)
        return 1

    return 0
