import json
import math
import socket
from pathlib import Path
from socketserver import TCPServer
from threading import enumerate as active_threads
from urllib.parse import quote, urlsplit
from urllib.request import url2pathname
from uuid import UUID

import pytest

from llm_bench import cli
from llm_bench.config import BenchConfig


@pytest.fixture
def demo_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, int]]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BENCH_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("BENCH_MODEL", "external-model")
    monkeypatch.setenv("BENCH_API_KEY", "external-api-key")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///external-tracking.db")
    listeners: list[tuple[str, int]] = []
    bind = TCPServer.server_bind

    def record_address(server: TCPServer) -> None:
        bind(server)
        listeners.append(server.server_address)

    monkeypatch.setattr(TCPServer, "server_bind", record_address)
    return listeners


def assert_server_closed(listeners: list[tuple[str, int]]) -> None:
    (address,) = listeners
    assert address[0] == "127.0.0.1"
    assert address[1] > 0
    with socket.socket() as client:
        client.settimeout(1)
        assert client.connect_ex(address) != 0
    assert all(thread.name != "bench-demo-http" for thread in active_threads())


def test_demo_without_external_service(
    tmp_path: Path,
    demo_workspace: list[tuple[str, int]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["demo"]) == 0

    captured = capsys.readouterr()
    (line,) = captured.out.splitlines()
    output = json.loads(line)
    root = Path(output["demo_dir"])
    assert root.parent == tmp_path / "runs"
    UUID(root.name.removeprefix("demo-"))
    assert {item.name for item in tmp_path.iterdir()} == {"runs"}
    report = Path(output["report"])
    assert report == root / "report.html"
    assert list(root.rglob("*.html")) == [report]
    assert report.read_text(encoding="utf-8").count("Демонстрационный прогон") == 2

    from mlflow import MlflowClient

    database = root / "tracking.db"
    assert database.is_file()
    location = quote(database.as_posix(), safe="/:")
    client = MlflowClient(tracking_uri=f"sqlite:///{location}")
    experiment = client.get_experiment_by_name("bench-demo")
    assert experiment is not None
    tracked = {
        run.info.run_id: run for run in client.search_runs([experiment.experiment_id])
    }
    assert len(tracked) == 2
    assert not client.search_runs(["0"])

    assert len(output["runs"]) == 2
    assert set(tracked) == {run["mlflow_run_id"] for run in output["runs"]}
    assert {folder.name for folder in (root / "runs").iterdir()} == {
        run["run_id"] for run in output["runs"]
    }
    for saved, mode in zip(output["runs"], ("closed-loop", "open-loop"), strict=True):
        local = root / "runs" / saved["run_id"]
        tracked_run = tracked[saved["mlflow_run_id"]]
        assert tracked_run.info.status == "FINISHED"
        assert tracked_run.data.tags["local_run_id"] == local.name
        uri = urlsplit(tracked_run.info.artifact_uri)
        assert uri.scheme == "file"
        copies = Path(url2pathname(uri.path))
        assert copies.is_relative_to(root / "mlflow-artifacts")
        for name in ("manifest.json", "requests.jsonl", "summary.json"):
            assert (copies / name).read_bytes() == (local / name).read_bytes()

        manifest = json.loads((local / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["demo"] is True
        assert manifest["load"]["mode"] == mode
        assert manifest["generation"]["stream"] is True
        assert manifest["target"]["model"] != "external-model"
        summary = json.loads((local / "summary.json").read_text(encoding="utf-8"))
        assert summary["ttft_s"]["n"] > 0
        assert summary["ttft_s"]["p50"] > 0
        tokens_per_s = summary["generated_tokens_per_s"]
        assert math.isfinite(tokens_per_s) and tokens_per_s > 0
        assert tracked_run.data.metrics["generated_tokens_per_s"] == tokens_per_s
        request_log = (local / "requests.jsonl").read_text(encoding="utf-8")
        assert "external-api-key" not in request_log
        assert "authorization" not in request_log.lower()
        assert "demo prompt" not in request_log
        assert "demo response" not in request_log

    assert "external-api-key" not in captured.err
    assert_server_closed(demo_workspace)


@pytest.mark.parametrize("error, exit_code", [(OSError, 1), (KeyboardInterrupt, 130)])
def test_demo_closes_listener_and_preserves_completed_run(
    tmp_path: Path,
    demo_workspace: list[tuple[str, int]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: type[BaseException],
    exit_code: int,
) -> None:
    run_benchmark = cli.run_benchmark

    def fail_open_loop(config: BenchConfig, *, demo: bool = False) -> cli.SavedRun:
        if config.load.mode == "open-loop":
            raise error("private details")
        return run_benchmark(config, demo=demo)

    monkeypatch.setattr(cli, "run_benchmark", fail_open_loop)

    assert cli.main(["demo"]) == exit_code

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "private details" not in captured.err
    (root,) = (tmp_path / "runs").iterdir()
    (run,) = (root / "runs").iterdir()
    assert (run / "manifest.json").is_file()
    assert (root / "tracking.db").is_file()
    assert (root / "report.html").exists() is False
    assert_server_closed(demo_workspace)
