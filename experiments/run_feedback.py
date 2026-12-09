"""Reproduce the CPU and GPU measurement matrices on local inference servers."""

import argparse
import json
import os
import platform
import signal
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from time import perf_counter, sleep

import httpx
import yaml

from llm_bench.cli import run_benchmark
from llm_bench.config import load_config
from llm_bench.report import write_report

CPU_MODELS = ("0.5b", "1.5b")
CPU_QUANTS = {"q4_k_m": "Q4_K_M", "q8_0": "Q8_0"}
CPU_SETTINGS = ((4, 128), (8, 128), (4, 512))
CPU_CLIENTS = (1, 2, 4, 8)
GPU_CLIENTS = (1, 2, 4, 8, 16, 32, 64)
GPU_MODELS = {
    "FP16": ("Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "AWQ": ("Qwen2.5-1.5B-Instruct-AWQ", "3ecffa0ceb27851800f45519bab9c457a04405e1"),
}


@contextmanager
def serve(
    command: list[str], env: dict[str, str], log: Path, url: str, health: str
) -> Iterator[int]:
    with httpx.Client(timeout=2, trust_env=False) as http:
        with suppress(httpx.RequestError):
            http.get(url + health)
            raise RuntimeError(f"Port already has an HTTP service: {url}")

        with log.open("w") as stream:
            process = subprocess.Popen(
                command,
                env={**os.environ, **env},
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            deadline = perf_counter() + 180
            while perf_counter() < deadline and process.poll() is None:
                with suppress(httpx.RequestError):
                    if http.get(url + health).is_success:
                        break
                sleep(1)
            else:
                raise RuntimeError(f"Server failed to start, see {log}")
            yield process.pid
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def prewarm(url: str, model: str) -> None:
    """Verify generation and initialization before entering the timed phases."""
    with httpx.Client(timeout=120, trust_env=False) as http:
        http.post(
            url + "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Count from one to five."}],
                "max_tokens": 8,
                "temperature": 0,
            },
        ).raise_for_status()


class Series:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.store: Path = args.store.resolve()
        self.output: Path = args.output.resolve()
        self.profiles = self.output / "profiles"
        self.logs = self.output / "runtime-logs"
        self.profiles.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(exist_ok=True)
        self.index = self.output / "index.jsonl"
        self.finished: set[str] = set()
        self.failed: list[str] = []
        if self.index.exists():
            for line in self.index.read_text().splitlines():
                row = json.loads(line)
                if row["exit_code"] == 0:
                    directory = self.output / "runs" / row["run_id"]
                    if all(
                        (directory / name).is_file()
                        for name in (
                            "manifest.json",
                            "summary.json",
                            "requests.parquet",
                            "events.out.tfevents",
                        )
                    ):
                        self.finished.add(row["profile"])
        self.sharegpt = self.store / "data/ShareGPT_V2_unfiltered_cleaned_split.json"
        if not self.sharegpt.is_file():
            raise FileNotFoundError(self.sharegpt)
        self.tokenizer = self.store / "models/Qwen2.5-1.5B-Instruct/tokenizer.json"
        self.os = platform.platform()
        self.cpu_name = next(
            line.partition(":")[2].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )

    def measure(
        self,
        name: str,
        target: dict[str, str],
        pid: int,
        *,
        clients: int | None = None,
        rps: float | None = None,
        sharegpt: bool = False,
        locust: bool = False,
        common_prefix: int = 0,
    ) -> None:
        gpu = target["compute"] == "gpu"
        load: dict[str, object] = {
            "duration_s": self.args.duration
            if rps is None
            else max(self.args.duration, 25 / rps),
            "warmup_s": 0 if locust else self.args.warmup,
            "timeout_s": 15,
        }
        if rps is None:
            load.update(mode="closed-loop", concurrency=clients, max_in_flight=clients)
        else:
            load.update(
                mode="open-loop", target_rps=rps, max_in_flight=128 if gpu else 16
            )
        workload = {
            "dataset": "sharegpt" if sharegpt else "synthetic",
            "tokenizer_file": str(self.tokenizer),
            "input_min": 96,
            "input_max": 256,
            "output_min": 16,
            "output_max": 48,
            "count": 500,
            "seed": 42,
        }
        if sharegpt:
            workload.update(
                prompts_file=str(self.sharegpt),
                input_min=32,
                input_max=512,
                output_max=128,
            )
        elif common_prefix:
            workload.update(prefix_tokens=common_prefix)
        profile = self.profiles / f"{name}.yaml"
        telemetry = {"gpu_index": 0} if gpu else {}
        document = {
            "target": target,
            "load": load,
            "workload": workload,
            "generation": {
                "max_tokens": 48,
                "include_usage": target.get("endpoint") != "responses",
            },
            "storage": {
                "output_dir": str(self.output / "runs"),
                "publish_mlflow": False,
            },
            "telemetry": telemetry,
        }
        if name in self.finished and profile.is_file():
            previous = yaml.safe_load(profile.read_text())
            previous["telemetry"].pop("server_pid", None)
            if previous != document:
                raise RuntimeError(f"Profile {name} has changed. Use a new --output.")
        else:
            telemetry["server_pid"] = pid
            profile.write_text(yaml.safe_dump(document, sort_keys=False))
            config = load_config(profile, {})
            print(f"Starting {name}", flush=True)
            saved = run_benchmark(config)
            row = {
                "profile": name,
                "run_id": saved.run_id,
                "exit_code": saved.exit_code,
                "run_dir": str(saved.run_dir),
            }
            with self.index.open("a") as out:
                out.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if saved.exit_code == 130:
                raise KeyboardInterrupt
            if saved.exit_code:
                self.failed.append(name)
                return
        locust_csv = self.output / "locust_stats.csv"
        locust_done = self.output / ".locust-complete"
        if (
            locust
            and self.args.locust
            and not (locust_done.is_file() and locust_csv.is_file())
        ):
            env = os.environ.copy()
            for key in ("BENCH_BASE_URL", "BENCH_MODEL", "BENCH_API_KEY"):
                env.pop(key, None)
            env["BENCH_LOCUST_CONFIG"] = str(profile)
            with (self.output / "locust.log").open("w") as log:
                subprocess.run(
                    [
                        self.args.locust,
                        "-f",
                        str(
                            Path(__file__).resolve().parents[1]
                            / "examples/locustfile.py"
                        ),
                        "--headless",
                        "-u",
                        str(clients),
                        "-r",
                        str(clients),
                        "-t",
                        f"{self.args.duration}s",
                        "--reset-stats",
                        "--stop-timeout",
                        "15",
                        "--csv",
                        str(self.output / "locust"),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            locust_done.touch()

    def cpu(self) -> None:
        root = self.store / "runtimes"
        llama = root / "llama-b7124-cpu/build/bin/llama-server"
        ollama = root / "ollama-v0.12.11/bin/ollama"
        for backend in ("llama.cpp", "ollama"):
            for size in CPU_MODELS:
                for key, quant in CPU_QUANTS.items():
                    gguf = self.store / "models" / f"qwen2.5-{size}-instruct-{key}.gguf"
                    base_name = f"qwen2.5-{size}-{key.replace('_', '-')}"
                    for threads, batch in CPU_SETTINGS:
                        stem = f"{backend}-{base_name}-t{threads}-b{batch}"
                        port = (
                            self.args.port
                            if backend == "llama.cpp"
                            else self.args.port + 2
                        )
                        url = f"http://127.0.0.1:{port}"
                        env = {
                            "CUDA_VISIBLE_DEVICES": "-1",
                            "ROCR_VISIBLE_DEVICES": "-1",
                            "OLLAMA_HOST": url,
                            "OLLAMA_MODELS": str(self.store / "ollama-models"),
                            "OLLAMA_NUM_PARALLEL": "8",
                            "OLLAMA_MAX_LOADED_MODELS": "1",
                            "OLLAMA_VULKAN": "false",
                            "OLLAMA_NO_CLOUD": "1",
                            "OLLAMA_NOPRUNE": "1",
                        }
                        if backend == "llama.cpp":
                            command = [
                                str(llama),
                                "-m",
                                str(gguf),
                                "--alias",
                                base_name,
                                "--host",
                                "127.0.0.1",
                                "--port",
                                str(port),
                                "--threads",
                                str(threads),
                                "--threads-batch",
                                str(threads),
                                "--batch-size",
                                str(batch),
                                "--ubatch-size",
                                str(batch),
                                "--ctx-size",
                                "8192",
                                "--parallel",
                                "8",
                                "--n-gpu-layers",
                                "0",
                            ]
                            model, health = base_name, "/health"
                        else:
                            command = [str(ollama), "serve"]
                            model, health = (
                                f"bench-feedback-{base_name}-t{threads}-b{batch}",
                                "/api/version",
                            )
                        with serve(
                            command, env, self.logs / f"{stem}.log", url, health
                        ) as pid:
                            if backend == "ollama":
                                with httpx.Client(
                                    base_url=url, timeout=60, trust_env=False
                                ) as http:
                                    response = http.post(
                                        "/api/create",
                                        json={
                                            "model": model,
                                            "from": base_name,
                                            "stream": False,
                                            "parameters": {
                                                "num_thread": threads,
                                                "num_batch": batch,
                                                "num_gpu": 0,
                                                "num_ctx": 1024,
                                            },
                                        },
                                    )
                                    response.raise_for_status()
                                prewarm(url, model)
                            target = {
                                "backend": backend,
                                "backend_version": "b7124"
                                if backend == "llama.cpp"
                                else "0.12.11",
                                "model": model,
                                "base_url": url + "/v1",
                                "compute": "cpu",
                                "server_hardware": self.cpu_name,
                                "server_os": self.os,
                                "model_format": "GGUF",
                                "quantization": quant,
                                "network": "loopback",
                                "runtime_settings": f"threads={threads}, batch={batch}, parallel=8, context_per_sequence=1024, gpu_layers=0",
                            }
                            for clients in CPU_CLIENTS:
                                self.measure(
                                    f"{stem}-c{clients}", target, pid, clients=clients
                                )
                            if (size, key, threads, batch) == (
                                "0.5b",
                                "q4_k_m",
                                4,
                                128,
                            ):
                                for rps in (0.5, 1, 2, 4, 8, 16, 32):
                                    self.measure(
                                        f"{stem}-rps{rps}", target, pid, rps=rps
                                    )
                                self.measure(
                                    f"{stem}-sharegpt-c4",
                                    target,
                                    pid,
                                    clients=4,
                                    sharegpt=True,
                                )
                                if self.args.locust and backend == "llama.cpp":
                                    self.measure(
                                        f"{stem}-locust-baseline-c4",
                                        target,
                                        pid,
                                        clients=4,
                                        sharegpt=True,
                                        locust=True,
                                    )

    def gpu(self, *, responses_only: bool = False) -> None:
        root = self.store / "runtimes"
        vllm = self.args.vllm or root / "vllm-0.10.2/bin/vllm"
        gpu = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
        ).strip()
        models = {"FP16": GPU_MODELS["FP16"]} if responses_only else GPU_MODELS
        for quant, (folder, revision) in models.items():
            weights = self.store / "models" / folder
            if not (weights / "model.safetensors").is_file():
                raise FileNotFoundError(weights / "model.safetensors")
            for seqs, prefix in (
                ((64, True),)
                if responses_only
                else ((8, False), (8, True), (64, False), (64, True))
            ):
                stem = f"vllm-{quant.lower()}-seq{seqs}-cache{int(prefix)}"
                port = self.args.port
                url = f"http://127.0.0.1:{port}"
                env = {
                    "CUDA_VISIBLE_DEVICES": "0",
                    "HF_HUB_OFFLINE": "1",
                    "VLLM_NO_USAGE_STATS": "1",
                    "VLLM_USE_V1": self.args.vllm_engine,
                    "VLLM_CONFIG_ROOT": str(self.output / "vllm-cache"),
                }
                model = f"qwen2.5-1.5b-{quant.lower()}"
                command = [
                    str(vllm),
                    "serve",
                    str(weights),
                    "--served-model-name",
                    model,
                    "--dtype",
                    "half",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--max-model-len",
                    "1024",
                    "--max-num-seqs",
                    str(seqs),
                    "--enforce-eager",
                    "--gpu-memory-utilization",
                    "0.7",
                    "--enable-prefix-caching"
                    if prefix
                    else "--no-enable-prefix-caching",
                ]
                if quant == "AWQ":
                    command.extend(["--quantization", "awq"])
                log_name = f"{stem}-responses" if responses_only else stem
                with serve(
                    command, env, self.logs / f"{log_name}.log", url, "/health"
                ) as pid:
                    prewarm(url, model)
                    target = {
                        "backend": "vllm",
                        "backend_version": self.args.vllm_version,
                        "model": model,
                        "base_url": url + "/v1",
                        "compute": "gpu",
                        "model_revision": revision,
                        "server_hardware": f"{gpu}; {self.cpu_name}",
                        "server_os": self.os,
                        "model_format": "safetensors",
                        "quantization": quant,
                        "network": "loopback",
                        "runtime_settings": f"max_num_seqs={seqs}, prefix_caching={str(prefix).lower()}, engine=V{self.args.vllm_engine}, context=1024, eager=true",
                    }
                    if responses_only:
                        self.measure(
                            f"{stem}-responses-c4",
                            {**target, "endpoint": "responses"},
                            pid,
                            clients=4,
                            common_prefix=64,
                        )
                        return
                    for clients in GPU_CLIENTS:
                        self.measure(
                            f"{stem}-c{clients}",
                            target,
                            pid,
                            clients=clients,
                            common_prefix=64,
                        )
                    if (seqs, prefix) == (64, True):
                        for rps in (0.5, 1, 2, 4, 8, 16, 32, 64, 128):
                            self.measure(
                                f"{stem}-rps{rps}",
                                target,
                                pid,
                                rps=rps,
                                common_prefix=64,
                            )
                        self.measure(
                            f"{stem}-sharegpt-c8",
                            target,
                            pid,
                            clients=8,
                            sharegpt=True,
                        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--suite", choices=["cpu", "gpu", "responses", "all"], default="all"
    )
    parser.add_argument("--duration", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--locust")
    parser.add_argument("--vllm", type=Path)
    parser.add_argument("--vllm-version", default="0.10.2")
    parser.add_argument("--vllm-engine", choices=["0", "1"], default="0")
    args = parser.parse_args()
    if args.duration <= 0 or args.warmup < 0:
        parser.error("--duration must be positive and --warmup nonnegative")
    if not 1 <= args.port <= 65533:
        parser.error("--port must be between 1 and 65533")
    if args.suite == "responses" and args.vllm_engine != "1":
        parser.error("--suite responses requires --vllm-engine 1 with vLLM 0.10.2")
    series = Series(args)
    try:
        if args.suite in {"all", "cpu"}:
            series.cpu()
        if args.suite in {"all", "gpu", "responses"}:
            series.gpu(responses_only=args.suite == "responses")
    finally:
        runs = sorted((series.output / "runs").glob("*/summary.json"))
        if runs:
            write_report([path.parent for path in runs], series.output / "report.html")
    if series.failed:
        print(
            "Profiles without successful runs: " + ", ".join(series.failed), flush=True
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
