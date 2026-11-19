import asyncio
import os
from pathlib import Path

import pytest

from llm_bench.client import ChatClient
from llm_bench.config import load_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    ("backend", "port", "prefix"),
    [("ollama", 11434, "ollama"), ("llama.cpp", 8080, "llama-cpp")],
)
@pytest.mark.parametrize("size", ["0.5b", "1.5b"])
@pytest.mark.parametrize(
    ("quantization", "suffix"), [("Q4_K_M", "q4-k-m"), ("Q8_0", "q8-0")]
)
def test_cpu_profile_loads(
    backend: str, port: int, prefix: str, size: str, quantization: str, suffix: str
) -> None:
    model = f"qwen2.5-{size}-{suffix}"
    config = load_config(EXAMPLES / f"{prefix}-{model}.toml", {})

    assert config.target.base_url == f"http://127.0.0.1:{port}/v1"
    assert config.target.model == model
    assert config.target.backend == backend
    assert config.target.compute == "cpu"
    assert config.target.model_format == "GGUF"
    assert config.target.quantization == quantization
    assert config.generation.stream and config.generation.include_usage


def test_vllm_profile_loads_with_remote_endpoint() -> None:
    endpoint = "https://gpu.example.invalid/v1"
    config = load_config(
        EXAMPLES / "vllm-qwen2.5-1.5b-fp16.toml", {"BENCH_BASE_URL": endpoint}
    )

    assert config.target.base_url == endpoint
    assert config.target.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config.target.backend == "vllm"
    assert config.target.compute == "gpu"
    assert config.target.model_format == "Safetensors"
    assert config.generation.stream and config.generation.include_usage


@pytest.mark.slow
def test_real_backend_stream() -> None:
    """Check streaming TTFT and require only completion tokens if usage is requested."""
    path = os.environ.get("BENCH_REAL_BACKEND_CONFIG")
    if not path:
        pytest.skip(
            "Set BENCH_REAL_BACKEND_CONFIG to the benchmark TOML for a real server"
        )
    config = load_config(Path(path), os.environ)
    assert config.generation.stream, "The smoke profile must enable streaming"

    async def run() -> None:
        async with ChatClient(config) as client:
            started_at = asyncio.get_running_loop().time()
            result = await client.complete(
                config.workload.prompts[0],
                started_at + config.load.timeout_s,
                started_at,
            )

        assert result.status == "ok", result
        assert result.ttft_s is not None
        assert result.latency_s is not None
        assert 0 <= result.ttft_s <= result.latency_s
        if config.generation.include_usage:
            assert result.usage is not None
            assert (
                result.usage.completion_tokens is not None
                and result.usage.completion_tokens > 0
            )

    asyncio.run(run())
