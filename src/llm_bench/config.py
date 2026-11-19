"""Load and validate benchmark settings before issuing HTTP requests."""

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit, urlunsplit

_T = TypeVar("_T")


class ConfigError(ValueError):
    """The benchmark configuration is invalid or unreadable."""


@dataclass(frozen=True)
class TargetConfig:
    base_url: str = field(repr=False)
    model: str
    backend: str
    backend_version: str | None
    model_revision: str | None
    weights_digest: str | None
    model_format: str | None
    quantization: str | None
    compute: str
    server_hardware: str | None
    server_os: str | None
    network: str | None
    chat_template: str | None
    runtime_settings: str | None
    generation_defaults: str | None


@dataclass(frozen=True)
class LoadConfig:
    mode: str
    duration_s: float
    warmup_s: float
    timeout_s: float
    max_in_flight: int
    concurrency: int | None = None
    think_time_s: float | None = None
    target_rps: float | None = None


@dataclass(frozen=True)
class WorkloadConfig:
    seed: int
    prompts: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True)
class GenerationConfig:
    stream: bool
    max_tokens: int
    temperature: float
    include_usage: bool


@dataclass(frozen=True)
class StorageConfig:
    output_dir: Path
    tracking_uri: str = field(repr=False)


@dataclass(frozen=True)
class BenchConfig:
    target: TargetConfig
    load: LoadConfig
    workload: WorkloadConfig
    generation: GenerationConfig
    storage: StorageConfig
    api_key: str | None = field(repr=False)


def load_config(path: Path, env: Mapping[str, str]) -> BenchConfig:
    """Load TOML and apply the supported environment overrides."""
    try:
        with path.open("rb") as stream:
            document: dict[str, object] = tomllib.load(stream)
    except OSError:
        raise ConfigError("Cannot read the TOML configuration file") from None
    except ValueError:
        raise ConfigError(
            "Configuration must be valid UTF-8 TOML with supported values"
        ) from None

    target = _section(document, "target")
    load = _section(document, "load")
    workload = _section(document, "workload")
    generation = _section(document, "generation")
    storage = _section(document, "storage")
    _check_unknown(document, "configuration")

    for variable, table, name in (
        ("BENCH_BASE_URL", target, "base_url"),
        ("BENCH_MODEL", target, "model"),
        ("MLFLOW_TRACKING_URI", storage, "tracking_uri"),
    ):
        if variable in env:
            table[name] = env[variable]

    api_key = env.get("BENCH_API_KEY") or None
    if api_key and any(not 33 <= ord(char) <= 126 for char in api_key):
        raise ConfigError("BENCH_API_KEY must contain only printable non-space ASCII")

    config = BenchConfig(
        target=_load_target(target),
        load=_load_profile(load),
        workload=_load_workload(workload, path.parent),
        generation=_load_generation(generation),
        storage=StorageConfig(
            output_dir=Path(_text(storage, "output_dir", "./runs")).absolute(),
            tracking_uri=_text(storage, "tracking_uri", "sqlite:///mlflow.db"),
        ),
        api_key=api_key,
    )
    for name, table in (
        ("target", target),
        ("load", load),
        ("workload", workload),
        ("generation", generation),
        ("storage", storage),
    ):
        _check_unknown(table, name)
    return config


def _load_target(table: dict[str, object]) -> TargetConfig:
    compute = _text(table, "compute", "unknown")
    if compute not in {"cpu", "gpu", "unknown"}:
        raise ConfigError("compute must be cpu, gpu, or unknown")

    return TargetConfig(
        base_url=_base_url(_text(table, "base_url")),
        model=_text(table, "model"),
        backend=_text(table, "backend", "unknown"),
        backend_version=_optional_text(table, "backend_version"),
        model_revision=_optional_text(table, "model_revision"),
        weights_digest=_optional_text(table, "weights_digest"),
        model_format=_optional_text(table, "model_format"),
        quantization=_optional_text(table, "quantization"),
        compute=compute,
        server_hardware=_optional_text(table, "server_hardware"),
        server_os=_optional_text(table, "server_os"),
        network=_optional_text(table, "network"),
        chat_template=_optional_text(table, "chat_template"),
        runtime_settings=_optional_text(table, "runtime_settings"),
        generation_defaults=_optional_text(table, "generation_defaults"),
    )


def _base_url(value: str) -> str:
    message = "base_url must be an HTTP(S) URL ending in /v1 without credentials, query or fragment"
    if any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value
    ) or any(char in value for char in "?#\\"):
        raise ConfigError(message)
    try:
        parts = urlsplit(value)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ConfigError(message) from None

    path = parts.path.removesuffix("/")
    if (
        parts.scheme not in {"http", "https"}
        or not host
        or any(char in parts.netloc for char in '<>"{}|^`')
        or parts.username is not None
        or port == 0
        or not path.endswith("/v1")
    ):
        raise ConfigError(message)
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _load_profile(table: dict[str, object]) -> LoadConfig:
    mode = _text(table, "mode", "closed-loop")
    duration = _number(table, "duration_s", 30.0, positive=True)
    warmup = _number(table, "warmup_s", 5.0)
    timeout = _number(table, "timeout_s", 60.0, positive=True)
    max_in_flight = _positive_int(table, "max_in_flight", 1)
    if mode == "open-loop":
        return LoadConfig(
            mode,
            duration,
            warmup,
            timeout,
            max_in_flight,
            target_rps=_number(table, "target_rps", positive=True),
        )
    if mode != "closed-loop":
        raise ConfigError("mode must be closed-loop or open-loop")
    concurrency = _positive_int(table, "concurrency", 1)
    if concurrency > max_in_flight:
        raise ConfigError("concurrency cannot exceed max_in_flight")
    return LoadConfig(
        mode,
        duration,
        warmup,
        timeout,
        max_in_flight,
        concurrency=concurrency,
        think_time_s=_number(table, "think_time_s", 0.0),
    )


def _load_workload(table: dict[str, object], base: Path) -> WorkloadConfig:
    prompt_file = base / _text(table, "prompts_file")
    try:
        prompts = tuple(prompt_file.read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeError, ValueError):
        raise ConfigError("Cannot read prompts_file as UTF-8") from None
    if not prompts or any(not prompt.strip() for prompt in prompts):
        raise ConfigError("prompts_file must contain one nonempty prompt per line")
    return WorkloadConfig(seed=_take(table, "seed", int, 0), prompts=prompts)


def _load_generation(table: dict[str, object]) -> GenerationConfig:
    temperature = _number(table, "temperature", 0.0)
    if temperature > 2.0:
        raise ConfigError("temperature must be between 0 and 2")
    return GenerationConfig(
        stream=_take(table, "stream", bool, True),
        max_tokens=_positive_int(table, "max_tokens", 64),
        temperature=temperature,
        include_usage=_take(table, "include_usage", bool, False),
    )


def _section(document: dict[str, object], name: str) -> dict[str, object]:
    return _take(document, name, dict, {})


def _check_unknown(table: dict[str, object], name: str) -> None:
    if table:
        raise ConfigError(
            f"Unknown or inapplicable keys in {name}: {', '.join(sorted(table))}"
        )


def _take(
    table: dict[str, object], name: str, kind: type[_T], default: _T | None = None
) -> _T:
    value = table.pop(name, default)
    if type(value) is not kind:
        raise ConfigError(f"{name} must have type {kind.__name__}")
    return value


def _text(table: dict[str, object], name: str, default: str | None = None) -> str:
    value = _take(table, name, str, default)
    if not value.strip() or "\x00" in value:
        raise ConfigError(f"{name} must be nonempty text without NUL characters")
    return value


def _optional_text(table: dict[str, object], name: str) -> str | None:
    return _text(table, name) if name in table else None


def _positive_int(table: dict[str, object], name: str, default: int) -> int:
    value = _take(table, name, int, default)
    if value < 1:
        raise ConfigError(f"{name} must be a positive integer")
    return value


def _number(
    table: dict[str, object],
    name: str,
    default: float | None = None,
    *,
    positive: bool = False,
) -> float:
    message = (
        f"{name} must be a finite {'positive' if positive else 'nonnegative'} number"
    )
    value = table.pop(name, default)
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        raise ConfigError(message)
    try:
        result = float(value)
    except OverflowError:
        raise ConfigError(message) from None
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ConfigError(message)
    return result
