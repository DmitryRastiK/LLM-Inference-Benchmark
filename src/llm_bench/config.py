"""Load and validate benchmark settings before issuing HTTP requests."""

import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Literal, TypeVar
from urllib.parse import urlsplit, urlunsplit

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from llm_bench import datasets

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
    endpoint: str = "chat/completions"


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
    arrival: str = "periodic"


@dataclass(frozen=True)
class WorkloadConfig:
    seed: int
    prompts: tuple[str, ...] = field(repr=False)
    max_tokens_by_prompt: tuple[int, ...] | None = None
    input_tokens_by_prompt: tuple[int, ...] | None = None
    dataset: str = "text"
    fingerprint: str | None = None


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
    publish_mlflow: bool = True


@dataclass(frozen=True)
class BenchConfig:
    target: TargetConfig
    load: LoadConfig
    workload: WorkloadConfig
    generation: GenerationConfig
    storage: StorageConfig
    api_key: str | None = field(repr=False)
    server_pid: int | None = None
    gpu_index: int | None = None
    sample_interval_s: float = 1.0


class _YamlModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _YamlTarget(_YamlModel):
    base_url: str = ""
    model: str = ""
    backend: str = "unknown"
    backend_version: str | None = None
    model_revision: str | None = None
    weights_digest: str | None = None
    model_format: str | None = None
    quantization: str | None = None
    compute: Literal["cpu", "gpu", "unknown"] = "unknown"
    server_hardware: str | None = None
    server_os: str | None = None
    network: str | None = None
    chat_template: str | None = None
    runtime_settings: str | None = None
    generation_defaults: str | None = None
    endpoint: Literal["chat/completions", "responses"] = "chat/completions"


class _YamlLoad(_YamlModel):
    mode: Literal["open-loop", "closed-loop"] = "closed-loop"
    arrival: Literal["poisson", "periodic"] | None = None
    duration_s: float = 30
    warmup_s: float = 5
    timeout_s: float = 60
    max_in_flight: int = 1
    concurrency: int | None = None
    think_time_s: float | None = None
    target_rps: float | None = None


class _YamlWorkload(_YamlModel):
    dataset: Literal["text", "sharegpt", "synthetic"] = "text"
    prompts_file: str | None = None
    tokenizer_file: str | None = None
    seed: int = 0
    count: int = 500
    input_min: int | None = None
    input_max: int | None = None
    output_min: int | None = None
    output_max: int | None = None
    prefix_tokens: int = 0
    input_distribution: dict[int, float] | None = None
    output_distribution: dict[int, float] | None = None


class _YamlGeneration(_YamlModel):
    stream: bool = True
    max_tokens: int = 64
    temperature: float = 0
    include_usage: bool = False


class _YamlStorage(_YamlModel):
    output_dir: str = "./runs"
    tracking_uri: str = "sqlite:///mlflow.db"
    publish_mlflow: bool = True


class _YamlTelemetry(_YamlModel):
    server_pid: int | None = None
    gpu_index: int | None = None
    sample_interval_s: float = 1


class _YamlScenario(_YamlModel):
    target: _YamlTarget
    workload: _YamlWorkload
    load: _YamlLoad = _YamlLoad()
    generation: _YamlGeneration = _YamlGeneration()
    storage: _YamlStorage = _YamlStorage()
    telemetry: _YamlTelemetry = _YamlTelemetry()


def _read_yaml(path: Path) -> dict[str, object]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError, RecursionError):
        raise ConfigError("Cannot read a valid YAML configuration") from None
    if not isinstance(document, dict) or not all(
        isinstance(key, str) for key in document
    ):
        raise ConfigError("YAML configuration must be a mapping")
    return document


def _validate_yaml(document: dict[str, object]) -> dict[str, object]:
    try:
        result: dict[str, object] = _YamlScenario.model_validate(document).model_dump(
            exclude_unset=True
        )
    except ValidationError:
        raise ConfigError("YAML configuration has invalid fields or types") from None
    return result


def load_config(path: Path, env: Mapping[str, str]) -> BenchConfig:
    """Load TOML or YAML and apply the supported environment overrides."""
    is_yaml = path.suffix.lower() in {".yaml", ".yml"}
    if is_yaml:
        document = _read_yaml(path)
        if "grid" in document:
            raise ConfigError("Use bench sweep for a YAML grid")
        document = _validate_yaml(document)
    else:
        try:
            with path.open("rb") as stream:
                document = tomllib.load(stream)
        except OSError:
            raise ConfigError("Cannot read the TOML configuration file") from None
        except ValueError:
            raise ConfigError(
                "Configuration must be valid UTF-8 TOML with supported values"
            ) from None
    return _load_config(document, path, env, is_yaml, {})


def load_sweep(path: Path, env: Mapping[str, str]) -> tuple[BenchConfig, ...]:
    """Validate every point of the YAML grid before issuing requests."""
    document = _read_yaml(path)
    grid = document.pop("grid", None)
    if not isinstance(grid, dict) or not grid:
        raise ConfigError("A sweep requires a nonempty YAML grid")
    fields: list[tuple[str, str]] = []
    choices: list[list[object]] = []
    sections: dict[str, type[_YamlModel]] = {
        "target": _YamlTarget,
        "load": _YamlLoad,
        "workload": _YamlWorkload,
        "generation": _YamlGeneration,
        "storage": _YamlStorage,
        "telemetry": _YamlTelemetry,
    }
    for key, values in grid.items():
        section, _, field_name = (
            key.partition(".") if isinstance(key, str) else ("", "", "")
        )
        model = sections.get(section)
        if (
            model is None
            or field_name not in model.model_fields
            or not isinstance(values, list)
            or not values
        ):
            raise ConfigError(
                "Grid axes must be known section.field keys with nonempty lists"
            )
        fields.append((section, field_name))
        choices.append(values)
    if math.prod(map(len, choices)) > 1024:
        raise ConfigError("A sweep is limited to 1024 profiles")

    configs = []
    cache: dict[str, WorkloadConfig] = {}
    for values in product(*choices):
        variant = dict(document)
        for (section, field_name), value in zip(fields, values, strict=True):
            original = variant.get(section, {})
            if not isinstance(original, dict):
                raise ConfigError("Grid sections must be mappings")
            variant[section] = {**original, field_name: value}
        configs.append(_load_config(_validate_yaml(variant), path, env, True, cache))
    return tuple(configs)


def _load_config(
    document: dict[str, object],
    path: Path,
    env: Mapping[str, str],
    is_yaml: bool,
    cache: dict[str, WorkloadConfig],
) -> BenchConfig:
    target = _section(document, "target")
    load = _section(document, "load")
    workload = _section(document, "workload")
    generation = _section(document, "generation")
    storage = _section(document, "storage")
    telemetry = _section(document, "telemetry")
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

    target_config = _load_target(target)
    generation_config = _load_generation(generation)
    workload_key = json.dumps(workload, sort_keys=True) if is_yaml else ""
    if not is_yaml or workload_key not in cache:
        current_workload = _load_workload(workload, path.parent)
        if is_yaml:
            cache[workload_key] = current_workload
    else:
        current_workload = cache[workload_key]
        workload.clear()

    caps = current_workload.max_tokens_by_prompt
    if caps and max(caps) > generation_config.max_tokens:
        caps = tuple(min(cap, generation_config.max_tokens) for cap in caps)
        current_workload = replace(current_workload, max_tokens_by_prompt=caps)

    if target_config.endpoint == "responses":
        if generation_config.max_tokens < 16 or (caps and min(caps) < 16):
            raise ConfigError("Responses max_output_tokens must be at least 16")
        if generation_config.include_usage:
            raise ConfigError("Responses includes usage without include_usage")

    config = BenchConfig(
        target=target_config,
        load=_load_profile(load, default_arrival="poisson" if is_yaml else "periodic"),
        workload=current_workload,
        generation=generation_config,
        storage=StorageConfig(
            output_dir=Path(_text(storage, "output_dir", "./runs")).absolute(),
            tracking_uri=_text(storage, "tracking_uri", "sqlite:///mlflow.db"),
            publish_mlflow=_take(storage, "publish_mlflow", bool, True),
        ),
        api_key=api_key,
        server_pid=_positive_int(telemetry, "server_pid", 1)
        if "server_pid" in telemetry
        else None,
        gpu_index=_gpu_index(telemetry),
        sample_interval_s=_number(telemetry, "sample_interval_s", 1.0, positive=True),
    )
    for name, table in (
        ("target", target),
        ("load", load),
        ("workload", workload),
        ("generation", generation),
        ("storage", storage),
        ("telemetry", telemetry),
    ):
        _check_unknown(table, name)
    return config


def _load_target(table: dict[str, object]) -> TargetConfig:
    compute = _text(table, "compute", "unknown")
    if compute not in {"cpu", "gpu", "unknown"}:
        raise ConfigError("compute must be cpu, gpu, or unknown")

    endpoint = _text(table, "endpoint", "chat/completions")
    if endpoint not in {"chat/completions", "responses"}:
        raise ConfigError("endpoint must be chat/completions or responses")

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
        endpoint=endpoint,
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


def _load_profile(table: dict[str, object], *, default_arrival: str) -> LoadConfig:
    mode = _text(table, "mode", "closed-loop")
    duration = _number(table, "duration_s", 30.0, positive=True)
    warmup = _number(table, "warmup_s", 5.0)
    timeout = _number(table, "timeout_s", 60.0, positive=True)
    max_in_flight = _positive_int(table, "max_in_flight", 1)
    if mode == "open-loop":
        arrival = _text(table, "arrival", default_arrival)
        if arrival not in {"periodic", "poisson"}:
            raise ConfigError("arrival must be periodic or poisson")
        return LoadConfig(
            mode,
            duration,
            warmup,
            timeout,
            max_in_flight,
            target_rps=_number(table, "target_rps", positive=True),
            arrival=arrival,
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
    kind = _text(table, "dataset", "text")
    seed = _take(table, "seed", int, 0)
    if kind in {"sharegpt", "synthetic"}:
        tokenizer = base / _text(table, "tokenizer_file")
        common = dict(
            count=_positive_int(table, "count", 500),
            seed=seed,
            input_min=_positive_int(table, "input_min", 64),
            input_max=_positive_int(table, "input_max", 256),
            output_min=_positive_int(table, "output_min", 16),
            output_max=_positive_int(table, "output_max", 64),
        )
        try:
            if kind == "sharegpt":
                result = datasets.load_sharegpt(
                    base / _text(table, "prompts_file"), tokenizer, **common
                )
            else:
                result = datasets.generate_synthetic(
                    tokenizer,
                    prefix_tokens=_take(table, "prefix_tokens", int, 0),
                    input_distribution=_take(table, "input_distribution", dict, {})
                    if "input_distribution" in table
                    else None,
                    output_distribution=_take(table, "output_distribution", dict, {})
                    if "output_distribution" in table
                    else None,
                    **common,
                )
        except datasets.DatasetError as error:
            raise ConfigError(str(error)) from None
        return WorkloadConfig(
            seed=seed,
            prompts=result.prompts,
            max_tokens_by_prompt=result.output_caps,
            input_tokens_by_prompt=result.input_tokens,
            dataset=kind,
            fingerprint=result.fingerprint,
        )
    if kind != "text":
        raise ConfigError("dataset must be text, sharegpt, or synthetic")

    prompt_file = base / _text(table, "prompts_file")
    try:
        prompts = tuple(prompt_file.read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeError, ValueError):
        raise ConfigError("Cannot read prompts_file as UTF-8") from None
    if not prompts or any(not prompt.strip() for prompt in prompts):
        raise ConfigError("prompts_file must contain one nonempty prompt per line")
    return WorkloadConfig(seed=seed, prompts=prompts)


def _gpu_index(table: dict[str, object]) -> int | None:
    if "gpu_index" not in table:
        return None
    value = _take(table, "gpu_index", int)
    if value < 0:
        raise ConfigError("gpu_index must be nonnegative")
    return value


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
