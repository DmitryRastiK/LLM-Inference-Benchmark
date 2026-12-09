import sys
from pathlib import Path

import pytest

from llm_bench.cli import main
from llm_bench.config import ConfigError, load_config

VALID_CONFIG = """\
[target]
base_url = "http://localhost:8000/proxy/v1/"
model = "configured-model"

[workload]
prompts_file = "prompts.txt"
seed = 17
"""


@pytest.fixture
def settings(tmp_path: Path) -> Path:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "prompts.txt").write_text(
        "Первый запрос\nSecond prompt\n", encoding="utf-8"
    )
    path = config_dir / "run.toml"
    path.write_text(VALID_CONFIG, encoding="utf-8")
    return path


def test_env_overrides_toml(settings: Path) -> None:
    config = load_config(
        settings,
        {
            "BENCH_BASE_URL": "https://example.com/proxy/v1/",
            "BENCH_MODEL": "other-model",
            "BENCH_API_KEY": "secret-api-key",
            "MLFLOW_TRACKING_URI": "sqlite:///other.db",
            "BENCH_DURATION_S": "invalid-unrecognized-override",
        },
    )

    assert config.target.base_url == "https://example.com/proxy/v1"
    assert config.target.model == "other-model"
    assert config.api_key == "secret-api-key"
    assert "secret-api-key" not in repr(config)
    assert config.storage.tracking_uri == "sqlite:///other.db"


def test_relative_paths_use_their_documented_base(
    settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(settings, {})

    assert config.target.base_url == "http://localhost:8000/proxy/v1"
    assert config.target.model == "configured-model"
    assert config.workload.seed == 17
    assert config.workload.prompts == ("Первый запрос", "Second prompt")
    assert config.storage.output_dir == tmp_path / "runs"
    assert config.storage.tracking_uri == "sqlite:///mlflow.db"


def test_open_loop_config_has_its_own_parameters(settings: Path) -> None:
    settings.write_text(
        VALID_CONFIG + '\n[load]\nmode = "open-loop"\ntarget_rps = 2.5\n',
        encoding="utf-8",
    )

    config = load_config(settings, {})

    assert config.load.mode == "open-loop"
    assert config.load.target_rps == 2.5
    assert config.load.concurrency is None


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ('[load]\nmode = "open-loop"\ntarget_rps = "fast"', "target_rps"),
        ('[load]\nmode = "open-loop"\ntarget_rps = inf', "target_rps"),
        ('[load]\nmode = "open-loop"\ntarget_rps = 0', "target_rps"),
        ('[load]\nmode = "open-loop"\ntarget_rps = true', "target_rps"),
        ('[load]\nmode = "open-loop"', "target_rps"),
        (
            '[load]\nmode = "open-loop"\ntarget_rps = 1\nthink_time_s = 0',
            "think_time_s",
        ),
        ("[load]\ntarget_rps = 1", "target_rps"),
        ("[load]\nconcurrency = 3\nmax_in_flight = 2", "concurrency"),
        ("[load]\nduration_s = 0", "duration_s"),
        ("[load]\nwarmup_s = -1", "warmup_s"),
        ("[load]\ntimeout_s = nan", "timeout_s"),
        ("[generation]\nmax_tokens = false", "max_tokens"),
        ("[load]\nextra = 1", "extra"),
        ("[extra]", "extra"),
    ],
)
def test_invalid_config(settings: Path, section: str, field: str) -> None:
    settings.write_text(VALID_CONFIG + "\n" + section, encoding="utf-8")

    with pytest.raises(ConfigError, match=field):
        load_config(settings, {})


@pytest.mark.parametrize(
    "url",
    [
        "http://user:secret@localhost/v1",
        "http://localhost/v1?token=secret",
        "http://localhost/v1?",
        "http://localhost/v1#secret",
        "http://localhost:bad/v1",
        "http://{HOST}/v1",
        "http://<invalid>/v1",
        "http://local\x7fhost/v1",
        "localhost/v1",
        "http://localhost/chat/completions",
        "http://localhost/v1//",
    ],
)
def test_invalid_endpoint_is_rejected_without_logging_value(
    settings: Path, url: str
) -> None:
    with pytest.raises(ConfigError, match="base_url") as error:
        load_config(settings, {"BENCH_BASE_URL": url})

    assert url not in str(error.value)


def test_ipv6_endpoint_preserves_reverse_proxy_path(settings: Path) -> None:
    config = load_config(settings, {"BENCH_BASE_URL": "http://[::1]:8000/proxy/v1/"})

    assert config.target.base_url == "http://[::1]:8000/proxy/v1"


@pytest.mark.parametrize("content", ["", " \n\t\n", "first prompt\n\nsecond prompt"])
def test_prompt_file_requires_nonempty_lines(settings: Path, content: str) -> None:
    (settings.parent / "prompts.txt").write_text(content, encoding="utf-8")

    with pytest.raises(ConfigError, match="prompts_file"):
        load_config(settings, {})


def test_cli_reports_bad_config_as_input_error(
    settings: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BENCH_BASE_URL", "https://example.com/v1?key=secret")

    with pytest.raises(SystemExit) as error:
        main(["run", "--config", str(settings)])

    output = capsys.readouterr()
    assert error.value.code == 2
    assert "base_url" in output.err
    assert "secret" not in output.err
    assert not output.out


def test_cli_reports_unreadable_toml_integer(
    settings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings.write_text(
        VALID_CONFIG.replace("seed = 17", "seed = " + "1" * 4301), encoding="utf-8"
    )
    old_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        with pytest.raises(SystemExit) as error:
            main(["run", "--config", str(settings)])
    finally:
        sys.set_int_max_str_digits(old_limit)

    assert error.value.code == 2
    assert "TOML" in capsys.readouterr().err


def test_yaml_sweep_expands_validated_poisson_profiles(settings: Path) -> None:
    from llm_bench.config import load_sweep

    path = settings.with_suffix(".yaml")
    path.write_text(
        """
target:
  base_url: http://localhost:8000/v1
  model: qwen
  endpoint: responses
load:
  mode: open-loop
  max_in_flight: 16
workload:
  prompts_file: prompts.txt
grid:
  load.target_rps: [0.5, 1, 2, 4]
""",
        encoding="utf-8",
    )
    configs = load_sweep(path, {})

    assert [cfg.load.target_rps for cfg in configs] == [0.5, 1, 2, 4]
    assert all(cfg.load.arrival == "poisson" for cfg in configs)
    assert all(cfg.target.endpoint == "responses" for cfg in configs)
    assert configs[0].workload is configs[-1].workload
    with pytest.raises(ConfigError, match="sweep"):
        load_config(path, {})


@pytest.mark.parametrize(
    "grid",
    [
        "load.target_rps: [1, 'secret-invalid-input']",
        "target.secret-invalid-input: [1]",
        "workload.seed: []",
        "load.target_rps: [true]",
    ],
)
def test_yaml_sweep_rejects_bad_variants_without_echoing_input(
    settings: Path, grid: str
) -> None:
    from llm_bench.config import load_sweep

    path = settings.with_suffix(".yaml")
    path.write_text(
        "target:\n  base_url: http://localhost/v1\n  model: qwen\n"
        "load:\n  mode: open-loop\n  target_rps: 1\n"
        f"workload:\n  prompts_file: prompts.txt\ngrid:\n  {grid}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as error:
        load_sweep(path, {})

    assert "secret-invalid-input" not in str(error.value)
