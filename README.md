# LLM Inference Benchmark

Python CLI для нагрузочного тестирования inference-серверов через `POST /v1/chat/completions`. Требуются Python 3.12 и `uv`.

## Установка и проверка

```sh
uv sync --locked
uv run --locked bench --help
uv run --locked bench run --help
uv run --locked bench report --help
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src
uv run --locked pytest -m "not slow" --cov=llm_bench --cov-fail-under=70
```

Для установки Git-хуков выполните `uv run --locked pre-commit install`.

## Запуск бенчмарка

Точка входа `bench` находится в `src/llm_bench/cli.py`. `src/llm_bench/config.py` загружает TOML и набор промптов. Клиент `client.py` выполняет запросы, `load.py` запускает прогрев и измерение, `metrics.py` рассчитывает сводку, а `storage.py` сохраняет и регистрирует результат.

Минимальный файл для проверки конфигурации — `benchmark.toml`.

```toml
[target]
base_url = "http://127.0.0.1:11434/v1"
model = "qwen2.5:0.5b"

[workload]
prompts_file = "prompts.txt"
```

`prompts.txt` хранится рядом с TOML в UTF-8. В каждой строке нужен один непустой промпт. `BENCH_BASE_URL`, `BENCH_MODEL` и `MLFLOW_TRACKING_URI` имеют приоритет над TOML. Ключ inference API задаётся через `BENCH_API_KEY`.

Укажите в `base_url` адрес работающего OpenAI-compatible сервера и запустите из рабочего каталога.

```sh
uv run --locked bench run --config benchmark.toml
```

По умолчанию сохраняются `runs/<UUID>/manifest.json`, `requests.jsonl` и `summary.json`. После записи запуск регистрируется в MLflow с локальной базой `mlflow.db` и копиями артефактов в `mlruns/`. Секция `[storage]` задаёт другой каталог `output_dir` и `tracking_uri`. Стандартный вывод содержит JSON с `run_dir`, `run_id` и `mlflow_run_id`. События прогона записываются в stderr как JSON.

| Код | Результат |
| --- | --- |
| `0` | Полный прогон с успешными измерениями зарегистрирован в MLflow. |
| `1` | Сбой, достижение лимита записей или отсутствие успешных измерений. При отказе MLflow локальный каталог доступен по `run_dir`. |
| `2` | Ошибка входных параметров. |
| `130` | Прогон прерван. Если измерение уже началось, собранные записи сохраняются. |

Формулы, локальную SQLite и обработку ошибок CLI можно проверить без модели.

```sh
uv run --locked pytest -q tests/test_metrics.py tests/test_storage.py tests/test_cli.py
```

[Архитектура и настройки](docs/architecture.md) · [План реализации](docs/implementation-plan.md)

## HTML-отчёт

Передайте команде один или несколько каталогов `run_dir` из вывода `bench run`.

```sh
uv run --locked bench report runs/UUID --output report.html
uv run --locked bench report runs/UUID-1 runs/UUID-2 --output comparison.html
```

Откройте HTML в браузере. Он содержит таблицы, графики задержки и пропускной способности, условия прогонов и предупреждения о неполных данных. Отчёт читает локальные `manifest.json` и `summary.json` и работает без подключения к MLflow.
