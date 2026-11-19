# LLM Inference Benchmark

Python CLI для нагрузочного тестирования inference-серверов через `POST /v1/chat/completions`. Требуются Python 3.12 и `uv`.

## Установка и проверка

```sh
uv sync --locked
uv run --locked bench --help
uv run --locked bench run --help
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src
uv run --locked pytest -m "not slow" --cov=llm_bench --cov-fail-under=70
```

Для установки Git-хуков выполните `uv run --locked pre-commit install`.

## Конфигурация

Точка входа `bench` находится в `src/llm_bench/cli.py`. `src/llm_bench/config.py` загружает TOML и набор промптов. `src/llm_bench/client.py` выполняет отдельные запросы с JSON- или SSE-ответом, а `src/llm_bench/load.py` запускает фазы прогрева и измерения. `src/llm_bench/metrics.py` рассчитывает сводку из результатов измерения. Формулы можно проверить на фиксированных данных командой `uv run --locked pytest -q tests/test_metrics.py`.

Минимальный файл для проверки конфигурации — `benchmark.toml`.

```toml
[target]
base_url = "http://127.0.0.1:11434/v1"
model = "qwen2.5:0.5b"

[workload]
prompts_file = "prompts.txt"
```

`prompts.txt` хранится рядом с TOML в UTF-8. В каждой строке нужен один непустой промпт. `BENCH_BASE_URL`, `BENCH_MODEL` и `MLFLOW_TRACKING_URI` имеют приоритет над TOML. Ключ inference API задаётся через `BENCH_API_KEY`.

`uv run --locked bench run --config benchmark.toml` проверяет конфигурацию. Каркас сообщает кодом 1, что запуск нагрузки ещё недоступен. Некорректные параметры дают код 2. Подключение нагрузки к CLI, `bench report` и `bench demo` относятся к следующим этапам. [Архитектура и настройки](docs/architecture.md) · [План реализации](docs/implementation-plan.md)
