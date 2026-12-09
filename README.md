# LLM Inference Benchmark

Python CLI для нагрузочного тестирования inference-серверов через OpenAI-совместимые `POST /v1/chat/completions` и `POST /v1/responses`. Требуются Python 3.12 и `uv`.

## Демонстрация без модели

```sh
uv run --locked bench demo
```

Команда запускает локальную SSE-заглушку, проводит два прогона (`closed-loop` и `open-loop`) и останавливает сервер. В `runs/demo-<UUID>/` остаются два набора артефактов, SQLite `tracking.db`, копии артефактов MLflow и `report.html`. Выходной JSON содержит `demo_dir`, путь `report` и идентификаторы обоих прогонов. Результаты помечены в отчёте как демонстрационные.

```mermaid
flowchart LR
    CLI["bench run / bench sweep / bench demo"] --> Load["Планировщик и HTTP-клиент"]
    Load --> Backend["Inference-сервер или SSE-заглушка"]
    Load --> Summary["События и метрики"]
    Summary --> Runs["JSON, Parquet, TensorBoard"]
    Runs --> MLflow["MLflow Tracking / SQLite"]
    Runs --> Report["bench report / HTML"]
    Runs --> Dashboard["bench dashboard / Streamlit"]
```

HTTP, планирование и замеры выполняются в одном асинхронном процессе. Запись и регистрация начинаются после завершения измерения. Локальные файлы остаются доступны при сбое MLflow.

## Установка и проверка

```sh
uv sync --locked
uv run --locked bench --help
uv run --locked bench run --help
uv run --locked bench report --help
uv run --locked bench demo --help
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src
uv run --locked pytest -m "not slow" --cov=llm_bench --cov-fail-under=70
uv run --locked pre-commit run --all-files
```

Для установки Git-хуков выполните `uv run --locked pre-commit install`.

## Запуск бенчмарка

Точка входа `bench` находится в `src/llm_bench/cli.py`. `src/llm_bench/config.py` загружает TOML или YAML и набор промптов. Клиент `client.py` выполняет запросы, `load.py` запускает прогрев и измерение, `metrics.py` рассчитывает сводку, а `storage.py` сохраняет и регистрирует результат.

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

Каждый прогон сохраняет `manifest.json`, `requests.jsonl`, `requests.parquet`, `summary.json` и события TensorBoard в `runs/<UUID>/`. После записи запуск регистрируется в MLflow с локальной базой `mlflow.db` и копиями артефактов в `mlruns/`. Секция `[storage]` задаёт другой каталог `output_dir` и `tracking_uri`. Стандартный вывод содержит JSON с `run_dir`, `run_id` и `mlflow_run_id`. События прогона записываются в stderr как JSON.

| Код | Результат |
| --- | --- |
| `0` | Полный прогон с успешными измерениями сохранён локально. При включённой публикации зарегистрирован в MLflow. |
| `1` | Сбой, достижение лимита записей или отсутствие успешных измерений. При отказе MLflow локальный каталог доступен по `run_dir`. |
| `2` | Ошибка входных параметров. |
| `130` | Прогон прерван. Если измерение уже началось, собранные записи сохраняются. |

Формулы, локальную SQLite и обработку ошибок CLI можно проверить без модели.

```sh
uv run --locked pytest -q tests/test_metrics.py tests/test_storage.py tests/test_cli.py
```

[Архитектура и настройки](docs/architecture.md) · [План реализации](docs/implementation-plan.md)

## Сетка нагрузок и сырые данные

Команда `bench run` читает TOML и YAML. В YAML для открытого цикла по умолчанию используются пуассоновские поступления. Пример [poisson-sweep.yaml](examples/poisson-sweep.yaml) задаёт сетку от 0,5 до 32 запросов/с для llama.cpp. Запускайте её при работающем сервере на указанном в файле адресе.

```bash
uv run --locked bench sweep --config examples/poisson-sweep.yaml --p95-limit 2
uv run --locked bench dashboard runs
uv run --locked tensorboard --logdir runs
```

`--p95-limit 2` выбирает наибольший проверенный RPS, при котором p95 полной задержки ниже 2 секунд, есть минимум 20 успешных ответов и отсутствуют ошибки и пропуски. Повторный запуск с другими RPS уточняет границу. Сырые замеры доступны в `requests.parquet`, а при настроенном сборе CPU или GPU — и в `system.parquet`. События TensorBoard записываются рядом с JSON и Parquet. Streamlit читает их из каталогов прогонов. Параметры наборов ShareGPT и synthetic, настройки сбора системных метрик и команды экспериментов приведены в [описании доработок](docs/benchmark-feedback.md).

## HTML-отчёт

Передайте команде один или несколько каталогов `run_dir` из вывода `bench run`.

```sh
uv run --locked bench report runs/UUID --output report.html
uv run --locked bench report runs/UUID-1 runs/UUID-2 --output comparison.html
```

Откройте HTML в браузере. Он содержит таблицы, графики задержки и пропускной способности, условия прогонов и предупреждения о неполных данных. Отчёт читает локальные `manifest.json` и `summary.json`. Распределение TTFT строится по сырым запросам из Parquet или JSONL. Подключение к MLflow не требуется.

Для просмотра обычных прогонов в MLflow запустите UI из того же рабочего каталога и откройте `http://127.0.0.1:5000`.

```sh
uv run --locked mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

## Docker и CI

Чтобы запустить демонстрацию без модели, используйте опубликованный образ для `linux/amd64`. [Docker Hub](https://hub.docker.com/r/dmitrytorov/llm-inference-benchmark/tags)

```sh
docker run --rm dmitrytorov/llm-inference-benchmark:latest demo
```

Для запуска текущей версии с Parquet, TensorBoard и Streamlit соберите образ из исходников этой ветки.

```sh
docker build -t llm-inference-benchmark:local .
docker run --rm llm-inference-benchmark:local demo
```

В образ входят Python 3.12 и зависимости из `uv.lock`. Inference-сервер запускается отдельно. SQLite используется внутри процесса CLI. Чтобы сохранить `runs/`, `mlflow.db` и `mlruns/` при настройках по умолчанию, подключите каталог или том к рабочему каталогу `/home/bench` и дайте пользователю контейнера с UID 10001 право записи. Сценарий GitHub Actions проверяет проект, запускает демонстрацию и собирает образ. Модель в CI не требуется. [Конфигурация CI](.github/workflows/ci.yml)

## Реальные модели на CPU

В [examples/](examples/) есть восемь профилей для Ollama и llama.cpp. Для одинаковых весов импортируйте в оба сервера один официальный GGUF. Ревизия и SHA-256 каждого файла указаны в соответствующем TOML. Например, Qwen2.5-0.5B-Instruct `Q4_K_M` можно получить так.

```sh
mkdir -p models
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' \
  -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf
sha256sum models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

Для `Q8_0` замените суффикс файла на `-q8_0.gguf`. Для модели 1.5B используйте `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, ревизию `91cad51170dc346986eccefdc2dd33a9da36ead9` и имя `qwen2.5-1.5b-instruct-<квант>.gguf`. Сверьте вывод `sha256sum` с `weights_digest` профиля. [Файлы модели 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) · [Файлы модели 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9)

Для CPU-проверки используйте контекст 2048, четыре потока и один параллельный запрос. Запускайте по одному бэкенду за раз. Для [Ollama v0.12.11](https://github.com/ollama/ollama/releases/tag/v0.12.11) запустите сервер и импортируйте веса в другом терминале.

```sh
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

```sh
cat > models/Modelfile <<'EOF'
FROM ./qwen2.5-0.5b-instruct-q4_k_m.gguf
PARAMETER num_ctx 2048
PARAMETER num_thread 4
PARAMETER num_gpu 0
EOF
ollama create qwen2.5-0.5b-q4-k-m -f models/Modelfile
uv run --locked bench run --config examples/ollama-qwen2.5-0.5b-q4-k-m.toml
```

Для [llama.cpp b7124](https://github.com/ggml-org/llama.cpp/releases/tag/b7124) запустите CPU-бинарник и затем CLI в другом терминале.

```sh
llama-server --host 127.0.0.1 --port 8080 \
  --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --alias qwen2.5-0.5b-q4-k-m \
  --ctx-size 2048 --threads 4 --threads-batch 4 --parallel 1 --n-gpu-layers 0
```

```sh
uv run --locked bench run --config examples/llama-cpp-qwen2.5-0.5b-q4-k-m.toml
```

Для другой комбинации используйте файл весов и псевдоним модели из соответствующего TOML. Для отдельной проверки API укажите путь к профилю явно.

```sh
BENCH_REAL_BACKEND_CONFIG=examples/llama-cpp-qwen2.5-0.5b-q4-k-m.toml \
  uv run --locked pytest -q -m slow tests/test_real_backend.py
```

Укажите в копии профиля фактическую версию рантайма, оборудование, ОС, сеть, шаблон чата и настройки сервера. Для сравнения выполните минимум три повтора с одинаковыми весами, промптами, seed, прогревом и профилем нагрузки. Для длинных запросов используйте отдельную серию с `prompts-long.txt`. После таймаутов и перегрузки дождитесь освобождения сервера или перезапустите его, затем зафиксируйте состояние перед повтором. [Методика и формулы](docs/requirements.md#методика-сравнений)

### Статус CPU-профилей

Таблица относится к прогонам на локальном ноутбуке.

| Qwen2.5-Instruct | GGUF | Ollama v0.12.11 | llama.cpp b7124 |
| --- | --- | --- | --- |
| 0.5B | `Q4_K_M` | Smoke прошёл на CPU | Smoke прошёл на CPU |
| 0.5B | `Q8_0` | Прогон не выполнен | Прогон не выполнен |
| 1.5B | `Q4_K_M` | Прогон не выполнен | Прогон не выполнен |
| 1.5B | `Q8_0` | Прогон не выполнен | Прогон не выполнен |

Оба прогона выполнили команды `bench run` из примеров выше с подстановкой временных loopback-портов и фактических метаданных. Использованы файл `qwen2.5-0.5b-instruct-q4_k_m.gguf` с проверенным SHA-256 из TOML, `prompts-short.txt`, seed 17, streaming, closed-loop с одним активным запросом, прогрев 5 с, измерение 30 с, таймаут 60 с, `max_tokens = 64` и `temperature = 0`.

Хост проверки — AMD Ryzen 5 5500U, 14 ГиБ ОЗУ по `free -h`, Ubuntu 22.04, Linux 6.8. Ollama использовал CPU-библиотеки из исходников v0.12.11 в контейнере Debian 12 с лимитами 4 CPU и 2 ГиБ. llama.cpp использовал официальный CPU-бинарник b7124 на хосте. Логи обоих серверов подтвердили работу на CPU. В хосте есть встроенная AMD Radeon Graphics. Проверка на физическом хосте без GPU остаётся открытой.

| Бэкенд | Успешные запросы | TTFT, N | TTFT p50 | Generated tokens/s | Покрытие usage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ollama | 25 | 25 | 203,4 мс | 51,89 | 100% |
| llama.cpp | 34 | 34 | 22,6 мс | 56,87 | 100% |

Оба прогона зарегистрированы в SQLite/MLflow и прошли отдельный streaming smoke-тест. Эта серия проверяет работоспособность профилей по одному прогону на бэкенд. [Журнал проверки](docs/implementation-plan.md#журнал)

## Результаты на RTX 5060 Ti

Проверочная серия на `gpu-server-2` от 6 декабря 2026 года. Клиент и сервер работали на одной машине. Каждая строка представляет один потоковый прогон Qwen2.5-Instruct в режиме closed-loop с одним активным запросом, 5 с прогрева, 30 с подачи измеряемых запросов и лимитом 64 выходных токена на ответ.

| Бэкенд | Модель | Веса | Успешные запросы | TTFT p50 / p95 / p99, мс | Полная задержка p50 / p95 / p99, мс | Выходные токены/с |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Ollama | 0.5B | `Q4_K_M` | 119 | 72,2 / 76,0 / 77,2 | 254,3 / 258,3 / 259,1 | 251,1 |
| Ollama | 0.5B | `Q8_0` | 112 | 71,8 / 75,5 / 77,4 | 269,6 / 273,0 / 275,5 | 237,0 |
| Ollama | 1.5B | `Q4_K_M` | 98 | 73,5 / 79,4 / 82,9 | 366,5 / 374,7 / 377,0 | 165,5 |
| Ollama | 1.5B | `Q8_0` | 67 | 75,4 / 80,1 / 87,7 | 452,5 / 457,6 / 464,8 | 141,2 |
| llama.cpp | 0.5B | `Q4_K_M` | 271 | 5,9 / 7,1 / 7,9 | 116,2 / 151,0 / 152,5 | 426,5 |
| llama.cpp | 0.5B | `Q8_0` | 221 | 6,1 / 9,1 / 10,0 | 161,7 / 167,1 / 169,3 | 389,9 |
| llama.cpp | 1.5B | `Q4_K_M` | 178 | 7,9 / 9,3 / 10,0 | 173,0 / 236,7 / 238,0 | 270,1 |
| llama.cpp | 1.5B | `Q8_0` | 121 | 9,3 / 10,6 / 11,0 | 247,7 / 315,1 / 316,5 | 193,2 |
| vLLM | 1.5B | `FP16` | 61 | 15,2 / 16,5 / 18,4 | 429,3 / 636,9 / 640,0 | 100,4 |

TTFT измеряется до первого фрагмента текста, полная задержка — до завершения ответа. При таких размерах выборок p99 чувствителен к отдельным запросам. В архиве сохранены все 17 прогонов, включая восемь замеров на CPU сервера, исходные данные и команды воспроизведения. HTML-файл можно скачать и открыть в браузере. [Полный HTML-отчёт](https://github.com/DmitryRastiK/LLM-Inference-Benchmark/blob/b7b099b54777f5a437b4ad49269089401083b79c/experiments/gpu-server-2-2026-12-06/report.html) · [Данные и воспроизведение](https://github.com/DmitryRastiK/LLM-Inference-Benchmark/tree/b7b099b54777f5a437b4ad49269089401083b79c/experiments/gpu-server-2-2026-12-06)

## Удалённый GPU

Профиль [vLLM FP16](examples/vllm-qwen2.5-1.5b-fp16.toml) подготовлен для Qwen2.5-1.5B-Instruct в Safetensors. Вариант для проверки на T4 16 ГБ — Linux, Python 3.12, vLLM 0.10.2 с CUDA 12.8 и совместимым драйвером NVIDIA. `--dtype half` загружает модель в FP16. На GPU-хосте с этим окружением запустите сервер.

```sh
VLLM_USE_V1=0 vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --dtype half \
  --host 127.0.0.1 --port 8000 --max-model-len 2048 --max-num-seqs 1 --enforce-eager
```

Подключите порт 8000 через SSH-туннель или задайте доступный `BENCH_BASE_URL`. Зафиксируйте версию драйвера, CUDA, GPU и сетевой путь. vLLM с Qwen2.5-1.5B-Instruct в FP16 проверен на RTX 5060 Ti. Отдельный замер на Colab T4 остаётся открытым. [Требования vLLM 0.10.2](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html) · [Модель](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)
