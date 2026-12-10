# Демонстрация LLM Inference Benchmark

На `gpu-server-2` запускаем llama.cpp с Qwen2.5-0.5B-Instruct Q4_K_M и доработанный бенчмарк. Показываем потоковый ответ, закрытый и пуассоновский открытый циклы, перегрузку и результаты в MLflow и HTML. Профили можно подготовить заранее в терминале 3.

## 1. Сначала запусти MLflow

Терминал 1 на ноутбуке. Подключись и оставь этот терминал открытым до конца показа.

```bash
ssh -L 5051:127.0.0.1:5051 gpu-server-2
```

После подключения подготовь рабочий каталог.

```bash
repo="$HOME/my_workspace/LLM-Inference-Benchmark-feedback"
mkdir -p "$repo/runs/defense-live"
cd "$repo/runs/defense-live"
```

Запусти MLflow.

```bash
"$repo/.venv/bin/mlflow" server \
  --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5051 --workers 1
```

На ноутбуке открой [MLflow](http://127.0.0.1:5051) → **Default**. Обновляй вкладку после каждого прогона.

## 2. Запусти inference-сервер

Терминал 2. Если llama.cpp уже запущен с этой моделью, портом 8080 и `--parallel 1`, переходи к шагу 3.

```bash
ssh gpu-server-2
```

После подключения задай путь к весам и рантайму.

```bash
store=/mnt/hdd2/dmitriitorov/LLM-Inference-Benchmark
```

Запусти llama.cpp. Покажи в логе количество слоёв на GPU.

```bash
"$store/runtimes/llama-b7124-vulkan/build/bin/llama-server" \
  --host 127.0.0.1 --port 8080 \
  --model "$store/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  --alias qwen2.5-0.5b-q4-k-m \
  --ctx-size 2048 --threads 4 --threads-batch 4 --parallel 1 \
  --n-gpu-layers 99
```

## 3. Проверь API и запусти обычные прогоны

Терминал 3. Подключись для проверки API и прогона бенчмарка.

```bash
ssh gpu-server-2
```

После подключения проверь оба сервера.

```bash
curl -fsS http://127.0.0.1:5051/health
curl -fsS http://127.0.0.1:8080/health
```

Отправь один потоковый запрос.

```bash
curl -fsSN --max-time 20 http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-0.5b-q4-k-m","messages":[{"role":"user","content":"What is inference? Answer in one sentence."}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":24}'
```

Покажи первый фрагмент с текстом, счётчик выходных токенов в `usage` и завершающее событие `[DONE]`. Время до первого фрагмента — TTFT. Для TPOT время от первого до последнего текстового фрагмента делится на число выходных токенов минус один. Полная задержка измеряется до завершения потока.

### Подготовь терминал

Один раз задай пути и адреса в терминале 3.

```bash
repo="$HOME/my_workspace/LLM-Inference-Benchmark-feedback"
store=/mnt/hdd2/dmitriitorov/LLM-Inference-Benchmark
profiles="$store/results/gpu-server-2-2026-12-06/profiles"
demo_profiles="$repo/runs/defense-live/profiles"
bench="$repo/.venv/bin/bench"

mkdir -p "$demo_profiles"
cd "$repo/runs/defense-live"
set -o pipefail
unset BENCH_API_KEY BENCH_MODEL
export BENCH_BASE_URL=http://127.0.0.1:8080/v1
export MLFLOW_TRACKING_URI=http://127.0.0.1:5051
export MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=true
```

Подготовь четыре YAML-профиля. Для обоих open-loop включены пуассоновские поступления. Сбор метрик RTX 5060 Ti добавляет `system.parquet`.

```bash
"$repo/.venv/bin/python" - "$demo_profiles" "$repo/examples/prompts-short.txt" <<'PY'
import sys
from pathlib import Path

import yaml

destination, prompts = map(Path, sys.argv[1:])
common = {
    "target": {
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "qwen2.5-0.5b-q4-k-m",
        "backend": "llama.cpp",
        "backend_version": "b7124",
        "compute": "gpu",
        "quantization": "Q4_K_M",
    },
    "workload": {"prompts_file": str(prompts), "seed": 17},
    "generation": {"max_tokens": 64, "include_usage": True},
    "telemetry": {"gpu_index": 0},
}
closed = {"mode": "closed-loop", "concurrency": 1}
opened = {"mode": "open-loop", "arrival": "poisson", "target_rps": 3}
cases = {
    "closed-loop": closed,
    "open-loop": opened,
    "overload-open": {**opened, "duration_s": 15, "target_rps": 25},
    "overload-closed": {
        **closed, "duration_s": 15, "concurrency": 4,
        "max_in_flight": 4, "timeout_s": 0.25,
    },
}
for name, load in cases.items():
    config = {**common, "load": {
        "duration_s": 30, "warmup_s": 5, "timeout_s": 60,
        "max_in_flight": 1, **load,
    }}
    (destination / f"{name}.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
PY
```

### Запусти closed-loop

Один клиент (`concurrency = 1`), 5 секунд прогрева, 30 секунд подачи запросов.

```bash
"$bench" run --config "$demo_profiles/closed-loop.yaml" | tee closed.json
```

### Запусти open-loop

После завершения closed-loop запусти open-loop со средней интенсивностью 3 запроса/с (`target_rps = 3`) и теми же прогревом и длительностью. Интервалы между запросами случайны и воспроизводимы по seed.

```bash
"$bench" run --config "$demo_profiles/open-loop.yaml" | tee open.json
```

Пока идёт замер, покажи в `load.py`, как каждый клиент closed-loop ждёт полного ответа, а open-loop рассчитывает интервалы через `expovariate`. После замера найди прогон в MLflow по `mlflow_run_id`.

## 4. Покажи два сценария перегрузки

### Open-loop с перегрузкой

При средней интенсивности 25 запросов/с и лимите в один активный запрос часть запросов пропускается до HTTP-отправки. Покажи `offered_rps`, `successful_rps` и `counts.dropped_capacity`.

```bash
"$bench" run --config "$demo_profiles/overload-open.yaml" | tee overload-open.json
```

### Closed-loop с перегрузкой

Четыре клиента делят один слот llama.cpp. Часть отправленных запросов выходит за дедлайн 250 мс. Покажи `counts.timeout` и `timeout_rate`. Если таймаут случится у всех, CLI вернёт код 1 и сохранит результаты.

```bash
"$bench" run --config "$demo_profiles/overload-closed.yaml" | tee overload-closed.json
```

## 5. Собери и открой HTML-отчёт

В терминале 3 собери один HTML из четырёх каталогов.

```bash
(
  set -e
  run_dirs=()
  for result in closed.json open.json overload-open.json overload-closed.json; do
    run_dir=$(jq -er '.run_dir' "$result")
    printf '%s → %s\n' "$result" "$run_dir"
    run_dirs+=("$run_dir")
  done

  "$bench" report "${run_dirs[@]}" --output report-with-overload.html
)
```

Открой HTML в отдельной вкладке на ноутбуке.

```bash
scp gpu-server-2:my_workspace/LLM-Inference-Benchmark-feedback/runs/defense-live/report-with-overload.html \
  /tmp/llm-bench-defense.html &&
xdg-open /tmp/llm-bench-defense.html
```

В HTML покажи распределение TTFT, TPOT, полную задержку p95 и токены/с. Сравни успешные запросы и пропуски в двух сценариях перегрузки. В MLflow открой параметры и метрики прогона, затем покажи `requests.parquet` и `system.parquet` во вкладке **Artifacts**.

## 6. Покажи сохранённое сравнение

Заранее скачай полный отчёт из каталога, где лежат результаты 189 профилей. Для CPU сравни Ollama и llama.cpp с Q4/Q8. Для RTX 5060 Ti покажи vLLM с FP16/AWQ, разным числом клиентов и префикс-кэшем. Цифры, выводы и команды воспроизведения приведены в [описании доработок](docs/benchmark-feedback.md).

```bash
scp gpu-server-2:/mnt/hdd2/dmitriitorov/LLM-Inference-Benchmark/results/gpu-server-2-feedback-2026-12-09/report.html \
  /tmp/llm-bench-matrix.html &&
xdg-open /tmp/llm-bench-matrix.html
```

### TensorBoard и Streamlit

Для показа TensorBoard открой ещё один терминал на ноутбуке.

```bash
ssh -L 6006:127.0.0.1:6006 gpu-server-2
```

Внутри SSH-сессии запусти TensorBoard для живых прогонов и открой [интерфейс](http://127.0.0.1:6006) на ноутбуке.

```bash
repo="$HOME/my_workspace/LLM-Inference-Benchmark-feedback"
"$repo/.venv/bin/tensorboard" --logdir "$repo/runs/defense-live/runs" \
  --host 127.0.0.1 --port 6006
```

Для сравнения сохранённых прогонов в Streamlit открой отдельный терминал на ноутбуке.

```bash
ssh -L 8501:127.0.0.1:8501 gpu-server-2
```

Внутри SSH-сессии выполни команды и открой [сравнение прогонов](http://127.0.0.1:8501) на ноутбуке.

```bash
repo="$HOME/my_workspace/LLM-Inference-Benchmark-feedback"
store=/mnt/hdd2/dmitriitorov/LLM-Inference-Benchmark
"$repo/.venv/bin/bench" dashboard "$store/results/gpu-server-2-feedback-2026-12-09/runs"
```

## Дополнительно. Ollama и vLLM

Если попросят показать другой бэкенд, останови llama.cpp через `Ctrl+C` и запусти один сервер в терминале 2. В терминале 3 сохрани текущее подключение к MLflow.

**Ollama** использует уже импортированную модель из локального каталога.

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS="$store/ollama-models" \
OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1 \
CUDA_VISIBLE_DEVICES=0 \
"$store/runtimes/ollama-v0.12.11/bin/ollama" serve
```

В терминале 3 проверь список моделей.

```bash
curl -fsS http://127.0.0.1:11434/v1/models
```

Запусти бенчмарк.

```bash
BENCH_BASE_URL=http://127.0.0.1:11434/v1 "$bench" run \
  --config "$profiles/ollama-qwen2.5-0.5b-q4-k-m-gpu.toml"
```

**vLLM** загружает FP16-веса с диска.

```bash
VLLM_USE_V1=0 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
"$store/runtimes/vllm-0.10.2/bin/vllm" serve \
  "$store/models/Qwen2.5-1.5B-Instruct" \
  --served-model-name Qwen/Qwen2.5-1.5B-Instruct \
  --dtype half --host 127.0.0.1 --port 8000 \
  --max-model-len 2048 --max-num-seqs 1 --enforce-eager
```

В терминале 3 дождись появления модели в списке.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

Запусти бенчмарк.

```bash
BENCH_BASE_URL=http://127.0.0.1:8000/v1 "$bench" run \
  --config "$profiles/vllm-qwen2.5-1.5b-fp16-gpu.toml"
```
