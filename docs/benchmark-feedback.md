# Доработки бенчмарка после уточнения задания

Бенчмарк проверяет пропускную способность, задержку и поведение inference-сервера при росте нагрузки. Код использует общие HTTP-контракты и сохраняет измерения по запросам, сводку и параметры сервера.

## Что доработано

| Уточнение задания | Реализация |
| --- | --- |
| Независимые поступления в open-loop | Пуассоновское расписание с `expovariate(target_rps)` и воспроизводимым seed. Дедлайны привязаны к монотонным часам. Слоты, пропущенные из-за лимита активных запросов или запаздывания планировщика, учитываются отдельно. Старые TOML по умолчанию используют периодическое расписание. |
| Потоковый API и TPOT | Поддерживаются `/v1/chat/completions` и `/v1/responses`. TTFT отсчитывается до первого непустого фрагмента текста. TPOT равен времени между первым и последним текстовыми фрагментами, делённому на число выходных токенов минус один. Метрика доступна при наличии счётчика токенов от сервера и двух текстовых событий. |
| YAML и сетка | Сценарий проходит строгую проверку Pydantic и проверку взаимосвязанных полей. `bench sweep` разворачивает декартово произведение параметров до первого запроса. |
| Два набора данных | ShareGPT выбирает 500 записей по seed и границам длин, используя первую пару вопроса и ответа. Synthetic задаёт длину входа и предел длины выхода независимыми случайными величинами. Поддерживаются равномерные границы и дискретные веса. Токенизатор Qwen проверяет длину текста. Серверный шаблон чата добавляет токены, а модель может завершить генерацию до предела. Общий `generation.max_tokens` ограничивает индивидуальные пределы. |
| Сырые замеры и системная нагрузка | `requests.parquet` хранит попытки и пропуски. Фоновый поток снимает CPU и RSS для PID сервера и его потомков через psutil, а при наличии NVIDIA GPU снимает загрузку и память выбранного устройства через NVML. `system.parquet` содержит доступные отсчёты. |
| Агрегаты и интерфейсы | NumPy считает p50/p95/p99 методом ближайшего ранга. Каждый прогон сохраняет события TensorBoard. HTML с Plotly показывает задержку от нагрузки, токены/с от числа клиентов и распределение TTFT. Streamlit читает сохранённые прогоны и TensorBoard, MLflow остаётся доступен при `publish_mlflow: true`. |
| Дополнительные сценарии | `bench sweep --p95-limit 2` оценивает максимум среди проверенных RPS. `examples/locustfile.py` повторяет закрытый сценарий Chat Completions для внешнего сравнения. |

Артефакты содержат идентификаторы промптов, их запланированные длины и отпечаток набора. Тексты запросов и ответов обрабатываются в памяти. Ключ inference API передаётся через `BENCH_API_KEY`.

## Сценарий YAML

Параметры `workload` для синтетики. Файл токенизатора считается относительно YAML, если указан относительный путь.

```yaml
workload:
  dataset: synthetic
  tokenizer_file: /path/to/tokenizer.json
  count: 500
  seed: 42
  input_min: 96
  input_max: 256
  output_min: 16
  output_max: 48
  prefix_tokens: 64
  input_distribution: {96: 1, 128: 4, 256: 1}
  output_distribution: {16: 1, 32: 2, 48: 1}
telemetry:
  server_pid: 12345
  gpu_index: 0
  sample_interval_s: 1
```

Для ShareGPT используйте `dataset: sharegpt` и `prompts_file: /path/to/ShareGPT_V2_unfiltered_cleaned_split.json`, убрав `prefix_tokens` и карты весов. Для равномерной синтетики достаточно границ длин. Оставляйте `gpu_index` пустым, удалив ключ, при CPU-прогоне. Для Responses укажите `target.endpoint: responses` и лимит выдачи от 16 токенов. Сервер возвращает usage в завершающем событии Responses. В Chat Completions его можно запросить через `generation.include_usage: true` на поддерживающих серверах.

## Матрица измерений

- CPU. Ollama 0.12.11 и llama.cpp b7124, Qwen2.5 Instruct 0.5B и 1.5B, GGUF Q4_K_M и Q8_0. Для каждого сочетания проверяются `(4 потока, батч 128)`, `(8, 128)` и `(4, 512)`, по 1, 2, 4 и 8 клиентов. Параллельность сервера — до восьми последовательностей. Open-loop на базовой конфигурации перебирает 0,5–32 RPS.
- GPU. vLLM 0.10.2, Qwen2.5 1.5B FP16 и AWQ, `max_num_seqs` 8 и 64, префикс-кэш включён и выключен. Проверяются 1, 2, 4, 8, 16, 32 и 64 клиента. Синтетические запросы имеют общий префикс из 64 токенов. Open-loop на варианте с 64 последовательностями и кэшем перебирает 0,5–128 RPS для каждой точности.
- Параметры нагрузки и выборки. Closed-loop — одно измерение на конфигурацию, с прогревом перед каждым прогоном. Длительность open-loop составляет максимум из длительности closed-loop и `25 / target_rps` секунд. При низкой нагрузке выборка остаётся небольшой, а для оценки p99 нужны повторения и более длинное окно. `target_rps` — средняя интенсивность, фактическое число поступлений варьируется. ShareGPT отбирает ответы из диапазона 16–128 токенов, затем ограничивает генерацию 48 токенами. Длины входа в ShareGPT — 32–512 токенов. Из 500 подготовленных записей в одном окне может быть использована часть.

## Воспроизведение

Пути подготовлены для `gpu-server-2`. Запускайте из корня доработанного проекта. Веса и ShareGPT доступны на постоянном диске.

```bash
store=/mnt/hdd2/dmitriitorov/LLM-Inference-Benchmark
result="$store/results/gpu-server-2-feedback-2026-12-09"
uv sync --locked
uv run --locked python experiments/run_feedback.py \
  --suite all --store "$store" --output "$result" \
  --duration 10 --warmup 2 --port 18080 --responses
uv run --locked bench dashboard "$result/runs"
uv run --locked tensorboard --logdir "$result/runs"
```

Сценарий поднимает только собственные серверы на loopback, измеряет по одному серверу за раз и завершает его процессы после серии. `--suite cpu` и `--suite gpu` позволяют запустить части отдельно. `index.jsonl` связывает профиль YAML и каталог прогона. Повторный запуск с тем же каталогом пропускает успешно сохранённые профили. Для серии с другой длительностью или другими условиями используйте новый каталог.

### Colab T4

Выберите T4 в настройках среды Colab. В первой ячейке проверьте карту и установите `uv`.

```python
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
%pip install uv==0.13.7
```

Загрузите и распакуйте архив с доработанным исходным кодом. В ячейке `%%bash` перейдите в каталог с `pyproject.toml`, установите зависимости и скачайте нужные файлы по зафиксированным ревизиям. Драйвер должен поддерживать выбранную сборку CUDA 12.8. [Установка vLLM 0.10.2 на GPU](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html) · [Поддержка AWQ на Turing](https://docs.vllm.ai/en/v0.10.2/features/quantization/index.html).

```bash
cd /content/LLM-Inference-Benchmark-feedback
uv python install 3.12.16
uv sync --locked --python 3.12.16
uv venv --python 3.12.16 /content/vllm-env
uv pip install --python /content/vllm-env/bin/python --torch-backend cu128 'vllm==0.10.2'

store=/content/llm-models
result=/content/colab-t4-results
uv run --locked hf download Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --local-dir "$store/models/Qwen2.5-1.5B-Instruct"
uv run --locked hf download Qwen/Qwen2.5-1.5B-Instruct-AWQ \
  --revision 3ecffa0ceb27851800f45519bab9c457a04405e1 \
  --local-dir "$store/models/Qwen2.5-1.5B-Instruct-AWQ"
uv run --locked hf download anon8231489123/ShareGPT_Vicuna_unfiltered \
  ShareGPT_V2_unfiltered_cleaned_split.json --repo-type dataset \
  --revision cbd955b7b768256343d0dcf7024733cc52683e56 --local-dir "$store/data"

uv run --locked python experiments/run_feedback.py \
  --suite gpu --store "$store" --output "$result" \
  --vllm /content/vllm-env/bin/vllm --vllm-engine 0 \
  --duration 10 --warmup 2 --responses
```

В Colab укажите фактический путь к распакованному проекту. После завершения скачайте отчёт и артефакты или скопируйте `$result` на подключённый Google Drive. [FP16](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) · [AWQ](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-AWQ/tree/3ecffa0ceb27851800f45519bab9c457a04405e1) · [ShareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/cbd955b7b768256343d0dcf7024733cc52683e56).
