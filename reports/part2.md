## Part 2: Model conversion to ONNX (optimization model)

### Что сделали
1. Экспортировали HF-модель `sergeyzh/rubert-mini-frida` в ONNX с mean-pooling:
   * скрипт: `scripts/export_onnx_part2.py`
   * выход: `models/onnx/rubert-mini-frida_pooled.onnx`
2. Реализовали CPU-сервис на `onnxruntime`:
   * backend: `src/rubert/inference/onnx_backend.py`
   * HTTP API: `src/rubert/app/api_onnx.py`
3. Замерили бенчмарки тем же подходом, что и в части 1 (latency/throughput + RSS/CPU на сервере).

### Метрики и обоснование
Использовались те же метрики, чтобы сравнение было корректным:

* latency: `p50/p90/p99` и `avg` для `POST /embed` (энд-ту-энд время запроса)
* throughput: `texts/sec` и `reqs/sec`
* ресурсы на сервере: RSS peak и `cpu_time` delta (проксируют потребление памяти/CPU)

### Результаты
ONNX runtime (`PORT=8003`, endpoint: `http://127.0.0.1:8003/embed`, `max_length=128`, `normalize=true`):

| batch_size | p50 (ms) | p90 (ms) | p99 (ms) | avg (ms) | texts/sec | RSS peak (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.61 | 4.87 | 5.04 | 4.58 | 217.1 | 672.0 |
| 2 | 7.29 | 7.68 | 7.86 | 7.19 | 277.5 | 672.9 |
| 4 | 11.76 | 13.24 | 13.63 | 12.00 | 332.5 | 673.4 |
| 8 | 18.80 | 19.75 | 20.19 | 18.57 | 430.1 | 673.9 |
| 16 | 28.98 | 31.03 | 31.71 | 29.34 | 544.8 | 674.8 |

Raw data: `reports/part2_bench.json`.

### Сравнение с частью 1 (baseline PyTorch)
Для справки baseline (`reports/part1_bench.json`):

* batch=1: p50 5.15ms -> 4.61ms (ONNX быстрее)
* batch=8: p50 9.50ms -> 18.80ms (на этом замере ONNX оказался медленнее)
* batch=16: p50 13.86ms -> 28.98ms (ONNX заметно медленнее)

Также сильно отличаются ресурсы: у ONNX-сервера RSS peak ~`674 MB` против `~151 MB` у baseline.

### Вывод
Экспорт и инференс через ONNXRuntime полностью работают и дают сопоставимый контракт сервиса.
По замерам на текущем CPU/окружении ONNX не даёт выигрыша по latency/throughput при больших batch-размерах; при этом потребление памяти существенно выше.

В отчёте это можно объяснить тем, что:
* tokenization всё равно происходит на CPU (и включена в end-to-end latency)
* ONNX-граф (включая mean pooling) может быть менее оптимально скомпилирован/кеширован, а размер batch сильнее влияет на реализацию attention/LayerNorm в конкретном runtime

### Concurrent load results (requests=100, max_length=128)
Endpoint: `POST /embed` (`http://127.0.0.1:8003/embed`).

| concurrent | req/s | p50 (ms) | p95 (ms) | p99 (ms) |
|---:|---:|---:|---:|---:|
| 5 | 648.6 | 7.26 | 9.15 | 11.57 |
| 30 | 404.2 | 44.05 | 146.54 | 163.56 |

Сравнение с Part 1 в этом сценарии:
* при `concurrent=5` ONNX быстрее по latency и пропускной способности (`p50 13.39ms -> 7.26ms`, `req/s 359.8 -> 648.6`)
* при `concurrent=30` ONNX всё ещё выигрывает по `p50` и `req/s`, но `p99` становится большим из‑за очереди и сильной конкуренции на CPU.

Raw data: `reports/part2_concurrent_bench.json`.

