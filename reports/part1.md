## Part 1: Baseline inference (CPU, PyTorch/transformers)

### Implementation
Baseline service: `src/rubert/app/api.py`

* Loads model from Hugging Face: `rubert.inference.torch_backend.TorchEmbedder`
* Embedding method: mean pooling over `last_hidden_state` with `attention_mask`
* Normalization: optional `L2` normalization (`normalize=true` by default in request)
* Endpoint: `POST /embed`

### Metrics and why
For serving-oriented evaluation we focus on:

* Latency per request: `p50/p90/p99` in milliseconds (better than only average because batching/tokenization is variable)
* Throughput: `texts/sec` and `reqs/sec` (shows how well CPU time is utilized for different batch sizes)
* Resource proxy on the server: RSS peak and CPU time delta (to capture memory growth and CPU utilization)

Latency is measured end-to-end on the client for `POST /embed` (tokenization + forward + pooling are also included in `inference_ms` returned by the API).

### How to run benchmarks
1. Start the service:
   * `uv run python -m rubert.app`
2. Run the benchmark script:
   * `uv run python scripts/bench_part1.py --server-pid <PID> --out reports/part1_bench.json`

### Results
CPU baseline results on your running service (`POST /embed`, `max_length=128`, `normalize=true`):

| batch_size | p50 (ms) | p90 (ms) | p99 (ms) | avg (ms) | texts/sec | RSS peak (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.15 | 8.74 | 11.10 | 5.40 | 184.3 | 129.5 |
| 2 | 5.54 | 5.78 | 5.81 | 5.47 | 364.1 | 132.0 |
| 4 | 7.77 | 7.94 | 8.00 | 7.67 | 520.4 | 135.1 |
| 8 | 9.50 | 9.95 | 10.07 | 9.44 | 846.0 | 140.0 |
| 16 | 13.86 | 17.97 | 21.75 | 13.92 | 1147.9 | 151.1 |

Key observations:

* Смещение latency: с ростом `batch_size` растёт стоимость матмулов/attention на один forward, поэтому `p50/p90/p99` увеличиваются, особенно после `batch_size=8`.
* Смещение throughput: `texts/sec` растёт почти линейно с `batch_size`, при этом `reqs/sec` падает — это ожидаемо при увеличении размера батча.
* Память/ресурсы: RSS у сервера растёт с `batch_size` и достигает пика ~`151 MB` на `batch_size=16`. Это соответствует временному хранению батчевых тензоров (tokenizer output + activations).

Raw data: `reports/part1_bench.json`.

### Concurrent load results (requests=100, max_length=128)
Endpoint: `POST /embed` (`http://127.0.0.1:8004/embed`).

| concurrent | req/s | p50 (ms) | p95 (ms) | p99 (ms) |
|---:|---:|---:|---:|---:|
| 5 | 359.8 | 13.39 | 18.17 | 21.88 |
| 30 | 321.9 | 91.14 | 115.73 | 118.05 |

Interpretation: при росте конкуренции медианная задержка и хвосты (`p95/p99`) быстро увеличиваются — это типичная очередь/занятость CPU при последовательной обработке инференса.

