## hw3-mlops-avito — Inference optimization homework

### Part 1 (baseline, CPU, PyTorch/transformers)

Run HTTP service:

```bash
uv run python -m rubert.app
```

Run benchmarks (example; укажите PID сервера):

```bash
uv run python scripts/bench_part1.py --server-pid <PID> --url http://127.0.0.1:8000/embed --out reports/part1_bench.json
```

Report: `reports/part1.md`.

### Part 2 (ONNX conversion + ONNX Runtime server)

Export model to ONNX:

```bash
uv run python scripts/export_onnx_part2.py --out models/onnx/rubert-mini-frida_pooled.onnx
```

Run ONNX HTTP service:

```bash
RUBERT_VARIANT=onnx PORT=8000 uv run python -m rubert.app
```

Run benchmarks:

```bash
uv run python scripts/bench_part1.py --server-pid <PID> --url http://127.0.0.1:8000/embed --out reports/part2_bench.json
```

Report: `reports/part2.md`.
