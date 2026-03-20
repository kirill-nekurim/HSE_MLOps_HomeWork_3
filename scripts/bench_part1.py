import argparse
import json
import os
import statistics
import time
import urllib.request
from dataclasses import dataclass

import psutil


def _make_ru_text(repeat_word_times: int) -> str:
    # Keep source file ASCII: use unicode escapes for Russian words.
    hello = "\u043f\u0440\u0438\u0432\u0435\u0442"  # привет
    world = "\u043c\u0438\u0440"  # мир
    word = f"{hello} {world}"
    # Add extra tokens to vary sequence length and tokenizer work.
    return " ".join([word] * repeat_word_times)


def _post_json(url: str, payload: dict) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "accept": "application/json",
        "Content-Type": "application/json",
    }
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=600) as resp:
        # Response body may be large; we just force full read.
        resp.read()


@dataclass
class RunStats:
    batch_size: int
    n_requests: int
    n_warmup: int
    max_length: int
    normalize: bool
    url: str
    p50_ms: float
    p90_ms: float
    p99_ms: float
    avg_ms: float
    throughput_texts_per_s: float
    throughput_reqs_per_s: float
    server_rss_mb_start: float
    server_rss_mb_end: float
    server_rss_mb_peak: float
    server_cpu_time_s_delta: float

    def to_dict(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "n_requests": self.n_requests,
            "n_warmup": self.n_warmup,
            "max_length": self.max_length,
            "normalize": self.normalize,
            "url": self.url,
            "latency_ms": {
                "p50": self.p50_ms,
                "p90": self.p90_ms,
                "p99": self.p99_ms,
                "avg": self.avg_ms,
            },
            "throughput": {
                "texts_per_s": self.throughput_texts_per_s,
                "reqs_per_s": self.throughput_reqs_per_s,
            },
            "server_resources": {
                "rss_mb_start": self.server_rss_mb_start,
                "rss_mb_end": self.server_rss_mb_end,
                "rss_mb_peak": self.server_rss_mb_peak,
                "cpu_time_s_delta": self.server_cpu_time_s_delta,
            },
        }


def _detect_uvicorn_pid(port: int = 8000) -> int | None:
    # Best-effort: use cmdline heuristics.
    for p in psutil.process_iter(attrs=["pid", "name", "cmdline"]):
        try:
            cmdline = " ".join(p.info.get("cmdline") or []).lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "uvicorn" in cmdline and f":{port}" in cmdline:
            return int(p.info["pid"])
    return None


def run_benchmark(
    *,
    url: str,
    server_pid: int,
    batch_size: int,
    n_requests: int,
    n_warmup: int,
    max_length: int,
    normalize: bool,
) -> RunStats:
    proc = psutil.Process(server_pid)

    repeat_word_times = max(1, int(max_length / (8 + batch_size / 4)))
    texts = [_make_ru_text(repeat_word_times + i % 3) for i in range(batch_size)]

    payload = {"texts": texts, "normalize": normalize, "max_length": max_length}

    # Warm-up.
    for _ in range(n_warmup):
        _post_json(url, payload)

    rss_start = proc.memory_info().rss / (1024**2)
    cpu_start = sum(proc.cpu_times()[:2])  # user + system

    latencies_ms: list[float] = []
    rss_peak = rss_start

    t0 = time.perf_counter()
    for _ in range(n_requests):
        t_req = time.perf_counter()
        _post_json(url, payload)
        t1 = time.perf_counter()
        lat_ms = (t1 - t_req) * 1000.0
        latencies_ms.append(lat_ms)

        rss = proc.memory_info().rss / (1024**2)
        rss_peak = max(rss_peak, rss)
    t1 = time.perf_counter()

    rss_end = proc.memory_info().rss / (1024**2)
    cpu_end = sum(proc.cpu_times()[:2])

    cpu_time_delta = max(0.0, cpu_end - cpu_start)
    elapsed_s = max(1e-9, t1 - t0)

    texts_processed = batch_size * n_requests
    throughput_texts_per_s = texts_processed / elapsed_s
    throughput_reqs_per_s = n_requests / elapsed_s

    p50 = statistics.median(latencies_ms)
    p90 = statistics.quantiles(latencies_ms, n=10)[8]  # 0.9 quantile
    p99 = statistics.quantiles(latencies_ms, n=100)[98]  # 0.99 quantile
    avg_ms = sum(latencies_ms) / len(latencies_ms)

    return RunStats(
        batch_size=batch_size,
        n_requests=n_requests,
        n_warmup=n_warmup,
        max_length=max_length,
        normalize=normalize,
        url=url,
        p50_ms=p50,
        p90_ms=p90,
        p99_ms=p99,
        avg_ms=avg_ms,
        throughput_texts_per_s=throughput_texts_per_s,
        throughput_reqs_per_s=throughput_reqs_per_s,
        server_rss_mb_start=rss_start,
        server_rss_mb_end=rss_end,
        server_rss_mb_peak=rss_peak,
        server_cpu_time_s_delta=cpu_time_delta,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/embed")
    parser.add_argument("--server-pid", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--normalize", action="store_true", default=True)
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.add_argument("--batches", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    parser.add_argument("--n-requests", type=int, default=20)
    parser.add_argument("--n-warmup", type=int, default=3)
    parser.add_argument("--out", type=str, default="reports/part1_bench.json")
    args = parser.parse_args()

    server_pid = args.server_pid
    if server_pid is None:
        server_pid = _detect_uvicorn_pid(8000)
    if server_pid is None:
        raise SystemExit(
            "Не удалось определить PID сервера. Передайте --server-pid 70793 (или ваш PID)."
        )

    results: list[dict] = []
    for batch_size in args.batches:
        stats = run_benchmark(
            url=args.url,
            server_pid=server_pid,
            batch_size=batch_size,
            n_requests=args.n_requests,
            n_warmup=args.n_warmup,
            max_length=args.max_length,
            normalize=args.normalize,
        )
        results.append(stats.to_dict())
        print(
            f"batch={batch_size}: p50={stats.p50_ms:.2f}ms "
            f"p90={stats.p90_ms:.2f}ms p99={stats.p99_ms:.2f}ms "
            f"avg={stats.avg_ms:.2f}ms "
            f"thr_texts/s={stats.throughput_texts_per_s:.1f}"
        )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()

