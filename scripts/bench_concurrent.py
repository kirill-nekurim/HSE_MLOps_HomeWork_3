from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any

import httpx

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


DEFAULT_TEXTS = [
    "Привет, как дела?",
    "Сегодня хорошая погода.",
    "Машинное обучение — это интересная область.",
]


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * p / 100.0
    f = int(k)
    c = f + 1
    if c >= len(sorted_values):
        return sorted_values[f]
    # Linear interpolation between f and c.
    return sorted_values[f] + (k - f) * (sorted_values[c] - sorted_values[f])


@dataclass
class ConcurrentResult:
    url: str
    concurrent: int
    requests: int
    warmup: int
    max_length: int
    normalize: bool
    p50_ms: float
    p95_ms: float
    p99_ms: float
    avg_ms: float
    reqs_per_s: float
    elapsed_s: float
    server_rss_peak_mb: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "concurrent": self.concurrent,
            "requests": self.requests,
            "warmup": self.warmup,
            "max_length": self.max_length,
            "normalize": self.normalize,
            "latency_ms": {
                "p50": self.p50_ms,
                "p95": self.p95_ms,
                "p99": self.p99_ms,
                "avg": self.avg_ms,
            },
            "throughput": {"reqs_per_s": self.reqs_per_s},
            "elapsed_s": self.elapsed_s,
            "server_resources": {"rss_peak_mb": self.server_rss_peak_mb},
        }


async def _post_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    payload: dict[str, Any],
) -> tuple[float, bool]:
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.post(url, json=payload)
            ok = r.status_code == 200
            if ok:
                # Read body to include transfer time, but avoid JSON parsing cost.
                await r.aread()
            else:
                return (time.perf_counter() - t0), False
        except Exception:
            return (time.perf_counter() - t0), False
        return (time.perf_counter() - t0), ok


async def _run_once(
    *,
    url: str,
    concurrent: int,
    requests: int,
    warmup: int,
    texts: list[str],
    max_length: int,
    normalize: bool,
    server_pid: int | None,
) -> ConcurrentResult:
    sem = asyncio.Semaphore(concurrent)

    server_proc = None
    rss_peak_mb: float | None = None
    if server_pid is not None and psutil is not None:
        server_proc = psutil.Process(server_pid)
        rss_peak_mb = server_proc.memory_info().rss / (1024**2)

    warm_payloads = []
    for i in range(warmup):
        txt = texts[i % len(texts)]
        warm_payloads.append(
            {"texts": [txt], "normalize": normalize, "max_length": max_length}
        )

    payloads = []
    for i in range(requests):
        txt = texts[i % len(texts)]
        payloads.append({"texts": [txt], "normalize": normalize, "max_length": max_length})

    timeout = httpx.Timeout(120.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        # Warmup sequentially (keeps results stable).
        for wp in warm_payloads:
            try:
                r = await client.post(url, json=wp)
                if r.status_code == 200:
                    await r.aread()
            except Exception:
                pass

        t0_all = time.perf_counter()

        tasks = [
            _post_one(client, sem, url, payloads[i])
            for i in range(requests)
        ]

        results: list[tuple[float, bool]] = await asyncio.gather(*tasks)
        elapsed_s = time.perf_counter() - t0_all

        latencies = [lat for lat, ok in results if ok]
        ok_count = len(latencies)
        if ok_count == 0:
            raise RuntimeError("All benchmark requests failed")

        if server_proc is not None:
            # Best-effort: rss may not be updated during the run, so sample after.
            rss_peak_mb = max(
                float(rss_peak_mb or 0.0),
                server_proc.memory_info().rss / (1024**2),
            )

    latencies_ms = sorted([x * 1000.0 for x in latencies])
    p50 = _percentile(latencies_ms, 50)
    p95 = _percentile(latencies_ms, 95)
    p99 = _percentile(latencies_ms, 99)
    avg = statistics.mean(latencies_ms)
    reqs_per_s = ok_count / elapsed_s if elapsed_s > 0 else 0.0

    return ConcurrentResult(
        url=url,
        concurrent=concurrent,
        requests=requests,
        warmup=warmup,
        max_length=max_length,
        normalize=normalize,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        avg_ms=avg,
        reqs_per_s=reqs_per_s,
        elapsed_s=elapsed_s,
        server_rss_peak_mb=rss_peak_mb,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent benchmark for /embed")
    parser.add_argument("--url", required=True, help="e.g. http://127.0.0.1:8000/embed")
    parser.add_argument("--concurrents", type=int, nargs="+", default=[5, 30])
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--normalize", action="store_true", default=True)
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.add_argument("--text", type=str, default=None, help="If set, uses only this text")
    parser.add_argument("--server-pid", type=int, default=None, help="Optional PID for RSS sampling")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    texts = [args.text] if args.text else DEFAULT_TEXTS

    async def runner() -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for c in args.concurrents:
            res = await _run_once(
                url=args.url,
                concurrent=c,
                requests=args.requests,
                warmup=args.warmup,
                texts=texts,
                max_length=args.max_length,
                normalize=args.normalize,
                server_pid=args.server_pid,
            )
            results.append(res.to_dict())
            print(
                f"concurrent={c}: req/s={res.reqs_per_s:.1f} "
                f"p50={res.p50_ms:.2f}ms p95={res.p95_ms:.2f}ms p99={res.p99_ms:.2f}ms"
            )
        return results

    results = asyncio.run(runner())

    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()

