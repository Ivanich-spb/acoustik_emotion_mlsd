"""Нагрузка через HTTP: фиксированное число клиентов и запросов, без очереди клиента.

В отчёт попадают длительности, статусы и задержки; имён файлов и аудио в нём нет.
Запускать только против собственного тестового сервиса.
"""

import argparse
import asyncio
import csv
import io
import json
import time
from collections import Counter
from pathlib import Path

import httpx
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def valid_result(response):
    if response.status_code != 200:
        return False
    try:
        result = response.json()
        p = list(result["probabilities"].values())
        return (
            len(p) == 6
            and all(0 <= v <= 1 for v in p)
            and abs(sum(p) - 1) < 1e-5
            and result["emotion"] in result["probabilities"]
            and result["stress"] == {"status": "stub", "value": None}
        )
    except (ValueError, KeyError, TypeError):
        return False


async def scenario(base_url, samples, clients, requests):
    rows = []
    async with httpx.AsyncClient(
        base_url=base_url, timeout=120, limits=httpx.Limits(max_connections=clients)
    ) as session:

        async def worker(index):
            for i in range(index, requests, clients):
                body, duration = samples[i % len(samples)]
                started = time.perf_counter()
                try:
                    response = await session.post(
                        "/v1/predict", content=body, headers={"Content-Type": "audio/wav"}
                    )
                    status, valid = response.status_code, valid_result(response)
                except httpx.HTTPError:
                    status, valid = 0, False
                rows.append(
                    {
                        "clients": clients,
                        "duration_s": duration,
                        "status": status,
                        "valid": valid,
                        "latency_s": time.perf_counter() - started,
                    }
                )

        start = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(clients)))
        elapsed = time.perf_counter() - start
    successes = [r for r in rows if r["valid"]]
    latencies = [r["latency_s"] for r in successes]
    summary = {
        "clients": clients,
        "requests": len(rows),
        "successes": len(successes),
        "elapsed_s": elapsed,
        "success_rps": len(successes) / elapsed,
        "status_counts": dict(Counter(str(r["status"]) for r in rows)),
        "invalid_200": sum(r["status"] == 200 and not r["valid"] for r in rows),
        "p50_s": float(np.percentile(latencies, 50)) if latencies else None,
        "p95_s": float(np.percentile(latencies, 95)) if latencies else None,
        "max_s": max(latencies, default=None),
        "audio_seconds_per_wall_second": sum(r["duration_s"] for r in successes) / elapsed,
    }
    return summary, rows


async def run(args):
    samples = []
    for path in sorted(args.audio_dir.glob("*.wav")):
        body = path.read_bytes()
        samples.append((body, sf.info(io.BytesIO(body)).duration))
    if not samples:
        raise ValueError("В --audio-dir нет WAV-файлов")
    async with httpx.AsyncClient(base_url=args.base_url, timeout=120) as client:
        ready = await client.get("/readyz")
        ready.raise_for_status()
        model_version = ready.json()["model_version"]
        for body, _ in samples:
            response = await client.post(
                "/v1/predict", content=body, headers={"Content-Type": "audio/wav"}
            )
            if not valid_result(response):
                raise ValueError("Прогрев или проверка ответа не прошли")
    summaries, rows = [], []
    for clients in args.clients:
        summary, new_rows = await scenario(args.base_url, samples, clients, args.requests)
        summaries.append(summary)
        rows.extend(new_rows)
        print(json.dumps(summary), flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model_version": model_version,
        "method": "closed-loop; warm; no retries",
        "sample_count": len(samples),
        "duration_min_s": min(s[1] for s in samples),
        "duration_max_s": max(s[1] for s in samples),
        "scenarios": summaries,
    }
    (args.out_dir / "load_results.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.out_dir / "requests.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = [s["clients"] for s in summaries]
    axes[0].plot(x, [s["p50_s"] for s in summaries], "o-", label="p50")
    axes[0].plot(x, [s["p95_s"] for s in summaries], "o-", label="p95")
    axes[0].set_ylabel("Задержка успешного запроса, с")
    axes[0].legend()
    axes[1].plot(x, [s["success_rps"] for s in summaries], "o-")
    axes[1].set_ylabel("Успешные запросы / с")
    axes[2].bar(
        [str(v) for v in x], [100 * (1 - s["successes"] / s["requests"]) for s in summaries]
    )
    axes[2].set_ylabel("Доля неуспешных запросов, %")
    for ax in axes:
        ax.set_xlabel("Параллельные клиенты")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out_dir / "load_test.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18764")
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/hw4"))
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=60)
    args = parser.parse_args()
    if min(args.clients) < 1 or args.requests < max(args.clients):
        parser.error("Нужен хотя бы один запрос на каждого клиента")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
