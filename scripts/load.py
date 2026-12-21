import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection

host = os.getenv("IRIS_HOST", "127.0.0.1:18080")
rng = random.Random(42)
payloads = [
    json.dumps(
        {
            "inputs": [
                {
                    "name": "input",
                    "shape": [1, 4],
                    "datatype": "FP32",
                    "data": [rng.uniform(-3, 3) for _ in range(4)],
                }
            ]
        }
    ).encode()
    for _ in range(256)
]


def client(count: int) -> list[float]:
    c = HTTPConnection(host, timeout=5)
    times = []
    for i in range(count):
        start = time.perf_counter()
        try:
            c.request(
                "POST",
                "/v2/models/iris/infer",
                payloads[i % 256],
                {"Content-Type": "application/json"},
            )
            r = c.getresponse()
            y = json.loads(r.read())["outputs"][0]["data"]
            ok = (
                r.status == 200
                and len(y) == 3
                and all(0 <= v <= 1 for v in y)
                and abs(sum(y) - 1) < 1e-6
            )
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            ok = False
            c.close()
        times.append((time.perf_counter() - start) * 1000 if ok else -1)
    c.close()
    return times


print(
    "| Клиенты | Запросы | Ошибки | Время, с | Успешных/с | p50, мс | p95, мс | p99, мс |"
)
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
for n in [1, 8, 32]:
    with ThreadPoolExecutor(n) as pool:
        list(pool.map(client, [32] * n))
        start = time.perf_counter()
        values = sorted(
            t for batch in pool.map(client, [3200 // n] * n) for t in batch if t >= 0
        )
        elapsed = time.perf_counter() - start
        percentiles = (
            " | ".join(
                f"{values[math.ceil(q * len(values)) - 1]:.2f}"
                for q in [0.5, 0.95, 0.99]
            )
            if values
            else "— | — | —"
        )
        print(
            f"| {n} | 3200 | {3200 - len(values)} | {elapsed:.3f} | {len(values) / elapsed:.1f} | {percentiles} |"
        )
