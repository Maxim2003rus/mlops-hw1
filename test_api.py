import json
import math
import os
import random
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

BASE = "/v2/models/iris"
HOST = os.getenv("IRIS_HOST", "127.0.0.1:18080")


def call(path: str, body: Any = None, status: int = 200) -> dict[str, Any]:
    conn = HTTPConnection(HOST, timeout=5)
    try:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        conn.request(
            "GET" if body is None else "POST",
            path,
            None if body is None else raw,
            {"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        data = json.loads(r.read())
        assert isinstance(data, dict) and r.status == status, (r.status, data)
        if status >= 400:
            assert isinstance(data["error"], str)
        return data
    finally:
        conn.close()


def test_routes() -> None:
    assert call("/v2")["extensions"] == []
    assert call("/v2/health/live")["live"]
    assert call("/v2/health/ready")["ready"]
    assert call(BASE + "/ready")["ready"]
    assert call(BASE + "/versions/1/ready")["name"] == "iris"
    assert call(BASE) == call(BASE + "/versions/1")
    call(BASE + "/versions/2", status=404)
    call("/v2/models/unknown", status=404)
    call(BASE + "/infer", status=405)


def test_reference() -> None:
    meta = call(BASE)
    for i, (x, y) in enumerate(json.loads(Path("reference.json").read_bytes())):
        req = {
            "id": str(i),
            "inputs": [{**meta["inputs"][0], "data": [x] if i % 2 else x}],
            "outputs": [{"name": meta["outputs"][0]["name"]}],
        }
        result = call(BASE + "/versions/1/infer", req)
        assert (
            result["id"] == str(i)
            and result["model_version"] == "1"
            and result["model_name"] == "iris"
        )
        out = result["outputs"][0]
        assert {k: out[k] for k in meta["outputs"][0]} == meta["outputs"][0]
        assert max(abs(a - b) for a, b in zip(out["data"], y, strict=True)) < 2e-6


def test_fuzz() -> None:
    rng = random.Random(42)
    meta = call(BASE)["inputs"][0]
    for n in range(500):
        x = [
            rng.uniform(-3.4e38, 3.4e38) if n % 2 else rng.uniform(-5, 5)
            for _ in range(math.prod(meta["shape"]))
        ]
        result = call(BASE + "/infer", {"inputs": [{**meta, "data": x}]})
        y = result["outputs"][0]["data"]
        assert len(y) == 3 and all(0 <= v <= 1 for v in y) and abs(sum(y) - 1) < 1e-6
        assert "id" not in result


def test_invalid() -> None:
    t = {**call(BASE)["inputs"][0], "data": [1, 2, 3, 4]}
    invalid: dict[str, list[Any]] = {
        "shape": [[True, 4], [4], [1, 5]],
        "name": ["x"],
        "datatype": ["INT32"],
        "data": [
            [],
            [1, 2, 3],
            [[1, 2], [3, 4]],
            [1, 2, 3, True],
            [1, 2, 3, 1e100],
            [1, 2, 3, 10**400],
            [1, 2, 3, float("nan")],
        ],
    }
    for key, bad in invalid.items():
        for v in bad:
            call(BASE + "/infer", {"inputs": [{**t, key: v}]}, 400)
    for body in [
        b"{",
        b"[" * 2000,
        {},
        {"inputs": [t, t]},
        {"inputs": [t], "outputs": [{"name": "bad"}]},
        {"inputs": [t], "id": 1},
    ]:
        call(BASE + "/infer", body, 400)
    call(BASE + "/infer", b"x" * 65537, 413)
    assert call(BASE + "/ready")["ready"]


if __name__ == "__main__":
    test_routes()
    test_reference()
    test_fuzz()
    test_invalid()
    print("HTTP checks passed")
