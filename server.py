import json
import math
import struct
from pathlib import Path
from typing import Any

from uvicorn._types import ASGIReceiveCallable, ASGISendCallable, HTTPScope, Scope

type Object = dict[str, Any]
INPUT: Object = {"name": "input", "shape": [1, 4], "datatype": "FP32"}
OUTPUT: Object = {"name": "output", "shape": [1, 3], "datatype": "FP32"}
MODEL: Object = {
    "name": "iris",
    "versions": ["1"],
    "platform": "onnx",
    "inputs": [INPUT],
    "outputs": [OUTPUT],
}
GET: dict[str, Object] = {
    "/v2": {"name": "iris-kserve", "version": "1.0", "extensions": []},
    "/v2/health/live": {"live": True},
    "/v2/health/ready": {"live": True, "ready": True},
}
INFER: set[str] = set()
for base in ("/v2/models/iris", "/v2/models/iris/versions/1"):
    GET[base] = MODEL
    GET[base + "/ready"] = {"name": "iris", "ready": True}
    INFER.add(base + "/infer")


def load_layers() -> list[tuple[list[list[float]], list[float]]]:
    weights = json.loads(Path(__file__).with_name("weights.json").read_bytes())
    return [
        (weights[f"layer{i}.weight"], weights[f"layer{i}.bias"]) for i in range(1, 4)
    ]


LAYERS = load_layers()


def predict(x: list[float]) -> list[float]:
    for i, (matrix, bias) in enumerate(LAYERS):
        x = [math.sumprod(row, x) + b for row, b in zip(matrix, bias, strict=True)]
        if i < 2:
            x = [max(v, 0.0) for v in x]
    peak = max(x)
    exp = [math.exp(v - peak) for v in x]
    total = sum(exp)
    return list(struct.unpack("3f", struct.pack("3f", *(v / total for v in exp))))


def validate(obj: Any) -> Object:
    if not isinstance(obj, dict) or not isinstance(
        params := obj.get("parameters", {}), dict
    ):
        raise TypeError("Expected object")
    if any(
        type(p) not in (str, int, float, bool)
        or (type(p) is float and not math.isfinite(p))
        for p in params.values()
    ):
        raise ValueError("Invalid parameters")
    return obj


def single(items: Any) -> Object:
    if not isinstance(items, list) or len(items) != 1:
        raise ValueError("Expected one tensor")
    return validate(items[0])


def infer(body: Any) -> Object:
    request = validate(body)
    if not isinstance(request.get("id", ""), str):
        raise TypeError("Expected string id")
    if "outputs" in request and single(request["outputs"]).get("name") != "output":
        raise ValueError("Unknown output")
    t = single(request.get("inputs"))
    if any(t.get(k) != v for k, v in INPUT.items()) or any(
        type(d) is not int for d in t["shape"]
    ):
        raise ValueError("Expected input FP32 [1,4]")
    data = t.get("data")
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if (
        not isinstance(data, list)
        or len(data) != 4
        or any(type(x) not in (int, float) for x in data)
    ):
        raise ValueError("Expected four numbers")
    x = list(struct.unpack("4f", struct.pack("4f", *data)))
    if not all(map(math.isfinite, x)):
        raise ValueError("Expected finite FP32")
    result: Object = {
        "model_name": "iris",
        "model_version": "1",
        "outputs": [{**OUTPUT, "data": predict(x)}],
    }
    if "id" in request:
        result["id"] = request["id"]
    return result


async def handle(scope: HTTPScope, receive: ASGIReceiveCallable) -> tuple[int, Object]:
    path = scope["path"].removesuffix("/")
    if path not in GET and path not in INFER:
        return 404, {"error": "Unknown endpoint, model or version"}
    if scope["method"] == "GET" and path in GET:
        return 200, GET[path]
    if scope["method"] != "POST" or path not in INFER:
        return 405, {"error": "Method not allowed"}
    raw = bytearray()
    while True:
        event = await receive()
        if event["type"] != "http.request":
            return 400, {"error": "Incomplete request"}
        raw.extend(event["body"])
        if len(raw) > 65536:
            return 413, {"error": "Request exceeds 64 KiB"}
        if not event["more_body"]:
            break
    try:
        return 200, infer(json.loads(raw.decode()))
    except (TypeError, ValueError, RecursionError, OverflowError, struct.error):
        return 400, {
            "error": "Invalid JSON or tensor. Expected input FP32 [1,4] with four finite numbers."
        }


async def app(
    scope: Scope, receive: ASGIReceiveCallable, send: ASGISendCallable
) -> None:
    if scope["type"] != "http":
        return
    status, payload = await handle(scope, receive)
    body = json.dumps(payload, allow_nan=False).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
