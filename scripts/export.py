"""Export the pinned ONNX network and reference predictions for offline use."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, cast
from urllib.request import urlopen

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

REV = "273d867c65e8e5fa5c64c23dcf19738282452beb"
URL = f"https://huggingface.co/Ritual-Net/iris-classification/resolve/{REV}/iris.onnx"
SHA = "2fd989c146a9ae157f3c7844378c9c0250ba395a0e50890bf6d6b26638a7136e"
raw = (
    Path(sys.argv[1]).read_bytes()
    if len(sys.argv) > 1
    else urlopen(URL, timeout=30).read()
)
if hashlib.sha256(raw).hexdigest() != SHA:
    raise ValueError("Incorrect ONNX digest")
model = onnx.load_model_from_string(raw)
onnx.checker.check_model(model)
weights = {
    t.name: onnx.numpy_helper.to_array(t).tolist() for t in model.graph.initializer
}
Path("weights.json").write_text(json.dumps(weights, separators=(",", ":")) + "\n")
ref = ReferenceEvaluator(model)
samples = [[-0.9, 1.0, -1.3, -1.3], [0.2, -0.3, 0.4, 0.3], [0.8, 0, 1.2, 1.5], [0] * 4]
samples.extend(np.random.default_rng(42).uniform(-4, 4, (50, 4)).tolist())
cases = [
    [
        x,
        cast(list[Any], ref.run(None, {"input": np.array([x], dtype=np.float32)}))[0][
            0
        ].tolist(),
    ]
    for x in samples
]
Path("reference.json").write_text(json.dumps(cases, indent=2) + "\n")
