"""Compare Python SDK submissions with NumPy and ORT. Needs --adb for a remote A1."""
# SPDX-License-Identifier: MIT
import argparse
from pathlib import Path
import sys
import tempfile
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"python"))
from opennpu.device import Device


def test(device, folder):
    digits = root/"examples/digits.onnx"
    x = np.fromfile(root/"examples/digits.0.f32", "<f4").reshape(100, 1, 8, 8)
    jobs = [device.submit(digits, x, precision=m) for m in ("fp16", "int8", "int4")]
    x.fill(0)
    for job in jobs:
        pred, = job.result()
        if not np.array_equal(pred.argmax(1), np.arange(100)%10):
            raise ValueError("digits")
    print("PYTHON_DIGITS 3x100")
    rng = np.random.default_rng(3576)
    x = rng.standard_normal((19, 65)).astype(np.float32)
    inputs = [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, x.shape)]
    outputs = [h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, x.shape) for name in ["z", "p"]]
    graph = h.make_graph([h.make_node("LayerNormalization", ["x", "gain", "b"], ["z"], axis=-1),
                          h.make_node("Softmax", ["z"], ["p"], axis=-1)], "norm", inputs, outputs,
                         [nh.from_array(x[0], "gain"), nh.from_array(x[1], "b")])
    net = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    model = folder/"norm.onnx"
    onnx.save(net, model)
    expected = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"]).run(None, {"x": x})
    result = device.run(model, x, norm=True)
    if len(result) != 2:
        raise ValueError("output count")
    for y, ref in zip(result, expected):
        np.testing.assert_allclose(y, ref, atol=.002, rtol=0)
        print("PYTHON_NORM", y.shape, "max_abs", float(np.abs(y-ref).max()))
    print("DEVICE_PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial")
    parser.add_argument("--adb", action="store_true")
    parser.add_argument("--runner")
    with Device(**vars(parser.parse_args())) as device, tempfile.TemporaryDirectory() as d:
        test(device, Path(d))
