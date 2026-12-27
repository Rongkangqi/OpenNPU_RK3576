"""Prepare local ONNX files or compare an already finished board run against ORT."""
# SPDX-License-Identifier: MIT
from pathlib import Path
import argparse
import hashlib
import runpy
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h

base = Path(__file__).parent
fixtures = runpy.run_path(str(base/"onnx-board.py"))


def cases():
    yield from fixtures["examples"]()
    rng = np.random.default_rng(3576)
    shape = [2, 8, 8, 8]
    filt = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    weights = np.tile(filt, (8, 1, 1, 1))
    yield "residual", fixtures["model"]([
        h.make_node("Conv", ["a", "kernel"], ["edge"], group=8, pads=[1]*4),
        h.make_node("Add", ["edge", "b"], ["res"]),
        h.make_node("Sub", ["res", "a"], ["diff"]),
        h.make_node("Relu", ["diff"], ["active"]),
        h.make_node("MaxPool", ["active"], ["max"], kernel_shape=[2, 2], strides=[2, 2]),
        h.make_node("AveragePool", ["max"], ["mean"], kernel_shape=[2, 2], strides=[2, 2]),
        h.make_node("GlobalAveragePool", ["mean"], ["out"])],
        [("a", shape), ("b", shape)], [("edge", shape), ("res", shape), ("diff", shape),
        ("active", shape), ("max", [2, 8, 4, 4]), ("mean", [2, 8, 2, 2]), ("out", [2, 8, 1, 1])],
        {"kernel": weights}), {k: rng.integers(-3, 4, shape).astype(np.float32) for k in "ab"}


    yield "layout", fixtures["model"]([
        h.make_node("Transpose", ["image"], ["hwc"], perm=[0, 2, 3, 1]),
        h.make_node("Constant", [], ["dims"], value=onnx.numpy_helper.from_array(
            np.array([0, -1], dtype=np.int64))),
        h.make_node("Reshape", ["hwc", "dims"], ["rows"]),
        h.make_node("MatMul", ["rows", "w"], ["logits"]),
        h.make_node("Sigmoid", ["logits"], ["y"])],
        [("image", ["N", 3, 4, 4])], [("y", ["N", 5])],
        {"w": rng.integers(-1, 2, (48, 5)).astype(np.float32)/4}), {
            "image": rng.integers(-1, 2, (3, 3, 4, 4)).astype(np.float32)/4}


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, net, feeds in cases():
        onnx.checker.check_model(net)
        onnx.save(net, folder/(name+".onnx"))
        for i, spec in enumerate(net.graph.input):
            feeds[spec.name].astype("<f4").tofile(folder/f"{name}.{i}.f32")
    # These are ordinary malformed/unsupported inputs. No model may yield a result.
    (folder/"short.onnx").write_bytes((folder/"digits.onnx").read_bytes()[:-4])
    (folder/"bad-input.f32").write_bytes(b"bad")
    (folder/"bad-weight.onnx").write_bytes(b"\x3a\x80")
    unsupported = fixtures["model"]([h.make_node("Exp", ["a"], ["y"])],
                                     [("a", [2, 8, 8, 8])], [("y", [2, 8, 8, 8])], {})
    onnx.save(unsupported, folder/"unsupported.onnx")
    for path in sorted(folder.glob("*.onnx")):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)


def compare(folder):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    print("ONNX", onnx.__version__, "ORT", ort.__version__, "provider=CPUExecutionProvider")
    for name, net, feeds in cases():
        ref = ort.InferenceSession(net.SerializeToString(), sess_options=opts,
                                   providers=["CPUExecutionProvider"]).run(None, feeds)
        for mode, limit in [("fp16", .002), ("int8", .035), ("int4", .20)]:
            err = energy = peak = total = 0
            for i, target in enumerate(ref):
                path = folder/(name+"-"+mode)/f"{i}.f32"
                y = np.fromfile(path, "<f4").reshape(target.shape)
                if not np.isfinite(y).all():
                    raise ValueError("nonfinite output")
                if name == "digits":
                    correct = int((y.argmax(1) == np.arange(100)%10).sum())
                    print("DIGITS", mode, correct)
                    if correct < 95:
                        raise ValueError("classification")
                if name == "residual" and mode == "int8" and i < 6:
                    np.testing.assert_array_equal(y, target)
                err += float(np.sum((y-target)**2, dtype=np.float64))
                energy += float(np.sum(target**2, dtype=np.float64))
                peak = max(peak, float(np.max(np.abs(y-target))))
                total += y.size
            rel = (err/max(energy, 1e-20))**.5
            print(f"RESULT {name} {mode} outputs={len(ref)} elements={total} rel={rel:.8f} max={peak:.8f}")
            if rel > limit:
                raise ValueError("numeric mismatch")
    print("STANDALONE_COMPARE_PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "compare"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    (prepare if args.action == "prepare" else compare)(args.folder)
