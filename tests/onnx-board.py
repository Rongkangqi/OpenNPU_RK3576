"""Generate ONNX fixtures and compare real board outputs with ONNX Runtime CPU."""
# SPDX-License-Identifier: MIT
from pathlib import Path
import argparse
import hashlib
import sys
import tempfile
import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper
import onnxruntime as ort
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from opennpu.onnx_import import compile_onnx, OnnxSession


def model(nodes, inputs, outputs, weights):
    def specs(items):
        return [h.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in items]
    tensors = [numpy_helper.from_array(a, name) for name, a in weights.items()]
    graph = h.make_graph(nodes, "rk3576", specs(inputs), specs(outputs), tensors)
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)


def digits():
    """Export the repository's trained synthetic seven-segment CNN."""
    raw = (Path(__file__).resolve().parents[1]/"src/models.h").read_text()
    def get(name):
        body = raw.split(name+"[] = {")[1].split("}")[0].replace("f", "")
        return np.array([float(v) for v in body.split(",") if v.strip()], np.float32)
    mask = np.array([63, 6, 91, 79, 102, 109, 125, 7, 127, 111])
    bits = np.zeros((8, 8), np.uint8)
    bits[0, 1:7], bits[3, 1:7], bits[7, 1:7] = 1, 64, 8
    bits[1:4, 1], bits[1:4, 6] = 32, 2
    bits[4:7, 1], bits[4:7, 6] = 16, 4
    labels = np.arange(100) % 10
    x = ((mask[labels, None, None] & bits) > 0).astype(np.float32)
    x += np.random.default_rng(2718).uniform(-.2, .2, x.shape).astype(np.float32)
    return "digits", model([
        h.make_node("Conv", ["image", "w", "b"], ["y"]),
        h.make_node("Relu", ["y"], ["r"]),
        h.make_node("Flatten", ["r"], ["flat"]),
        h.make_node("Gemm", ["flat", "v", "bias"], ["out"])],
        [("image", ["N", 1, 8, 8])], [("out", ["N", 10])],
        {"w": get("conv_w").reshape(9, 4).T.reshape(4, 1, 3, 3), "b": get("conv_b"),
         "v": get("head_w").reshape(36, 4, 10).transpose(1, 0, 2).reshape(144, 10),
         "bias": get("head_b")}), {"image": x[:, None]}


def examples():
    rng = np.random.default_rng(3576)

    def data(*shape):
        return rng.standard_normal(shape).astype(np.float32)/4

    def codes(*shape):
        return rng.integers(-1, 2, shape).astype(np.float32)/4

    yield digits()
    yield "mlp", model([
        h.make_node("Gemm", ["x", "w", "b"], ["a"], transB=1, alpha=.5, beta=.25),
        h.make_node("Relu", ["a"], ["r"]),
        h.make_node("MatMul", ["r", "v"], ["z"]),
        h.make_node("Softmax", ["z"], ["p"], axis=1)],
        [("x", [8, 96])], [("p", [8, 128])],
        {"w": data(128, 96), "b": data(128), "v": data(128, 128)}), {"x": data(8, 96)}
    yield "cnn", model([
        h.make_node("Conv", ["image", "w", "b"], ["y"], strides=[2, 1],
                    pads=[1, 1, 1, 1], dilations=[1, 2], group=2),
        h.make_node("Relu", ["y"], ["r"]),
        h.make_node("MaxPool", ["r"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
        h.make_node("GlobalAveragePool", ["p"], ["avg"]),
        h.make_node("Flatten", ["avg"], ["flat"]),
        h.make_node("Gemm", ["flat", "v"], ["out"], transB=1)],
        [("image", ["B", 4, 8, 10])], [("out", ["B", 128])],
        {"w": codes(8, 2, 3, 3), "b": codes(8), "v": codes(128, 8)}), {"image": codes(2, 4, 8, 10)}
    yield "batch", model([
        h.make_node("MatMul", ["a", "b"], ["y"]),
        h.make_node("Softmax", ["y"], ["p"], axis=-1)],
        [("a", ["B", 3, 64]), ("b", [1, 64, 128])],
        [("y", ["B", 3, 128]), ("p", ["B", 3, 128])], {}), {
            "a": codes(2, 3, 64), "b": codes(1, 64, 128)}
    yield "wide", model([h.make_node("MatMul", ["x", "w"], ["z"])],
        [("x", [5, 2112])], [("z", [5, 129])], {"w": codes(2112, 129)}), {"x": codes(5, 2112)}


def test(folder, runner, serial, offline):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    dest = dict(adb=True, runner=runner, serial=serial)
    print("ONNX", onnx.__version__, "ORT", ort.__version__)
    for name, net, feeds in examples():
        path = folder/(name+".onnx")
        onnx.save(net, path)
        np.savez(folder/(name+".npz"), **feeds)
        ref = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        targets = ref.run(None, feeds)
        print("MODEL", name, hashlib.sha256(path.read_bytes()).hexdigest())
        if name == "mlp":
            compile_onnx(path).save(folder/"mlp.a1g")
        else:
            try:
                compile_onnx(path)
            except ValueError:
                pass
            else:
                raise AssertionError("expected unsupported standalone model")
        session = OnnxSession(path)
        try:
            session.run({})
        except ValueError:
            pass
        else:
            raise AssertionError("missing feeds accepted")
        if offline:
            continue
        for backend in ("fp16", "int8", "int4"):
            if name == "mlp":
                program = compile_onnx(path, backend)
                result = [program.run(feeds["x"], **dest)]
                calls = 1
            else:
                session = OnnxSession(path, backend, **dest)
                result = list(session.run(feeds).values())
                calls = session.stats["board_calls"]
            if len(result) != len(targets):
                raise AssertionError("missing output")
            error = energy = peak = count = 0
            for y, t in zip(result, targets):
                if y.shape != t.shape or not np.isfinite(y).all():
                    raise AssertionError("invalid tensor")
                error += np.sum((y-t)**2)
                energy += np.sum(t**2)
                peak = max(peak, float(np.max(np.abs(y-t))))
                count += y.size
            rel = (error/max(1e-20, energy))**.5
            print(f"RESULT {name} {backend} calls={calls} elements={count} rel={rel:.8f} max={peak:.8f}",flush=True)
            if name == "digits":
                correct = int((np.argmax(result[0], axis=1) == np.arange(100)%10).sum())
                print("DIGITS", backend, correct)
                if correct < 95:
                    raise AssertionError("digit classification")
            if rel > {"fp16": .002, "int8": .035, "int4": .20}[backend]:
                raise AssertionError("numeric mismatch")
    print("ONNX_IMPORT_PASS" if offline else "ONNX_BOARD_PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--runner", default="/tmp/opennpu-a1/a1-graph")
    p.add_argument("--serial")
    p.add_argument("--adb", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        target = args.out or Path(d)
        target.mkdir(exist_ok=True, parents=True)
        test(target, args.runner, args.serial, not args.adb)
