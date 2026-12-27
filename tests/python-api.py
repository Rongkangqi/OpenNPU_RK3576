"""Run the compiler and RK3576 graph VM against NumPy over ADB."""
# SPDX-License-Identifier: MIT
import argparse
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'python'))
from opennpu import Graph, Program


def expect_error(f):
    try:
        f()
    except (ValueError, RuntimeError, subprocess.CalledProcessError):
        return
    raise AssertionError("expected rejection")


def test(run):
    rng = np.random.default_rng(3576)
    x = rng.integers(-4, 5, (4, 64)).astype(np.float32)/8
    w = rng.integers(-1, 2, (64, 64)).astype(np.float32)/4
    bias = rng.integers(-3, 4, (1, 64)).astype(np.float32)/8
    g = Graph(x.shape)
    w1, w2 = g.constant(w), g.constant(w)
    b = g.binary("add", g.constant(bias), g.constant(bias))
    g.unary("silu", 0)  # intentionally unused
    y = g.binary("add", g.mm(0, w1, core=1), g.mm(0, w2, core=1))
    z = g.unary("softmax", g.unary("relu", g.binary("add", y, b)))
    p, opt = g.compile(z, False), g.compile(z)
    print("GRAPH", len(p.ops), "->", len(opt.ops), opt.stats, opt.ops)
    assert all(opt.stats.values()) and "add_relu" in opt.ops
    ref = np.maximum(0, (x@w + bias)*2)
    soft = np.exp(ref-ref.max(1, keepdims=True))
    expected = soft/soft.sum(1, keepdims=True)
    expect_error(lambda: g.binary("add", 0, 777))
    expect_error(lambda: g.mm(0, 0))
    expect_error(lambda: g.constant([[float("inf")]]))
    expect_error(lambda: g.mm(0, w1, "int8", 1))
    expect_error(lambda: opt.run(x[:2]))
    if run is None:
        print("COMPILER_PASS")
        return
    a, b = p.run(x, **run), opt.run(x, **run)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, expected, atol=1e-6)
    print(f"FUSION exact=256 max_abs={np.max(np.abs(a-expected)):.8f}")
    for backend in ("cpu", "fp16", "int8", "int4"):
        g = Graph(x.shape)
        y = g.mm(0, g.constant(w), backend)
        y = g.unary("silu", g.unary("rmsnorm", g.binary("mul", y, g.constant([[.5]]))))
        result = g.compile(y).run(x, **run)
        xa = np.rint(x*254)/254 if backend == "int8" else x
        t = xa@w*.5
        r = t/np.sqrt(np.mean(t*t, axis=1, keepdims=True)+1e-6)
        ref = r/(1+np.exp(-r))
        err = np.max(np.abs(result-ref))
        print(f"BACKEND {backend} checked=256 max_abs={err:.8f}")
        np.testing.assert_allclose(result, ref, atol=3e-6)
    for blob in [opt.data[:-1], opt.data+b"x", b"A1GRAPH1"+struct.pack("<I", 129),
                 b"INVALID!"+opt.data[8:]]:
        expect_error(lambda: Program(blob, x.shape, x.shape, (), {}).run(x, **run))
    print("PYTHON_PASS malformed=4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adb", action="store_true")
    p.add_argument("--runner")
    p.add_argument("--serial")
    args = p.parse_args()
    test(vars(args) if args.adb or args.runner else None)
