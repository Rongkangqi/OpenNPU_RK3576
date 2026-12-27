"""Exercise uneven INT8 tiles and W4 tails through the same runner as ONNX."""
# SPDX-License-Identifier: MIT
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from opennpu import Graph


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adb", action="store_true")
    p.add_argument("--runner")
    p.add_argument("--serial")
    args = p.parse_args()
    rng = np.random.default_rng(3576)
    # 2016 columns split into 992 and 1024. 264x1024 exceeds 262144.
    for mode, m, k, n in [
        ("int8", 300, 64, 2016), ("int8", 257, 67, 2048),
        ("int8", 11, 1537, 1055), ("int8", 19, 129, 95),
        ("int4", 5, 195, 159), ("int4", 3, 2048, 2048),
    ]:
        x = rng.integers(-1, 2, (m, k)).astype(np.float32)
        w = rng.integers(-1, 2, (k, n)).astype(np.float32)
        g = Graph(x.shape)
        program = g.compile(g.mm(g.input, g.constant(w), mode))
        result = program.run(x, **vars(args))
        np.testing.assert_allclose(result, x @ w, rtol=0, atol=0.0001)
        print(mode, f"{m}x{k}x{n}", "checked", result.size,
              "max_abs", float(np.max(np.abs(result-x @ w))), flush=True)
    print("QUANT_EDGES_PASS")


if __name__ == "__main__":
    main()
