"""Compile a standalone graph or execute a hybrid ONNX model against an NPZ file."""
# SPDX-License-Identifier: MIT
from pathlib import Path
import argparse
import numpy as np
from .onnx_import import OnnxSession, compile_onnx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--backend", choices=["fp16", "int8", "int4"], default="fp16")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compile", type=Path, metavar="OUTPUT.a1g")
    mode.add_argument("--input", type=Path, metavar="FEEDS.npz")
    p.add_argument("--output", type=Path, metavar="RESULT.npz")
    p.add_argument("--adb", action="store_true")
    p.add_argument("--serial")
    p.add_argument("--runner")
    args = p.parse_args()
    if args.compile:
        if args.output or args.adb or args.runner or args.serial:
            p.error("compile mode is offline")
        model = compile_onnx(args.model, args.backend)
        with args.compile.open("xb") as file:
            file.write(model.data)
        print(args.backend, model.input_shape, "->", model.output_shape, model.ops)
        return
    if not args.output or args.output.exists():
        p.error("supply a new --output file for hybrid execution")
    engine = OnnxSession(args.model, args.backend, adb=args.adb, serial=args.serial, runner=args.runner)
    with np.load(args.input, allow_pickle=False) as feeds:
        values = engine.run(dict(feeds))
    with args.output.open("xb") as file:
        np.savez(file, **values)
    print("host operators", engine.host_ops)
    print("board dispatch", dict(engine.stats))
    for name, a in values.items():
        print(name, a.shape, a.dtype)


if __name__ == "__main__":
    main()
