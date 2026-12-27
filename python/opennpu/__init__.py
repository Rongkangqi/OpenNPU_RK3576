"""Small static matrix compiler and RK3576 client. No Python needed on the board."""
# SPDX-License-Identifier: MIT
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import numpy as np

OPS = ("input", "const", "mm", "add", "mul", "relu", "silu", "softmax", "rmsnorm", "add_relu")
BACKENDS = ("cpu", "fp16", "int8", "int4")


def shape2(shape):
    if len(shape) != 2 or not all(type(n) is int and 1 <= n <= 2048 for n in shape):
        raise ValueError("expected two dimensions in 1..2048")
    return tuple(shape)


def tensor(value):
    a = np.asarray(value, dtype="<f4", order="C")
    shape2(a.shape)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite tensor")
    return a


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple
    shape: tuple
    data: bytes = b""
    backend: str = "cpu"
    core: int = 0


class Graph:
    """Use integer handles local to one graph. Input handle is always zero."""
    def __init__(self, shape):
        self.nodes = [Node("input", (), shape2(shape))]
        self.input = 0

    def _append(self, node):
        if len(self.nodes) == 128:
            raise ValueError("limit of 128 nodes")
        self.nodes.append(node)
        return len(self.nodes)-1

    def constant(self, value):
        a = tensor(value)
        return self._append(Node("const", (), a.shape, a.tobytes()))

    def _get(self, index):
        if type(index) is not int or not 0 <= index < len(self.nodes):
            raise ValueError("invalid node handle")
        return self.nodes[index]

    def mm(self, lhs, rhs, backend="fp16", core=0):
        a, b = self._get(lhs), self._get(rhs)
        if a.shape[1] != b.shape[0] or backend not in BACKENDS:
            raise ValueError("matmul shape or backend")
        if core not in (0, 1) or (core and (backend != "fp16" or b.op != "const")):
            raise ValueError("core 1 requires FP16 and constant weights")
        return self._append(Node("mm", (lhs, rhs), (a.shape[0], b.shape[1]),
                                 backend=backend, core=core))

    def binary(self, op, lhs, rhs):
        if op not in ("add", "mul"):
            raise ValueError("expected add or mul")
        shape = np.broadcast_shapes(self._get(lhs).shape, self._get(rhs).shape)
        return self._append(Node(op, (lhs, rhs), shape))

    def unary(self, op, src):
        if op not in ("relu", "silu", "softmax", "rmsnorm"):
            raise ValueError("unsupported unary operator")
        return self._append(Node(op, (src,), self._get(src).shape))

    def compile(self, output, optimize=True):
        self._get(output)
        code, intern, rewrite = [], {}, {}
        stats = dict(fold=0, cse=0, fuse=0, dead=0)
        for i, old in enumerate(self.nodes[:output+1]):
            args = tuple(rewrite[j] for j in old.args)
            node = Node(old.op, args, old.shape, old.data, old.backend, old.core)
            if optimize:
                if old.op in ("add", "mul", "relu") and all(code[j].op == "const" for j in args):
                    arrays = [np.frombuffer(code[j].data, "<f4").reshape(code[j].shape) for j in args]
                    with np.errstate(over="raise", invalid="raise"):
                        val = {"add": np.add, "mul": np.multiply,
                               "relu": lambda a: np.maximum(a, 0)}[old.op](*arrays)
                    node = Node("const", (), node.shape, tensor(val).tobytes())
                    stats["fold"] += 1
                elif old.op == "relu" and code[args[0]].op == "add":
                    node = Node("add_relu", code[args[0]].args, old.shape)
                    stats["fuse"] += 1
                if node in intern:
                    rewrite[i] = intern[node]
                    stats["cse"] += 1
                    continue
            rewrite[i] = intern[node] = len(code)
            code.append(node)
        # The VM returns the final instruction. Keep input even for a constant result.
        root = rewrite[output]
        live = {0, root}
        for i in reversed(range(root+1)):
            if i in live or not optimize:
                live.add(i)
                live.update(code[i].args)
        stats["dead"] = len(code)-len(live)+len(self.nodes)-output-1
        remap = {old: new for new, old in enumerate(sorted(live))}
        blob = bytearray(struct.pack("<8sI", b"A1GRAPH1", len(live)))
        constants = 0
        ops = []
        for idx in sorted(live):
            op = code[idx]
            lhs, rhs = ([remap[j] for j in op.args]+[0, 0])[:2]
            rows, cols = (0, 0) if op.args else op.shape
            if op.op == "mm" and op.backend == "fp16" and code[op.args[1]].op == "const":
                m, k = code[op.args[0]].shape
                if m*((k+31)//32*32) > 131072:
                    raise ValueError("FP16 plan exceeds CBUF budget")
            constants += len(op.data)
            if constants > 64*1024*1024:
                raise ValueError("constant budget")
            blob.extend(struct.pack("<7I", OPS.index(op.op), lhs, rhs,
                                    BACKENDS.index(op.backend), op.core, rows, cols))
            blob.extend(op.data)
            ops.append(op.op)
        return Program(bytes(blob), code[0].shape, code[root].shape, tuple(ops), stats)


@dataclass
class Program:
    data: bytes
    input_shape: tuple
    output_shape: tuple
    ops: tuple
    stats: dict

    def save(self, path):
        Path(path).write_bytes(self.data)

    def run(self, value, *, adb=False, serial=None, runner=None):
        a = tensor(value)
        if a.shape != self.input_shape:
            raise ValueError("wrong input shape")
        with tempfile.TemporaryDirectory() as folder:
            model, raw = Path(folder)/"net.a1g", Path(folder)/"input.f32"
            self.save(model)
            raw.write_bytes(a.tobytes())
            if adb:
                runner = runner or "/tmp/opennpu-a1/a1-graph"
                if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", runner):
                    raise ValueError("expected an absolute board runner path")
                cmd = ["adb"] + (["-s", serial] if serial else [])
                target = subprocess.check_output(cmd+["shell", "mktemp -d /tmp/a1py.XXXXXX"],
                                                 text=True).strip()
                if not re.fullmatch(r"/tmp/a1py\.[a-zA-Z0-9]{6}", target):
                    raise RuntimeError("unexpected temporary directory")
                files = [target+"/net.a1g", target+"/input.f32"]
                try:
                    subprocess.run(cmd+["push", str(model), str(raw), target+"/"],
                                   capture_output=True, check=True)
                    data = subprocess.check_output(cmd+["exec-out", runner, *files], timeout=180)
                finally:
                    subprocess.run(cmd+["shell", "rm", "-f", *files], check=False)
                    subprocess.run(cmd+["shell", "rmdir", target], check=False)
            else:
                data = subprocess.check_output([runner or "./a1-graph", model, raw], timeout=180)
        header = struct.pack("<8sII", b"A1OUT001", *self.output_shape)
        if not data.startswith(header) or len(data) != 16+4*np.prod(self.output_shape):
            raise RuntimeError("board rejected program or invalid result")
        out = np.frombuffer(data, "<f4", offset=16).reshape(self.output_shape).copy()
        if not np.isfinite(out).all():
            raise RuntimeError("nonfinite output")
        return out
