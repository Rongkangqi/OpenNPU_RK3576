"""ONNX import for A1. Strict standalone compilation or explicit host/NPU execution."""
# SPDX-License-Identifier: MIT
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

from . import BACKENDS, Graph


def _read(model):
    if isinstance(model, (str, Path)):
        model = onnx.load(model, load_external_data=False)
    if not isinstance(model, onnx.ModelProto):
        raise TypeError("expected a .onnx path or ModelProto")
    if any(t.data_location == TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError("use a self-contained ONNX file")
    onnx.checker.check_model(model)
    versions = [v.version for v in model.opset_import if not v.domain]
    if len(versions) != 1 or versions[0] < 13:
        raise ValueError("expected standard ONNX opset >= 13")
    return model


def _attrs(node):
    return {x.name: helper.get_attribute_value(x) for x in node.attribute}


def compile_onnx(model, backend="fp16", *, optimize=True):
    """Lower one static float32 matrix graph to a standalone A1GRAPH1 program."""
    net = _read(model).graph
    if backend not in BACKENDS:
        raise ValueError("unknown precision")
    constants = {t.name: numpy_helper.to_array(t) for t in net.initializer}
    inputs = [v for v in net.input if v.name not in constants]
    if len(inputs) != 1 or len(net.output) != 1:
        raise ValueError("standalone compiler expects one input and output")
    spec = inputs[0].type.tensor_type
    if spec.elem_type != TensorProto.FLOAT or len(spec.shape.dim) != 2:
        raise ValueError("standalone compiler expects float32 [M,K]")
    graph = Graph(tuple(d.dim_value for d in spec.shape.dim))
    values = {inputs[0].name: graph.input}

    def constant(a):
        if a.dtype != np.float32 or a.ndim > 2:
            raise ValueError("expected scalar, vector or matrix float32 initializer")
        return graph.constant(np.atleast_2d(a))

    def get(name):
        if name not in values:
            values[name] = constant(constants[name])
        return values[name]

    for node in net.node:
        op, args, attrs = node.op_type, node.input, _attrs(node)
        if node.domain or len(node.output) != 1:
            raise ValueError("unsupported domain or output count: "+op)
        out = node.output[0]
        if op == "Constant" and "value" in attrs:
            constants[out] = numpy_helper.to_array(attrs["value"])
            continue
        if op == "Identity":
            result = get(args[0])
        elif op in ("Add", "Mul"):
            result = graph.binary(op.lower(), get(args[0]), get(args[1]))
        elif op == "Relu" or (op == "Softmax" and attrs.get("axis", -1) in (-1, 1)):
            if args[0] in constants and constants[args[0]].ndim != 2:
                raise ValueError("standalone unary expects a matrix")
            result = graph.unary(op.lower(), get(args[0]))
        elif op in ("MatMul", "Gemm"):
            if any(a in constants and constants[a].ndim != 2 for a in args[:2]):
                raise ValueError("standalone matmul needs two matrices")
            if attrs.get("transA"):
                raise ValueError("use hybrid mode for transA")
            if attrs.get("transB"):
                if args[1] not in constants:
                    raise ValueError("transB requires a constant")
                rhs = constant(constants[args[1]].T)
            else:
                rhs = get(args[1])
            result = graph.mm(get(args[0]), rhs, backend)
            shape = graph.nodes[result].shape
            alpha, beta = attrs.get("alpha", 1), attrs.get("beta", 1)
            if alpha != 1:
                result = graph.binary("mul", result, graph.constant([[alpha]]))
            if len(args) == 3 and args[2]:
                bias = get(args[2])
                if beta != 1:
                    bias = graph.binary("mul", bias, graph.constant([[beta]]))
                result = graph.binary("add", result, bias)
                if graph.nodes[result].shape != shape:
                    raise ValueError("invalid Gemm broadcast")
        else:
            raise ValueError(f"{node.name or op}: unsupported standalone {op}, use OnnxSession")
        values[out] = result
    root = get(net.output[0].name)
    output = net.output[0].type.tensor_type
    shape = graph.nodes[root].shape
    if output.elem_type != TensorProto.FLOAT or len(output.shape.dim) != 2 or any(
            d.dim_value and d.dim_value != size for d, size in zip(output.shape.dim, shape)):
        raise ValueError("inconsistent output shape or type")
    return graph.compile(root, optimize=optimize)


class OnnxSession:
    """ONNX host operator executor with board MatMul/Gemm/Conv2D.
    A failed board call is never replayed on the CPU.
    """
    def __init__(self, model, backend="fp16", *, adb=False, serial=None, runner=None):
        self.model = _read(model)
        if backend not in ("fp16", "int8", "int4"):
            raise ValueError("hybrid backend must select NPU precision")
        self.backend = backend
        self.device = dict(adb=adb, serial=serial, runner=runner)
        self.stats = Counter()
        net = self.model.graph
        names = {v.name for v in net.initializer}
        self.inputs = {v.name: v.type.tensor_type for v in net.input if v.name not in names}
        self.outputs = [v.name for v in net.output]
        self.host_ops = [n.op_type for n in net.node if n.op_type not in ("Conv", "Gemm", "MatMul")]
        owner = self

        class MatMul(OpRun):
            def _run(self, a, b):
                owner.stats["MatMul"] += 1
                return (owner._matmul(a, b),)

        class Gemm(OpRun):
            def _run(self, a, b, c=None, alpha=1., beta=1., transA=0, transB=0):
                owner.stats["Gemm"] += 1
                result = owner._matrix(a.T if transA else a, b.T if transB else b)*alpha
                if c is not None:
                    result += beta*c
                return (result.astype(a.dtype),)

        class Conv(OpRun):
            def _run(self, x, w, b=None, **attributes):
                owner.stats["Conv"] += 1
                return (owner._conv(x, w, b, **attributes),)

        self.engine = ReferenceEvaluator(self.model, new_ops=[MatMul, Gemm, Conv], optimized=False)

    def run(self, feeds):
        self.stats.clear()
        if set(feeds) != set(self.inputs):
            raise ValueError(f"provide exactly {list(self.inputs)}")
        symbols = {}
        for name, spec in self.inputs.items():
            x = feeds[name]
            if x.dtype != helper.tensor_dtype_to_np_dtype(spec.elem_type):
                raise TypeError("wrong dtype: "+name)
            if spec.HasField("shape"):
                if x.ndim != len(spec.shape.dim):
                    raise ValueError("rank: "+name)
                for d, n in zip(spec.shape.dim, x.shape):
                    if d.HasField("dim_value") and n != d.dim_value:
                        raise ValueError("shape: "+name)
                    if d.dim_param and symbols.setdefault(d.dim_param, n) != n:
                        raise ValueError("inconsistent symbolic dimensions")
        values = self.engine.run(None, feeds)
        if not self.stats["board_calls"]:
            raise ValueError("no NPU work in this graph")
        return dict(zip(self.outputs, values))

    def _matrix(self, a, b):
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError("invalid matrix dimensions")
        if a.dtype not in (np.float32, np.float16) or b.dtype != a.dtype:
            raise TypeError("NPU needs matching float32 or float16 inputs")
        m, k = a.shape
        n = b.shape[1]
        if not min(m, k, n):
            raise ValueError("zero dimensions are unsupported")
        result = np.zeros((m, n), dtype=np.float32)
        for z in range(0, k, 2048):
            depth = min(2048, k-z)
            block = min(2048, 131072 // ((depth+31)//32*32)) if self.backend == "fp16" else 2048
            for j in range(0, n, 2048):
                w = b[z:z+depth, j:j+2048]
                for i in range(0, m, block):
                    x = a[i:i+block, z:z+depth]
                    g = Graph(x.shape)
                    p = g.compile(g.mm(0, g.constant(w), self.backend))
                    result[i:i+block, j:j+2048] += p.run(x, **self.device)
                    self.stats["board_calls"] += 1
        return result.astype(a.dtype, copy=False)

    def _matmul(self, a, b):
        if not a.ndim or not b.ndim:
            raise ValueError("MatMul expects rank >= 1")
        lhs, rhs = a.ndim == 1, b.ndim == 1
        if lhs:
            a = a[None, :]
        if rhs:
            b = b[:, None]
        shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        a, b = (np.broadcast_to(v, shape+v.shape[-2:]) for v in (a, b))
        out = np.empty(shape+(a.shape[-2], b.shape[-1]), dtype=a.dtype)
        for key in np.ndindex(shape):
            out[key] = self._matrix(a[key], b[key])
        if lhs:
            out = out.squeeze(-2)
        if rhs:
            out = out.squeeze(-1)
        return out

    def _conv(self, x, w, b=None, *, pads=None, group=1, strides=None,
              dilations=None, kernel_shape=None, auto_pad="NOTSET"):
        if x.ndim != 4 or w.ndim != 4:
            raise ValueError("expected Conv2D NCHW")
        batch, channels, h, width = x.shape
        outputs, depth, kh, kw = w.shape
        group = group or 1
        if group < 1 or channels != group*depth or outputs % group:
            raise ValueError("invalid Conv groups")
        if kernel_shape and tuple(kernel_shape) != (kh, kw):
            raise ValueError("kernel_shape disagrees with weights")
        sh, sw = strides or (1, 1)
        dh, dw = dilations or (1, 1)
        if min(sh, sw, dh, dw) < 1:
            raise ValueError("invalid Conv stride or dilation")
        eh, ew = (kh-1)*dh+1, (kw-1)*dw+1
        if isinstance(auto_pad, bytes):
            auto_pad = auto_pad.decode("ascii")
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            y = max(0, ((h-1)//sh)*sh+eh-h)
            z = max(0, ((width-1)//sw)*sw+ew-width)
            extra = int(auto_pad == "SAME_LOWER")
            top, left = (y+extra)//2, (z+extra)//2
            bottom, right = y-top, z-left
        elif auto_pad in (None, "", "VALID", "NOTSET"):
            top, left, bottom, right = pads or (0, 0, 0, 0)
        else:
            raise ValueError("unknown auto_pad")
        x = np.pad(x, ((0, 0), (0, 0), (top, bottom), (left, right)))
        view = np.lib.stride_tricks.sliding_window_view(x, (eh, ew), axis=(2, 3))
        view = view[:, :, ::sh, ::sw, ::dh, ::dw]
        oh, ow = view.shape[2:4]
        y = np.empty((batch, oh, ow, outputs), dtype=x.dtype)
        for g in range(group):
            lo, hi = g*outputs//group, (g+1)*outputs//group
            filt = w[lo:hi].reshape(hi-lo, -1).T
            # Combine batches before transfer, materialising at most 2048 windows.
            windows = view[:, g*depth:(g+1)*depth].transpose(0, 2, 3, 1, 4, 5)
            dest = y.reshape(batch*oh*ow, outputs)
            for first in range(0, batch*oh*ow, 2048):
                pos = np.arange(first, min(batch*oh*ow, first+2048))
                rows = windows[pos//(oh*ow), pos//ow % oh, pos%ow].reshape(len(pos), -1)
                dest[first:first+len(pos), lo:hi] = self._matrix(rows, filt)
        if b is not None:
            y += b.reshape(1, 1, 1, outputs)
        return y.transpose(0, 3, 1, 2)
