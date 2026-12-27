"""Specialize static ONNX shapes for the small A1 executor, retaining standard ONNX."""
# SPDX-License-Identifier: MIT
import argparse
import tempfile
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper


def compile_model(source, output):
    import onnxruntime as ort
    src = onnx.load(source, load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in src.graph.initializer):
        raise ValueError("inline weights required")
    onnx.checker.check_model(src)
    if any(n.domain for n in src.graph.node):
        raise ValueError("standard domain required")
    # Let the CPU reference implementation evaluate shape-only subgraphs.
    with tempfile.TemporaryDirectory() as tmp:
        opt = ort.SessionOptions()
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opt.optimized_model_filepath = str(Path(tmp)/"folded.onnx")
        ort.InferenceSession(src.SerializeToString(), opt, providers=["CPUExecutionProvider"])
        net = onnx.load(opt.optimized_model_filepath)
    g = net.graph
    if any(n.domain for n in g.node):
        raise ValueError("optimizer introduced nonstandard ops")
    opset = next(v.version for v in net.opset_import if not v.domain)
    del net.opset_import[:]
    net.opset_import.append(helper.make_opsetid("", opset))
    constants = {i.name: i for i in g.initializer}
    nodes = []
    for idx, node in enumerate(g.node):
        if node.op_type != "Split":
            nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        axis = attrs.get("axis", 0)
        lengths = numpy_helper.to_array(constants[node.input[1]])
        if len(lengths) != len(node.output) or min(lengths) <= 0:
            raise ValueError("constant positive split sizes required")
        offset = 0
        for j, (size, name) in enumerate(zip(lengths, node.output)):
            inputs = [node.input[0]]
            for k, value in enumerate((offset, offset+size, axis)):
                key = f"split_{idx}_{j}_{k}"
                g.initializer.append(numpy_helper.from_array(np.array([value], np.int64), key))
                inputs.append(key)
            nodes.append(helper.make_node("Slice", inputs, [name]))
            offset += size
    del g.node[:]
    g.node.extend(nodes)
    used = {v for n in nodes for v in n.input} | {o.name for o in g.output}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    onnx.checker.check_model(net)
    with Path(output).open("xb") as f:
        f.write(net.SerializeToString())
    return len(src.graph.node), len(nodes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("output")
    args = p.parse_args()
    print("nodes", *compile_model(args.source, args.output))
