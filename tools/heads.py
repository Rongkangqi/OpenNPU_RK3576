"""Export the three raw COCO heads from pinned Ultralytics PyTorch checkpoints."""
# SPDX-License-Identifier: MIT
from pathlib import Path
import argparse
import hashlib
import numpy as np
from PIL import Image

checkpoints = {
    "yolov8n": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "yolo11n": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
}


def export(directory):
    import onnx
    import torch
    from ultralytics import YOLO
    from collections import Counter

    class Heads(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            return tuple(self.model(x)[1])

    torch.set_num_threads(2)
    for name, digest in checkpoints.items():
        src = directory/(name+".pt")
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError("use the documented v8.3.0 checkpoint")
        model = Heads(YOLO(str(src)).model.float().eval().fuse()).eval()
        dst = directory/(name+".onnx")
        torch.onnx.export(model, torch.zeros(1, 3, 320, 320), str(dst), opset_version=17,
                          input_names=["images"], output_names=["s8", "s16", "s32"])
        net = onnx.load(dst)
        onnx.checker.check_model(net)
        print(name, Counter(n.op_type for n in net.graph.node))


def prepare(path):
    img = Image.open(path).convert("RGB")
    ratio = 320/max(img.size)
    img = img.resize(tuple(round(ratio*s) for s in img.size), Image.Resampling.BILINEAR)
    dst = Image.new("RGB", (320, 320), (114,)*3)
    dst.paste(img, ((320-img.width)//2, (320-img.height)//2))
    x = np.asarray(dst, dtype="<f4").transpose(2, 0, 1)/255
    x.tofile(path.with_suffix(".320.f32"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    p.add_argument("images", nargs="*", type=Path)
    args = p.parse_args()
    if args.export:
        export(args.export)
    for path in args.images:
        prepare(path)
