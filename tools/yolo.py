"""Prepare a raw RGB tensor and optionally check the board against FP32 PyTorch."""
import argparse
import hashlib
from pathlib import Path
from PIL import Image


def reference(path, raw):
    import numpy as np
    import torch
    from torch.nn import functional as F

    data = np.fromfile(path, dtype="<f4", offset=20)
    pos = 0

    def read(n):
        nonlocal pos
        pos += n
        return torch.from_numpy(data[pos-n:pos])

    def conv(x, channels, k=3):
        bias = read(channels)
        if channels != 255:
            scale, mean, var = (read(channels) for _ in range(3))
        w = read(channels*x.shape[1]*k*k).view(channels, -1, k, k)
        y = F.conv2d(x, w, padding=k//2)
        if channels == 255:
            return y + bias[None, :, None, None]
        return F.leaky_relu(F.batch_norm(y, mean, var, scale, bias), .1)

    def decode(y, anchors):
        d = y.shape[-1]
        head = y.view(3, 85, d, d).permute(0, 2, 3, 1)
        scores, cls = head[..., 5:].sigmoid().max(-1)
        scores *= head[..., 4].sigmoid()
        for a, r, c in (scores >= .25).nonzero().tolist():
            p = head[a, r, c]
            center = (torch.tensor([c, r])+p[:2].sigmoid())/d
            radius = torch.tensor(anchors[a])*p[2:4].exp()/832
            xy = torch.cat([center-radius, center+radius]).clamp(0, 1)
            yield int(cls[a, r, c]), float(scores[a, r, c]), xy.tolist()

    x = torch.from_numpy(np.frombuffer(raw, np.uint8).copy()).view(1, 416, 416, 3)
    x = x.permute(0, 3, 1, 2).float()/255
    for c in [16, 32, 64, 128, 256, 512]:
        x = conv(x, c)
        if c == 256:
            skip = x
        if c == 512:
            x = F.max_pool2d(F.pad(x, (0, 1, 0, 1), value=-float("inf")), 2, 1)
        else:
            x = F.max_pool2d(x, 2)
    neck = conv(conv(x, 1024), 256, 1)
    large = conv(conv(neck, 512), 255, 1)
    up = F.interpolate(conv(neck, 128, 1), scale_factor=2)
    small = conv(conv(torch.cat([up, skip], 1), 256), 255, 1)
    if pos != data.size:
        raise ValueError("wrong weight size")
    candidates = list(decode(large, [(81, 82), (135, 169), (344, 319)]))
    candidates += list(decode(small, [(10, 14), (23, 27), (37, 58)]))
    keep = []
    for label, score, xy in sorted(candidates, key=lambda b: -b[1]):
        if not any(label == c and iou(xy, rect) > .45 for c, _, rect in keep):
            keep.append((label, score, xy))
    return keep


def iou(a, b):
    def area(v):
        return (v[2]-v[0])*(v[3]-v[1])
    overlap = [max(0, min(a[i+2], b[i+2])-max(a[i], b[i])) for i in [0, 1]]
    inter = overlap[0]*overlap[1]
    return inter/(area(a)+area(b)-inter+1e-10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("weights", type=Path, nargs="?")
    p.add_argument("--log", type=Path)
    args = p.parse_args()
    raw = Image.open(args.image).convert("RGB").resize((416, 416), Image.Resampling.BILINEAR).tobytes()
    args.image.with_suffix(".rgb").write_bytes(raw)
    print("rgb", hashlib.sha256(raw).hexdigest())
    if not args.log:
        return
    if not args.weights:
        p.error("supply Darknet weights to compare")
    log = args.log.read_text()
    if hashlib.sha256(raw).hexdigest() not in log or hashlib.sha256(args.weights.read_bytes()).hexdigest() not in log:
        raise SystemExit("log must include matching sha256sum of both inputs")
    actual = []
    for line in log.splitlines():
        if line.startswith("BOX "):
            _, cls, score, *xy = line.split()
            actual.append((int(cls), float(score), list(map(float, xy))))
    expected = reference(args.weights, raw)
    if len(actual) != len(expected) or not any(
            f"layers=13 npu_tasks={jobs} " in log for jobs in (300, 600)):
        raise SystemExit("incomplete run or different detection count")
    for c, score, xy in expected:
        candidate = max((b for b in actual if b[0] == c), key=lambda b: iou(xy, b[2]))
        actual.remove(candidate)
        diff, overlap = abs(candidate[1]-score), iou(xy, candidate[2])
        print(f"class={c:2} cpu={score:.7f} board={candidate[1]:.7f} diff={diff:.7f} IoU={overlap:.7f}")
        if not (diff <= .02 and overlap >= .95):
            raise SystemExit("detection mismatch")
    print(f"PASS {len(expected)} detections")


if __name__ == "__main__":
    main()
