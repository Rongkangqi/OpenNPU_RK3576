"""Compare raw heads and decoded boxes to the original ONNX graph on ORT CPU."""
# SPDX-License-Identifier: MIT
from pathlib import Path
import hashlib
import argparse
import re
import numpy as np
import onnxruntime as ort


def iou(a, b):
    area = lambda z: (z[2]-z[0])*(z[3]-z[1])
    inter = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    return inter / max(area(a)+area(b)-inter, 1e-8)


def decode(heads):
    candidates = []
    for stride, head in zip([8, 16, 32], heads):
        m = head.shape[2]
        raw = head[0].reshape(144, -1)
        cls = raw[64:].argmax(0)
        scores = 1/(1+np.exp(-raw[64:].max(0)))
        bins = raw[:64].reshape(4, 16, -1)
        prob = np.exp(bins-bins.max(1, keepdims=True))
        distance = (prob*np.arange(16)[None, :, None]).sum(1)/prob.sum(1)
        for p in np.flatnonzero(scores >= .25):
            centre = np.array([p % m+.5, p//m+.5]*2)
            box = stride*(centre+distance[:, p]*[-1, -1, 1, 1])
            candidates.append((cls[p], scores[p], box))
    kept = []
    for c, s, box in sorted(candidates, key=lambda x: -x[1]):
        if not any(c == d and iou(box, b) > .45 for d, _, b in kept):
            kept.append((c, s, box))
    return kept


def compare(models, outputs, log):
    text = log.read_text(encoding="ascii")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    for name in ("yolov8n", "yolo11n"):
        src = models/(name+".onnx")
        session = ort.InferenceSession(str(src), sess_options=opts, providers=["CPUExecutionProvider"])
        print("SOURCE", name, hashlib.sha256(src.read_bytes()).hexdigest())
        for image in ("bus", "dog", "zidane"):
            inp = np.fromfile(models/(image+".320.f32"), "<f4").reshape(1, 3, 320, 320)
            ref = session.run(None, {"images": inp})
            results = []
            for mode in (["optimized", "raw"] if image == "bus" else ["optimized"]):
                key = f"{name} {image} {mode}"
                body = text.split("BEGIN "+key+"\n")[1].split("\nEND")[0]
                pred = []
                for i, r in enumerate(ref):
                    f = outputs/key.replace(" ", "-")/f"{i}.f32"
                    if hashlib.sha256(f.read_bytes()).hexdigest()+"  "+f.name not in body:
                        raise ValueError("head hash")
                    pred.append(np.fromfile(f, "<f4").reshape(r.shape))
                values = np.concatenate([a.ravel() for a in pred])
                target = np.concatenate([a.ravel() for a in ref])
                rel = np.linalg.norm(values-target)/np.linalg.norm(target)
                if not rel < .02:
                    raise ValueError((key, rel))
                results.append(values)
                truth = decode(ref)
                matches = []
                for row in re.findall(r"^DETECT (.*)$", body, re.M):
                    cls, score, *box = map(float, row.split())
                    sim, idx = max((iou(np.array(box), b) if cls == c else -1, i)
                                   for i, (c, _, b) in enumerate(truth))
                    if sim < .9 or abs(score-truth[idx][1]) > .06:
                        raise ValueError((key, row, sim))
                    truth.pop(idx)
                    matches.append(sim)
                if truth or not matches:
                    raise ValueError("missing detections")
                print(f"HEAD {key} boxes={len(matches)} min_iou={min(matches):.6f} rel={rel:.7f}")
            if len(results) == 2:
                print("PLAN", name, "max_abs", np.max(np.abs(results[0]-results[1])))
                np.testing.assert_allclose(results[0], results[1], rtol=.005, atol=.03)
    print("HEADS_COMPARE_PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("outputs", type=Path)
    p.add_argument("--log", type=Path, default=Path(__file__).with_name("heads31.log"))
    a = p.parse_args()
    compare(a.models, a.outputs, a.log)
