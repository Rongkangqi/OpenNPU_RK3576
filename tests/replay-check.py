"""Person-only IoU@0.50 on the deterministic 12-frame YUYV sanity clip."""
# SPDX-License-Identifier: MIT
from pathlib import Path
import json
import re
import statistics
import argparse

tests = Path(__file__).resolve().parent


def iou(a, b):
    dx, dy = [max(0, min(a[t+2], b[t+2]) - max(a[t], b[t])) for t in (0, 1)]
    def area(box):
        return (box[2]-box[0])*(box[3]-box[1])
    return dx*dy / max(area(a)+area(b)-dx*dy, 1e-12)


def score(text):
    truth = json.loads((tests/"people.json").read_text())
    if text.count("REPLAY_PASS") != 1:
        raise ValueError("incomplete clip")
    frames = text.split("FRAME ")[1:]
    if len(frames) != len(truth):
        raise ValueError("frame count")
    tp = fp = fn = 0
    elapsed = []
    for i, (frame, gt) in enumerate(zip(frames, truth)):
        if not frame.startswith(str(i)+" "):
            raise ValueError("frame index")
        remaining = list(gt["boxes"])
        elapsed.append(sum(float(re.search(key+r"_ms=([\d.]+)", frame)[1]) for key in ("prepare", "elapsed")))
        for row in frame.splitlines():
            if row.startswith("BOX 0 "):
                pred = list(map(float, row.split()[3:]))
                target = max(remaining, key=lambda box: iou(box, pred), default=None)
                if target is not None and iou(target, pred) >= .5:
                    tp += 1
                    remaining.remove(target)
                else:
                    fp += 1
        fn += len(remaining)
    return (tp, fp, fn, 2*tp/(2*tp+fp+fn), statistics.median(elapsed[1:]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path, nargs="?", default=tests/"replay.log")
    data = p.parse_args().log.read_text()
    for body in data.split("BEGIN ")[1:]:
        print(body.splitlines()[0], "TP=%d FP=%d FN=%d F1=%.3f ms=%.2f" % score(body))
