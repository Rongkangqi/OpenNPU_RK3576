"""Audit the DshanPi A1 stages 14-19 logs with the Python standard library."""
# SPDX-License-Identifier: MIT
import argparse
import hashlib
import re
import runpy
from pathlib import Path

tests = Path(__file__).resolve().parent
fast = runpy.run_path(str(tests/"fast-check.py"))
need, find, counts = (fast[x] for x in ("need", "find", "counts"))


def read(name):
    return (tests/(name+".log")).read_text(encoding="ascii")


def boxes(s):
    rows = find(s, r"^BOX (\d+) ([0-9. ]+)$")
    result = {int(k): [] for k, _ in rows}
    for k, line in rows:
        score, x, y, u, v = map(float, line.split())
        need(.25 <= score <= 1 and 0 <= x < u <= 1 and 0 <= y < v <= 1, "box bounds")
        result[int(k)].append((x, y, u, v))
    return result


def iou(a, b):
    def area(x):
        return (x[2]-x[0])*(x[3]-x[1])
    overlap = 1
    for i in (0, 1):
        overlap *= max(0, min(a[i+2], b[i+2])-max(a[i], b[i]))
    return overlap/(area(a)+area(b)-overlap)


def compare(name, fp16, int8, classes):
    a, b = boxes(fp16), boxes(int8)
    for rows in (a, b):
        need({k: len(v) for k, v in rows.items()} == classes, name+" counts")
    scores = []
    for k, group in a.items():
        for item in group:
            match = max(b[k], key=lambda v: iou(v, item))
            scores.append(iou(match, item))
            b[k].remove(match)
    need(min(scores) > .85, name+" boxes")
    print(f"{name} FP16 vs INT8 min IoU={min(scores):.4f}")


def video(s, frames, jobs, irq=True):
    rows = find(s, r"^FRAME (\d+) seq=(\d+) npu_unpack=10 prepare_ms=[0-9.]+$")
    need([int(i) for i, _ in rows] == list(range(frames)), "frame index")
    seq = [int(j) for _, j in rows]
    need(all(i < j for i, j in zip(seq, seq[1:])), "capture sequence")
    need(len(find(s, "^YOLOv3-tiny layers=13 npu_tasks="+str(sum(jobs))+" boxes=")) == frames,
         "inference count")
    need(not find(s, "^BOX "), "unexpected camera detections in archive")
    match = find(s, r"^CAMERA_PASS frames=(\d+) dropped_queued=\d+ fps=([0-9.]+)$")
    need(len(match) == 1 and int(match[0][0]) == frames and float(match[0][1]) > 0, "camera")
    counts(s, ((10+jobs[0])*frames, jobs[1]*frames), "camera", irq)
    print(f"UVC frames={frames} fps={match[0][1]}")


def check(log, binaries, archive):
    s = log.read_text(encoding="ascii")
    need(s.startswith("# CONFIG_ROCKCHIP_RKNPU is not set\n") and s.endswith("EXTENDED_PASS\n")
         and "FAIL" not in s, "extended log")
    hashes = dict((name, h) for h, name in find(s, r"^([a-f0-9]{64})  (\S+)$"))
    for name, h in dict(fast["inputs"], **{
            "q4.bin": "54b4039482880198fc83f3799732bb9cd900f581a72eadfe40c8257f30be0b1d"}).items():
        need(hashes.get(name) == h, name)
    for name in ("opennpu_rk3576.ko", "a1-open", "open-import", "a1-graph"):
        need(name in hashes, name)
        if binaries:
            need(hashes[name] == hashlib.sha256((binaries/name).read_bytes()).hexdigest(), name)
    blocks = find(s, r"^BEGIN (\w+)\n([\s\S]*?)^END$")
    items = dict(blocks)
    required = ["import", "gqa", "fp16", "int8", "zh", "en", "q4zh", "q4en"]
    if archive or "camera" in items:
        required += ["camera", "camera8"]
    need([k for k, _ in blocks] == required and s.count("BEGIN ") == len(blocks), "missing stage")
    for label, part in blocks:
        need(find(part, "^tainted=(.*)$") == ["4096", "4096"], label+" taint")
    imp = items["import"]
    counts(imp, (4, 0), "import")
    need("IMPORT_PASS" in imp and find(imp, r"outputs=(\d+) errors=0 guard=ok$") ==
         ["256", "9600", "65536", "172032"], "INT8 import")
    gqa = items["gqa"]
    counts(gqa, (64, 64), "gqa")
    rows = find(gqa, r"^GQA_TEST start=(\d+) rows=(\d+) max_abs=([0-9.]+)")
    need("GQA_PASS" in gqa and [(int(a), int(b)) for a, b, _ in rows] ==
         [(0, 63), (63, 1), (64, 64), (0, 128)] and max(float(v) for _, _, v in rows) < .003, "GQA")
    counts(items["fp16"], (300, 300), "fp16")
    counts(items["int8"], (333, 0), "int8")
    need("affine_activation_fused=11" in items["int8"], "INT8 fusion")
    compare("dog", items["fp16"], items["int8"], {16: 1, 1: 1, 2: 1, 7: 1})
    for lang, reference, steps, w4jobs in (("zh", "qwen-zh", 6, 65010), ("en", "qwen", 8, 80152)):
        def ids(text):
            return find(text, r"^STEP \d+ pos=\d+ id=(\d+) ")
        orig = read(reference)
        for key in (lang, "q4"+lang):
            body = items[key]
            need(find(body, r"^PROMPT .*") == find(orig, r"^PROMPT .*"), key+" input")
            need(len(ids(body)) == steps and f"GQA jobs={steps*96} span=64 packed_bytes=884736" in body, key)
            if key == lang:
                need(ids(body) == ids(orig), key+" tokens")
                jobs = (steps*653, steps*653)
            else:
                need(f"W4 groups=4307 jobs={w4jobs} model=335024648" in body and
                     "resident=246980608 slots=16" in body, key+" W4")
                rows = find(read(key+"-reference"), r"^step=\d+ cpu=(\d+) npu=(\d+) abs_logit_diff=([0-9.]+)")
                need([a for a, _, _ in rows] == ids(body) and
                     all(a == b and float(v) < .2 for a, b, v in rows), key+" reference")
                jobs = (w4jobs+steps*48, steps*48)
            counts(body, jobs, key)
            need("npu_tasks="+str(sum(jobs))+" " in body, key+" total")
    if "camera" in items:
        need("YUYV checked=614400 errors=0" in items["camera"], "camera deinterleave")
        video(items["camera"], 100, (63, 63))
        video(items["camera8"], 30, (65, 0))
    if archive:
        for name, expected in (("bus", {0: 3, 5: 1}), ("zidane", {0: 1})):
            f, q = read(name+"-0"), read(name+"-1")
            for part in (f, q):
                for file in ("a1-open", "opennpu_rk3576.ko", "yolo.weights"):
                    need(hashes[file]+"  "+file in part, file)
                need(read(name+"-reference").splitlines()[0].split()[1]+"  "+name+".rgb" in part, name)
            counts(f, (300, 300), name, False)
            counts(q, (333, 0), name+"8", False)
            compare(name, f, q, expected)
            need(f"PASS {sum(expected.values())} detections" in read(name+"-reference"), name+" FP32")
        video(read("live-person"), 24, (300, 300), False)
        video(read("live-fast"), 100, (63, 63), False)
        api = read("python-api")
        counts(api, (9, 3), "api", False)
        need(hashes["a1-graph"] in api and "GRAPH 13 -> 7" in api and "FUSION exact=256" in api
             and "PYTHON_PASS malformed=4" in api and len(find(api, "^BACKEND ")) == 4, "graph")
    print("EXTENDED_CHECK_PASS")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path, nargs="?")
    cli.add_argument("--bin", type=Path)
    args = cli.parse_args()
    check(args.log or tests/"extended.log", args.bin, args.log is None)
