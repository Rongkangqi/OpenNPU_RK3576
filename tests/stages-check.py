"""Offline consistency checks for stages 26-31. Does not require NumPy or ADB."""
# SPDX-License-Identifier: MIT
import argparse
import hashlib
from pathlib import Path
import re
import runpy
from statistics import median

root = Path(__file__).resolve().parent
utils = runpy.run_path(str(root/"fast-check.py"))
need, counts, find = (utils[k] for k in ("need", "counts", "find"))


def read(name):
    return (root/(name+".log")).read_text(encoding="utf8")


def hashes(log):
    return dict((n, h) for h, n in find(log, r"^([0-9a-f]{64})  (\S+)$"))


def blocks(log, n):
    items = find(log, r"^BEGIN (.+)\n([\s\S]*?)^END$")
    need(len(items) == n and len(dict(items)) == n, "incomplete or duplicate blocks")
    return dict(items)


def verify(binaries):
    sdk, heads, comp, chat = map(read, ("sdk", "heads31", "heads-compare", "chat"))
    tiny, results = read("standalone31"), read("compare31")
    build = hashes(sdk)
    need(build["opennpu_rk3576.ko"] == hashes(read("standalone"))["opennpu_rk3576.ko"], "kernel")
    for name in ("a1-onnx", "a1-open", "a1-cpp", "a1-sdk-test", "liba1-open.so", "opennpu_rk3576.ko"):
        need(name in build, name)
        if binaries:
            need(hashlib.sha256((binaries/name).read_bytes()).hexdigest() == build[name], name)
    for log in (heads, tiny):
        need(all(hashes(log)[n] == build[n] for n in ("a1-onnx", "opennpu_rk3576.ko")), "runner")
    need(tiny.endswith("STANDALONE_PASS\n") and results.endswith("STANDALONE_COMPARE_PASS\n") and
         tiny.count("REJECT ") == 5 and results.count("RESULT ") == 21, "standalone")
    for label, body in blocks(tiny, 21).items():
        rows = find(results, rf"^RESULT {label} outputs=(\d+) elements=(\d+) rel=([.0-9]+) ")
        need(len(rows) == 1 and "ONNX_PASS" in body, label)
        out = find(body, r"^OUTPUT .* elements=(\d+)$")
        qty, size, error = rows[0]
        need(len(out) == int(qty) and sum(map(int, out)) == int(size) and
             float(error) <= {"fp16": .002, "int8": .035, "int4": .2}[label.split()[1]], label)
    need(heads.endswith("HEADS_PASS\n") and comp.endswith("HEADS_COMPARE_PASS\n"), "heads")
    minimum = 1
    for key, part in blocks(heads, 8).items():
        model, image, mode = key.split()
        opt = mode == "optimized"
        nodes, steps, calls = {"yolov8n": (220, 106, 93), "yolo11n": (310, 156, 163)}[model]
        plan = find(part, r"^PLAN nodes=(\d+) steps=(\d+) allocs=(\d+) reuse=(\d+) ")
        need(len(plan) == 1 and list(map(int, plan[0][:2])) == [nodes, steps if opt else nodes] and
             (int(plan[0][3]) > 0) == opt, "schedule "+key)
        need(f"ONNX_PASS bits=16 nodes={nodes} calls={calls if opt or model=='yolov8n' else 928} " in part,
             "dispatch "+key)
        before, after = find(part, r"completed=(\d+),(\d+) poisoned=0")
        need(all(int(b) > int(a) for a, b in zip(before, after)), "dual "+key)
        matches = find(comp, rf"^HEAD {key} boxes=(\d+) min_iou=([.0-9]+) rel=([.0-9]+)$")
        need(len(matches) == 1 and int(matches[0][0]) == part.count("DETECT ") > 0 and
             float(matches[0][1]) >= .9 and float(matches[0][2]) < .02, "YOLO "+key)
        minimum = min(minimum, float(matches[0][1]))
    print("21 local ONNX cases, 8 YOLO runs, minimum IoU", minimum)
    counts(sdk, (414, 414), "queue", False)
    need("CPP_PASS tag=42 exact=256" in sdk and sdk.endswith("CPP_MODEL_PASS\n") and
         "SDK_PASS" in sdk and "FAIL" not in sdk, "native API")
    for op in range(3):
        err = [float(v) for v in find(sdk, rf"^NORM op={op} .* max_abs=([.0-9]+)$")]
        need(len(err) == 3 and max(err) < (.006 if op else .001), "norm")
        print(("Softmax", "LayerNorm", "RMSNorm")[op], max(err))
    ms = []
    for depth in (1, 3):
        data = find(sdk, rf"^PIPE depth={depth} frames=48 ready=\d+ ms=([.0-9]+)$")
        need(len(data) == 4 and min(map(float, data)) > 0, "pipeline")
        ms.append(median(map(float, data)))
    print("depth 1/3 ms", *ms, "ratio", round(ms[0]/ms[1], 3))
    need(read("tokens").endswith("TOKEN_PASS 20\n") and read("device").endswith("DEVICE_PASS\n") and
         "PYTHON_DIGITS 3x100" in read("device"), "host APIs")
    need(chat.endswith("CHAT_PASS\n") and hashes(chat)["a1-open"] == build["a1-open"] and
         hashes(chat)["q4.bin"] == hashes(read("next"))["q4.bin"], "chat")
    runs = blocks(chat, 2)
    counts(runs["cache"], (87672, 72492), "cached", False)
    counts(runs["replay"], (117408, 97188), "replay", False)
    for k, s in runs.items():
        need("RESET\nTURN 1 cached=0 prefill=9 total=9" in s and
             ("TURN 2 cached=21 prefill=15 total=36" if k == "cache" else
              "TURN 2 cached=0 prefill=36 total=36") in s, "KV")
    for prefix in ("HISTORY", "ANSWER"):
        a, b = (find(runs[n], "^"+prefix+" (.+)$") for n in ("cache", "replay"))
        need(len(a) == 3 and a == b, prefix)
    print("BPE 20 cases, multi-turn KV and replay agree")
    print("STAGES_CHECK_PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path)
    verify(p.parse_args().bin)
