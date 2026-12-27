"""Offline verification of the stage 20-22 hardware evidence. Standard library only."""
# SPDX-License-Identifier: MIT
import argparse
from pathlib import Path
import re
import runpy
import hashlib
from statistics import median

tests = Path(__file__).resolve().parent
fast = runpy.run_path(str(tests/"fast-check.py"))
need, find, counts = (fast[n] for n in ("need", "find", "counts"))
score = runpy.run_path(str(tests/"replay-check.py"))["score"]


def read(name):
    return (tests/(name+".log")).read_text(encoding="ascii")


def check(folder, binaries):
    def log(name):
        return (folder/(name+".log")).read_text(encoding="ascii")
    s = log("next")
    need(s.startswith("# CONFIG_ROCKCHIP_RKNPU is not set\n") and s.endswith("NEXT_PASS\n")
         and "FAIL" not in s, "incomplete quant log")
    hashes = {n: h for h, n in find(s, r"^([a-f0-9]{64})  (\S+)$")}
    for name in ("a1-graph", "open-quant", "a1-open", "opennpu_rk3576.ko"):
        need(name in hashes, name)
        if binaries:
            need(hashlib.sha256((binaries/name).read_bytes()).hexdigest() == hashes[name], name)
    for name, ref in [("q4.bin", "extended"), ("bus.rgb", "bus-1"), ("yolo.weights", "bus-1"),
                      ("zh.txt", "extended"), ("prompt.txt", "extended")]:
        need(hashes[name]+"  "+name in read(ref), "input "+name)
    blocks = find(s, r"^BEGIN ([^\n]+)\n([\s\S]*?)^END$")
    need(len(blocks) == s.count("BEGIN ") == 19 and blocks[0][0] == "hardware", "trial count")
    for label, part in blocks:
        need(find(part, "^tainted=(.*)$") == ["4096"]*2, label+" taint")
    hw = blocks[0][1]
    counts(hw, (965, 325), "quant kernels")
    need("QUANT_PAIR_PASS" in hw and
         find(hw, r"^PAIR W[48] .* checked=(\d+) errors=0$") ==
         ["256", "2048", "2048", "172032", "122880"], "matrix comparisons")
    timings, proof = {}, {}
    jobs = {"yolo": [(172, 170), (333, 0)], "zh": [(36264, 29322), (65298, 288)],
            "en": [(44752, 36168), (80536, 384)]}
    for label, part in blocks[1:]:
        trial, one, task = label.split()
        key = task, one, trial
        need(trial in ("1", "2", "3") and one in ("0", "1") and task in jobs
             and key not in timings, label)
        expected = jobs[task][int(one)]
        counts(part, expected, label)
        need(f"jobs={expected[0]},{expected[1]} " in part and
             f"npu_tasks={sum(expected)} " in part, label+" totals")
        if task == "yolo":
            need(find(part, "^BOX .+$") == find(read("bus-1"), "^BOX .+$") and
                 "W8A8 layers=13 affine_activation_fused=11" in part, label+" boxes")
            fp = find(part, r"^HEADS [0-9a-f]{16}$")
            need(len(fp) == 1, label)
        else:
            steps = 6 if task == "zh" else 8
            need(find(part, r"^STEP .* id=(\d+) ") ==
                 find(read("q4"+task+"-reference"), r" npu=(\d+) "), label+" tokens")
            need(f"GQA jobs={steps*96} " in part and "W4 groups=4307" in part, label)
            fp = find(part, r"^LOGITS \d+ [0-9a-f]{16}$")
            need(len(fp) == steps, label)
        need(proof.setdefault(task, fp) == fp, label+" fingerprint")
        ms = find(part, r"^DEMO_MS (\d+\.\d+)$")
        need(len(ms) == 1 and float(ms[0]) > 0, label+" time")
        timings[key] = float(ms[0])
    for task in jobs:
        a, b = (median(timings[task, mode, i] for i in "123") for mode in "10")
        print(f"{task} single_ms={a:.3f} dual_ms={b:.3f} ratio={a/b:.3f}")
    repeated = log("yolo20")
    need(repeated.endswith("YOLO20_PASS\n") and "FAIL" not in repeated, "incomplete repetitions")
    for name in ("a1-open", "opennpu_rk3576.ko", "bus.rgb", "yolo.weights"):
        need(hashes[name]+"  "+name+"\n" in repeated, "repeated "+name)
    repeats = find(repeated, r"^BEGIN (\d+) ([01]) yolo\n([\s\S]*?)^END$")
    need(len(repeats) == repeated.count("BEGIN ") == 40, "expected 20 pairs")
    pairs = [[], []]
    for i, (trial, single, part) in enumerate(repeats):
        mode = int(single)
        need(int(trial) == i//2+1 and mode == int(i % 4 in (0, 3)), "comparison order")
        counts(part, jobs["yolo"][mode], "repeat "+trial)
        need(find(part, "^HEADS [0-9a-f]{16}$") == proof["yolo"] and
             find(part, "^BOX .+$") == find(read("bus-1"), "^BOX .+$"), "repeated output")
        ms = find(part, r"^DEMO_MS (\d+\.\d+)$")
        need(len(ms) == 1 and float(ms[0]) > 0, "time")
        pairs[mode].append(float(ms[0]))
    dual, single = pairs
    wins = sum(d < s for d, s in zip(dual, single))
    print(f"yolo20 single_ms={median(single):.3f} dual_ms={median(dual):.3f} "
          f"ratio={median(single)/median(dual):.3f} paired_wins={wins}/20")
    onnx = log("onnx-board")
    need("\nONNX_BOARD_PASS\n" in onnx and hashes["a1-graph"] in onnx and
         hashes["opennpu_rk3576.ko"] in onnx, "model runner")
    counts(onnx, (1961, 1949), "onnx", False)
    models = {"digits": (3, 1000), "mlp": (1, 1024), "cnn": (3, 256),
              "batch": (2, 1536), "wide": (2, 645)}
    for model, (calls, size) in models.items():
        for mode, threshold in (("fp16", .002), ("int8", .035), ("int4", .20)):
            rel = find(onnx, f"^RESULT {model} {mode} calls={calls} elements={size} rel=([0-9.]+) ")
            need(len(rel) == 1 and float(rel[0]) <= threshold, model+" "+mode)
    need(find(onnx, "^DIGITS (.*) 100$") == ["fp16", "int8", "int4"], "digits")
    edges = log("quant-edges")
    shapes = ["int8 300x64x2016", "int8 257x67x2048", "int8 11x1537x1055",
              "int8 19x129x95", "int4 5x195x159", "int4 3x2048x2048"]
    need(edges.endswith("QUANT_EDGES_PASS\n"), "incomplete edge cases")
    for shape in shapes:
        m, _, n = map(int, shape.split()[1].split("x"))
        err = find(edges, rf"^{shape} checked {m*n} max_abs ([-+.0-9eE]+)$")
        need(len(err) == 1 and 0 <= float(err[0]) <= .0001, shape)
    replay = log("replay")
    need(hashes["a1-open"] in replay and hashes["yolo.weights"] in replay and
         "0867d9c726a3fd0ac71ef6fb1c600ad5a8a974d88470fab9ac1827bccd9af862  people.yuyv" in replay,
         "replay hashes")
    expected_boxes = {
        "160 stretch": (10, 46, 26), "160 rect25": (12, 43, 24), "160 rect35": (12, 23, 24),
        "416 stretch": (25, 14, 11), "416 rect25": (23, 19, 13), "416 rect35": (18, 14, 18),
    }
    seen = set()
    for body in replay.split("BEGIN ")[1:]:
        label = body.splitlines()[0]
        need(label not in seen, label)
        seen.add(label)
        stats = score(body)
        need(stats[:3] == expected_boxes.get(label), "person metrics "+label)
        print(label, "TP=%d FP=%d FN=%d F1=%.3f ms=%.2f" % stats)
    need(seen == {str(n)+" "+m for n in (160, 416) for m in ("stretch", "rect25", "rect35")}, "clip")
    vision = log("vision")
    need(vision.endswith("LIVE_PASS\n") and hashes["a1-open"] in vision and
         read("extended").splitlines()[2].split()[0]+"  a1-previous" in vision and
         not find(vision, "^BOX "), "live build or raw camera detection")
    need(find(vision, "^INPUT (.*)$") == ["160x128 resize=letterbox threshold=0.350"]*3,
         "live input settings")
    speeds = {}
    for trial, exe, part in find(vision, r"^BEGIN ([123]) (a1-open|a1-previous)\n([\s\S]*?)^END$"):
        need((exe, trial) not in speeds and "YUYV checked=614400 errors=0" in part, "camera")
        counts(part, (6100, 6100) if exe == "a1-open" else (7300, 6300), exe, False)
        need(find(part, r"^FRAME (\d+) ") == list(map(str, range(100))), "frame count")
        fps = find(part, r"^CAMERA_PASS frames=100 dropped_queued=\d+ fps=([0-9.]+)$")
        need(len(fps) == 1 and float(fps[0]) > 0, "fps")
        speeds[exe, trial] = float(fps[0])
    need(len(speeds) == 6, "live trial count")
    for exe in ("a1-previous", "a1-open"):
        print(exe, "fps", median(speeds[exe, trial] for trial in "123"))
    print("NEXT_CHECK_PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=tests)
    parser.add_argument("--bin", type=Path)
    args = parser.parse_args()
    check(args.folder, args.bin)
