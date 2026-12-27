"""Verify local execution and both versions of each dual-core inference."""
# SPDX-License-Identifier: MIT
import argparse
import hashlib
from pathlib import Path
import runpy
from statistics import median

tests = Path(__file__).resolve().parent
fast = runpy.run_path(str(tests/"fast-check.py"))
need, find, counts = (fast[k] for k in ("need", "find", "counts"))


def read(name):
    return (tests/(name+".log")).read_text(encoding="ascii")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files(text):
    return {n: h for h, n in find(text, r"^([a-f0-9]{64})  (\S+)$")}


def blocks(s, end, n):
    need(s.endswith(end+"_PASS\n") and "FAIL" not in s, end)
    bodies = find(s, r"^BEGIN (.+)\n([\s\S]*?)^END$")
    need(len(bodies) == s.count("BEGIN ") == n, end+" count")
    for key, body in bodies:
        need(find(body, "^tainted=(.*)$") == ["4096", "4096"], key+" taint")
    return bodies


def check(binaries):
    board, score, bench = [read(n) for n in ("standalone", "standalone-compare", "board-speed")]
    bs, speed = files(board), files(bench)
    old = files(read("next"))
    need(bs["opennpu_rk3576.ko"] == speed["opennpu_rk3576.ko"] == old["opennpu_rk3576.ko"], "module")
    need(speed["a1-stage22"] == old["a1-open"], "stage22 baseline")
    for name in ("q4.bin", "yolo.weights", "bus.rgb", "zh.txt", "prompt.txt"):
        need(speed[name] == old[name], name)
    need(speed["dog.rgb"] == files(read("extended"))["dog.rgb"] and
         speed["zidane.rgb"] == files(read("zidane-1"))["zidane.rgb"], "other images")
    demo = read("board-serial")
    counts(demo, (5, 5), "serial", False)
    need(find(demo, "^TOP1 (.+)$") == [" ".join(map(str, list(range(10))*10))], "serial demo")
    for name in ("a1-onnx", "digits.onnx", "digits.0.f32"):
        need(files(demo)[name] == bs[name], "serial "+name)
    for path in ("digits.onnx", "digits.0.f32"):
        need(bs[path] == sha(tests.parent/"examples"/path), path)
    for model, digest in find(read("onnx-board"), r"^MODEL (\w+) ([a-f0-9]{64})$"):
        need(bs[model+".onnx"] == digest, model+" fixture")
    if binaries:
        for name in ("opennpu_rk3576.ko", "a1-open", "a1-onnx"):
            need(sha(binaries/name) == {**bs, **speed}[name], name)
        if (binaries/"a1-stage22").exists():
            need(sha(binaries/"a1-stage22") == speed["a1-stage22"], "baseline binary")
    need(find(score, "^DIGITS (.*) 100$") == ["fp16", "int8", "int4"] and
         score.endswith("STANDALONE_COMPARE_PASS\n"), "digit accuracy")
    need(find(board, "^REJECT (.+)$") == ["short digits.0", "bad-weight digits.0",
          "digits bad-input", "unsupported residual.0", "batch batch.0"], "rejections")
    # nodes, output count, total elements, submitted jobs by precision and core
    models = {
        "digits": (4, 1, 1000, [3, 5, 1850]), "mlp": (4, 1, 1024, [2, 2, 8]),
        "cnn": (6, 1, 256, [4, 4, 73]), "batch": (2, 2, 1536, [2, 2, 4]),
        "wide": (1, 1, 645, [2, 4, 6]), "residual": (7, 7, 4432, [10, (13, 1), 552]),
        "layout": (5, 1, 15, [1, (1, 0), (2, 1)])}
    modes = ["fp16", "int8", "int4"]
    widths = [16, 8, 4]
    seen, total = set(), [0, 0]
    for key, part in blocks(board, "STANDALONE", 21):
        name, mode = key.split()
        need(key not in seen, key)
        seen.add(key)
        i = modes.index(mode)
        nodes, outputs, size, tasks = models[name]
        jobs = tasks[i] if isinstance(tasks[i], tuple) else (tasks[i], tasks[i])
        counts(part, jobs, key)
        total = [a+b for a, b in zip(total, jobs)]
        calls = find(part, r"^NODE \S+ \S+ calls=(\d+) elements=\d+$")
        need(len(calls) == nodes and
             f"ONNX_PASS bits={widths[i]} nodes={nodes} calls={sum(map(int, calls))} " in part,
             key+" dispatch")
        out = find(part, r"^OUTPUT \d+ shape .*elements=(\d+)$")
        need(len(out) == outputs and sum(map(int, out)) == size, key+" outputs")
        rel = find(score, rf"^RESULT {key} outputs={outputs} elements={size} rel=([.0-9]+) ")
        need(len(rel) == 1 and float(rel[0]) <= [.002, .035, .20][i], key+" ORT")
        if key == "residual int8":
            need(find(part, r"^NODE \S+ (\S+) ") == ["npu-depthwise-conv8", "npu-add-conv8",
                 "npu-sub-conv8", "npu-relu8", "npu-maxpool8", "npu-mean-conv8", "npu-mean-dot"],
                 "spatial routes")
    print("ONNX 21 cases, 42 output files, core jobs", *total)
    need(bench.startswith("# CONFIG_ROCKCHIP_RKNPU is not set\n"), "stock driver")
    parts = iter(blocks(bench, "BOARD_SPEED", 88))
    for model in ("bus", "dog", "zidane", "zh", "en"):
        times = [[], []]
        first = [[], []]
        decode = [[], []]
        ref = None
        trials = 20 if model == "bus" else 6
        for r in range(1, trials+1):
            for ver in ([0, 1] if r%2 else [1, 0]):
                exe = ["a1-stage22", "a1-open"][ver]
                key, part = next(parts)
                need(key == f"{model} {r} {exe}", key+" order")
                if model in ("zh", "en"):
                    steps = 6 if model == "zh" else 8
                    jobs = {"zh": [(36264, 29322), (27576, 22806)],
                            "en": [(44752, 36168), (33936, 28056)]}[model][ver]
                    proof = find(part, r"^LOGITS \d+ [0-9a-f]{16}$")
                    ids = find(part, r"^STEP .* id=(\d+) ")
                    need(len(proof) == steps and ids ==
                         find(read("q4"+model+"-reference"), r" npu=(\d+) "), key+" tokens")
                    durations = list(map(float, find(part, r"^STEP .* ms=([\d.]+)$")))
                    need(len(durations) == steps and min(durations) > 0, key+" step times")
                    first[ver].append(durations[0])
                    decode[ver].append(1000*(steps-1)/sum(durations[1:]))
                    groups = [4307, 3117][ver]
                    need(f"W4 groups={groups} jobs={sum(jobs)-steps*96} " in part, key+" W4")
                    need(f"GQA jobs={steps*96} " in part, key+" GQA")
                else:
                    jobs = (172, 170)
                    heads = find(part, "^HEADS [0-9a-f]{16}$")
                    boxes = find(part, "^BOX .+$")
                    need(len(heads) == 1 and boxes and "W8A8 layers=13 " in part, key+" YOLO")
                    proof = heads+boxes
                counts(part, jobs, key)
                if ref is None:
                    ref = proof
                need(proof == ref, key+" FP32 fingerprint")
                ms = find(part, r"^DEMO_MS (\d+\.\d+)$")
                need(len(ms) == 1 and float(ms[0]) > 0, key+" ms")
                times[ver].append(float(ms[0]))
        a, b = map(median, times)
        wins = sum(now < old for old, now in zip(*times))
        print(f"{model} previous_ms={a:.3f} current_ms={b:.3f} speed={a/b:.3f} wins={wins}/{trials}")
        if first[0]:
            print("first step ms", *(round(median(v), 2) for v in first),
                  "decode tokens/s", *(round(median(v), 3) for v in decode))
    print("BOARD_CHECK_PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path)
    check(p.parse_args().bin)
