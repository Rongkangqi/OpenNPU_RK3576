"""Check DMA safety, dual-core counters and model equivalence on DshanPi A1."""
import argparse
import hashlib
import re
from pathlib import Path
from statistics import median

tests = Path(__file__).resolve().parent
inputs = {
    "yolo.weights": "dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c",
    "dog.rgb": "4fdfc04a9c6b80503667883244e3ba8fe88c30376bbea62f9b7a685a78ffc2f6",
    "qwen.bin": "9747371c2b045308f9915d86cb079a3ec9cb30904544894b77dfee1007ae3db3",
    "zh.txt": "e1b5b86a814da33f338b15ca537aec5d1f955e1eb71358ba7ec08e5884a362bb",
    "prompt.txt": "fa528e47a5132be9c7ecb846e671cec5ae3f159f31600a66d11a4a180464811e",
}
modes = ("copy", "single", "auto")
# task -> reference, number of logical tiles, row splits, output steps
cases = {"yolo": ("yolo", 300, 259, 0), "zh": ("qwen-zh", 3630, 48, 6),
         "en": ("qwen", 4840, 48, 8)}


def need(ok, why):
    if not ok:
        raise SystemExit("FAIL " + why)


def find(s, pattern):
    return re.findall(pattern, s, re.M)


def counts(s, expected, label, irq=True):
    values = find(s, r"^OpenNPU abi=1 cores=2 hw=0x46495247,0x46495247 completed=(\d+),(\d+) poisoned=0$")
    need(len(values) == 2, label + " snapshots")
    for i, diff in enumerate(expected):
        need(int(values[1][i])-int(values[0][i]) == diff, label + f" core{i}")
        if irq:
            lines = [line.split() for line in s.splitlines() if line.endswith(f", opennpu{i}")]
            need(len(lines) == 2 and all(row[0] == f"{47+i}:" for row in lines), label + " IRQ")
            before, after = (sum(map(int, row[1:9])) for row in lines)
            need(after-before == diff, label + f" IRQ{i} delta")


def check(path, safety, binaries):
    s = path.read_text(encoding="ascii")
    d = safety.read_text(encoding="ascii")
    need(s.startswith("# CONFIG_ROCKCHIP_RKNPU is not set\n") and
         s.endswith("END\nFAST_SUITE_PASS\n") and "FAIL" not in s+d, "incomplete log")
    for name in ("opennpu_rk3576.ko", "a1-open", "open-dma"):
        hashes = find(d, r"^([0-9a-f]{64})  " + re.escape(name) + "$")
        need(len(hashes) == 1, name)
        if name != "open-dma":
            need(hashes[0]+"  "+name+"\n" in s, "different builds")
        if binaries:
            need(hashlib.sha256((binaries/name).read_bytes()).hexdigest() == hashes[0], name)
    for name, digest in inputs.items():
        need(digest+"  "+name in s.splitlines(), "model/input " + name)
    need("mapping=5 foreign_fd=1 malformed=9 completed_delta=0 PASS" in d and
         "shared_weights=128 pairs=128 outputs=16384 isolation=ok close_before_unmap=ok DMA_PASS" in d
         and d.endswith("\n4096\n"), "DMA safety")
    need(len(find(d, r"^GEMM .* max_abs=0 .* PASS$")) == 5, "split correctness")
    counts(d, (134, 133), "DMA", False)
    timings, rates, proofs = {}, {}, {}
    blocks = find(s, r"^BEGIN ([123]) (copy|single|auto) (yolo|zh|en)\n([\s\S]*?)^END$")
    need(len(blocks) == s.count("BEGIN ") == 27, "expected 27 trials")
    for trial, mode, task, body in blocks:
        key = (task, mode, trial)
        label = "/".join(key)
        ref, tiles, rows, steps = cases[task]
        dual = mode == "auto"
        jobs = (tiles, tiles if dual else 0)
        counts(body, jobs, label)
        need(find(body, "^tainted=(.*)$") == ["4096"]*2 and
             find(body, r"npu_tasks=(\d+) ") == [str(sum(jobs))], label+" summary")
        dma = [] if mode == "copy" else [
            f"DMA mode={mode} jobs={jobs[0]},{jobs[1]} rows={rows if dual else 0} "
            f"cols={tiles-rows if dual else 0} resident={987922432 if steps else 0} slots={63 if steps else 1}"]
        need(find(body, "^DMA .*$") == dma, label+" split")
        results = r"^(?:PROMPT [0-9 ]+|STEP .*?input_rows=\d+)" if steps else "^BOX .*$"
        need(find(body, results) == find((tests/(ref+".log")).read_text(), results), label+" output")
        fp = find(body, r"^(?:HEADS|LOGITS \d+) [0-9a-f]{16}$")
        need([v.rsplit(" ", 1)[0] for v in fp] == ([f"LOGITS {i}" for i in range(steps)] or ["HEADS"])
             and fp == proofs.setdefault(task, fp), label+" fingerprint")
        ms = find(body, r"^DEMO_MS (\d+\.\d+)$")
        need(len(ms) == 1 and float(ms[0]) > 0 and key not in timings, label+" time or duplicate")
        timings[key] = float(ms[0])
        if steps:
            times = list(map(float, find(body, r"^STEP .* ms=(\d+\.\d+)$")))
            need(len(times) == steps and min(times) > 0, label+" decode")
            rates[key] = (steps-1)*1000/sum(times[1:])
    print("PASS DMA, 27 trials, both IRQs, outputs and FP32 fingerprints")
    for task in cases:
        def med(data):
            return [median(data[task, m, i] for i in "123") for m in modes]
        a, b, c = med(timings)
        print(f"{task} copy/single/auto ms {a:.3f} {b:.3f} {c:.3f} speedups {a/c:.3f}x {b/c:.3f}x")
        if task != "yolo":
            print("decode tokens/s", *(f"{x:.3f}" for x in med(rates)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, default=tests/"fast.log")
    parser.add_argument("--dma", type=Path, default=tests/"dma-check.log")
    parser.add_argument("--bin", type=Path)
    args = parser.parse_args()
    check(args.log, args.dma, args.bin)
