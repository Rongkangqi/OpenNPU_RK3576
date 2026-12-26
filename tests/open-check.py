"""Validate OpenNPU hardware logs using only the Python standard library."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import re

tests = Path(__file__).resolve().parent


def need(condition, text):
    if not condition:
        raise SystemExit("FAIL " + text)


def find(text, pattern):
    return re.findall(pattern, text, re.M)


def check(path, binaries, unload=None):
    s = path.read_text(encoding="ascii")
    need(s.endswith("OPEN_SUITE_PASS\n") and "FAIL" not in s, "incomplete log")
    need("vendor_driver=absent card1=absent" in s and
         "/platform/drivers/opennpu-rk3576" in s, "owner")
    if "# CONFIG_ROCKCHIP_RKNPU is not set" in s:
        print("Kernel compiled without RKNPU.")
    else:
        need("CONFIG_ROCKCHIP_RKNPU=y" in s and "initcall rknpu_init blacklisted" in s,
             "RKNPU not excluded at boot")
        print("Stock kernel with RKNPU initialization skipped.")
    need("IOMMU DMA32" in s and "OpenNPU ABI 1 ready" in s, "probe")
    need(find(s, r"opennpu-rk3576 27700000\.npu: core(\d+) hw=(\w+) IRQ=(\d+)$") ==
         [("0", "0x46495247", "47"), ("1", "0x46495247", "48")], "probe core IDs and IRQs")
    need(find(s, r"^6\.1\.75 aarch64$"), "board kernel")
    for name in ("opennpu_rk3576.ko", "a1-open", "liba1-open.so", "open-abi", "compute-open"):
        need(len(find(s, r"^[0-9a-f]{64}  "+re.escape(name)+"$")) == 1, "missing SHA-256 "+name)
    need(find(s, r"^tainted=(\d+)$") == ["4096", "4096"], "unexpected kernel taint flags")
    if binaries:
        for name in ["opennpu_rk3576.ko", "a1-open", "liba1-open.so", "open-abi", "compute-open"]:
            digest = hashlib.sha256((binaries/name).read_bytes()).hexdigest()
            need(digest+"  "+name+"\n" in s, "SHA-256 "+name)
        print("Module and four user binaries match.")
    for expected in ["invalid requests=16 completed_delta=0 PASS",
                     "processes=4 jobs=128 checked=8192 PASS", "100/100 PASS", "4/4 PASS",
                     "256 samples: max_abs=0 PASS", "views, copy, reshape, broadcast",
                     "async pairs=100 shape=16x512x256 checked=819200"]:
        need(expected in s, expected)
    for pattern, count in [(r"^GEMM .* max_abs=0 .* PASS$", 5), (r"^W[48]A.* errors=0 PASS$", 6),
                           (r"^W[48] scaled .* PASS$", 2), (r"^conv.* mismatches=0$", 6),
                           (r"^DPU .* errors=0 PASS$", 3), (r"^residual .* PASS$", 5),
                           (r"^FIR backend=.* checked=4096 .* PASS$", 2)]:
        need(len(find(s, pattern)) == count, pattern)
    traces = find(s, r"^open op=(\d+) core=0 words=(\d+) irq=(0x[0-9a-f]+) elapsed_ns=\d+$")
    ops = Counter()
    for op, words, irq in traces:
        need(int(words) == {1: 122, 2: 143, 3: 127, 4: 143, 5: 35}.get(int(op)), "command count")
        need(int(irq, 16) in ((0x400, 0x800) if op == "5" else (0x100, 0x200)), "IRQ")
        ops[int(op)] += 1
    need(ops == Counter({1: 7, 2: 9, 3: 9, 4: 9, 5: 3}), "traces")
    expected = [374, 168]
    if "YOLOv3" in s or "RUN qwen-" in s:
        for file, digest in [
            ("yolo.weights", "dccea06f59b781ec1234ddf8d1e94b9519a97f4245748a7d4db75d5b7080a42c"),
            ("dog.rgb", "4fdfc04a9c6b80503667883244e3ba8fe88c30376bbea62f9b7a685a78ffc2f6"),
            ("qwen.bin", "9747371c2b045308f9915d86cb079a3ec9cb30904544894b77dfee1007ae3db3"),
        ]:
            need(digest+"  "+file+"\n" in s, "model/input digest "+file)
        yolo = (tests/"yolo.log").read_text()
        need(find(s, "^BOX .*$") == find(yolo, "^BOX .*$") and
             "layers=13 npu_tasks=300 boxes=4" in s, "YOLO outputs")
        expected[0] += 300
        for language, reference, steps in [("zh", "qwen-zh", 6), ("en", "qwen", 8)]:
            part = s.split(f"RUN qwen-{language}\n", 1)[-1].split("RUN ", 1)[0]
            pattern = r"^(?:PROMPT [0-9 ]+|STEP .*?input_rows=\d+)"
            need(find(part, pattern) == find((tests/f"{reference}.log").read_text(), pattern)
                 and f"npu_tasks={steps*605} " in part, "Qwen "+language)
            expected[0] += steps*605
        print("4 boxes and 14 Qwen steps match the archived references.")
    counts = find(s, r"^OpenNPU abi=1 cores=2 hw=0x46495247,0x46495247 completed=(\d+),(\d+) poisoned=0$")
    need(len(counts) == 2, "counter snapshots")
    for core in range(2):
        lines = [line for line in s.splitlines() if line.endswith(f"27702000.iommu, opennpu{core}")]
        need(all(line.split()[0] == f"{47+core}:" for line in lines), f"IRQ line {core}")
        irq = [sum(map(int, line.split()[1:9])) for line in lines]
        need(len(irq) == 2 and irq[1]-irq[0] == expected[core] ==
             int(counts[1][core])-int(counts[0][core]), f"core {core} counters")
    if unload:
        u = unload.read_text(encoding="ascii")
        need("removed, completed="+",".join(counts[1])+" poisoned=0\n" in u, "unload final counters")
        need("\nDEVICE_REMOVED\nsuspended\n" in u and u.endswith("\n4096\n"), "unload status")
        need(len(find(u, r"^\s*4[78]:.* 27702000\.iommu$")) == 2 and
             ", opennpu" not in u, "shared IRQ removal")
        print("Module unloaded, device gone, IOMMU suspended.")
    print(f"PASS core0={expected[0]} core1={expected[1]} jobs={sum(expected)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, default=tests/"open-stock.log")
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--unload", type=Path, help="check immediate module removal against the last counters")
    args = parser.parse_args()
    check(args.log, args.bin, args.unload)
