"""Offline checks for the fixed on-board release suite. No third-party imports."""
from pathlib import Path
import argparse
import hashlib
import re
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"tools"))
from pc import decode


def require(ok, reason):
    if not ok:
        raise SystemExit("FAIL " + reason)


def matches(text, pattern):
    return re.findall(pattern, text, re.M)


def check(log, binaries=None):
    s = log.read_text(encoding="ascii")
    require(s.endswith("SUITE_PASS\n") and "FAIL" not in s, "incomplete run")
    require("RK3576 card1 driver=907" in s and "iommu=1" in s, "target")
    if binaries:
        for name in ("a1", "liba1.so", "inspect", "compute"):
            digest = hashlib.sha256((binaries/name).read_bytes()).hexdigest()
            require(digest+"  "+name+"\n" in s, "binary hash "+name)
        print("All four ELF hashes match the board.")
    require(len(matches(s, r"^GEMM .* max_abs=0 .* PASS$")) == 5, "FP16")
    for key in ("100/100 PASS", "4/4 PASS", "256 samples: max_abs=0 PASS",
                "views, copy, reshape, broadcast, unary, shape and alias guards PASS",
                "async pairs=100 shape=16x512x256 checked=819200", "invalid backend/core PASS"):
        require(key in s, key)
    for bits in (8, 4):
        require(len(matches(s, f"^W{bits}A.* errors=0 PASS$")) == 3, "raw quant")
        require(len(matches(s, f"^W{bits} scaled .* PASS$")) == 1, "scaled quant")
    require(len(matches(s, "^conv.* mismatches=0$")) == 6 and
            len(matches(s, "^DPU .* errors=0 PASS$")) == 3, "spatial")
    require(len(list(decode(s))) == 2, "driver")
    require(len(matches(s, "^residual .* checked=768 .* PASS$")) == 5 and
            len(matches(s, "^FIR .* checked=4096 .* PASS$")) == 2, "graph")
    # smoke + test + digits + lm + fir, W8/W4, tensor, spatial, dual and graph
    tasks = 99 + 14 + 5 + 12 + 121 + 60
    if "RUN qwen-" in s or "YOLOv3" in s:
        yolo = (root/"tests/yolo.log").read_text()
        require(matches(s, "^BOX .*$") == matches(yolo, "^BOX .*$") and
                "layers=13 npu_tasks=300 boxes=4" in s, "YOLO")
        tasks += 300
        for lang, archive, count in [("zh", "qwen-zh", 6), ("en", "qwen", 8)]:
            part = s.split("RUN qwen-"+lang+"\n", 1)[-1].split("RUN ", 1)[0]
            expected = (root/f"tests/{archive}.log").read_text()
            pattern = r"^(?:PROMPT [0-9 ]+|STEP .*?input_rows=\d+)"
            require(matches(part, pattern) == matches(expected, pattern) and
                    f"npu_tasks={605*count} " in part, "Qwen "+lang)
            tasks += 605*count
        print("YOLO boxes, prompts, token IDs and selected logits match the reference runs.")
    irq = [sum(map(int, row.split()[1:9])) for row in s.splitlines() if "27700000.npu" in row]
    require(len(irq) == 4 and (irq[2]-irq[0], irq[3]-irq[1]) == (tasks, 105), "IRQ delta")
    print(f"PASS core0={tasks} core1=105 total={tasks+105}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path, nargs="?", default=root/"tests/release.log")
    p.add_argument("--bin", type=Path)
    a = p.parse_args()
    check(a.log, a.bin)
