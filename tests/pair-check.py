"""Recompute FP16 timing and IRQ deltas from pair-run.sh output."""
import argparse
import hashlib
import re
import statistics
from pathlib import Path


def need(test, error):
    if not test:
        raise SystemExit("FAIL "+error)


def check(path, binaries):
    text = path.read_text(encoding="ascii")
    need(text.endswith("PAIR_SUITE_PASS\n") and "FAIL" not in text, "incomplete log")
    need("pair rejected=8 completed_delta=0 PASS" in text, "invalid arguments")
    need(re.findall(r"^tainted=(\d+)$", text, re.M) == ["4096", "4096"], "kernel taint")
    for name in ["opennpu_rk3576.ko", "a1-open", "open-pair"]:
        sums = re.findall(r"^([0-9a-f]{64})  "+re.escape(name)+"$", text, re.M)
        need(len(sums) == 1, name)
        if binaries:
            need(hashlib.sha256((binaries/name).read_bytes()).hexdigest() == sums[0], name+" digest")
    match = re.search(r"^shape=128x512x512 rounds=(\d+)$", text, re.M)
    need(match, "shape")
    rounds = int(match[1])
    need(1 <= rounds <= 1000, "rounds")
    need(f"jobs={4*rounds} checked={4*rounds*128*512} PAIR_PASS\n" in text, "outputs")
    counts = re.findall(r"^OpenNPU abi=1 cores=2 hw=0x46495247,0x46495247 completed=(\d+),(\d+) poisoned=0$",
                        text, re.M)
    need(len(counts) == 2, "driver status")
    for c in range(2):
        lines = [l for l in text.splitlines() if l.endswith(f"27702000.iommu, opennpu{c}")]
        need(len(lines) == 2 and all(l.split()[0] == f"{47+c}:" for l in lines), "IRQ snapshots")
        irqs = [sum(map(int, l.split()[1:9])) for l in lines]
        need(irqs[1]-irqs[0] == 2*rounds == int(counts[1][c])-int(counts[0][c]), "job delta")
    rows = [line.split() for line in text.splitlines() if re.match(r"^pair \d", line)]
    need(len(rows) == 2*rounds, "missing rounds")
    times = {k: [] for k in ["serial", "parallel"]}
    end_to_end = {k: [] for k in times}
    overlaps = []
    last = 0
    for i, row in enumerate(rows):
        mode = "parallel" if (i//2+i) % 2 else "serial"
        need(len(row) == 12 and row[1:3] == [str(i//2), mode], "sample order")
        a, b, c, d, p0, p1, irq0, irq1, wall = (int(v, 0) for v in row[3:])
        need(irq0 in (256, 512) and irq1 in (256, 512), "completion bits")
        need(last < a < b and a < c < d and wall >= max(b, d)-a, "time order")
        last = max(b, d)
        if mode == "serial":
            need(b < c, "reference must finish core 0 first")
        elif p0 == p1 == 0 and min(b, d) > c:
            overlaps.append(min(b, d)-c)
        times[mode].append(max(b, d)-a)
        end_to_end[mode].append(wall)
    need(len(overlaps)*10 >= rounds*9, "insufficient simultaneous submissions")
    print(f"PASS rounds={rounds} jobs={4*rounds} outputs={4*rounds*128*512} pending_both={len(overlaps)}")
    print(f"Median pending overlap {statistics.median(overlaps)/1000:.2f} us")
    for name, data in [("PC start to last IRQ", times), ("ioctl", end_to_end)]:
        a, b = [statistics.median(data[k])/1000 for k in ("serial", "parallel")]
        print(f"{name}: serial={a:.2f} us parallel={b:.2f} us ratio={a/b:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--bin", type=Path)
    args = parser.parse_args()
    check(args.log, args.bin)
