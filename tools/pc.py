"""Decode an A1 inspect trace using the RK3576 BSP's single-task PC rules.
This is an offline prediction from ioctl arguments, never a register read.
"""
import argparse
from pathlib import Path
import re


def decode(log):
    requests = re.findall(r"^ABI (.*)$", log, re.M)
    results = re.findall(r"^core=([0-9]+ words=.*)$", log, re.M)
    if len(requests) != 2 or len(results) != 2:
        raise ValueError("need one identity task per core with both trace variables")
    for core, (req, result) in enumerate(zip(requests, results)):
        fields = {k: int(v, 0) for k, v in (pair.split("=") for pair in req.split())}
        words = (122, 127)[core]
        expected = dict(create=48, task=40, job=104, flags=5, cores=1 << core, split=1,
                        count=words-4, mask=0x300, cmd_bytes=words*8)
        if fields != expected:
            raise ValueError(f"core {core} inconsistent ABI or task length")
        got = {k: int(v, 0) for k, v in (p.split("=") for p in ("core="+result).split())}
        if (got["core"], got["words"], got["enable"], got["tasks"]) != (core, words, 13, 1):
            raise ValueError("unexpected completion")
        if got["irq"] not in (0x100, 0x200) or f"identity core={core} checked=64 PASS" not in log:
            raise ValueError("missing IRQ or identity check")
        amount = (fields["count"] + 4 + 1)//2 - 1
        pingpong = (fields["flags"] >> 2) & 1
        control = ((6 | pingpong) << 16) | fields["split"]
        yield core, amount, control, fields["mask"], got["irq"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1]/"tests/framework.log")
    for c, amount, ctrl, mask, irq in decode(parser.parse_args().log.read_text()):
        print(f"core={c} predicted PC[0x14]={amount} PC[0x30]={ctrl:#x} mask={mask:#x} observed_irq={irq:#x}")
