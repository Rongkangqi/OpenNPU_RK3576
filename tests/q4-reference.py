"""Independent full-sequence CPU check of the A1QW4G01 INT4 stream."""
# SPDX-License-Identifier: MIT
import argparse
import re
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

D, H, KV, V, L = 896, 4864, 128, 151936, 24


def unpack(a):
    q = np.stack((a & 15, a >> 4), axis=-1).astype(np.int8)
    q[q >= 8] -= 16
    return q.astype(np.float32)


def verify(f, log):
    ids = list(map(int, re.search(r"^PROMPT ([\d ]+)$", log, re.M)[1].split()))
    steps = re.findall(r"^STEP \d+ pos=\d+ id=(\d+) logit=([-\d.]+)", log, re.M)
    if not steps or f"generated={len(steps)} " not in log:
        raise ValueError("one complete generation log required")
    seq = ids + [int(i) for i, _ in steps[:-1]]
    t = len(seq)
    if f.read(8) != b'A1QW4G01':
        raise ValueError("expected q4.bin")
    table = np.fromfile(f, np.uint8, V*7*68).reshape(V, 7, 68)[seq]
    x = torch.from_numpy((unpack(table[:, :, 4:]).reshape(t, 7, 128)
                          * table[:, :, :4].view('<f4')).reshape(t, D))
    angle = torch.arange(t)[:, None, None] * (1000000.0 ** (-torch.arange(32)/32.0))
    mask = torch.triu(torch.full((t, t), -torch.inf), diagonal=1)

    def vec(n):
        return torch.from_numpy(np.fromfile(f, '<f4', n))

    def norm(a, w):
        return a * torch.rsqrt((a*a).mean(-1, keepdim=True)+1e-6) * w

    def rope(a):
        l, r = a.view(t, -1, 64).chunk(2, -1)
        return torch.cat((l*angle.cos()-r*angle.sin(), l*angle.sin()+r*angle.cos()), -1)

    def linear(a, n):
        outputs = []
        a = a.half().float()
        for j in range(0, n, 1024):
            cols = min(n-j, 1024)
            raw = np.fromfile(f, np.uint8, (a.size(1)//128)*68*cols).reshape(-1, cols*68)
            scales = raw[:, :cols*4].view('<f4')
            weights = unpack(raw[:, cols*4:]).reshape(-1, cols//16, 4, 16, 32)
            w = weights.transpose(0, 1, 3, 2, 4).reshape(-1, cols, 128) * scales[:, :, None]
            w = w.transpose(1, 0, 2).reshape(cols, -1)
            outputs.append(F.linear(a, torch.from_numpy(w)))
        return torch.cat(outputs, 1)

    for _ in range(L):
        wa, wf, bq, bk, bv = (vec(n) for n in (D, D, D, KV, KV))
        a = norm(x, wa)
        q = rope(linear(a, D)+bq).half().float()
        k = rope(linear(a, KV)+bk).half().float().repeat_interleave(7, dim=1)
        v = (linear(a, KV)+bv).view(t, 2, 64).half().float().repeat_interleave(7, dim=1)
        score = torch.einsum('thd,shd->hts', q, k)/8 + mask
        prob = (score-score.amax(-1, keepdim=True)).exp().half().float()
        ctx = torch.einsum('hts,shd->thd', prob/prob.sum(-1, keepdim=True), v).reshape(t, D)
        x += linear(ctx, D)
        a = norm(x, wf)
        x += linear(F.silu(linear(a, H))*linear(a, H), D)
    logits = linear(norm(x[len(ids)-1:], vec(D)), V)
    if f.read(1):
        raise ValueError("extra model data")
    for i, (token, value) in enumerate(steps):
        top = int(logits[i].argmax())
        diff = abs(float(logits[i, int(token)])-float(value))
        print(f"step={i} cpu={top} npu={token} abs_logit_diff={diff:.6f}")
        if top != int(token) or not diff < .2:
            raise ValueError("CPU reference mismatch")
    print("Q4_REFERENCE_PASS", len(steps))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('log', type=Path)
    p.add_argument('--case', choices=['q4zh', 'q4en'])
    torch.set_num_threads(4)
    args = p.parse_args()
    text = args.log.read_text()
    if args.case:
        text = text.split("BEGIN "+args.case+"\n")[1].split("\nEND\n")[0]
    with args.model.open('rb') as f:
        verify(f, text)
