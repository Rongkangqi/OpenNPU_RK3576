"""Convert the fixed A1QW2501 Qwen2.5 0.5B stream to signed W4A16, group size 128."""
# SPDX-License-Identifier: MIT
from pathlib import Path
import argparse
import numpy as np

D, H, KV, V, L, T, G = 896, 4864, 128, 151936, 24, 1024, 128


def quant(rows):
    a = rows.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite weight")
    scale = np.max(np.abs(a), axis=1, keepdims=True) / 7
    scale[scale == 0] = 1
    # Fit scale to the reconstructed vector while retaining symmetric signed codes.
    for _ in range(3):
        q = np.clip(np.rint(a / scale), -8, 7)
        scale = np.where(q.any(axis=1, keepdims=True),
                         (a*q).sum(1, keepdims=True)/np.maximum(1, (q*q).sum(1, keepdims=True)), 1)
    return scale.astype('<f4'), q.astype(np.int8).view(np.uint8) & 15


def codes(f, q):
    v = q.ravel()
    f.write((v[::2] | v[1::2] << 4).tobytes())


def pack(src, dst):
    if src.resolve() == dst.resolve() or dst.exists():
        raise ValueError("choose a new output file")
    if src.stat().st_size != 1260477960:
        raise ValueError("unexpected size")
    with src.open('rb') as r, dst.open('xb') as f:
        if r.read(8) != b'A1QW2501':
            raise ValueError("wrong model header")
        f.write(b'A1QW4G01')
        for j in range(0, V, T):
            m = min(T, V-j)
            a = np.fromfile(r, '<f2', m*D).reshape(-1, G)
            scale, q = quant(a)
            out = np.empty((m, D//G, 4+G//2), dtype=np.uint8)
            out[:, :, :4] = scale.view(np.uint8).reshape(m, D//G, 4)
            out[:, :, 4:] = (q[:, ::2] | q[:, 1::2] << 4).reshape(m, D//G, G//2)
            f.write(out.tobytes())

        def matrix(k, n):
            for j in range(0, n, T):
                cols = min(n-j, T)
                for z in range(0, k, T):
                    depth = min(k-z, T)
                    raw = np.fromfile(r, '<f2', cols*depth)
                    w = raw.reshape(cols//16, depth//32, 16, 32).transpose(0, 2, 1, 3).reshape(cols, depth)
                    scales, q = quant(w.reshape(-1, G))
                    scales = scales.reshape(cols, -1)
                    q = q.reshape(cols, -1, G)
                    for group in range(depth//G):
                        f.write(scales[:, group].tobytes())
                        codes(f, q[:, group].reshape(cols//16, 16, 4, 32).transpose(0, 2, 1, 3))
        for _ in range(L):
            f.write(r.read(4*(3*D+2*KV)))
            for k, n in [(D,D), (D,KV), (D,KV), (D,D), (D,H), (D,H), (H,D)]:
                matrix(k, n)
        f.write(r.read(4*D))
        matrix(D, V)
        if r.tell() != src.stat().st_size:
            raise ValueError("layout mismatch")
        print("A1QW4G01 bytes", f.tell())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.model, args.output)
