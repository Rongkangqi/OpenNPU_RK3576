"""Pack one specific Qwen GGUF for RK3576, tokenize a prompt, or verify a run."""
import argparse
from pathlib import Path
import hashlib
import re

D, H, KV, V, L, TILE = 896, 4864, 128, 151936, 24, 1024
MODEL_SHA = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
TOKEN_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    import gguf
    if sha(path) != MODEL_SHA:
        raise ValueError("expected official Qwen2.5-0.5B-Instruct Q8_0 GGUF")
    tensors = {t.name: t for t in gguf.GGUFReader(str(path)).tensors}

    def get(name, rows=slice(None)):
        t = tensors[name]
        return gguf.quants.dequantize(t.data[rows], t.tensor_type)
    return get


def pack(args):
    get = load(args.model)
    with args.out.open("xb") as f:
        def matrix(name, n, k, embedding=False):
            for i in range(0, n, TILE):
                slab = get(name, slice(i, i+TILE)).astype("<f2")
                if slab.shape != (min(TILE, n-i), k):
                    raise ValueError(name)
                if embedding:
                    f.write(slab.tobytes())
                    continue
                for j in range(0, k, TILE):
                    w = slab[:, j:j+TILE]
                    tile = w.reshape(w.shape[0]//16, 16, w.shape[1]//32, 32)
                    f.write(tile.transpose(0, 2, 1, 3).tobytes())

        f.write(b"A1QW2501")
        matrix("token_embd.weight", V, D, True)
        for i in range(L):
            b = f"blk.{i}."
            for v in ["attn_norm.weight", "ffn_norm.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias"]:
                f.write(get(b+v).astype("<f4").tobytes())
            for key, n, k in [("attn_q", D, D), ("attn_k", KV, D), ("attn_v", KV, D),
                              ("attn_output", D, D), ("ffn_gate", H, D), ("ffn_up", H, D),
                              ("ffn_down", D, H)]:
                matrix(b+key+".weight", n, k)
        f.write(get("output_norm.weight").astype("<f4").tobytes())
        matrix("output.weight", V, D)
    print(args.out.stat().st_size, sha(args.out))


def tokenizer(args):
    from tokenizers import Tokenizer
    if sha(args.tokenizer) != TOKEN_SHA:
        raise ValueError("tokenizer hash mismatch")
    return Tokenizer.from_file(str(args.tokenizer))


def prompt(args):
    text = args.text
    if args.chat:
        text = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    ids = tokenizer(args).encode(text).ids
    if not 1 <= len(ids) <= 127:
        raise ValueError("use 1..127 prompt tokens")
    print(" ".join(map(str, ids)))


def verify(args):
    """Parallel full-sequence causal FP32 reference. No KV state or A1 packed file."""
    import torch
    from torch.nn import functional as F
    get = load(args.model)
    log = args.log.read_text()
    ids = list(map(int, re.search(r"^PROMPT ([0-9 ]+)$", log, re.M)[1].split()))
    rows = re.findall(r"^STEP (\d+) pos=(\d+) id=(\d+) logit=([-0-9.]+)", log, re.M)
    if not rows or f"generated={len(rows)} " not in log:
        raise ValueError("missing output")
    generated = [int(r[2]) for r in rows]
    tok = tokenizer(args)
    print("prompt", repr(tok.decode(ids, skip_special_tokens=False)))
    print("response", repr(tok.decode(generated, skip_special_tokens=False)))
    seq = ids + generated[:-1]
    t = len(seq)
    x = torch.tensor(get("token_embd.weight", seq))
    angle = torch.arange(t)[:, None, None] * (1000000.0 ** (-torch.arange(32)/32.0))
    mask = torch.triu(torch.full((t, t), -torch.inf), diagonal=1)

    def rope(h):
        a, b = h.view(t, -1, 64).chunk(2, -1)
        return torch.cat([a*angle.cos()-b*angle.sin(), b*angle.cos()+a*angle.sin()], -1)

    def norm(v, key):
        return v * torch.rsqrt(v.square().mean(-1, keepdim=True)+1e-6) * torch.tensor(get(key))

    def linear(v, key, bias=False):
        return F.linear(v, torch.tensor(get(base+key+".weight")),
                        torch.tensor(get(base+key+".bias")) if bias else None)

    for i in range(L):
        base = f"blk.{i}."
        y = norm(x, base+"attn_norm.weight")
        q = rope(linear(y, "attn_q", True))
        k = rope(linear(y, "attn_k", True)).repeat_interleave(7, dim=1)
        v = linear(y, "attn_v", True).view(t, 2, 64).repeat_interleave(7, dim=1)
        scores = torch.einsum("thd,shd->hts", q, k)/8 + mask
        ctx = torch.einsum("hts,shd->thd", scores.softmax(-1), v)
        x = x + linear(ctx.reshape(t, D), "attn_output")
        y = norm(x, base+"ffn_norm.weight")
        z = F.silu(linear(y, "ffn_gate")) * linear(y, "ffn_up")
        x = x + linear(z, "ffn_down")
    y = norm(x[len(ids)-1:], "output_norm.weight")
    logits = torch.cat([F.linear(y, torch.tensor(get("output.weight", slice(i, i+4096))))
                        for i in range(0, V, 4096)], dim=1)
    failed = False
    for i, (step, pos, token, score) in enumerate(rows):
        top = int(logits[i].argmax())
        diff = abs(float(logits[i, int(token)])-float(score))
        print(f"step={step} fp32_id={top} board_id={token} abs_logit_diff={diff:.6f}")
        if int(step) != i or int(pos) != len(ids)-1+i or top != int(token) or not diff <= .5:
            failed = True
    if failed:
        raise SystemExit("token or logit mismatch")
    print(f"PASS {len(rows)} greedy steps vs full causal FP32")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("pack")
    a.add_argument("model", type=Path)
    a.add_argument("out", type=Path)
    a.set_defaults(run=pack)
    a = sub.add_parser("prompt")
    a.add_argument("tokenizer", type=Path)
    a.add_argument("text")
    a.add_argument("--chat", action="store_true")
    a.set_defaults(run=prompt)
    a = sub.add_parser("verify")
    a.add_argument("model", type=Path)
    a.add_argument("tokenizer", type=Path)
    a.add_argument("log", type=Path)
    a.set_defaults(run=verify)
    args = p.parse_args()
    args.run(args)
