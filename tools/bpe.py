"""Build the byte vocabulary and ranked pairs for the pinned Qwen2.5 tokenizer."""
# SPDX-License-Identifier: MIT
import argparse
import hashlib
import json
from pathlib import Path
import struct

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("tokenizer", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
raw = args.tokenizer.read_bytes()
if hashlib.sha256(raw).hexdigest() != "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539":
    raise ValueError("wrong tokenizer.json, use the Qwen2.5-0.5B-Instruct tokenizer from tools/qwen.py")
model = json.loads(raw)["model"]
vocab = model["vocab"]
visible = list(range(33, 127))+list(range(161, 173))+list(range(174, 256))
mapping = {chr(b): b for b in visible}
for i, b in enumerate(b for b in range(256) if b not in visible):
    mapping[chr(256+i)] = b
with args.output.open("xb") as f:
    f.write(b"A1BPE001")
    for idx, (s, code) in enumerate(sorted(vocab.items(), key=lambda pair: pair[1])):
        token = bytes(mapping[c] for c in s)
        if idx != code or not 0 < len(token) <= 128:
            raise ValueError("vocabulary")
        f.write(bytes([len(token)])+token)
    for entry in model["merges"]:
        a, b = entry.split(" ")
        f.write(struct.pack("<III", vocab[a], vocab[b], vocab[a+b]))
print(len(vocab), len(model["merges"]), hashlib.sha256(args.output.read_bytes()).hexdigest())
