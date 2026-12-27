"""Cross-check the board's NFC + pretokenization + ranked BPE against tokenizer.json."""
# SPDX-License-Identifier: MIT
from tokenizers import Tokenizer
from pathlib import Path
import argparse
import subprocess
import hashlib
import unicodedata
import re

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("tokenizer", type=Path)
p.add_argument("--serial")
p.add_argument("--root", default="/tmp/opennpu-a1")
a = p.parse_args()
if not re.fullmatch(r"/[a-zA-Z0-9./_-]+", a.root):
    raise ValueError("board folder")
tok = Tokenizer.from_file(str(a.tokenizer))
examples = ["你好", "What is my name?", "    test  words  ", "Café", "Cafe\u0301", "a\tb  c",
            "RK3576 NPU: 3.14159", "It's Python, isn't it?", "翻译一下：OpenNPU! 🎉", "😀 🧠",
            "日本語のテスト", "한글", "Привет, мир.", "مرحبا", "abc123", "A1 开发板",
            "你好，世界！", "My name is Lin. Say OK.", "Learning AI...", "Data 2026-12-27."]
cmd = ["adb"]+(["-s", a.serial] if a.serial else [])
text = "\n".join(examples)+"\n"
out = subprocess.check_output(cmd+["shell", "-T", "cd "+a.root+" && ./a1-open tokenize qwen.bpe"],
                              input=text.encode()).decode()
rows = out.splitlines()
if len(rows) != len(examples):
    raise ValueError(out)
for i, (s, line) in enumerate(zip(examples, rows)):
    expected = tok.encode(s).ids
    ids = list(map(int, line.split()[1:]))
    if ids != expected or tok.decode(ids) != unicodedata.normalize("NFC", s):
        raise ValueError((i, expected, ids))
    print(i, line)
print("VOCAB", hashlib.sha256(a.tokenizer.read_bytes()).hexdigest())
print("TOKEN_PASS", len(rows))
