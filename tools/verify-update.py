"""Inspect this project's DshanPi A1 update.img using the standard library.
Only supports the complete RKFW/RKAF package emitted by pack-update.sh.
"""
import argparse
import hashlib
import mmap
import struct
from pathlib import Path


def need(condition, hint):
    if not condition:
        raise SystemExit("FAIL "+hint)


def verify(update, boot):
    with update.open("rb") as f:
        mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        inspect(mapped, boot)
        mapped.close()


def inspect(mapped, boot):
    raw = memoryview(mapped)
    image = boot.read_bytes()
    need(len(raw) > 102 and raw[:4] == b"RKFW" and raw[21:25] == b"6753", "RK3576 header")
    # Check the SDK's legacy transport checksum, not a signature.
    need(hashlib.md5(raw[:-32]).hexdigest().encode() == raw[-32:], "wrapper checksum")
    a, n, start, size = struct.unpack_from("<4I", raw, 25)
    need(a == 102 and n and a+n == start and start+size+32 == len(raw), "RKFW ranges")
    archive = raw[start:start+size]
    need(len(archive) > 2048 and archive[:4] == b"RKAF", "archive")
    need(struct.unpack_from("<I", archive, 136)[0] == 10, "unexpected payloads")
    entries = {}
    targets = {
        "package-file": 0xffffffff, "parameter": 0, "bootloader": 0xffffffff,
        "uboot": 0x4000, "misc": 0x6000, "boot": 0x8000, "recovery": 0x28000,
        "rootfs": 0x78000, "oem": 0x1c78000, "userdata": 0x1cb8000,
    }
    previous_end = 2048
    for i, (key, target) in enumerate(targets.items()):
        row = 140 + i*112
        name = bytes(archive[row:row+32]).split(b"\0", 1)[0].decode("ascii")
        pos, sector, _, length = struct.unpack_from("<4I", archive, row+96)
        need(name == key and sector == target and pos >= previous_end and pos+length <= size and length, key)
        previous_end = pos+length
        entries[name] = archive[pos:pos+length]
        print(f"{name} offset={pos:#x} target={sector:#x} bytes={length}")
    need(len(entries["boot"]) <= 64*1024**2, "boot size")
    expected = {
        "package-file": "d54d132ce40b0a620e9329db3204dc97fcfce15b9a160a86fd0399e00bd42484",
        "bootloader": "cb080d1ada4b968cf5a098c4a57a8a2caff2eecfc1d2f2b11538b18c8b0540ef",
        "uboot": "7f54aad1d521cb39ee79d48c1cd8e7dff707525703ab3c02e6a34a71e522b04d",
        "misc": "2aae7dc846aaf25f1cadf55f1666862046c6db9d65d84bdc07fa039dac405606",
        "recovery": "e95ed7e46ec091b2e83b43ff68801c8c56b81c6af92b292810bcd2f2c13a7343",
        "rootfs": "d477d81cbd6765fd2a6c4cea8e1df7463fd34a0faab61c97a755a41e6fa7454c",
        "oem": "5c62919f93172700bad647fdf6b1f9439a2b8c6e06de6cea14a3d693c0c9d3f4",
        "userdata": "bd60e37f773878ceeecee09aaf86fda763c588e226322dbbe96e9b586444da60",
    }
    for key, digest in expected.items():
        need(hashlib.sha256(entries[key]).hexdigest() == digest, key+" content")
    need(entries["bootloader"] == raw[a:a+n], "download loaders differ")
    param = entries["parameter"]
    need(param[:4] == b"PARM" and hashlib.sha256(param[8:-4]).hexdigest() ==
         "dfa7927998c5d2a4dbfbde1028a033225d4bb5edde9c1e051106101574dc6576", "partition table")
    need(entries["boot"] == image and image[:4] == bytes.fromhex("d00dfeed"), "FIT content")
    print(hashlib.sha256(image).hexdigest(), "boot.img")
    print(hashlib.sha256(raw).hexdigest(), "update.img")
    print("UPDATE_PACKAGE_PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("update", type=Path)
    p.add_argument("boot", type=Path)
    args = p.parse_args()
    verify(args.update, args.boot)
