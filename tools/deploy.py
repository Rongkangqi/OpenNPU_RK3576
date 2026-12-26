"""Copy a complete build to a fresh DshanPi A1 RAM directory over ADB.
Does not execute the uploaded programs. Python 3.9+, adb on PATH.
"""
import argparse
from pathlib import Path
import hashlib
import re
import subprocess

root = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--serial", help="adb device ID if several are connected")
    parser.add_argument("--models", type=Path, help="also copy the five prepared model and input files")
    args = parser.parse_args()
    adb = ["adb"] + (["-s", args.serial] if args.serial else [])

    def shell(command):
        return subprocess.check_output(adb+["shell", command], encoding="ascii").strip()

    files = [root/"bin"/name for name in ("a1", "liba1.so", "compute", "inspect")]
    files.append(root/"tests/run.sh")
    if args.models:
        files += [args.models/name for name in ("yolo.weights", "dog.rgb", "qwen.bin", "zh.txt", "prompt.txt")]
    for f in files:
        if not f.is_file():
            parser.error(f"missing {f.name}")
    if shell("cat /sys/class/drm/card1/device/of_node/compatible") != "rockchip,rk3576-rknpu\x00":
        raise SystemExit("expected RK3576 RKNPU on card1")
    folder = shell("mktemp -d /tmp/a1adb.XXXXXX")
    if not re.fullmatch(r"/tmp/a1adb\.[A-Za-z0-9]{6}", folder):
        raise SystemExit("failed to create a fresh upload directory")
    print("Target", folder, flush=True)
    subprocess.run(adb+["push"]+[str(f) for f in files]+[folder+"/"],
                   stdout=subprocess.DEVNULL, check=True)
    sums = shell("cd "+folder+" && sha256sum "+" ".join(f.name for f in files)).splitlines()
    for f in files:
        if sha(f)+"  "+f.name not in sums:
            raise SystemExit("checksum mismatch for "+f.name)
        print("SHA256 OK", f.name)
    shell("cd "+folder+" && chmod 700 a1 compute inspect")
    print("cd "+folder)
    print("sh run.sh"+(" --models" if args.models else ""))


if __name__ == "__main__":
    main()
