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
    parser.add_argument("--open", action="store_true", help="deploy the independent kernel driver and clients")
    args = parser.parse_args()
    adb = ["adb"] + (["-s", args.serial] if args.serial else [])

    def shell(command):
        return subprocess.check_output(adb+["shell", command], encoding="ascii").strip()

    if args.open:
        programs = ["a1-open", "compute-open", "open-abi", "open-pair", "open-dma", "open-import", "open-quant", "a1-graph", "a1-onnx", "a1-sdk-test", "a1-cpp"]
        extra = ["liba1-open.so", "opennpu_rk3576.ko"]
        script = "open-run.sh"
        dt = "/sys/bus/platform/devices/27700000.npu"
    else:
        programs = ["a1", "compute", "inspect"]
        extra = ["liba1.so"]
        script = "run.sh"
        dt = "/sys/class/drm/card1/device"
    files = [root/"bin"/name for name in programs+extra] + [root/"tests"/script]
    if args.open:
        files.extend(root/"examples"/name for name in ("digits-run.sh", "digits.onnx", "digits.0.f32"))
        files.extend(root/"tests"/name for name in ("pair-run.sh", "fast-run.sh", "extended-run.sh", "people-run.sh",
                                                        "next-run.sh", "vision-run.sh", "board-run.sh", "standalone-run.sh",
                                                        "chat-run.sh", "conversation.txt", "heads-run.sh", "stages-run.sh"))
    if args.models:
        files += [args.models/name for name in ("yolo.weights", "dog.rgb", "qwen.bin", "zh.txt", "prompt.txt")]
        if args.open:
            files.extend(args.models/name for name in ("q4.bin", "bus.rgb", "zidane.rgb", "people.yuyv",
                          "qwen.bpe", "yolo11n.a1.onnx", "yolov8n.a1.onnx", "bus.320.f32", "dog.320.f32", "zidane.320.f32")
                         if (args.models/name).is_file())
    for f in files:
        if not f.is_file():
            parser.error(f"missing {f.name}")
    if shell("cat "+dt+"/of_node/compatible") != "rockchip,rk3576-rknpu\x00":
        raise SystemExit("expected an RK3576 NPU device")
    if args.open:
        if shell("uname -r") != "6.1.75":
            raise SystemExit("this recipe targets Linux 6.1.75")
        if shell(f"if test -L {dt}/driver || test -L {dt}/iommu_group || test -d /sys/bus/platform/drivers/RKNPU; then echo busy; fi"):
            raise SystemExit("use a fresh boot with RKNPU disabled; do not unbind the stock driver")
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
    shell("cd "+folder+" && chmod 700 "+" ".join(programs))
    print("cd "+folder)
    if args.open:
        print("insmod ./opennpu_rk3576.ko")
        print("./a1-open probe")
        print("sh digits-run.sh int8")
        print("./open-dma")
        print("./open-import")
        print("./open-quant")
        print("./a1-open gqa")
        print("A1_TRACE=1 ./a1-open split")
        print("sh pair-run.sh")
        if args.models:
            print("sh fast-run.sh > fast.log 2>&1")
    print("sh "+script+(" --models" if args.models else ""))


if __name__ == "__main__":
    main()
