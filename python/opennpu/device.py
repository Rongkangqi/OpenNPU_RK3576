"""Run self-contained ONNX on a local A1 or via ADB. No host graph execution."""
# SPDX-License-Identifier: MIT
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import tempfile
import threading

import numpy as np


class Device:
    """Each request is a separate a1-onnx process. One worker per device client."""
    def __init__(self, *, adb=False, serial=None, runner=None, depth=3):
        self.runner = runner or ("/tmp/opennpu-a1/a1-onnx" if adb else "./a1-onnx")
        self.cmd = ["adb"] + (["-s", serial] if serial else []) if adb else None
        if adb and not re.fullmatch(r"/[a-zA-Z0-9_./-]+", self.runner):
            raise ValueError("expected absolute board runner path")
        if depth not in range(1, 17):
            raise ValueError("queue depth must be 1..16")
        self.slots = threading.BoundedSemaphore(depth)
        self.pool = ThreadPoolExecutor(max_workers=1)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.pool.shutdown(wait=True)

    def submit(self, model, *inputs, precision="fp16", norm=False):
        """Copy inputs at submit time. Keep model file unchanged until completion."""
        if precision not in ("fp16", "int8", "int4") or not 1 <= len(inputs) <= 32:
            raise ValueError("precision or input count")
        if not self.slots.acquire(blocking=False):
            raise BufferError("device queue full")
        try:
            arrays = [np.asarray(x, dtype="<f4", order="C").copy() for x in inputs]
            for x in arrays:
                if not x.size or x.size > 1 << 24 or not np.isfinite(x).all():
                    raise ValueError("bad input")
            job = self.pool.submit(self._infer, Path(model), arrays, precision, norm)
        except BaseException:
            self.slots.release()
            raise
        job.add_done_callback(lambda _: self.slots.release())
        return job

    def run(self, model, *inputs, **kwargs):
        return self.submit(model, *inputs, **kwargs).result()

    def _infer(self, model, arrays, precision, norm):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = []
            for i, a in enumerate(arrays):
                name = f"x{i}.f32"
                a.tofile(root/name)
                inputs.append(name)
            out = root/"out"
            prefix = ["env", "A1_NORM=1"] if norm else []
            if self.cmd:
                def adb(*args):
                    return subprocess.check_output(self.cmd+list(args), text=True, encoding="ascii",
                                                   errors="replace", timeout=300)
                dest = adb("shell", "mktemp -d /tmp/a1dev.XXXXXX").strip()
                if not re.fullmatch(r"/tmp/a1dev\.[a-zA-Z0-9]{6}", dest):
                    raise RuntimeError("unexpected staging path")
                try:
                    adb("push", str(model), dest+"/net.onnx")
                    adb("push", *(str(root/x) for x in inputs), dest+"/")
                    log = adb("shell", *prefix, self.runner, precision, dest+"/net.onnx", dest+"/out",
                              *(dest+"/"+x for x in inputs))
                    adb("pull", dest+"/out", str(out))
                finally:
                    # Only files created for this request, never user-specified paths.
                    adb("shell", "rm", "-f", dest+"/net.onnx", *(dest+"/"+x for x in inputs),
                        dest+"/out/[0-9]*.f32")
                    adb("shell", "rmdir", dest+"/out", "2>/dev/null", ";", "rmdir", dest)
            else:
                log = subprocess.check_output([*prefix, self.runner, precision, str(model), str(out),
                                               *(str(root/x) for x in inputs)], text=True, timeout=300)
            if "ONNX_PASS " not in log:
                raise RuntimeError(log)
            tensors = []
            for i, dims, count in re.findall(r"^OUTPUT (\d+) shape(.*?) elements=(\d+)", log, re.M):
                y = np.fromfile(out/(i+".f32"), "<f4")
                if int(i) != len(tensors) or y.size != int(count) or not np.isfinite(y).all():
                    raise RuntimeError("invalid output")
                tensors.append(y.reshape(tuple(map(int, dims.split()))))
            if not tensors:
                raise RuntimeError("missing output")
            return tensors
