"""Extract only the two original board blobs from a verified DshanPi A1 factory image."""
import argparse
import hashlib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("factory", type=Path)
parser.add_argument("new_directory", type=Path)
args = parser.parse_args()
digest = hashlib.sha256()
with args.factory.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 22), b""):
        digest.update(chunk)
    if digest.hexdigest() != "74e8aa13eb1d9d354a7b20b1120b25465739545b73e16710998d1cd75919d61c":
        raise SystemExit("Wrong factory file or version. Use the verified original, not a repacked image.")
    # Fixed offsets are safe only for the exact archive verified above.
    # The RKAF entry for boot begins at 0x57e25f. FIT data positions
    # are relative to the beginning of this entry.
    blobs = {}
    for name, offset, length, expected in [
        ("board.dtb", 0x800, 270017, "cb8c0e2a085121e6d0c5f6b48c0d9850d7067119483151529b94407aa8ef2c98"),
        ("resource.img", 0x25c2200, 308224, "5679e5637fecaec28cbcac1dbcb8f59736ee7087b697ed83ed6d2d00a1fb74fa"),
    ]:
        f.seek(0x57e25f + offset)
        data = f.read(length)
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit("Bad "+name)
        blobs[name] = data
args.new_directory.mkdir()
for name, data in blobs.items():
    (args.new_directory/name).write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), name)
