#!/bin/sh
# SPDX-License-Identifier: MIT
# Create an uncompressed RK3576 FIT in a new file. No device writes.
set -eu
[ "$#" -eq 5 ] || { echo 'Usage: sh pack-boot.sh SDK Image board.dtb resource.img boot.img' >&2; exit 2; }
sdk=$(realpath "$1")
out=$(realpath -m "$5")
[ ! -e "$out" ] || { echo 'Output already exists' >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp "$2" "$tmp/kernel"
cp "$3" "$tmp/fdt"
cp "$4" "$tmp/resource"
cd "$tmp"
test "$(od -An -tx1 -j56 -N4 kernel | tr -d ' ')" = 41524d64
fdtget -t s fdt / compatible | grep -q 'rockchip,rk3576'
sed 's/arch = ""/arch = "arm64"/g; s/compression = ""/compression = "none"/g' \
    "$sdk/kernel-6.1/boot.its" > boot.its
"$sdk/rkbin/tools/mkimage" -E -p 0x800 -f boot.its trial.itb
python3 - <<'PY'
import hashlib, pathlib, subprocess
raw = pathlib.Path('trial.itb').read_bytes()
def cell(node, prop):
    return int(subprocess.check_output(['fdtget','-t','u','trial.itb',node,prop]))
for name in ['fdt', 'kernel', 'resource']:
    node = '/images/'+name
    off, size = (cell(node, p) for p in ['data-position', 'data-size'])
    data = raw[off:off+size]
    if off % 512 or len(data) != size or data != pathlib.Path(name).read_bytes():
        raise SystemExit('unexpected FIT layout for '+name)
    expected = bytes(map(int, subprocess.check_output(
        ['fdtget','-t','bu','trial.itb',node+'/hash','value']).split()))
    if hashlib.sha256(data).digest() != expected:
        raise SystemExit('bad digest for '+name)
    print(name, off, size, expected.hex())
PY
cp -n trial.itb "$out"
sha256sum "$out"
