#!/bin/sh
# SPDX-License-Identifier: MIT
# Build outside the source tree. Pass a fully built Linux 6.1.75 output tree.
set -eu
: "${KDIR:?set KDIR to the Linux output directory}"
export ARCH=${ARCH:-arm64}
export CROSS_COMPILE=${CROSS_COMPILE:-aarch64-linux-gnu-}
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
test -s "$KDIR/Module.symvers" || { echo 'build Image and modules first' >&2; exit 1; }
grep -qx '# CONFIG_ROCKCHIP_RKNPU is not set' "$KDIR/.config" || {
    echo 'this recipe checks a build without the vendor NPU driver' >&2
    exit 1
}
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/kernel" "$stage/src" "$repo/bin"
cp "$repo"/kernel/*.c "$repo"/kernel/*.h "$repo"/kernel/Makefile "$stage/kernel/"
cp "$repo"/src/encode.h "$repo"/src/program.h "$stage/src/"
make -C "$KDIR" M="$stage/kernel" W=1 modules
file="$stage/kernel/opennpu_rk3576.ko"
"${CROSS_COMPILE}nm" -u "$file" > "$stage/imports"
if grep -Ei 'rknpu|drm_|rk_iommu|rockchip_' "$stage/imports"; then
    echo 'unexpected driver dependency' >&2
    exit 1
fi
echo "Linux imports: $(wc -l < "$stage/imports")"
modinfo -F vermagic "$file"
mkdir -p "$repo/bin"
cp "$file" "$repo/bin/"
sha256sum "$repo/bin/opennpu_rk3576.ko"
