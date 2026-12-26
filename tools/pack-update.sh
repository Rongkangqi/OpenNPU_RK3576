#!/bin/sh
# SPDX-License-Identifier: MIT
# Repack the complete DshanPi A1 factory image, replacing only the boot FIT.
# No USB commands. Allow at least 8 GiB free space under TMPDIR.
set -eu
[ "$#" -eq 4 ] || { echo 'Usage: sh pack-update.sh SDK factory.img boot.img output.img' >&2; exit 2; }
tool="$(realpath "$1")/tools/linux/Linux_Pack_Firmware/rockdev"
factory=$(realpath "$2")
boot=$(realpath "$3")
out=$(realpath -m "$4")
[ ! -e "$out" ] || { echo 'Output already exists' >&2; exit 1; }
test "$(sha256sum "$factory" | cut -d ' ' -f1)" = 74e8aa13eb1d9d354a7b20b1120b25465739545b73e16710998d1cd75919d61c
test "$(stat -c%s "$boot")" -le 67108864
test "$(fdtget -t s "$boot" /images/kernel arch)" = arm64
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
mkdir factory full check
"$tool/rkImageMaker" -unpack "$factory" factory
"$tool/afptool" -unpack factory/firmware.img factory
cmp factory/boot.bin factory/MiniLoaderAll.bin
keep='package-file parameter.txt MiniLoaderAll.bin uboot.img misc.img recovery.img rootfs.img oem.img userdata.img'
for f in $keep; do cp "factory/$f" "full/$f"; done
cp "$boot" full/boot.img
(cd full && "$tool/afptool" -pack ./ ../update.raw.img)
"$tool/rkImageMaker" -RK3576 full/MiniLoaderAll.bin update.raw.img update.img -os_type:androidos
"$tool/rkImageMaker" -unpack update.img check
"$tool/afptool" -unpack check/firmware.img check
cmp check/boot.bin factory/boot.bin
cmp check/firmware.img update.raw.img
for f in $keep; do cmp "factory/$f" "check/$f"; done
cmp "$boot" check/boot.img
test "$(find check -type f | wc -l)" -eq 12
sha256sum update.img check/boot.img
cp -n update.img "$out"
