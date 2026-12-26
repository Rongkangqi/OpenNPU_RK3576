#!/bin/sh
# SPDX-License-Identifier: MIT
# Read-only. Run on the board BEFORE inserting the new external module.
set -eu
boot=/dev/block/by-name/boot
npu=/sys/bus/platform/devices/27700000.npu
test "$(uname -rm)" = "6.1.75 aarch64"
test "$(readlink -f "$boot")" = /dev/mmcblk0p3
test "$(cat /sys/class/block/mmcblk0p3/start)" = 32768
test "$(cat /sys/class/block/mmcblk0p3/size)" = 131072
uname -rm
cat /proc/version
zcat /proc/config.gz | grep -x '# CONFIG_ROCKCHIP_RKNPU is not set'
zcat /proc/config.gz | grep -x 'CONFIG_ROCKCHIP_IOMMU=y'
zcat /proc/config.gz | grep -x 'CONFIG_MODULES=y'
cfg=$(zcat /proc/config.gz | sha256sum | cut -d ' ' -f1)
echo "$cfg  running.config"
if grep -q 'initcall_blacklist=' /proc/cmdline; then exit 1; fi
test ! -d /sys/bus/platform/drivers/RKNPU
test -d "$npu"
test ! -L "$npu/driver"
test ! -L "$npu/iommu_group"
test ! -e /dev/dri/card1
test ! -e /dev/opennpu0
echo 'blacklist=absent vendor_driver=absent card1=absent npu=free'
echo "tainted=$(cat /proc/sys/kernel/tainted)"
test "$(cat /proc/sys/kernel/tainted)" = 0
# The caller supplies the byte length and SHA-256 of its own local boot.img.
if [ "$#" -ne 0 ]; then
    test "$#" -eq 2
    test "$1" -gt 0 && test "$1" -le 67108864 || exit 1
    test "$(($1 % 512))" -eq 0
    img=$(dd if="$boot" bs=512 count="$(($1 / 512))" 2>/dev/null | sha256sum | cut -d ' ' -f1)
    echo "$img  boot.img ($1 bytes)"
    test "$img" = "$2"
fi
echo CUSTOM_BOOT_PASS
