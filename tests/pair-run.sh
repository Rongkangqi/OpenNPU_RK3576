#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
test "$(basename "$(readlink /sys/bus/platform/devices/27700000.npu/driver)")" = opennpu-rk3576
test ! -d /sys/bus/platform/drivers/RKNPU
uname -rm
zcat /proc/config.gz | grep -E '^CONFIG_ROCKCHIP_RKNPU=|^# CONFIG_ROCKCHIP_RKNPU is not set'
sha256sum opennpu_rk3576.ko a1-open open-pair
snapshot() {
    ./a1-open probe
    grep -E 'opennpu[01]$' /proc/interrupts
    echo "tainted=$(cat /proc/sys/kernel/tainted)"
}
snapshot
./open-pair "${1:-64}"
snapshot
echo PAIR_SUITE_PASS
