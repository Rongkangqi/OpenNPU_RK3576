#!/bin/sh
# SPDX-License-Identifier: MIT
# Start with opennpu_rk3576.ko already bound. Never unbind the factory driver.
set -eu
# Preserve the reference workload and its fixed per-core counters.
export A1_MODE=copy
unset A1_GQA A1_YOLO8 A1_PROOF
device=/sys/bus/platform/devices/27700000.npu
test ! -d /sys/bus/platform/drivers/RKNPU
test ! -e /dev/dri/card1
test -c /dev/opennpu0
test "$(basename "$(readlink "$device/driver")")" = opennpu-rk3576
echo 'vendor_driver=absent card1=absent'
uname -rm
zcat /proc/config.gz | grep -E '^CONFIG_ROCKCHIP_RKNPU=|^# CONFIG_ROCKCHIP_RKNPU is not set'
dmesg | grep -E 'initcall rknpu_init blacklisted|opennpu-rk3576 27700000.npu:'
readlink "$device/driver"
sha256sum opennpu_rk3576.ko a1-open liba1-open.so compute-open open-abi
snapshot() {
    ./a1-open probe
    grep -E 'opennpu[01]$' /proc/interrupts
    echo "tainted=$(cat /proc/sys/kernel/tainted)"
}
snapshot
./open-abi
for op in smoke test int8 int4 tensor spatial
do
    echo "RUN $op"
    A1_TRACE=1 ./a1-open "$op" 2>&1
done
for op in digits lm fir dual
do
    echo "RUN $op"
    ./a1-open "$op"
done
LD_LIBRARY_PATH=. ./compute-open
if [ "${1:-}" = "--models" ]; then
    sha256sum yolo.weights dog.rgb qwen.bin
    ./a1-open yolo yolo.weights dog.rgb
    echo "RUN qwen-zh"
    ./a1-open qwen qwen.bin zh.txt 12
    echo "RUN qwen-en"
    ./a1-open qwen qwen.bin prompt.txt 12
fi
snapshot
echo OPEN_SUITE_PASS
