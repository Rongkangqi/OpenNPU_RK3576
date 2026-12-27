#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
test "$(basename "$(readlink /sys/bus/platform/devices/27700000.npu/driver)")" = opennpu-rk3576
zcat /proc/config.gz | grep -x '# CONFIG_ROCKCHIP_RKNPU is not set'
sha256sum opennpu_rk3576.ko a1-open yolo.weights dog.rgb qwen.bin zh.txt prompt.txt
snapshot(){
    ./a1-open probe
    grep -E 'opennpu[01]$' /proc/interrupts
    echo "tainted=$(cat /proc/sys/kernel/tainted)"
}
unset A1_GQA A1_YOLO8
export A1_PROOF=1
for round in 1 2 3; do
    case $round in
        1) order='copy single auto';;
        2) order='single auto copy';;
        3) order='auto copy single';;
    esac
    for mode in $order; do
        export A1_MODE=$mode
        for task in yolo zh en; do
            echo "BEGIN $round $mode $task"
            snapshot
            case $task in
                yolo) ./a1-open yolo yolo.weights dog.rgb;;
                zh) ./a1-open qwen qwen.bin zh.txt 12;;
                en) ./a1-open qwen qwen.bin prompt.txt 12;;
            esac
            snapshot
            echo END
        done
    done
done
echo FAST_SUITE_PASS
