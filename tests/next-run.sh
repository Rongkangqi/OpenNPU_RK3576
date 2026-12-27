#!/bin/sh
# SPDX-License-Identifier: MIT
# Run on an otherwise idle board. Pin only the worker, do not alter clocks.
set -eu
# Preserve stage 21's W4 tile widths and per-core counts on newer binaries.
export A1_MODE=auto A1_GQA=1 A1_PROOF=1 A1_W4_NARROW=1
unset A1_YOLO8 A1_Q_SINGLE A1_SIDE A1_CONF A1_STRETCH
zcat /proc/config.gz | grep -x '# CONFIG_ROCKCHIP_RKNPU is not set'
sha256sum opennpu_rk3576.ko a1-open open-quant a1-graph yolo.weights bus.rgb q4.bin zh.txt prompt.txt
snap(){
    ./a1-open probe
    grep -E 'opennpu[01]$' /proc/interrupts
    echo "tainted=$(cat /proc/sys/kernel/tainted)"
}
# Standalone repeated measurement, never mix this with an active NPU workload.
if [ "${1:-}" = "--yolo20" ]; then
    round=1
    while [ "$round" -le 20 ]; do
        order="1 0"
        if [ $((round%2)) -eq 0 ]; then order="0 1"; fi
        for single in $order; do
            echo "BEGIN $round $single yolo"
            snap
            A1_Q_SINGLE=$single A1_YOLO8=1 taskset 80 ./a1-open yolo yolo.weights bus.rgb
            snap
            echo END
        done
        round=$((round+1))
    done
    echo YOLO20_PASS
    exit 0
fi
echo "BEGIN hardware"
snap
taskset 80 ./open-quant
snap
echo END
for round in 1 2 3; do
    order="1 0"
    if [ "$round" = 2 ]; then order="0 1"; fi
    for single in $order; do
        export A1_Q_SINGLE=$single
        for task in yolo zh en; do
            echo "BEGIN $round $single $task"
            snap
            case $task in
                yolo) A1_YOLO8=1 taskset 80 ./a1-open yolo yolo.weights bus.rgb;;
                zh) taskset 80 ./a1-open qwen q4.bin zh.txt 6;;
                en) taskset 80 ./a1-open qwen q4.bin prompt.txt 8;;
            esac
            snap
            echo END
        done
    done
done
echo NEXT_PASS
