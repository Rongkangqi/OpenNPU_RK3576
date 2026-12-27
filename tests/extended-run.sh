#!/bin/sh
# SPDX-License-Identifier: MIT
# Run alone on a quiet board. Camera use is explicit. Do not archive live boxes.
set -eu
# Reproduce the stage 14-19 task counters on newer dual-quant builds.
export A1_MODE=auto A1_Q_SINGLE=1 A1_STRETCH=1
unset A1_CONF
unset A1_PROOF A1_TRACE A1_GQA A1_SIDE A1_YOLO8
test "$(basename "$(readlink /sys/bus/platform/devices/27700000.npu/driver)")" = opennpu-rk3576
zcat /proc/config.gz | grep -x '# CONFIG_ROCKCHIP_RKNPU is not set'
sha256sum opennpu_rk3576.ko a1-open open-import a1-graph yolo.weights dog.rgb qwen.bin q4.bin zh.txt prompt.txt
snap(){
    ./a1-open probe
    grep -E 'opennpu[01]$' /proc/interrupts
    echo "tainted=$(cat /proc/sys/kernel/tainted)"
}
run(){
    echo "BEGIN $1"
    shift
    snap
    "$@"
    snap
    echo END
}
run import ./open-import
run gqa ./a1-open gqa
run fp16 ./a1-open yolo yolo.weights dog.rgb
run int8 env A1_YOLO8=1 ./a1-open yolo yolo.weights dog.rgb
run zh env A1_GQA=1 ./a1-open qwen qwen.bin zh.txt 12
run en env A1_GQA=1 ./a1-open qwen qwen.bin prompt.txt 12
run q4zh env A1_GQA=1 ./a1-open qwen q4.bin zh.txt 6
run q4en env A1_GQA=1 ./a1-open qwen q4.bin prompt.txt 8
if [ -n "${1:-}" ]; then
    # Drop live detections, but propagate a missing success marker.
    for task in camera camera8; do
        if [ "$task" = camera ]; then
            set -- "$1" 100 0
            export A1_VERIFY_CAMERA=1
        else
            set -- "$1" 30 1
            unset A1_VERIFY_CAMERA
        fi
        run "$task" env A1_YOLO8="$3" A1_SIDE=160 ./a1-open camera yolo.weights "$1" "$2" |
            awk '/^BOX /{next} /^CAMERA_PASS /{ok=1} /^END$/{done=1} {print} END{if(!ok||!done)exit 1}'
    done
fi
echo EXTENDED_PASS
