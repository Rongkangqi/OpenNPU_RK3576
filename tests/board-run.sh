#!/bin/sh
# SPDX-License-Identifier: MIT
# Compare both dual-core versions on the same kernel, interleaving AB and BA.
set -eu
export A1_PROOF=1 A1_MODE=auto A1_GQA=1
unset A1_YOLO8 A1_Q_SINGLE A1_W4_NARROW
zcat /proc/config.gz | grep -x '# CONFIG_ROCKCHIP_RKNPU is not set'
sha256sum opennpu_rk3576.ko a1-stage22 a1-open yolo.weights bus.rgb dog.rgb zidane.rgb q4.bin zh.txt prompt.txt
snap(){
    ./a1-open probe
    grep -E 'opennpu[01]$' /proc/interrupts
    echo "tainted=$(cat /proc/sys/kernel/tainted)"
}
for model in bus dog zidane zh en; do
    rounds=6
    if [ "$model" = bus ]; then rounds=20; fi
    r=1
    while [ "$r" -le "$rounds" ]; do
        order='a1-stage22 a1-open'
        if [ $((r%2)) -eq 0 ]; then order='a1-open a1-stage22'; fi
        for exe in $order; do
            echo "BEGIN $model $r $exe"
            snap
            case "$model" in
                zh) taskset 80 "./$exe" qwen q4.bin zh.txt 6;;
                en) taskset 80 "./$exe" qwen q4.bin prompt.txt 8;;
                *) A1_YOLO8=1 taskset 80 "./$exe" yolo yolo.weights "$model.rgb";;
            esac
            snap
            echo END
        done
        r=$((r+1))
    done
done
echo BOARD_SPEED_PASS
