#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
unset A1_PROOF A1_Q_SINGLE A1_YOLO8 A1_VERIFY_CAMERA A1_CONF A1_STRETCH
export A1_MODE=auto
if [ "$#" = 0 ]; then
    sha256sum a1-open people.yuyv yolo.weights
    for size in 160 416; do
        for variant in stretch rect25 rect35; do
            conf=.25
            legacy=0
            if [ "$variant" = stretch ]; then legacy=1; fi
            if [ "$variant" = rect35 ]; then conf=.35; fi
            echo "BEGIN $size $variant"
            A1_SIDE=$size A1_CONF=$conf A1_STRETCH=$legacy taskset 80 ./a1-open replay yolo.weights people.yuyv 12
        done
    done
    exit 0
fi
# Optional live comparison with the previous release executable.
sha256sum a1-open a1-previous yolo.weights
for round in 1 2 3; do
    order="a1-previous a1-open"
    if [ "$round" = 2 ]; then order="a1-open a1-previous"; fi
    for exe in $order; do
        echo "BEGIN $round $exe"
        ./a1-open probe
        A1_VERIFY_CAMERA=1 A1_SIDE=160 taskset 80 "./$exe" camera yolo.weights "$1" 100 |
            awk '/^YUYV checked=|^INPUT |^UVC |^FRAME /{print} /^CAMERA_PASS /{print;ok=1} END{if(!ok)exit 1}'
        ./a1-open probe
        echo END
    done
done
echo LIVE_PASS
