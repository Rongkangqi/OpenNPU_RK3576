#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
export A1_MODE=auto A1_Q_SINGLE=1
for image in bus zidane; do
    for q in 0 1; do
        (
            sha256sum a1-open opennpu_rk3576.ko yolo.weights "$image.rgb"
            ./a1-open probe
            A1_YOLO8=$q ./a1-open yolo yolo.weights "$image.rgb"
            ./a1-open probe
        ) > "$image-$q.log"
    done
done
