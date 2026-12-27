#!/bin/sh
# SPDX-License-Identifier: MIT
set -eu
unset A1_RAW A1_NORM
export A1_MODE=auto A1_DETECT=1
dest=${1:-heads-out}
mkdir "$dest"
sha256sum a1-onnx opennpu_rk3576.ko yolov8n.a1.onnx yolo11n.a1.onnx bus.320.f32 dog.320.f32 zidane.320.f32
for model in yolov8n yolo11n; do
    for image in bus dog zidane; do
        for mode in optimized raw; do
            if [ "$mode" = raw ] && [ "$image" != bus ]; then continue; fi
            echo "BEGIN $model $image $mode"
            ./a1-open probe
            if [ "$mode" = raw ]; then export A1_RAW=1; else unset A1_RAW; fi
            result="$dest/$model-$image-$mode"
            ./a1-onnx fp16 "$model.a1.onnx" "$result" "$image.320.f32" > "$result.txt"
            grep -E '^(PLAN|DETECT|COCO|OUTPUT|ONNX_PASS)' "$result.txt"
            (cd "$result" && sha256sum *.f32)
            ./a1-open probe
            echo END
        done
    done
done
echo HEADS_PASS
