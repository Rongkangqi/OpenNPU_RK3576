#!/bin/sh
# SPDX-License-Identifier: MIT
# Everything below executes locally. No host program, ADB calls or network.
set -eu
export A1_MODE=auto
unset A1_Q_SINGLE
src=${1:-standalone}
dest=${2:-standalone-results}
mkdir "$dest"
sha256sum a1-onnx opennpu_rk3576.ko
(cd "$src" && sha256sum *.onnx *.f32)
snap(){
    ./a1-open probe
    grep -E 'opennpu[01]$' /proc/interrupts
    echo "tainted=$(cat /proc/sys/kernel/tainted)"
}
for name in digits mlp cnn batch wide residual layout; do
    set -- "$src/$name.0.f32"
    if [ -f "$src/$name.1.f32" ]; then set -- "$@" "$src/$name.1.f32"; fi
    for mode in fp16 int8 int4; do
        echo "BEGIN $name $mode"
        snap
        ./a1-onnx "$mode" "$src/$name.onnx" "$dest/$name-$mode" "$@"
        snap
        echo END
    done
done
reject(){
    if ./a1-onnx int8 "$src/$1.onnx" "$dest/invalid" "$src/$2.f32"; then exit 1; else code=$?; fi
    test "$code" = 2 && test ! -e "$dest/invalid" || exit 1
    echo "REJECT $1 $2"
}
reject short digits.0
reject bad-weight digits.0
reject digits bad-input
reject unsupported residual.0
reject batch batch.0
echo STANDALONE_PASS
