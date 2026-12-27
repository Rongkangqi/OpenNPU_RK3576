#!/bin/sh
# SPDX-License-Identifier: MIT
# Run from a fresh deployment. Keep all evidence in one new directory.
set -eu
dst=${1:-stage31}
mkdir "$dst"
export LD_LIBRARY_PATH=.
unset A1_RAW A1_NORM A1_DETECT A1_TOP1 A1_CHAT_REPLAY A1_W4_NARROW A1_Q_SINGLE
sh standalone-run.sh standalone "$dst/results" > "$dst/standalone31.log" 2>&1
(
    sha256sum a1-onnx a1-sdk-test a1-cpp a1-open liba1-open.so opennpu_rk3576.ko
    ./a1-open probe
    ./a1-cpp
    taskset c0 ./a1-sdk-test
    ./a1-open probe
    ./a1-cpp standalone/digits.onnx standalone/digits.0.f32 "$dst/cpp"
    cmp "$dst/cpp/0.f32" "$dst/results/digits-int8/0.f32"
    echo CPP_MODEL_PASS
) > "$dst/sdk.log" 2>&1
sh heads-run.sh "$dst/heads" > "$dst/heads31.log" 2>&1
sh chat-run.sh > "$dst/chat.log" 2>&1
echo STAGES_PASS
