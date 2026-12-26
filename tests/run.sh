#!/bin/sh
# In a private directory containing all four build products. Optional public
# model files are required only when the caller passes --models.
set -eu
uname -rm
cat /sys/kernel/debug/rknpu/version
sha256sum a1 liba1.so inspect compute
grep '27700000.npu' /proc/interrupts
for op in probe smoke test digits lm fir int8 int4 tensor spatial dual
do
    echo "RUN $op"
    ./a1 "$op"
done
LD_LIBRARY_PATH=. A1_TRACE=1 A1_ABI_TRACE=1 ./inspect
LD_LIBRARY_PATH=. ./compute
if [ "${1:-}" = "--models" ]; then
    sha256sum yolo.weights dog.rgb qwen.bin
    ./a1 yolo yolo.weights dog.rgb
    echo "RUN qwen-zh"
    ./a1 qwen qwen.bin zh.txt 12
    echo "RUN qwen-en"
    ./a1 qwen qwen.bin prompt.txt 12
fi
grep '27700000.npu' /proc/interrupts
echo SUITE_PASS
