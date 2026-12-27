#!/bin/sh
# SPDX-License-Identifier: MIT
# Invoked from the directory containing the executable and example inputs.
set -eu
test -c /dev/opennpu0 || { echo "Load the matching OpenNPU module first." >&2; exit 1; }
tmp=$(mktemp -d /tmp/a1digits.XXXXXX)
trap 'rm -f "$tmp/out/0.f32"; rmdir "$tmp/out" "$tmp" 2>/dev/null || true' EXIT
A1_TOP1=1 ./a1-onnx "${1:-int8}" digits.onnx "$tmp/out" digits.0.f32
