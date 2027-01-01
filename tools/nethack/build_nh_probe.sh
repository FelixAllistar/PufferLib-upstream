#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$ROOT/build"
nvcc -O2 -arch=native \
    "$ROOT/tools/nethack/nh_probe.cu" \
    -o "$ROOT/build/nh_probe" \
    -lcublas -lcudart -lm
echo "Built $ROOT/build/nh_probe"
