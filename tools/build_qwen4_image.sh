#!/usr/bin/env bash
# Standalone CPU build, also called from the SYCL project's qwen4-image target.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-"$root/build"}
mkdir -p "$out/vision/tmp"
out=$(cd "$out" && pwd)
export TMPDIR="$out/vision/tmp"
bash "$root/tools/vision/ensure-llama.sh"
cmake -S "$root/tools/vision" -B "$out/vision" \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$out" "${@:2}"
cmake --build "$out/vision" --target qwen4_vision --parallel "${ARCANGEL_IMAGE_JOBS:-3}"
