#!/usr/bin/env bash
# Stage 2 exposes bench/ and server/ but not tests/. Build inkling-vision first.
set -euo pipefail
cd "$(dirname "$0")/.."
quant=${1:-Q2}
case "$quant" in Q2|Q4) ;; *) echo "usage: $0 [Q2|Q4]" >&2; exit 2 ;; esac
dir=/models/Qwen4-35B-A3B
export QWEN4_IMAGE_PROJECTOR="$dir/mmproj-F16.gguf"
export QWEN4_IMAGE_MODEL="$dir/Qwen4-35B-A3B-UD-${quant}_K_XL-00001-of-00002.gguf"
export PYTHONPATH=server
if [[ ${2:-} == full ]]; then
    export QWEN4_VIDEO_CAPACITY=full
elif [[ ${2:-} == capacity ]]; then
    export QWEN4_VIDEO_CAPACITY=1
else
    server/.venv/bin/python -u bench/qwen4_video_parity.py
fi
command -v ffmpeg || { echo "FFmpeg required for HTTP checks" >&2; exit 1; }
server/.venv/bin/python -u bench/qwen4_video_http.py
