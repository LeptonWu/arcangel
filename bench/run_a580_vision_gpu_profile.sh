#!/usr/bin/env bash
# A580 per-stage profiling and parity verification for Qwen4 GPU VisionEncoder.
set -euo pipefail
cd "$(dirname "$0")/.."

model="/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
mmproj="/models/Qwen4-35B-A3B/mmproj-F16.gguf"
py="server/.venv/bin/python"

mkdir -p /tmp/vgpu_prof

"$py" - <<'PY'
import struct, zlib
from pathlib import Path

def write_png(path, w, h, fn):
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            r, g, b = fn(x, y, w, h)
            row.extend((r & 255, g & 255, b & 255))
        rows.append(bytes(row))
    raw = b"".join(rows)
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw, level=1)) +
           chunk(b"IEND", b""))
    Path(path).write_bytes(png)

write_png("/tmp/vgpu_prof/288x192_grad.png", 288, 192,
          lambda x, y, w, h: ((x * 255) // w, (y * 255) // h, ((x ^ y) * 3)))
write_png("/tmp/vgpu_prof/1920x1080_rich.png", 1920, 1080,
          lambda x, y, w, h: ((x * 255) // w, (y * 255) // h, ((x // 32 + y // 32) & 1) * 200))
print("generated profile PNGs in /tmp/vgpu_prof")
PY

IMAGES=("/tmp/vgpu_prof/288x192_grad.png" "/tmp/vgpu_prof/1920x1080_rich.png")

echo "=== DRM render node drivers ==="
ls -l /sys/class/drm/renderD*/device/driver || true

echo "=== Unprofiled GPU 2-pass (stream / sync_copy / vram) + parity dump ==="
build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" "${IMAGES[@]}"
ARCANGEL_VISION_SYNC_COPY=1 build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" "${IMAGES[@]}"
ARCANGEL_VISION_VRAM=1 build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" "${IMAGES[@]}"
build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" --dump /tmp/vgpu_prof/gpu_out.bin

IMG_1080="/tmp/vgpu_prof/1920x1080_rich.png"
echo "=== Profiled GPU 2-pass (stream) ==="
build/bench-qwen4-vision "$mmproj" "$IMG_1080" "$IMG_1080" --profile
echo "=== Profiled GPU 2-pass (vram) ==="
ARCANGEL_VISION_VRAM=1 build/bench-qwen4-vision "$mmproj" "$IMG_1080" "$IMG_1080" --profile
echo "=== Profiled GPU 2-pass (wall fallback on stream) ==="
ARCANGEL_VISION_PROFILE=wall build/bench-qwen4-vision "$mmproj" "$IMG_1080" "$IMG_1080"

if [ -f build/libqwen4_vision.so ]; then
  ARCANGEL_IMAGE_THREADS=8 "$py" - "$model" "$mmproj" "${IMAGES[@]}" <<'PY'
import struct, sys, time
import numpy as np
sys.path.insert(0, "server")
from qwen4_image import Vision

model, mmproj, *paths = sys.argv[1:]

def read_dump(path):
    out = []
    data = open(path, "rb").read()
    off = 0
    while off < len(data):
        w, h, dim = struct.unpack_from("<III", data, off)
        off += 12
        n = w * h * dim
        arr = np.frombuffer(data, dtype=np.float32, count=n, offset=off).reshape(w * h, dim).copy()
        off += n * 4
        out.append((w, h, arr))
    return out

with Vision(model, mmproj, threads=8, lib="build/libqwen4_vision.so") as cpu:
    gpu_rows = read_dump("/tmp/vgpu_prof/gpu_out.bin")
    assert len(gpu_rows) == len(paths)
    for idx, p in enumerate(paths):
        raw = open(p, "rb").read()
        t0 = time.monotonic()
        cw, ch, crows = cpu.process(raw)
        cdt = (time.monotonic() - t0) * 1000.0
        gw, gh, grows = gpu_rows[idx]
        assert (gw, gh) == (cw, ch), f"grid mismatch on {p}: gpu={(gw,gh)} cpu={(cw,ch)}"
        a = crows.reshape(-1).astype(np.float64)
        b = grows.reshape(-1).astype(np.float64)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        max_abs = float(np.max(np.abs(a - b)))
        print(f"PARITY {p}: grid={cw}x{ch} ({cw*ch} tok) cpu={cdt:.1f}ms cos={cos:.6f} max_abs={max_abs:.5f}")
        assert cos >= 0.9995, f"low cosine similarity {cos} on {p}"
print("PROFILE_PARITY_OK")
PY
else
  echo "SKIP CPU parity check: build/libqwen4_vision.so not present"
fi
