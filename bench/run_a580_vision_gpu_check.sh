#!/usr/bin/env bash
# A580 verification for Qwen4 GPU VisionEncoder: parity vs CPU libqwen4_vision.so, speed, and live server smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."

model="/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
mmproj="/models/Qwen4-35B-A3B/mmproj-F16.gguf"
py="server/.venv/bin/python"

if command -v ldd >/dev/null 2>&1; then
  echo "=== library deps check ==="
  ldd build/libinkling.so | grep -E 'mkl|sycl|ze_|not found' || true
  if ldd build/libinkling.so | grep -q 'not found'; then
    echo "ERROR: missing shared library dependency" >&2
    exit 1
  fi
fi

mkdir -p /tmp/vgpu_check

# Generate rich PNG test inputs (validates non-constant pixels, bicubic resize, bilinear pos_emb, 2D M-RoPE, softmax, chunked FFN).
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

write_png("/tmp/vgpu_check/288x192_grad.png", 288, 192,
          lambda x, y, w, h: ((x * 255) // w, (y * 255) // h, ((x ^ y) * 3)))
write_png("/tmp/vgpu_check/1920x1080_rich.png", 1920, 1080,
          lambda x, y, w, h: ((x * 255) // w, (y * 255) // h, ((x // 32 + y // 32) & 1) * 200))
print("generated test PNGs in /tmp/vgpu_check")
PY

IMAGES=("/tmp/vgpu_check/288x192_grad.png")
if [ -f third_party/llama.cpp/tools/mtmd/test-1.jpeg ]; then
  IMAGES+=("third_party/llama.cpp/tools/mtmd/test-1.jpeg")
fi
IMAGES+=("/tmp/vgpu_check/1920x1080_rich.png")

echo "=== GPU standalone bench (default pinned-host double-buffered streaming) ==="
build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" --dump /tmp/vgpu_check/gpu_stream.bin
echo "=== GPU standalone bench (in-process 2-pass: streaming vs sync_copy vs VRAM) ==="
build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" "${IMAGES[@]}"
ARCANGEL_VISION_SYNC_COPY=1 build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" "${IMAGES[@]}"
ARCANGEL_VISION_VRAM=1 build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" --dump /tmp/vgpu_check/gpu_vram.bin
ARCANGEL_VISION_VRAM=1 build/bench-qwen4-vision "$mmproj" "${IMAGES[@]}" "${IMAGES[@]}"

if [ -f build/libqwen4_vision.so ]; then
  echo "=== CPU baseline & GPU vs CPU numerical parity ==="
  ARCANGEL_IMAGE_THREADS=8 "$py" - "$model" "$mmproj" "${IMAGES[@]}" <<'PY'
import os, struct, sys, time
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

gpu_stream = read_dump("/tmp/vgpu_check/gpu_stream.bin")
gpu_vram = read_dump("/tmp/vgpu_check/gpu_vram.bin")
assert len(gpu_stream) == len(paths) == len(gpu_vram)

with Vision(model, mmproj, threads=8, lib="build/libqwen4_vision.so") as cpu:
    for idx, p in enumerate(paths):
        raw = open(p, "rb").read()
        t0 = time.monotonic()
        cw, ch, crows = cpu.process(raw)
        cdt = (time.monotonic() - t0) * 1000.0
        gw, gh, grows = gpu_stream[idx]
        vw, vh, vrows = gpu_vram[idx]
        assert (gw, gh) == (cw, ch) == (vw, vh), f"grid mismatch on {p}: gpu={(gw,gh)} cpu={(cw,ch)} vram={(vw,vh)}"
        a = crows.reshape(-1).astype(np.float64)
        b = grows.reshape(-1).astype(np.float64)
        c = vrows.reshape(-1).astype(np.float64)
        cos_stream = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        cos_vram = float(np.dot(a, c) / (np.linalg.norm(a) * np.linalg.norm(c)))
        max_abs = float(np.max(np.abs(a - b)))
        print(f"PARITY {p}: grid={cw}x{ch} ({cw*ch} tok) cpu={cdt:.1f}ms cos_stream={cos_stream:.6f} cos_vram={cos_vram:.6f} max_abs={max_abs:.5f}")
        assert cos_stream >= 0.9995, f"low cosine similarity {cos_stream} on {p}"
        assert cos_vram >= 0.9995, f"low vram cosine similarity {cos_vram} on {p}"
print("PARITY_ALL_OK")
PY
else
  echo "SKIP CPU parity check: build/libqwen4_vision.so not present"
fi

echo "=== Live server GPU vision + 256k KV4 smoke test ==="
rm -rf /tmp/vgpu_check/sock
mkdir -p /tmp/vgpu_check/sock
"$py" -u server/inkling_server.py \
  --model "$model" \
  --mmproj "$mmproj" \
  --n-ctx 262144 \
  --kv-bits 4 \
  --spec-copy \
  --reasoning-effort off \
  --unix-socket /tmp/vgpu_check/sock/vgpu.sock &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT

PYTHONPATH=bench "$py" -u - "$pid" <<'PY'
import base64, http.client, json, os, socket, sys, time
from qwen4_image_cpu import solid_png

def req(path, body=None, method="POST"):
    conn = http.client.HTTPConnection("localhost")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(120)
        sock.connect("/tmp/vgpu_check/sock/vgpu.sock")
        conn.sock = sock
        if body is None and method == "GET":
            conn.request("GET", path)
        elif body is None:
            conn.request(method, path, b"")
        else:
            conn.request(method, path, json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        assert resp.status == 200, (resp.status, data)
        return data

pid = int(sys.argv[1])
for _ in range(180):
    os.kill(pid, 0)
    try:
        m = req("/v1/models", method="GET")
        break
    except (FileNotFoundError, ConnectionRefusedError):
        time.sleep(0.5)
else:
    raise TimeoutError("server did not become ready")

assert m["data"][0]["architecture"]["input_modalities"] == ["text", "image"]

red_uri = "data:image/png;base64," + base64.b64encode(solid_png(288, 192, b"\xff\0\0")).decode()
blue_uri = "data:image/png;base64," + base64.b64encode(solid_png(192, 192, b"\0\0\xff")).decode()

p1 = req("/v1/vision/preencode", {"image_url": red_uri})
print("preencode miss:", p1)
assert p1["cached"] is False and p1["grid"] == [9, 6]
p2 = req("/v1/vision/preencode", {"image_url": red_uri})
print("preencode hit:", p2)
assert p2["cached"] is True and p2["grid"] == [9, 6]

r1 = req("/v1/chat/completions", {
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": red_uri}},
        {"type": "text", "text": "What color is the image? Reply with one word."},
    ]}],
    "temperature": 0, "reasoning_effort": "off", "max_tokens": 16,
})
a1 = r1["choices"][0]["message"]["content"].strip()
print("turn1:", repr(a1), r1.get("timings"))
assert "red" in a1.lower()

msgs = [
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": red_uri}},
        {"type": "text", "text": "What color is the image? Reply with one word."},
    ]},
    {"role": "assistant", "content": a1},
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": blue_uri}},
        {"type": "text", "text": "What color is this second image? Reply with one word."},
    ]},
]
r2 = req("/v1/chat/completions", {
    "model": "qwen4-35b-a3b", "messages": msgs,
    "temperature": 0, "reasoning_effort": "off", "max_tokens": 16,
})
a2 = r2["choices"][0]["message"]["content"].strip()
print("turn2:", repr(a2), r2.get("timings"))
assert "blue" in a2.lower()

msgs.extend([
    {"role": "assistant", "content": a2},
    {"role": "user", "content": "List the colors of image 1 and image 2 in order, separated by a comma."},
])
r3 = req("/v1/chat/completions", {
    "model": "qwen4-35b-a3b", "messages": msgs,
    "temperature": 0, "reasoning_effort": "off", "max_tokens": 24,
})
a3 = r3["choices"][0]["message"]["content"].strip()
print("turn3 (KV reuse follow-up):", repr(a3), r3.get("timings"))
assert "red" in a3.lower() and "blue" in a3.lower()

req("/exit")
print("SERVER_GPU_VISION_OK")
PY

wait "$pid"
trap - EXIT
