#!/usr/bin/env bash
# A580 CI stage 2. Build the inkling-vision target first.
set -euo pipefail
cd "$(dirname "$0")/.."
export ARCANGEL_IMAGE_THREADS=${ARCANGEL_IMAGE_THREADS:-8}
export ARCANGEL_MMPROJ=/models/Qwen4-35B-A3B/mmproj-F16.gguf
quant=${1:-Q2}
case "$quant" in Q2|Q4) ;; *) echo "usage: $0 [Q2|Q4]" >&2; exit 2 ;; esac
model="/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-${quant}_K_XL-00001-of-00002.gguf"
python=server/.venv/bin/python
deps=$(ldd build/libqwen4_vision.so)
echo "$deps"
if grep -Eq 'lib(ggml|llama|mtmd)|not found' <<<"$deps"; then
    echo "Unexpected runtime dependency in libqwen4_vision.so" >&2
    exit 1
fi
# Exercise the same Python interface before starting any GPU engine.
PYTHONPATH=bench "$python" -u - "$model" <<'PY'
import os, sys
import numpy as np
from qwen4_image_cpu import Vision, solid_png

with Vision(sys.argv[1], os.environ["ARCANGEL_MMPROJ"]) as vision:
    red = solid_png(288, 192)
    w, h, rows = vision.process(red)
    saved = rows.copy()
    assert rows.shape == (w*h, 2048)
    try:
        vision.process(b"\xff\xd8\xfftruncated")
    except RuntimeError:
        pass
    else:
        raise AssertionError("accepted a truncated JPEG")
    w2, h2, _ = vision.process(solid_png(192, 192, b"\0\0\xff"))
    assert (w2, h2) != (w, h)
    np.testing.assert_array_equal(rows, saved)
    np.testing.assert_allclose(vision.process(red)[2], saved, atol=1e-5, rtol=1e-5)
print("CPU vision reuse and error recovery passed")
PY
"$python" -u server/inkling_server.py --model "$model" --kv-bits 4 --n-ctx 65536 \
    --unix-socket build/sock/vision.sock --public-unix-socket build/sock/vision-public.sock &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
PYTHONPATH=bench "$python" -u - "$pid" <<'PY'
import base64, http.client, json, os, socket, sys, time
from qwen4_image_cpu import solid_png

def request(public=False, body=None, expected=200, shutdown=False):
    path = 'build/sock/vision-public.sock' if public else 'build/sock/vision.sock'
    conn = http.client.HTTPConnection('localhost')
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(180)
        sock.connect(path)
        conn.sock = sock
        if shutdown:
            conn.request('POST', '/exit', b'')
        elif body is None:
            conn.request('GET', '/v1/models')
        else:
            conn.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
        reply = conn.getresponse()
        obj = json.load(reply)
        assert reply.status == expected, (reply.status, obj)
        return obj

for _ in range(240):
    os.kill(int(sys.argv[1]), 0)
    try:
        private = request()
        public = request(True)
        break
    except (FileNotFoundError, ConnectionRefusedError):
        time.sleep(1)
else:
    raise TimeoutError('waiting for Qwen4 server')
assert private['data'][0]['architecture']['input_modalities'] == ['text', 'image']
assert public['data'][0]['architecture']['input_modalities'] == ['text', 'image']
for color, pixel in [('red', b'\xff\0\0'), ('blue', b'\0\0\xff'), ('red', b'\xff\0\0')]:
    data = base64.b64encode(solid_png(288, 192, pixel)).decode()
    parts = [dict(type='image_url', image_url=dict(url='data:image/png;base64,' + data)),
             dict(type='text', text='What color is the image? Reply with a single color word.')]
    body = dict(model='qwen4-35b-a3b', messages=[dict(role='user', content=parts)],
                temperature=0, reasoning_effort='off', max_tokens=10)
    if pixel == b'\xff\0\0':
        pub_answer = request(True, body)['choices'][0]['message']['content']
        assert pub_answer.lower().strip(' .\n') == color
    answer = request(body=body)['choices'][0]['message']['content']
    print(color, repr(answer))
    assert answer.lower().strip(' .\n') == color
request(shutdown=True)
PY
wait "$pid"
trap - EXIT
