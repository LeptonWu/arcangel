"""Exercise real MP4 requests against isolated private and public A580 sockets."""
import base64
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time

from qwen4_image_cpu import solid_png
from qwen4_video import MAX_BYTES, PREFIX


def clip(colors, directory):
    path = directory / "input.mp4"
    pixels = {"R": b"\xff\0\0", "B": b"\0\0\xff"}
    raw = b"".join(pixels[c] * (192 * 128) for c in colors)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                    "-video_size", "192x128", "-framerate", "2", "-i", "pipe:0",
                    "-c:v", "mpeg4", "-q:v", "2", str(path)], input=raw, check=True)
    return PREFIX + base64.b64encode(path.read_bytes()).decode()


def message(uri):
    return [{"type": "video_url", "video_url": {"url": uri}},
            {"type": "text", "text": "What color appears first and what color appears last? "
             "Answer with just the two color names in chronological order."}]


def preencode(path, payload, status=200):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(600)
        sock.connect(str(path))
        conn = http.client.HTTPConnection("localhost")
        conn.sock = sock
        conn.request("POST", "/v1/vision/preencode", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        result = json.load(response)
        assert response.status == status, (response.status, result)
        return result


def request(path, content=None, status=200, *, expected_samples=None, budget=None, expected_tokens=None, follow_up=None, session=None):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(600)
        sock.connect(str(path))
        conn = http.client.HTTPConnection("localhost")
        conn.sock = sock
        if content is None:
            conn.request("GET", "/v1/models")
        else:
            body = {"messages": [{"role": "user", "content": content}], "temperature": 0,
                    "max_tokens": 32, "stream": status == 200, "stream_options": {"include_usage": True}}
            if session:
                body["session_id"] = session
            if follow_up:
                body["messages"].extend([{"role": "assistant", "content": follow_up},
                                         {"role": "user", "content": "Repeat those two color names in the same order."}])
            if budget is not None:
                body["video_token_budget"] = budget
            start = time.monotonic()
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != status:
            raise AssertionError((response.status, response.read()[:500]))
        if content is None:
            return json.load(response)["data"][0]["architecture"]["input_modalities"]
        if status != 200:
            return json.load(response)["error"]["message"]
        text = ""
        timings = None
        progress = []
        for line in response:
            if line.startswith(b": video frames="):
                progress.append(int(line.split(b"=")[1]))
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta and not text:
                first = time.monotonic() - start
            text += delta
            if "timings" in chunk:
                timings = chunk["timings"]
        if expected_samples == 0:
            assert not progress, progress
        if isinstance(content, list) and content[0]["type"] == "video_url":
            if follow_up:
                assert not progress and timings["prompt_processed"] < 256, (progress, timings)
            elif expected_samples != 0:
                assert progress and progress == list(range(1, len(progress) + 1)), progress
            assert 0 < timings["video_tokens"] <= (budget or 98304), timings
            if expected_tokens is not None:
                assert timings["video_tokens"] == expected_tokens, timings
            if expected_samples is not None:
                assert len(progress) == expected_samples, progress
            print(f"sampled={len(progress)}")
        if isinstance(content, list) and any(p["type"] == "image_url" for p in content):
            assert timings["image_tokens"] == 24 and timings["visual_tokens"] == 24 + timings["video_tokens"], timings
        assert text and timings, (text, timings)
        print(f"first_content={first:.3f}s {timings} answer={text!r}")
        return text.lower()


def sample_memory(pid, done):
    # i915 and xe expose per-client resident local memory through DRM fdinfo.
    root = Path(f"/proc/{pid}/fdinfo")
    peak = 0
    while not done.wait(0.1):
        clients = {}
        for path in root.glob("*"):
            try:
                data = path.read_text()
            except OSError:
                continue
            client = re.search(r"drm-client-id:\s*(\d+)", data)
            if client:
                clients[client[1]] = sum(int(n) for n in re.findall(
                    r"drm-resident-(?:local|vram)\d*:\s*(\d+) KiB", data))
        peak = max(peak, sum(clients.values()))
    print(f"Peak sampled resident VRAM: {peak / 1024:.1f} MiB" if peak else "VRAM counters unavailable")


def capacity(private, directory):
    # A moving test pattern in the corner keeps the sampled pairs distinct.
    full = os.getenv("QWEN4_VIDEO_CAPACITY") == "full"
    cases = [("1024x1024", "2", 96, 192, 98304)] if full else [
        ("3840x2160", "1/5", 3600, 512, 30720),
        ("1024x1024", "2", 32, 64, 32768),
        ("1920x1080", "30", 120, 124, 32674),
    ]
    for size, fps, seconds, samples, tokens in cases:
        dense = fps == "30"
        print(f"capacity {size} {seconds}s at {fps} FPS")
        path = directory / "capacity.mp4"
        sources = [f"color={c}:s={size}:r={fps}:d={seconds // 2}" for c in ("red", "blue")]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", sources[0],
                        "-f", "lavfi", "-i", sources[1], "-f", "lavfi", "-i",
                        f"testsrc2=s=320x180:r={fps}:d={seconds}",
                        "-filter_complex_threads", "2", "-filter_complex", "[0][1]concat=n=2:v=1:a=0[bg];[bg][2]overlay=shortest=1",
                        "-r", fps, "-c:v", "libx264", "-preset", "ultrafast", "-threads", "4",
                        "-g", "60" if dense else "4", "-bf", "2" if dense else "0", str(path)], check=True)
        if dense:
            # Exercise the largest allowed upload without changing the encoded video.
            pad = MAX_BYTES - 1 - path.stat().st_size
            assert pad >= 8, pad
            with path.open("ab") as f:
                f.write(pad.to_bytes(4, "big") + b"free")
                f.truncate(MAX_BYTES - 1)
        print(f"MP4 bytes={path.stat().st_size}")
        body = message(PREFIX + base64.b64encode(path.read_bytes()).decode())
        if full:
            answer = request(private, body, session="full", expected_samples=samples, expected_tokens=tokens)
            request(private, body, session="full", follow_up=answer, expected_tokens=tokens)
            png = "data:image/png;base64," + base64.b64encode(solid_png(192, 128)).decode()
            for extra in ([{"type": "image_url", "image_url": {"url": png}}], message(clip("RRBB", directory))):
                assert "96K" in request(private, extra, 400, session="full")
            print("96K session accepted text and rejected additional image and video")
        else:
            answer = request(private, body, budget=32768, expected_samples=samples, expected_tokens=tokens)
        if dense:
            request(private, body, budget=32768, follow_up=answer, expected_tokens=tokens)
        if seconds == 32:
            request(private, body, budget=4096, expected_samples=24)
        assert re.findall(r"\b(?:red|blue)\b", answer) == ["red", "blue"], answer


def run(directory):
    private, public = directory / "private", directory / "public"
    rb = message(clip("RRBB", directory))
    br = message(clip("BBRR", directory))
    odd = message(clip("RRB", directory))

    cmd = [sys.executable, "-u", "server/inkling_server.py", "--model", os.environ["QWEN4_IMAGE_MODEL"],
           "--mmproj", os.environ["QWEN4_IMAGE_PROJECTOR"], "--n-ctx", "131072" if os.getenv("QWEN4_VIDEO_CAPACITY") == "full" else "65536", "--kv-bits", "4",
           "--unix-socket", str(private), "--public-unix-socket", str(public)]
    with subprocess.Popen(cmd) as proc:
        done = threading.Event()
        sampler = threading.Thread(target=sample_memory, args=(proc.pid, done))
        sampler.start()
        try:
            deadline = time.monotonic() + 180
            while not public.exists():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("server failed to start")
                time.sleep(0.2)
            assert "video" in request(private) and "video" in request(public)
            assert "MP4" in request(public, message(PREFIX + "AAAA"), 400)
            assert "MP4" in request(private, message(PREFIX + "AAAA"), 400)
            if os.getenv("QWEN4_VIDEO_CAPACITY"):
                capacity(private, directory)
                return
            failures = []
            # The six-sample cases change color inside the middle pair.
            cases = [("forward", rb), ("reverse", br), ("repeat", rb), ("odd", odd)]
            cases.extend((colors, message(clip(colors, directory)))
                         for colors in ("RB", "BR", "RRRBBB", "BBBRRR"))
            for name, parts in cases:
                print(name)
                reverse = name == "reverse" or name.startswith("B")
                expected = ["blue", "red"] if reverse else ["red", "blue"]
                if re.findall(r"\b(?:red|blue)\b", request(private, parts, expected_samples=0 if name == "repeat" else None)) != expected:
                    failures.append(name)
            png = "data:image/png;base64," + base64.b64encode(solid_png(192, 128)).decode()
            still = {"type": "image_url", "image_url": {"url": png}}
            mixed = [still, rb[0], {"type": "text", "text": "What color is the image and what color is the final video frame? Give the two colors in order."}]
            warm = preencode(public, {"attachments": mixed[:2], "session_id": "mixed"})
            assert warm["tokens"] == 72 and warm["attachments"][1]["groups"] == 2, warm
            assert preencode(public, {"attachments": mixed[:2], "session_id": "mixed"})["cached"]
            assert re.findall(r"\b(?:red|blue)\b", request(public, mixed, session="mixed", expected_samples=0)) == ["red", "blue"]
            assert "red" in request(private, [{"type": "image_url", "image_url": {"url": png}},
                                              {"type": "text", "text": "Name the color in one word."}])
            assert "ok" in request(private, "Reply only with OK.")
            assert not failures, failures
        finally:
            done.set()
            sampler.join()
            proc.terminate()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
