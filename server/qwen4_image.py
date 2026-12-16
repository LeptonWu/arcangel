"""Local PNG/JPEG support for Qwen4, encoded by the optional CPU vision library."""
import base64
import binascii
from collections import OrderedDict
import ctypes
import hashlib
import os
from pathlib import Path
import threading
import time
import weakref

import numpy as np

MAX_IMAGES_PER_REQUEST = 16


def decode_image_data_uri(url):
    """Validate and decode a PNG/JPEG base64 data URI up to 12 MiB."""
    if not isinstance(url, str) or len(url) > 12 * 1024 * 1024:
        raise ValueError("expected a PNG or JPEG image_url data URI up to 12 MiB")
    header, _, payload = url.partition(",")
    signatures = {"data:image/png;base64": b"\x89PNG\r\n\x1a\n", "data:image/jpeg;base64": b"\xff\xd8\xff"}
    if header not in signatures:
        raise ValueError("use a base64 PNG or JPEG data URI, remote URLs are unsupported")
    try:
        image = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error) as e:
        raise ValueError("invalid base64 image") from e
    if not image.startswith(signatures[header]):
        raise ValueError("image signature does not match the data URI")
    return image


def extract_images(body, enabled, max_images=MAX_IMAGES_PER_REQUEST):
    """Extract and validate up to `max_images` user images from chat request body."""
    images = []
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            continue
        for part in msg["content"]:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind in ("video", "video_url", "audio", "audio_url"):
                raise ValueError("video and audio inputs are unsupported")
            if kind not in ("image_url", "image"):
                continue
            if not enabled:
                raise ValueError("image input requires Qwen4 with --mmproj")
            if msg.get("role") != "user":
                raise ValueError("only user images are supported")
            if len(images) >= max_images:
                raise ValueError(f"at most {max_images} user images per request are supported")
            field = part.get("image_url")
            url = field.get("url") if isinstance(field, dict) else None
            images.append(decode_image_data_uri(url))
    return images


def extract_image(body, enabled):
    images = extract_images(body, enabled, max_images=1)
    return images[0] if images else None


class VisionCache:
    """Thread-safe LRU/TTL cache + in-flight coalescing for encoded vision embeddings."""

    def __init__(self, max_entries=24, ttl_s=1800.0):
        self.max_entries = max(1, int(max_entries))
        self.ttl_s = max(1.0, float(ttl_s))
        self._lock = threading.Lock()
        self._cache = OrderedDict()  # sha256 -> (expires_at, (width, height, rows))
        self._inflight = {}  # sha256 -> [Event, result, exc]

    def peek(self, raw):
        """Return cached (width, height, rows) if fresh, without creating inflight state."""
        key = hashlib.sha256(raw).digest()
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (exp, _) in self._cache.items() if exp <= now]
            for k in expired:
                del self._cache[k]
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit[1]
        return None

    def get_or_encode(self, raw, encode_fn):
        key = hashlib.sha256(raw).digest()
        now = time.monotonic()
        inflight = None
        owner = False
        with self._lock:
            expired = [k for k, (exp, _) in self._cache.items() if exp <= now]
            for k in expired:
                del self._cache[k]
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit[1], True
            inflight = self._inflight.get(key)
            if inflight is None:
                inflight = [threading.Event(), None, None]
                self._inflight[key] = inflight
                owner = True

        if not owner:
            inflight[0].wait()
            if inflight[2] is not None:
                raise inflight[2]
            return inflight[1], True

        try:
            result = encode_fn(raw)
        except Exception as exc:
            with self._lock:
                inflight[2] = exc
                self._inflight.pop(key, None)
                inflight[0].set()
            raise

        with self._lock:
            self._cache[key] = (time.monotonic() + self.ttl_s, result)
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)
            inflight[1] = result
            self._inflight.pop(key, None)
            inflight[0].set()
        return result, False


class Vision:
    """Reusable CPU encoder. Each process() result owns its embedding storage."""

    def __init__(self, model, projector, *, threads=None, lib=None):
        threads = int(os.environ.get("ARCANGEL_IMAGE_THREADS", "4")) if threads is None else threads
        if not isinstance(threads, int) or not 1 <= threads <= 256:
            raise ValueError("vision threads must be between 1 and 256")
        path = Path(lib) if lib else Path(__file__).resolve().parents[1] / "build/libqwen4_vision.so"
        self._lock = threading.Lock()
        self._lib = native = ctypes.CDLL(str(path.absolute()))
        u32p = ctypes.POINTER(ctypes.c_uint32)
        native.ink_vision_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        native.ink_vision_init.restype = ctypes.c_void_p
        native.ink_vision_error.argtypes = []
        native.ink_vision_error.restype = ctypes.c_char_p
        native.ink_vision_free.argtypes = [ctypes.c_void_p]
        native.ink_vision_free.restype = None
        native.ink_vision_process.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
            np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags=("C_CONTIGUOUS", "WRITEABLE")),
            ctypes.c_size_t, u32p, u32p]
        native.ink_vision_process.restype = ctypes.c_int
        self._handle = native.ink_vision_init(os.fsencode(model), os.fsencode(projector), threads)
        if not self._handle:
            raise RuntimeError(native.ink_vision_error().decode(errors="replace"))
        self._free = weakref.finalize(self, native.ink_vision_free, self._handle)

    def process(self, image):
        """Return (grid width, grid height, float32 rows) from encoded PNG/JPEG bytes."""
        if not isinstance(image, bytes) or not image.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            raise ValueError("expected PNG or JPEG bytes")
        width, height = ctypes.c_uint32(), ctypes.c_uint32()
        rows = np.empty((1024, 2048), dtype=np.float32)
        with self._lock:
            if not self._free.alive:
                raise RuntimeError("vision encoder is closed")
            if self._lib.ink_vision_process(self._handle, image, len(image), rows, rows.size,
                                            ctypes.byref(width), ctypes.byref(height)):
                raise RuntimeError(self._lib.ink_vision_error().decode(errors="replace"))
        count = width.value * height.value
        if not 0 < count <= len(rows):
            raise ValueError("invalid image embedding shape")
        if not np.isfinite(rows[:count]).all():
            raise ValueError("non-finite visual embeddings")
        return width.value, height.value, rows[:count]

    def close(self):
        with self._lock:
            self._free()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class GpuVision:
    """Reusable GPU encoder backed by libinkling.so (`ink_qwen4_vision_*`)."""

    uses_gpu = True

    def __init__(self, encode_fn):
        self._encode_fn = encode_fn

    def process(self, image):
        """Return (grid width, grid height, float32 rows) from encoded PNG/JPEG bytes."""
        if not isinstance(image, bytes) or not image.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
            raise ValueError("expected PNG or JPEG bytes")
        width, height, rows = self._encode_fn(image)
        count = int(width) * int(height)
        if not 0 < count <= len(rows):
            raise ValueError("invalid image embedding shape")
        if not np.isfinite(rows[:count]).all():
            raise ValueError("non-finite visual embeddings")
        return int(width), int(height), rows[:count]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def expand_images(toks, pad, grids, capacity):
    """Replace each image placeholder token with `w * h` pad copies and return `(toks, spans)`."""
    if not grids:
        return list(toks), []
    if pad is None or toks.count(pad) != len(grids):
        raise ValueError("expected one image placeholder per image in the rendered Qwen4 prompt")
    extra = sum(w * h - 1 for w, h in grids)
    if len(toks) + extra >= capacity:
        raise ValueError("image and text exceed the context window")
    out = []
    spans = []
    idx = 0
    for tok in toks:
        if tok == pad:
            w, h = grids[idx]
            idx += 1
            spans.append((len(out), w, h))
            out.extend([pad] * (w * h))
        else:
            out.append(tok)
    return out, spans


def expand(toks, pad, width, height, capacity):
    out, spans = expand_images(toks, pad, [(width, height)], capacity)
    return out, spans[0][0]


if __name__ == "__main__":
    import argparse
    from time import perf_counter

    parser = argparse.ArgumentParser(description="Test the Qwen4 CPU vision library without a GPU or server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mmproj", required=True)
    parser.add_argument("--lib")
    parser.add_argument("--threads", type=int)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    with Vision(args.model, args.mmproj, threads=args.threads, lib=args.lib) as encoder:
        print(f"init {perf_counter() - start:.3f}s")
        for path in args.images:
            image = path.read_bytes()
            start = perf_counter()
            width, height, rows = encoder.process(image)
            print(f"{path} grid={width}x{height} embeddings={rows.shape} time={perf_counter() - start:.3f}s")
