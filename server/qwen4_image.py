"""Single local PNG/JPEG for Qwen4, encoded by the optional CPU vision library."""
import base64
import binascii
import ctypes
import os
from pathlib import Path
import threading
import weakref

import numpy as np


def extract_image(body, enabled):
    image = None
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
                raise ValueError("image input requires the private Qwen4 endpoint with --mmproj")
            if image is not None or msg.get("role") != "user":
                raise ValueError("only one user image per request is supported")
            field = part.get("image_url")
            url = field.get("url") if isinstance(field, dict) else None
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


def expand(toks, pad, width, height, capacity):
    if pad is None or toks.count(pad) != 1:
        raise ValueError("expected exactly one image placeholder in the rendered Qwen4 prompt")
    start = toks.index(pad)
    count = width * height
    if len(toks) - 1 + count >= capacity:
        raise ValueError("image and text exceed the context window")
    return toks[:start] + [pad] * count + toks[start + 1:], start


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
