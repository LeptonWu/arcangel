"""Bounded MP4 input for Qwen4. FFmpeg is only needed for video requests."""
import base64
import hashlib
import struct
import ctypes
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass

MAX_GROUPS = 768
MAX_TOKENS = 96 * 1024
MAX_BYTES = 64 * 1024 * 1024  # exclusive, before base64 encoding
PREFIX = "data:video/mp4;base64,"


class VideoInputError(ValueError):
    """Invalid clip supplied to the chat endpoint."""


@dataclass(frozen=True)
class FramePair:
    width: int
    height: int
    rgb: bytes
    repeated_tail: bool = False
    midpoint: float = 0.0

    def digest(self):
        key = hashlib.sha256(b"rgb24-pair-v1" + struct.pack(">II", self.width, self.height))
        key.update(self.rgb)
        return key.digest()


def check_media_bytes(total):
    if total >= MAX_BYTES:
        raise VideoInputError("combined attachments must be smaller than 64 MiB")


_FRAME = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64)
_CANCEL = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
DEFAULT_LIB = Path(__file__).resolve().parents[1] / "build/libqwen4_video.so"


@lru_cache(maxsize=4)
def decoder(path=DEFAULT_LIB):
    lib = ctypes.CDLL(str(path))
    fn = lib.ink_video_decode_budget
    fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, _FRAME, _CANCEL, ctypes.c_void_p,
                   ctypes.c_char_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    return fn


def decode(uri, *, budget=MAX_TOKENS, available=131072, native=None, gone=None, progress=None):
    try:
        data = base64.b64decode(uri[len(PREFIX):], validate=True)
    except ValueError as exc:
        raise ValueError("invalid base64 video") from exc
    check_media_bytes(len(data))
    if data[4:8] != b"ftyp":
        raise ValueError("expected an MP4 file")
    frames = []
    times = []
    dimensions = None
    sampled = 0
    errors = []

    # ctypes cannot propagate exceptions across the callback boundary.
    @_CANCEL
    def cancel(_):
        try:
            return int(bool(errors or (gone and gone())))
        except BaseException as exc:
            errors.append(exc)
            return 1

    @_FRAME
    def receive(_, ptr, w, h, sample_us):
        nonlocal dimensions, sampled
        try:
            if not (96 <= w <= 2048 and 96 <= h <= 2048 and w * h <= 1024 ** 2 and w % 32 == h % 32 == 0):
                raise ValueError("invalid video grid")
            if dimensions and dimensions != (w, h):
                raise ValueError("video resolution changed")
            if sampled >= 2 * MAX_GROUPS:
                raise ValueError("too many video samples")
            dimensions = (w, h)
            times.append(sample_us / 1e6)
            frames.append(ctypes.string_at(ptr, w * h * 3))
            sampled += 1
            if progress:
                progress(sampled)
            return cancel(None)
        except BaseException as exc:
            errors.append(exc)
            return 1

    error = ctypes.create_string_buffer(256)
    fn = native or decoder()
    rc = fn(data, len(data), budget, available, receive, cancel, None, error, len(error))
    if errors:
        raise errors[0]
    if rc or not sampled:
        raise ValueError(error.value.decode(errors="replace") or "empty video")
    return pair_frames(*dimensions, frames, times)


def pair_frames(w, h, frames, times=None):
    if not 1 <= len(frames) <= 2 * MAX_GROUPS or any(len(f) != w * h * 3 for f in frames):
        raise ValueError("invalid video frames")
    if times is None:
        times = [i / 2 for i in range(len(frames))]
    pairs = []
    for i in range(0, len(frames), 2):
        j = min(i + 1, len(frames) - 1)
        pairs.append(FramePair(w, h, frames[i] + frames[j], i == j, (times[i] + times[j]) / 2))
    return pairs


def decode_pairs(uri, **options):
    pairs = decode(uri, **options)
    # One merged grid has no second time position. Preserve both endpoints
    # of a two-sample clip by pairing each sample with itself.
    split = len(pairs) == 1 and not pairs[0].repeated_tail
    if split:
        pair = pairs[0]
        half = len(pair.rgb) // 2
        pairs = [FramePair(pair.width, pair.height, frame * 2, midpoint=k * 2 * pair.midpoint)
                 for k, frame in enumerate((pair.rgb[:half], pair.rgb[half:]))]
    return pairs
