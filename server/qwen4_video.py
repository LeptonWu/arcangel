"""Bounded MP4 input for Qwen4. FFmpeg is only needed for video requests."""
import base64
import hashlib
import struct
import ctypes
import threading
import queue
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass

MAX_GROUPS = 768
MAX_TOKENS = 96 * 1024
SESSION_TOKENS = MAX_TOKENS
MAX_BYTES = 64 * 1024 * 1024  # exclusive, before base64 encoding
MAX_ATTACHMENTS = 15
PREFIX = "data:video/mp4;base64,"
MAX_URI = len("data:image/jpeg;base64,") + 4 * ((MAX_BYTES + 2) // 3)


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


class ReferenceMiss(ValueError):
    def __init__(self):
        super().__init__("media cache miss, resend inline data")


@dataclass(frozen=True)
class MediaRef:
    digest: bytes
    size: int
    image_key: bytes | None  # video grids are indexed by digest and sampling plan


def is_video(source):
    return source.image_key is None if isinstance(source, MediaRef) else source.startswith(PREFIX)


def inline_bytes(media):
    return sum(len(source) for _, _, source in media if isinstance(source, str))


def media_size(uri):
    length = len(uri) - uri.index(",") - 1
    if not length or length % 4:
        raise VideoInputError("invalid base64 attachment")
    return length // 4 * 3 - int(uri.endswith("=")) - int(uri.endswith("=="))


def find_media(body, enabled, cache=None):
    """Return ordered (message, part, source) triples for MP4 or referenced media."""
    parts = [(i, j, msg.get("role"), part)
             for i, msg in enumerate(body.get("messages") or [])
             if isinstance(msg, dict) and isinstance(msg.get("content"), list)
             for j, part in enumerate(msg["content"])
             if isinstance(part, dict) and part.get("type") != "text"]
    has_video = any(p.get("type") == "video_url" for _, _, _, p in parts)
    if not has_video and not any(isinstance(p.get("image_url"), dict) and "ref" in p["image_url"]
                                 for _, _, _, p in parts):
        return []
    if has_video and not enabled:
        raise VideoInputError("video input requires Qwen4 with video support")
    limit = MAX_ATTACHMENTS if has_video else 16
    if len(parts) > limit:
        raise VideoInputError(f"at most {limit} attachments")
    media = []
    total = 0
    for i, j, role, part in parts:
        kind = part.get("type")
        if role != "user" or kind not in ("image_url", "image", "video_url"):
            raise VideoInputError("only user images and MP4 videos may be combined")
        video = kind == "video_url"
        field = part.get("video_url" if video else "image_url")
        if isinstance(field, dict) and "ref" in field:
            if cache is None or "url" in field:
                raise ReferenceMiss()
            ref = cache.resolve_ref(body.get("_public_session", False), body.get("session_id"), field["ref"])
            if is_video(ref) != video:
                raise ReferenceMiss()
            total += ref.size
            media.append((i, j, ref))
            continue
        uri = field.get("url") if isinstance(field, dict) else None
        prefixes = (PREFIX,) if video else ("data:image/png;base64,", "data:image/jpeg;base64,")
        if not isinstance(uri, str) or not uri.startswith(prefixes):
            raise VideoInputError("expected a base64 MP4" if video else "expected a base64 PNG or JPEG")
        if not has_video and len(uri) > 12 * 1024 * 1024:
            raise VideoInputError("expected an image data URI up to 12 MiB")
        total += media_size(uri)
        media.append((i, j, uri))
    check_media_bytes(total)
    return media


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


def decode(uri, *, budget=MAX_TOKENS, available=131072, native=None, gone=None, progress=None, on_pair=None):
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
            # Wait for sample three to distinguish the special two-endpoint clip.
            if on_pair and sampled > 2 and len(frames) >= 2:
                on_pair(FramePair(w, h, frames[0] + frames[1], midpoint=(times[0] + times[1]) / 2))
                del frames[:2], times[:2]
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
    return pair_frames(*dimensions, frames, times) if frames else []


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


def replace_clip(body, video, parts):
    i, j, _ = video
    messages = list(body["messages"])
    content = list(messages[i]["content"])
    content[j:j + 1] = parts
    messages[i] = dict(messages[i], content=content)
    return dict(body, messages=messages)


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


def stream_pairs(uri, *, gone=None, **options):
    """Decode on one worker, leaving the scheduler thread free to encode each pair."""
    pending = queue.Queue(maxsize=2)
    stopped = threading.Event()
    errors = []

    def cancelled():
        return stopped.is_set() or (gone and gone())

    def push(pair):
        while not stopped.is_set():
            try:
                pending.put(pair, timeout=0.05)
                return
            except queue.Full:
                continue
        raise ValueError("video decode cancelled")

    def produce():
        try:
            for pair in decode_pairs(uri, gone=cancelled, on_pair=push, **options):
                push(pair)
        except BaseException as exc:
            errors.append(exc)
        finally:
            if not stopped.is_set():
                try:
                    push(None)
                except ValueError:
                    pass  # consumer exited while the queue was full

    worker = threading.Thread(target=produce, name="mp4-decode")
    worker.start()
    try:
        while True:
            pair = pending.get()
            if pair is None:
                break
            yield pair
        if errors:
            raise errors[0]
    finally:
        stopped.set()
        worker.join()


def with_timestamps(body, video, times):
    parts = []
    for midpoint in times:
        stamp = round(midpoint, 3)
        parts.extend([{"type": "text", "text": f"<{stamp} seconds>"},
                      {"type": "video"}])
    return replace_clip(body, video, parts)


def image_parts(body):
    # Called only after extract_images has validated the still-only request.
    return [(i, j, part["image_url"]["url"])
            for i, msg in enumerate(body.get("messages") or [])
            if isinstance(msg, dict) and isinstance(msg.get("content"), list)
            for j, part in enumerate(msg["content"])
            if isinstance(part, dict) and part.get("type") in ("image", "image_url")]


def attachment_keys(body, media):
    """Charge a repeated attachment once per occurrence, even when bytes match."""
    counts, keys = {}, {}
    for i, j, uri in media:
        ident = body["messages"][i]["content"][j].get("attachment_id", "")
        if not isinstance(ident, str) or len(ident) > 128:
            raise VideoInputError("invalid attachment_id")
        digest = uri.digest if isinstance(uri, MediaRef) else hashlib.sha256(uri.encode()).digest()
        pair = digest, ident
        counts[pair] = counts.get(pair, 0) + 1
        keys[i, j] = (*pair, counts[pair])
    return keys
