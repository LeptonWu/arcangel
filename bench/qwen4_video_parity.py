"""Compare the A580 patch path with mtmd, including nonuniform temporal inputs."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np

import inkling_server as srv
from qwen4_image import Vision
from qwen4_image_cpu import solid_png
from qwen4_video import FramePair


def check_pairs(model, projector):
    lib = Path(__file__).resolve().parents[1] / "build/libinkling.so"
    eng = srv.Engine(lib, model, 65536, 0, kv_bits=4)
    try:
        eng.load_vision(projector)
        red = b"\xff\0\0" * (192 * 128)
        blue = b"\0\0\xff" * (192 * 128)
        y, x = np.indices((192, 320))
        pattern = np.stack([x, y, x ^ y], axis=-1).astype(np.uint8)
        cases = [
            ("AA", FramePair(192, 128, red + red)),
            ("AB", FramePair(192, 128, red + blue)),
            ("BA", FramePair(192, 128, blue + red)),
            ("pattern", FramePair(320, 192, pattern.tobytes() + pattern[::-1].tobytes())),
            ("still", solid_png(192, 128)),
        ]
        with Vision(model, projector, threads=8) as cpu:
            for name, media in cases:
                w, h, expected = cpu.process(media)
                start = perf_counter()
                gw, gh, actual = eng.encode_image(media)
                ms = (perf_counter() - start) * 1000
                if (w, h) != (gw, gh):
                    raise AssertionError((name, w, h, gw, gh))
                cosine = (expected * actual).sum() / (np.linalg.norm(expected) * np.linalg.norm(actual))
                print(f"{name} grid={w}x{h} gpu={ms:.1f}ms cos={cosine:.7f} "
                      f"max_abs={np.max(np.abs(expected - actual)):.6f}", flush=True)
                if not cosine > (0.9995 if name == "still" else 0.99):
                    raise AssertionError(name)
    finally:
        eng.close()


if __name__ == "__main__":
    check_pairs(os.environ["QWEN4_IMAGE_MODEL"], os.environ["QWEN4_IMAGE_PROJECTOR"])
