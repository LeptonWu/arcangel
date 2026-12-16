"""Measure CPU vision initialization separately from repeated encoding."""
import argparse
from pathlib import Path
from statistics import median
import struct
import sys
from time import perf_counter
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from qwen4_image import Vision


def solid_png(width, height, pixel=b"\xff\0\0"):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = (b"\0" + pixel * width) * height
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("projector")
    parser.add_argument("--lib", help="path to libqwen4_vision.so")
    parser.add_argument("--jpeg", type=Path, help="optional 640x480 JPEG in place of the synthetic PNG")
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    images = {"288x192": solid_png(288, 192),
              "640x480": args.jpeg.read_bytes() if args.jpeg else solid_png(640, 480),
              "1920x1080": solid_png(1920, 1080)}
    times = {}
    refs = {}
    for threads in args.threads:
        start = perf_counter()
        with Vision(args.model, args.projector, threads=threads, lib=args.lib) as encoder:
            print(f"threads={threads} init={perf_counter()-start:.3f}s", flush=True)
            for i in range(args.runs):
                for name, image in images.items():
                    start = perf_counter()
                    w, h, rows = encoder.process(image)
                    elapsed = perf_counter() - start
                    ref = refs.setdefault(name, rows.copy())
                    cosine = np.vdot(rows, ref) / (np.linalg.norm(rows) * np.linalg.norm(ref))
                    times.setdefault((name, threads), []).append(elapsed)
                    print(f"{name} tokens={w*h} threads={threads} run={i+1} seconds={elapsed:.3f} cosine={cosine:.6f}", flush=True)
    for key, values in times.items():
        print(f"{key} median={median(values):.3f}s range={min(values):.3f}-{max(values):.3f}s")


if __name__ == "__main__":
    main()
