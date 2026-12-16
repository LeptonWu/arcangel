"""CPU-only unit tests and opt-in native and HTTP checks."""
import base64
import json
import os
import struct
import sys
import unittest
import urllib.request
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import inkling_server as srv
import qwen4_image as vision


def request(data=b"\xff\xd8\xfftest"):
    uri = "data:image/jpeg;base64," + base64.b64encode(data).decode()
    image = {"type": "image_url", "image_url": {"url": uri}}
    return {"messages": [{"role": "user", "content": [image, {"type": "text", "text": "describe"}]}]}


def solid_png(width, height, pixel):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + pixel * width) * height)) + chunk(b"IEND", b""))


class ImageTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("QWEN4_IMAGE_MODEL") and os.getenv("QWEN4_IMAGE_PROJECTOR"),
                         "requires a Qwen4 vocabulary and F16 projector")
    def test_native_reuse(self):
        red = solid_png(288, 192, b"\xff\0\0")
        with vision.Vision(os.environ["QWEN4_IMAGE_MODEL"], os.environ["QWEN4_IMAGE_PROJECTOR"]) as encoder:
            w, h, first = encoder.process(red)
            saved = first.copy()
            with self.assertRaises(RuntimeError):
                encoder.process(b"\xff\xd8\xfftruncated")
            w2, h2, second = encoder.process(solid_png(192, 192, b"\0\0\xff"))
            self.assertNotEqual((w, h), (w2, h2))
            self.assertEqual(second.shape, (w2 * h2, 2048))
            np.testing.assert_array_equal(first, saved)
            np.testing.assert_allclose(encoder.process(red)[2], saved, atol=1e-5, rtol=1e-5)


    @unittest.skipUnless(os.getenv("QWEN4_IMAGE_ENDPOINT"), "requires a local --mmproj server")
    def test_image_answers(self):
        """Exercise the full private chat endpoint with identical token sequences."""
        for expected, pixel in [("red", b"\xff\0\0"), ("blue", b"\0\0\xff"), ("red", b"\xff\0\0")]:
            png = solid_png(288, 192, pixel)
            uri = "data:image/png;base64," + base64.b64encode(png).decode()
            parts = [{"type": "image_url", "image_url": {"url": uri}},
                     {"type": "text", "text": "What color is the image? Reply with a single color word."}]
            body = dict(messages=[dict(role="user", content=parts)], model="qwen4-35b-a3b",
                        temperature=0, reasoning_effort="off", max_tokens=10)
            req = urllib.request.Request(os.environ["QWEN4_IMAGE_ENDPOINT"], json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=240) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
            self.assertEqual(answer.lower().strip(" .\n"), expected)

    def test_local_only(self):
        self.assertIsNone(vision.extract_image({"messages": [{"content": "hello"}]}, False))
        self.assertEqual(vision.extract_image(request(), True), b"\xff\xd8\xfftest")
        with self.assertRaises(ValueError):
            vision.extract_image(request(), False)
        for url in ["http://localhost/image", "data:image/png;base64,?", "data:image/jpeg;base64,YQ=="]:
            body = request()
            body["messages"][0]["content"][0]["image_url"]["url"] = url
            with self.assertRaises(ValueError):
                vision.extract_image(body, True)
        body = request()
        body["messages"] *= 2
        with self.assertRaises(ValueError):
            vision.extract_image(body, True)

    def test_pad_expansion(self):
        self.assertEqual(vision.expand([1, 7, 2], 7, 2, 2, 7), ([1, 7, 7, 7, 7, 2], 1))
        for tokens in ([1], [7, 7], [1, 7, 2]):
            with self.assertRaises(ValueError):
                vision.expand(tokens, 7, 2, 2, 6)

    def test_vision_reuses_handle_and_preserves_results(self):
        lib = Mock()
        lib.ink_vision_init.return_value = 123
        image = b"\xff\xd8\xfftest\0test"

        def process(handle, data, length, rows, capacity, width, height):
            self.assertEqual((handle, data, length, capacity), (123, image, len(image), rows.size))
            width._obj.value, height._obj.value = 2, 1
            rows[:2] = lib.ink_vision_process.call_count
            return 0

        lib.ink_vision_process.side_effect = process
        with patch.object(vision.ctypes, "CDLL", return_value=lib):
            with vision.Vision("model", "proj", threads=8) as encoder:
                w, h, first = encoder.process(image)
                _, _, second = encoder.process(image)
                self.assertEqual((w, h, first.shape), (2, 1, (2, 2048)))
                self.assertTrue((first == 1).all() and (second == 2).all())
                with self.assertRaises(ValueError):
                    encoder.process(b"invalid")
            encoder.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                encoder.process(image)
        lib.ink_vision_init.assert_called_once_with(b"model", b"proj", 8)
        lib.ink_vision_free.assert_called_once_with(123)

    def test_vision_errors(self):
        lib = Mock()
        lib.ink_vision_init.return_value = None
        lib.ink_vision_error.return_value = b"bad projector"
        with patch.object(vision.ctypes, "CDLL", return_value=lib):
            with self.assertRaisesRegex(RuntimeError, "bad projector"):
                vision.Vision("model", "proj")
            lib.ink_vision_free.assert_not_called()
            lib.ink_vision_init.return_value = 1
            lib.ink_vision_process.return_value = -1
            lib.ink_vision_error.return_value = b"bad image"
            with vision.Vision("model", "proj") as encoder:
                with self.assertRaisesRegex(RuntimeError, "bad image"):
                    encoder.process(b"\xff\xd8\xfftest")
                lib.ink_vision_process.return_value = 0
                with self.assertRaisesRegex(ValueError, "shape"):
                    encoder.process(b"\xff\xd8\xfftest")
            lib.ink_vision_free.assert_called_once_with(1)

    def test_cache_cleanup_after_failure(self):
        server = srv.Server.__new__(srv.Server)
        server.mmproj, server.vision = "proj", Mock()
        server.args = SimpleNamespace(model="model")
        server.eng = Mock()
        server._generate = Mock(side_effect=RuntimeError("prefill failed"))
        server.vision.process.return_value = (2, 1, None)
        with self.assertRaisesRegex(RuntimeError, "prefill failed"):
            server.generate(request(), None)
        server.eng.clear_image_prompt.assert_called_once()

    def test_equal_pad_ids_are_never_a_cache_hit(self):
        eng = srv.Engine.__new__(srv.Engine)
        eng.lib, eng.h, eng.lp = Mock(), 1, None
        eng.lib.ink_restore.return_value = 0
        eng.lib.ink_prefill_image.return_value = 0
        eng.tokens, eng.prompt_len, eng.stash = [], 0, []
        for pixel in (0, 1):
            eng.load_image_prompt([7, 7], 0, 2, 1, np.full((2, 2048), pixel, dtype=np.float32))
        eng.clear_image_prompt()
        self.assertEqual(eng.lib.ink_prefill_image.call_count, 2)
        self.assertEqual((eng.tokens, eng.prompt_len), ([], 0))
        eng.lib.ink_save.assert_not_called()
