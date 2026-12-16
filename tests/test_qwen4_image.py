"""CPU-only unit tests and opt-in native and HTTP checks."""
import base64
import http.client
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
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

    def test_chat_ui_data_image_input_flag(self):
        class _UnixHTTPConn(http.client.HTTPConnection):
            def __init__(self, sock_path):
                super().__init__("localhost", timeout=5.0)
                self._sock_path = str(sock_path)

            def connect(self):
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(self.timeout)
                s.connect(self._sock_path)
                self.sock = s

        def fetch_root(mmproj, public):
            args = SimpleNamespace(
                public_max_body_bytes=524288,
                public_max_input_chars=8192,
                public_max_total_chars=65536,
                public_max_tokens=8192,
                public_max_queue=3,
                public_get_burst=120,
                public_get_per_min=180.0,
                public_req_burst=10,
                public_req_per_min=20.0,
                public_input_chars_burst=24576,
                public_input_chars_per_min=18000.0,
                public_body_bytes_burst=524288,
                public_body_bytes_per_min=393216.0,
                public_search_per_min=0.0,
                public_search_burst=0,
                no_public_search=True,
            )
            server = SimpleNamespace(
                args=args,
                mmproj=mmproj,
                web_search_available=lambda **_kw: False,
            )
            with tempfile.TemporaryDirectory() as td:
                sock_path = Path(td) / ("pub.sock" if public else "int.sock")
                httpd, _, _ = srv.create_unix_http_server(str(sock_path), srv.make_handler(server, public=public))
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                try:
                    conn = _UnixHTTPConn(sock_path)
                    conn.request("GET", "/")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    conn.close()
                    return html
                finally:
                    httpd.shutdown()
                    httpd.server_close()

        self.assertIn('data-image-input="1"', fetch_root("mmproj.gguf", public=False))
        self.assertIn('data-image-input="0"', fetch_root(None, public=False))
        self.assertIn('data-image-input="1"', fetch_root("mmproj.gguf", public=True))
        self.assertIn('data-image-input="0"', fetch_root(None, public=True))

    def test_public_endpoint_accepts_image_and_advertises_modality(self):
        class _UnixHTTPConn(http.client.HTTPConnection):
            def __init__(self, sock_path):
                super().__init__("localhost", timeout=5.0)
                self._sock_path = str(sock_path)

            def connect(self):
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(self.timeout)
                s.connect(self._sock_path)
                self.sock = s

        def make_server(mmproj, max_body=4096):
            args = SimpleNamespace(
                name="qwen4-35b-a3b",
                public_max_body_bytes=max_body,
                public_max_input_chars=8192,
                public_max_total_chars=65536,
                public_max_tokens=8192,
                public_max_queue=3,
                public_get_burst=120,
                public_get_per_min=180.0,
                public_req_burst=10,
                public_req_per_min=20.0,
                public_input_chars_burst=24576,
                public_input_chars_per_min=18000.0,
                public_body_bytes_burst=max_body,
                public_body_bytes_per_min=393216.0,
                public_priority="auto",
                public_search_per_min=0.0,
                public_search_burst=0,
                no_public_search=True,
            )
            calls = []

            def generate(body, emit, *_args, **_kw):
                calls.append(body)
                emit("content", "ok")
                return {
                    "finish": "stop",
                    "tool_calls": [],
                    "timing": {"prompt_tokens": 12, "completion_tokens": 1},
                }

            server = SimpleNamespace(
                args=args,
                mmproj=mmproj,
                sched=srv.PriorityTurn(),
                model_info={
                    "id": "qwen4-35b-a3b",
                    "object": "model",
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                },
                web_search_available=lambda **_kw: False,
                generate=generate,
            )
            return server, calls

        def start_public(server):
            td = tempfile.TemporaryDirectory()
            self.addCleanup(td.cleanup)
            sock_path = Path(td.name) / "pub.sock"
            httpd, _, _ = srv.create_unix_http_server(str(sock_path), srv.make_handler(server, public=True))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
            return sock_path

        srv_off, _ = make_server(None)
        sock_off = start_public(srv_off)
        c = _UnixHTTPConn(sock_off)
        c.request("GET", "/v1/models")
        models_off = json.loads(c.getresponse().read())
        c.close()
        self.assertEqual(models_off["data"][0]["architecture"]["input_modalities"], ["text"])

        srv_on, calls = make_server("mmproj.gguf", max_body=4096)
        sock_on = start_public(srv_on)
        c = _UnixHTTPConn(sock_on)
        c.request("GET", "/v1/models")
        models_on = json.loads(c.getresponse().read())
        c.close()
        self.assertEqual(models_on["data"][0]["architecture"]["input_modalities"], ["text", "image"])

        big_png = solid_png(64, 64, b"\xaa\x55\x11") + b"\x00" * 4500
        img_req = {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(big_png).decode()}},
                        {"type": "text", "text": "describe"},
                    ],
                }
            ],
        }
        payload = json.dumps(img_req).encode()
        self.assertGreater(len(payload), 4096)
        c = _UnixHTTPConn(sock_on)
        c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = c.getresponse()
        body = json.loads(resp.read())
        c.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")
        self.assertEqual(len(calls), 1)

        too_big_text = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "a" * 5000}]}).encode()
        c = _UnixHTTPConn(sock_on)
        c.request("POST", "/v1/chat/completions", body=too_big_text, headers={"Content-Type": "application/json"})
        resp = c.getresponse()
        resp.read()
        c.close()
        self.assertEqual(resp.status, 413)

    def test_vision_cache_hit_coalescing_eviction_and_error_not_cached(self):
        cache = vision.VisionCache(max_entries=2, ttl_s=60.0)
        calls = 0

        def enc(raw):
            nonlocal calls
            calls += 1
            return (2, 1, np.full((2, 4), float(raw[0]), dtype=np.float32))

        res1, hit1 = cache.get_or_encode(b"\x01img", enc)
        res2, hit2 = cache.get_or_encode(b"\x01img", enc)
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertEqual(calls, 1)
        np.testing.assert_array_equal(res1[2], res2[2])

        # LRU eviction with max_entries=2: touching b"\x01img" keeps it; inserting b"\x02" then b"\x03" evicts b"\x02".
        cache.get_or_encode(b"\x02img", enc)
        cache.get_or_encode(b"\x01img", enc)
        cache.get_or_encode(b"\x03img", enc)
        self.assertEqual(calls, 3)
        _, hit_kept = cache.get_or_encode(b"\x01img", enc)
        self.assertTrue(hit_kept)
        self.assertEqual(calls, 3)

        # In-flight coalescing across two threads for the same payload.
        entered = threading.Event()
        release = threading.Event()
        barrier = threading.Barrier(2)
        co_calls = 0

        def slow_enc(_raw):
            nonlocal co_calls
            co_calls += 1
            entered.set()
            self.assertTrue(release.wait(timeout=5.0))
            return (3, 2, np.ones((6, 4), dtype=np.float32))

        results = []

        t1 = threading.Thread(target=lambda: (barrier.wait(timeout=5.0), results.append(cache.get_or_encode(b"\x04same", slow_enc))))
        t2 = threading.Thread(target=lambda: (barrier.wait(timeout=5.0), self.assertTrue(entered.wait(timeout=5.0)), results.append(cache.get_or_encode(b"\x04same", slow_enc))))
        t1.start()
        t2.start()
        self.assertTrue(entered.wait(timeout=5.0))
        threading.Event().wait(0.02)
        release.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertEqual(co_calls, 1)
        self.assertEqual(sorted(hit for _, hit in results), [False, True])

        # Errors propagate and are never cached.
        bad_calls = 0

        def fail_once(_raw):
            nonlocal bad_calls
            bad_calls += 1
            if bad_calls == 1:
                raise RuntimeError("decode boom")
            return (1, 1, np.zeros((1, 4), dtype=np.float32))

        with self.assertRaisesRegex(RuntimeError, "decode boom"):
            cache.get_or_encode(b"\x05err", fail_once)
        _, hit_after_err = cache.get_or_encode(b"\x05err", fail_once)
        self.assertFalse(hit_after_err)
        self.assertEqual(bad_calls, 2)

    def test_preencode_endpoint_caches_for_chat_completion(self):
        class _UnixHTTPConn(http.client.HTTPConnection):
            def __init__(self, sock_path):
                super().__init__("localhost", timeout=5.0)
                self._sock_path = str(sock_path)

            def connect(self):
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(self.timeout)
                s.connect(self._sock_path)
                self.sock = s

        def make_server(mmproj):
            args = SimpleNamespace(
                name="qwen4-35b-a3b",
                public_max_body_bytes=4096,
                public_max_input_chars=8192,
                public_max_total_chars=65536,
                public_max_tokens=8192,
                public_max_queue=3,
                public_get_burst=120,
                public_get_per_min=180.0,
                public_req_burst=10,
                public_req_per_min=20.0,
                public_input_chars_burst=24576,
                public_input_chars_per_min=18000.0,
                public_body_bytes_burst=4096,
                public_body_bytes_per_min=393216.0,
                public_priority="auto",
                public_search_per_min=0.0,
                public_search_burst=0,
                no_public_search=True,
            )
            vision_enc = Mock()
            vision_enc.process.return_value = (9, 6, np.zeros((54, 2048), dtype=np.float32))
            server = SimpleNamespace(
                args=args,
                mmproj=mmproj,
                vision=vision_enc,
                vision_cache=vision.VisionCache() if mmproj else None,
                sched=srv.PriorityTurn(),
                model_info={
                    "id": "qwen4-35b-a3b",
                    "object": "model",
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                },
                web_search_available=lambda **_kw: False,
            )
            server.encode_image_with_status = srv.Server.encode_image_with_status.__get__(server, srv.Server)

            def generate(body, emit, *_args, **_kw):
                raw = vision.extract_image(body, server.mmproj)
                if raw is not None:
                    server.encode_image_with_status(raw)
                emit("content", "cached-ok")
                return {
                    "finish": "stop",
                    "tool_calls": [],
                    "timing": {"prompt_tokens": 12, "completion_tokens": 1},
                }

            server.generate = generate
            return server, vision_enc

        for public in (False, True):
            server, vision_enc = make_server("mmproj.gguf")
            with tempfile.TemporaryDirectory() as td:
                sock_path = Path(td) / "srv.sock"
                httpd, _, _ = srv.create_unix_http_server(str(sock_path), srv.make_handler(server, public=public))
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                try:
                    png = solid_png(288, 192, b"\xff\0\0")
                    uri = "data:image/png;base64," + base64.b64encode(png).decode()

                    c = _UnixHTTPConn(sock_path)
                    c.request("POST", "/v1/vision/preencode", json.dumps({"image_url": uri}), {"Content-Type": "application/json"})
                    r1 = c.getresponse()
                    d1 = json.loads(r1.read())
                    c.close()
                    self.assertEqual(r1.status, 200)
                    self.assertFalse(d1["cached"])
                    self.assertEqual(d1["grid"], [9, 6])
                    self.assertEqual(d1["tokens"], 54)
                    self.assertEqual(vision_enc.process.call_count, 1)

                    c = _UnixHTTPConn(sock_path)
                    c.request("POST", "/v1/vision/preencode", json.dumps({"image_url": uri}), {"Content-Type": "application/json"})
                    r2 = c.getresponse()
                    d2 = json.loads(r2.read())
                    c.close()
                    self.assertEqual(r2.status, 200)
                    self.assertTrue(d2["cached"])
                    self.assertEqual(vision_enc.process.call_count, 1)

                    chat_body = {
                        "model": "qwen4-35b-a3b",
                        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "color?"}]}],
                    }
                    c = _UnixHTTPConn(sock_path)
                    c.request("POST", "/v1/chat/completions", json.dumps(chat_body), {"Content-Type": "application/json"})
                    r3 = c.getresponse()
                    d3 = json.loads(r3.read())
                    c.close()
                    self.assertEqual(r3.status, 200)
                    self.assertEqual(d3["choices"][0]["message"]["content"], "cached-ok")
                    self.assertEqual(vision_enc.process.call_count, 1)
                finally:
                    httpd.shutdown()
                    httpd.server_close()

        server_off, _ = make_server(None)
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "off.sock"
            httpd, _, _ = srv.create_unix_http_server(str(sock_path), srv.make_handler(server_off, public=False))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                uri = "data:image/png;base64," + base64.b64encode(solid_png(32, 32, b"\0\0\0")).decode()
                c = _UnixHTTPConn(sock_path)
                c.request("POST", "/v1/vision/preencode", json.dumps({"image_url": uri}), {"Content-Type": "application/json"})
                r = c.getresponse()
                r.read()
                c.close()
                self.assertEqual(r.status, 400)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_multi_image_extract_and_expand(self):
        img1 = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xfffirst").decode()
        img2 = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nsecond").decode()
        body = {
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img1}}, {"type": "text", "text": "one"}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img2}}, {"type": "text", "text": "two"}]},
            ]
        }
        got = vision.extract_images(body, True)
        self.assertEqual(got, [b"\xff\xd8\xfffirst", b"\x89PNG\r\n\x1a\nsecond"])

        with self.assertRaises(ValueError):
            vision.extract_images(body, True, max_images=1)
        bad_role = {"messages": [{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": img1}}]}]}
        with self.assertRaises(ValueError):
            vision.extract_images(bad_role, True)

        self.assertEqual(vision.MAX_IMAGES_PER_REQUEST, 16)
        self.assertGreaterEqual(vision.VisionCache().max_entries, 16)
        sixteen_imgs = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img1}}] * 16}]}
        self.assertEqual(len(vision.extract_images(sixteen_imgs, True)), 16)
        seventeen_imgs = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img1}}] * 17}]}
        with self.assertRaises(ValueError):
            vision.extract_images(seventeen_imgs, True)

        toks, spans = vision.expand_images([1, 7, 2, 7, 3, 4], 7, [(2, 2), (3, 1)], 50)
        self.assertEqual(toks, [1, 7, 7, 7, 7, 2, 7, 7, 7, 3, 4])
        self.assertEqual(spans, [(1, 2, 2), (6, 3, 1)])
        with self.assertRaises(ValueError):
            vision.expand_images([1, 7, 2], 7, [(2, 2), (3, 1)], 50)

    def test_multimodal_lcp_and_incremental_kv_cache(self):
        # lcp_mm matches shared image spans and stops at differing hashes or split spans.
        self.assertEqual(srv.Engine.lcp_mm([1, 7, 7, 2, 3], [(1, 2, 1, b"A")], [1, 7, 7, 2, 4], [(1, 2, 1, b"A")]), 4)
        self.assertEqual(srv.Engine.lcp_mm([1, 7, 7, 2, 3], [(1, 2, 1, b"A")], [1, 7, 7, 2, 4], [(1, 2, 1, b"B")]), 1)
        self.assertEqual(srv.Engine.lcp_mm([1, 7, 7, 2], [(1, 2, 1, b"A")], [1, 7, 8], []), 1)

        eng = srv.Engine.__new__(srv.Engine)
        eng.h, eng.lp, eng.n_ctx = 1, None, 10000
        eng.has_multi_image = True
        eng.STASH_MIN, eng.STASH_MAX = 10, 2
        eng.stash_bpt, eng.stash_budget = 64, 1024 * 1024
        eng.tokens, eng.image_spans, eng.prompt_len, eng.stash = [], [], 0, None
        snaps = {srv.Engine.SNAP_ZERO: 0}
        stashes = {}
        prefill_text_calls = []
        prefill_img_calls = []

        def fake_save(_h, sid, pos):
            snaps[sid] = pos
            return 0

        def fake_restore(_h, sid):
            if sid in stashes:
                return stashes[sid]
            return snaps.get(sid, -1)

        def fake_stash(_h, src, dst):
            stashes[dst] = snaps[src]
            return 0

        def fake_drop(_h, sid):
            snaps.pop(sid, None)
            stashes.pop(sid, None)
            return 0

        def fake_prefill(_h, arr, n, pos0, _lp):
            prefill_text_calls.append((pos0, [arr[i] for i in range(n)]))
            return 0

        def fake_prefill_images(_h, arr, n, pos0, starts, widths, heights, n_img, _data, _lp):
            spans = [(starts[i], widths[i], heights[i]) for i in range(n_img)]
            prefill_img_calls.append((pos0, n, spans))
            return 0

        lib = Mock()
        lib.ink_save.side_effect = fake_save
        lib.ink_restore.side_effect = fake_restore
        lib.ink_stash.side_effect = fake_stash
        lib.ink_drop.side_effect = fake_drop
        lib.ink_prefill.side_effect = fake_prefill
        lib.ink_prefill_images.side_effect = fake_prefill_images
        eng.lib = lib

        rows_a = np.ones((4, 8), dtype=np.float32)
        rows_b = np.full((4, 8), 2.0, dtype=np.float32)

        # Turn 1: system [10, 11, 12] + image A [7]*4 + Q1 [20, 21, 22, 23, 24]
        t1 = [10, 11, 12, 7, 7, 7, 7, 20, 21, 22, 23, 24]
        p1 = eng.load_prompt(t1, images=[(3, 2, 2, b"imgA", rows_a)])
        self.assertEqual(p1, len(t1))
        self.assertEqual(prefill_img_calls[-1], (0, len(t1), [(3, 2, 2)]))

        # Turn 2 (text follow-up after answer [30, 31] + Q2 [40, 41]): reuses all of Turn 1 + image A!
        eng.tokens.extend([30, 31])
        t2 = t1 + [30, 31, 40, 41]
        p2 = eng.load_prompt(t2, images=[(3, 2, 2, b"imgA", rows_a)])
        self.assertEqual(p2, 2)
        self.assertEqual(prefill_text_calls[-1], (14, [40, 41]))

        # Unrelated text chat >= STASH_MIN: stashes multimodal Turn 2!
        txt_chat = list(range(100, 116))
        eng.load_prompt(txt_chat)
        self.assertEqual(len(eng.stash), 1)
        self.assertEqual(eng.stash[0][2], [(3, 2, 2, b"imgA")])

        # Different image B with same pad positions: restores system prefix mismatch safely, never hits Image A's KV!
        t_other = [10, 11, 12, 7, 7, 7, 7, 20, 21, 22, 23, 24]
        p_other = eng.load_prompt(t_other, images=[(3, 2, 2, b"imgB", rows_b)])
        self.assertEqual(p_other, len(t_other))
        self.assertEqual(prefill_img_calls[-1], (0, len(t_other), [(3, 2, 2)]))

        # Return to Image A + Q3 + Image B at end: restores stashed Image A conversation and prefills ONLY Image B suffix!
        t3 = t2 + [42, 43, 7, 7, 7, 7, 50, 51, 52, 53]
        img_a_calls_before = len(prefill_img_calls)
        p3 = eng.load_prompt(t3, images=[(3, 2, 2, b"imgA", rows_a), (18, 2, 2, b"imgB", rows_b)])
        self.assertEqual(p3, len(t3) - len(t2))
        self.assertEqual(len(prefill_img_calls), img_a_calls_before + 1)
        self.assertEqual(prefill_img_calls[-1], (len(t2), len(t3) - len(t2), [(18, 2, 2)]))

    def test_chat_html_image_wiring(self):
        html = (Path(__file__).resolve().parents[1] / "server" / "chat.html").read_text("utf-8")
        for marker in (
            "dataset.imageInput",
            'id="btn-image"',
            'id="cfg-image-file"',
            'id="img-preview"',
            'id="img-preview-status"',
            'id="img-lightbox"',
            '"image_url"',
            "/v1/vision/preencode",
            "startImagePreencode",
            "estimateImageEncodeSec",
            "img-chip-bar",
            "pendingImages",
            "MAX_CHAT_IMAGES",
            "const MAX_CHAT_IMAGES = 16;",
            "Processing...",
            "Processing image...",
            "stripVolatileForStorage",
            "sanitizeImageMeta",
            'addEventListener("paste"',
            'addEventListener("drop"',
        ):
            self.assertIn(marker, html)

    def test_vision_cache_peek_and_gpu_vision_wrapper(self):
        cache = vision.VisionCache(max_entries=2, ttl_s=0.05)
        self.assertIsNone(cache.peek(b"\x01miss"))
        self.assertEqual(cache._inflight, {})

        rows = np.ones((4, 2048), dtype=np.float32)
        gv = vision.GpuVision(lambda raw: (2, 2, rows))
        self.assertTrue(gv.uses_gpu)
        with self.assertRaises(ValueError):
            gv.process(b"not-an-image")
        w, h, out = gv.process(solid_png(64, 64, b"\x01\x02\x03"))
        self.assertEqual((w, h), (2, 2))
        self.assertEqual(out.shape, (4, 2048))

        _, hit1 = cache.get_or_encode(b"\x02png", lambda _r: (w, h, out))
        self.assertFalse(hit1)
        peeked = cache.peek(b"\x02png")
        self.assertIsNotNone(peeked)
        self.assertEqual(peeked[:2], (2, 2))
        with patch.object(vision.time, "monotonic", return_value=time.monotonic() + 5.0):
            self.assertIsNone(cache.peek(b"\x02png"))

    def test_gpu_preencode_uses_scheduler_only_on_miss(self):
        class _UnixHTTPConn(http.client.HTTPConnection):
            def __init__(self, sock_path):
                super().__init__("localhost", timeout=5.0)
                self._sock_path = str(sock_path)

            def connect(self):
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(self.timeout)
                s.connect(self._sock_path)
                self.sock = s

        calls = []
        sched = srv.PriorityTurn()
        orig_acquire = sched.acquire
        orig_release = sched.release
        acq_count = 0
        rel_count = 0

        def spy_acquire(prio, gone_fn, **kw):
            nonlocal acq_count
            acq_count += 1
            return orig_acquire(prio, gone_fn, **kw)

        def spy_release(ticket):
            nonlocal rel_count
            rel_count += 1
            return orig_release(ticket)

        sched.acquire = spy_acquire
        sched.release = spy_release

        def fake_encode(raw):
            calls.append(len(raw))
            return (9, 6, np.zeros((54, 2048), dtype=np.float32))

        args = SimpleNamespace(
            name="qwen4-35b-a3b",
            public_max_body_bytes=4096,
            public_max_input_chars=8192,
            public_max_total_chars=65536,
            public_max_tokens=8192,
            public_max_queue=3,
            public_get_burst=120,
            public_get_per_min=180.0,
            public_req_burst=10,
            public_req_per_min=20.0,
            public_input_chars_burst=24576,
            public_input_chars_per_min=18000.0,
            public_body_bytes_burst=4096,
            public_body_bytes_per_min=393216.0,
            public_priority="auto",
            public_search_per_min=0.0,
            public_search_burst=0,
            no_public_search=True,
        )
        server = SimpleNamespace(
            args=args,
            mmproj="mmproj.gguf",
            vision=vision.GpuVision(fake_encode),
            vision_cache=vision.VisionCache(),
            sched=sched,
            model_info={
                "id": "qwen4-35b-a3b",
                "object": "model",
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            },
            web_search_available=lambda **_kw: False,
        )
        server.encode_image_with_status = srv.Server.encode_image_with_status.__get__(server, srv.Server)

        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "gpu.sock"
            httpd, _, _ = srv.create_unix_http_server(str(sock_path), srv.make_handler(server, public=False))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                uri = "data:image/png;base64," + base64.b64encode(solid_png(288, 192, b"\xff\0\0")).decode()

                # Miss acquires and releases GPU scheduler.
                c = _UnixHTTPConn(sock_path)
                c.request("POST", "/v1/vision/preencode", json.dumps({"image_url": uri}), {"Content-Type": "application/json"})
                r1 = c.getresponse()
                d1 = json.loads(r1.read())
                c.close()
                self.assertEqual(r1.status, 200)
                self.assertFalse(d1["cached"])
                self.assertEqual((acq_count, rel_count, len(calls)), (1, 1, 1))

                # Cache hit via peek() skips GPU scheduler completely.
                c = _UnixHTTPConn(sock_path)
                c.request("POST", "/v1/vision/preencode", json.dumps({"image_url": uri}), {"Content-Type": "application/json"})
                r2 = c.getresponse()
                d2 = json.loads(r2.read())
                c.close()
                self.assertEqual(r2.status, 200)
                self.assertTrue(d2["cached"])
                self.assertEqual((acq_count, rel_count, len(calls)), (1, 1, 1))
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_server_prefers_gpu_vision_and_cpu_fallback(self):
        tok_mock = Mock()
        tok_mock.token_to_id.side_effect = lambda s: {"<|im_end|>": 1, "<|image_pad|>": 248056, "<|endoftext|>": 2}.get(s)

        def fake_gguf_meta(path, keys):
            if str(path).endswith("mmproj.gguf"):
                return {
                    "general.name": "Qwen4-35B-A3B",
                    "clip.vision.projection_dim": 2048,
                    "clip.projector_type": "qwen3vl_merger",
                    "clip.vision.is_deepstack_layers": [False],
                }
            return {
                "qwen4exp.ple.image_token_id": 248056,
                "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
            }

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            lib_path = tdp / "libinkling.so"
            lib_path.write_bytes(b"")
            mm_path = tdp / "mmproj.gguf"
            mm_path.write_bytes(b"")
            vis_lib = tdp / "libqwen4_vision.so"

            eng = Mock()
            eng.has_gpu_vision = True
            eng.lib = SimpleNamespace(ink_prefill_image=True)
            eng.chunk = 1024
            eng.n_ctx = 8192
            eng.n_vocab = 248320

            args = SimpleNamespace(
                model=str(tdp / "model.gguf"),
                lib=str(lib_path),
                mmproj=str(mm_path),
                assets=str(tdp),
                name="qwen4-35b-a3b",
                n_ctx=8192,
                chunk=1024,
                kv_bits=4,
                stash_ram_gb=1,
                spec_dspark=None,
                spec_dflash2=None,
                no_spec_dflash2=True,
                spec_copy=False,
                tavily_key_file=None,
            )

            with patch.object(srv, "gguf_arch", return_value="qwen4exp"), \
                 patch.object(srv, "gguf_meta", side_effect=fake_gguf_meta), \
                 patch.object(srv, "load_template_qwen4", return_value=Mock()), \
                 patch.object(srv.Tokenizer, "from_file", return_value=tok_mock), \
                 patch.object(srv, "Engine", return_value=eng):
                # Default: GPU vision selected without requiring libqwen4_vision.so.
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("ARCANGEL_VISION_CPU", None)
                    s_gpu = srv.Server(args)
                eng.load_vision.assert_called_once_with(str(mm_path))
                self.assertIsInstance(s_gpu.vision, vision.GpuVision)
                self.assertTrue(s_gpu.vision.uses_gpu)

                # ARCANGEL_VISION_CPU=1 falls back to CPU libqwen4_vision.so.
                vis_lib.write_bytes(b"")
                cpu_inst = Mock()
                with patch.dict(os.environ, {"ARCANGEL_VISION_CPU": "1"}), \
                     patch.object(vision, "Vision", return_value=cpu_inst) as v_cls:
                    s_cpu = srv.Server(args)
                v_cls.assert_called_once_with(args.model, str(mm_path), lib=vis_lib)
                self.assertIs(s_cpu.vision, cpu_inst)
