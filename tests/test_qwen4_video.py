"""Short video ingestion, temporal encoding and chat prompt checks."""
import base64
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import inkling_server as srv
import qwen4_image as vision
import qwen4_video as video


def request(uri):
    return {"messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": uri}},
        {"type": "text", "text": "Describe the motion."}]}]}


def frame(color):
    return [color * (192 * 128)]


RED = frame(b"\xff\0\0")
BLUE = frame(b"\0\0\xff")


def pairs_for(frames):
    return video.pair_frames(192, 128, frames)


class VideoTests(unittest.TestCase):
    def test_limits_and_order(self):
        ab, aa = pairs_for(RED + BLUE + RED)
        ba, = pairs_for(BLUE + RED)
        self.assertNotEqual(vision.media_digest(ab), vision.media_digest(ba))
        self.assertTrue(aa.repeated_tail)
        self.assertEqual(aa.rgb, pairs_for(RED * 2)[0].rgb)
        self.assertEqual(16, len(pairs_for(RED * 32)))
        for invalid in ([], [RED[0][:-1]], RED * (2 * video.MAX_GROUPS + 1)):
            with self.assertRaises(ValueError):
                pairs_for(invalid)

    def test_two_samples_have_separate_times(self):
        body = request(video.PREFIX + "AAAA")
        with patch.object(video, "decode", return_value=pairs_for(RED + BLUE)):
            clip = video.find_media(body, True)[0]
            pairs = video.decode_pairs(clip[2])
            expanded = video.with_timestamps(body, clip, [p.midpoint for p in pairs])
        self.assertEqual([p.rgb for p in pairs], [RED[0] * 2, BLUE[0] * 2])
        parts = expanded["messages"][0]["content"]
        self.assertEqual([parts[0]["text"], parts[2]["text"]], ["<0.0 seconds>", "<0.5 seconds>"])

    def test_user_only(self):
        body = request(video.PREFIX + "AAAA")
        with self.assertRaises(ValueError):
            video.find_media(body, False)
        with self.assertRaises(ValueError):
            video.find_media(request("https://example.com/test.mp4"), True)
        with self.assertRaises(ValueError):
            video.decode(video.PREFIX + "AAAA")
        msg = body["messages"][0]
        msg["role"] = "assistant"
        with self.assertRaises(ValueError):
            video.find_media(body, True)
        msg["role"] = "user"
        for part in ({"type": "image_url"}, {"type": "audio"}, {"type": "input_audio"}):
            with self.assertRaises(ValueError):
                video.find_media({"messages": [msg, dict(msg, content=[part])]}, True)

    @unittest.skipUnless(shutil.which("ffmpeg") and video.DEFAULT_LIB.exists(), "requires decoder and FFmpeg fixture generator")
    def test_real_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            for seconds in (2, 17):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                                f"testsrc2=s=320x180:r=10:d={seconds}", "-c:v", "mpeg4", str(path)], check=True)
                uri = video.PREFIX + base64.b64encode(path.read_bytes()).decode()
                if seconds > 16:
                    pairs = video.decode(uri, budget=32768)
                    self.assertEqual(len(pairs), 17)
                    self.assertEqual(pairs[0].midpoint, 0.25)
                    self.assertEqual(pairs[-1].midpoint, 16.25)
                    small = video.decode(uri, budget=512)
                    self.assertEqual(len(small), 4)
                    self.assertLessEqual(sum(p.width * p.height // 1024 for p in small), 512)
                else:
                    progress = []
                    with patch.dict(os.environ, {"PATH": ""}), patch("subprocess.Popen", side_effect=AssertionError):
                        pairs = video.decode(uri, progress=progress.append)
                    self.assertEqual(progress, [1, 2, 3, 4])
                    progress.clear()
                    with self.assertRaisesRegex(ValueError, "cancelled"):
                        video.decode(uri, gone=lambda: len(progress) == 2, progress=progress.append)
                    self.assertEqual(progress, [1, 2])
                    with self.assertRaisesRegex(RuntimeError, "callback"):
                        video.decode(uri, progress=Mock(side_effect=RuntimeError("callback")))
                    with self.assertRaises(ValueError):
                        video.decode(video.PREFIX + base64.b64encode(path.read_bytes()[:32]).decode())
                    self.assertEqual(pairs, video.decode(uri))
                    self.assertEqual(pairs, list(video.stream_pairs(uri)))
                    self.assertEqual([(320, 192)] * 2, [(p.width, p.height) for p in pairs])
                    self.assertNotEqual(pairs[0].rgb, pairs[1].rgb)

    @unittest.skipUnless(shutil.which("ffmpeg") and video.DEFAULT_LIB.exists(), "requires native video")
    def test_long_clip_and_grid_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "indexed.mp4"
            for seconds in (3600, 3601):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                                f"color=red:s=160x96:r=1:d={seconds}", "-vf",
                                "drawbox=w=iw:h=ih:c=blue:t=fill:enable='gte(t,1800)'",
                                "-g", "10", "-c:v", "mpeg4", str(path)], check=True)
                uri = video.PREFIX + base64.b64encode(path.read_bytes()).decode()
                if seconds > 3600:
                    with self.assertRaisesRegex(ValueError, "one hour"):
                        video.decode(uri)
                else:
                    pairs = video.decode(uri, budget=32768)
                    self.assertEqual(len(pairs), 256)
                    self.assertEqual([p.rgb[0] > p.rgb[2] for p in pairs], [True] * 128 + [False] * 128)
                    self.assertGreater(pairs[-1].midpoint, 3500)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                            "color=red:s=3840x2160:r=1:d=1", "-c:v", "mpeg4", str(path)], check=True)
            pair, = video.decode(video.PREFIX + base64.b64encode(path.read_bytes()).decode())
            self.assertEqual((pair.width, pair.height), (1344, 768))

    @unittest.skipUnless(shutil.which("ffmpeg") and video.DEFAULT_LIB.exists(), "requires native video")
    def test_adaptive_token_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grid.mp4"
            for seconds, count in ((5, 5), (32, 32), (120, 62)):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                                f"color=red:s=1024x1024:r=2:d={seconds}", "-c:v", "mpeg4", str(path)], check=True)
                uri = video.PREFIX + base64.b64encode(path.read_bytes()).decode()
                pairs = video.decode(uri, budget=32768)
                self.assertEqual(len(pairs), count)
                tokens = sum(p.width * p.height // 1024 for p in pairs)
                self.assertLessEqual(tokens, 32768)
                if seconds <= 32:
                    self.assertEqual(tokens, seconds * 1024)
                else:
                    self.assertAlmostEqual(pairs[0].midpoint, 119.5 / 246, places=5)
                    self.assertGreater(pairs[-1].midpoint, 119)
                del pairs
                limited = video.decode(uri, budget=4096, available=2048)
                self.assertLessEqual(sum(p.width * p.height // 1024 + 16 for p in limited), 2048)

    @unittest.skipUnless(shutil.which("ffmpeg") and video.DEFAULT_LIB.exists(), "requires native video")
    def test_indexed_b_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bframes.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                            "color=red:s=160x96:r=24:d=120", "-vf",
                            "drawbox=w=iw:h=ih:c=blue:t=fill:enable='gte(t,60)'",
                            "-threads", "2", "-g", "48", "-bf", "2", "-c:v", "mpeg4", str(path)], check=True)
            uri = video.PREFIX + base64.b64encode(path.read_bytes()).decode()
            for budget, count in ((32768, 120), (2048, 16)):
                pairs = video.decode(uri, budget=budget)
                self.assertEqual(len(pairs), count)
                self.assertEqual([p.rgb[0] > p.rgb[2] for p in pairs],
                                 [True] * (count // 2) + [False] * (count // 2))

    def test_http_video_capability_and_errors(self):
        from qwen4_video_http import request as http_request, message
        server = srv.Server.__new__(srv.Server)
        server.mmproj = "model"
        server.eng = Mock(n_ctx=32768)
        server.render = Mock(return_value="prompt")
        server.tok = Mock()
        server.tok.encode.return_value.ids = [1, 2]
        server.video_enabled = True
        server.model_info = {"architecture": {}}
        server.args = SimpleNamespace(name="test")
        server.sched = srv.PriorityTurn()
        server.vision = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            for public in (False, True):
                path = Path(tmp) / "test.sock"
                httpd, _, _ = srv.create_unix_http_server(str(path), srv.make_handler(server, public=public))
                with httpd:
                    threading.Thread(target=httpd.serve_forever, daemon=True).start()
                    try:
                        self.assertIn("video", http_request(path))
                        err = http_request(path, message(video.PREFIX + "AAAA"), 400)
                        self.assertIn("MP4", err)
                    finally:
                        httpd.shutdown()
        server.vision.process.assert_not_called()

    def test_video_preencode_and_chat(self):
        from qwen4_video_http import preencode
        for public in (False, True):
            server = srv.Server.__new__(srv.Server)
            server.mmproj = "model"
            server.eng = Mock(n_ctx=32768, has_multi_image=True)
            server.render = Mock(return_value="prompt")
            server.tok = Mock()
            server.image_pad = 7
            server.tok.encode.return_value.ids = [1, 2]
            server.video_enabled = True
            server.args = SimpleNamespace(name="test")
            server.sched = srv.PriorityTurn()
            server.vision = Mock()
            server.vision_cache = vision.VisionCache()
            server.vision.process.return_value = (6, 4, np.ones((24, 2048), np.float32))
            server._generate = Mock(return_value={"timing": {}})
            uri = video.PREFIX + "AAAA"
            image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
            clip = request(uri)["messages"][0]["content"][0]
            batch = {"attachments": [image, clip], "session_id": "test"}
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "test.sock"
                httpd, _, _ = srv.create_unix_http_server(str(path), srv.make_handler(server, public=public))
                with httpd:
                    threading.Thread(target=httpd.serve_forever, daemon=True).start()
                    try:
                        preencode(path, {"video_url": "https://example.org"}, 400)
                        preencode(path, {"video_url": uri}, 400)
                        with patch.object(video, "decode", return_value=pairs_for(RED * 2 + BLUE * 2)) as decode:
                            first = preencode(path, batch)
                            self.assertEqual(first["tokens"], 72)
                            self.assertFalse(first["cached"])
                            self.assertEqual(first["attachments"][1]["groups"], 2)
                            self.assertTrue(preencode(path, batch)["cached"])
                            self.assertFalse(server._visual_sessions)
                            server._generate.assert_not_called()
                            server.tok.encode.return_value.ids = list(range(200))
                            body = dict(request(uri), session_id="test", _public_session=public)
                            body["max_tokens"] = 32
                            body["messages"][0]["content"].insert(0, image)
                            self.assertEqual(server.generate(body, None)["timing"]["visual_tokens"], 72)
                            self.assertEqual(decode.call_count, 1)
                            for part, info in zip(body["messages"][0]["content"], first["attachments"]):
                                part[part["type"]] = {"ref": info["ref"]}
                            self.assertEqual(server.generate(body, None)["timing"]["visual_tokens"], 72)
                            self.assertEqual(decode.call_count, 1)
                            self.assertEqual(server.vision.process.call_count, 3)
                            server.vision_cache._cache.clear()
                            with self.assertRaises(video.ReferenceMiss):
                                server.generate(body, None)
                            self.assertEqual(preencode(path, {"video_url": uri})["tokens"], 48)
                            self.assertEqual(decode.call_count, 2)  # different budget without the still
                    finally:
                        httpd.shutdown()

    def test_pipeline_streams_before_eof_and_joins(self):
        import ctypes
        import threading
        from contextlib import closing
        uri = video.PREFIX + base64.b64encode(b"1234ftyp").decode()
        seen = threading.Event()
        released = threading.Event()
        def native(data, size, budget, room, receive, cancel, opaque, error, error_size):
            try:
                for i in range(9):
                    frame = ctypes.create_string_buffer((RED + BLUE)[i % 2])
                    if receive(None, frame, 192, 128, i * 500000):
                        return -1
                    if i == 2 and not seen.wait(3):
                        raise AssertionError("producer waited for EOF before supplying a pair")
                return 0
            finally:
                released.set()
        with closing(video.stream_pairs(uri, native=native)) as stream:
            first = next(stream)
            self.assertFalse(released.is_set())
            seen.set()
            self.assertEqual([first, *stream], pairs_for((RED + BLUE) * 4 + RED))
        self.assertTrue(released.is_set())
        released.clear()
        with closing(video.stream_pairs(uri, native=native)) as stream:
            next(stream)
        self.assertTrue(released.is_set())
        self.assertFalse(any(t.name == "mp4-decode" for t in threading.enumerate()))

    def test_reference_scope_size_and_expiration(self):
        cache = vision.VisionCache()
        source = video.MediaRef(b"digest", video.MAX_BYTES - 1, None)
        ref = cache.issue_ref(False, "chat", source)
        body = dict(request(video.PREFIX + "AAAA"), session_id="chat")
        parts = body["messages"][0]["content"]
        parts[0]["video_url"] = {"ref": ref}
        self.assertEqual(video.find_media(body, True, cache)[0][2], source)
        for other in (dict(body, session_id="other"), dict(body, _public_session=True)):
            with self.assertRaises(video.ReferenceMiss):
                video.find_media(other, True, cache)
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}})
        with self.assertRaisesRegex(ValueError, "64 MiB"):
            video.find_media(body, True, cache)
        with patch.object(vision.time, "monotonic", return_value=float("inf")), self.assertRaises(video.ReferenceMiss):
            video.find_media(body, True, cache)

    def test_video_cache_byte_limit(self):
        cache = vision.VisionCache(max_entries=256, max_bytes=8)
        def encode(raw):
            return 1, 1, np.array([raw[0]], dtype=np.float32)
        keys = [vision.media_digest(raw) for raw in (b"a", b"b", b"c")]
        for raw in (b"a", b"b"):
            cache.get_or_encode(raw, encode)
        self.assertEqual([row[0] for row in cache.lookup_video(keys[1::-1])], keys[1::-1])
        cache.get_or_encode(b"c", encode)
        self.assertIsNone(cache.lookup_video(keys[:2]))
        self.assertIsNotNone(cache.lookup_video([keys[0], keys[2]]))

    def test_shared_byte_limit(self):
        self.assertEqual(video.MAX_BYTES, 64 * 1024 * 1024)
        body = request(video.PREFIX + "AAAA")
        with patch.object(video, "MAX_BYTES", 4):
            self.assertEqual(len(video.find_media(body, True)), 1)
        with patch.object(video, "MAX_BYTES", 3), self.assertRaisesRegex(ValueError, "64 MiB"):
            video.find_media(body, True)
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        history = {"messages": [{"role": "user", "content": [image]}] * 2}
        with patch.object(video, "MAX_BYTES", 17):
            self.assertEqual(len(vision.extract_images(history, True)), 2)
        with patch.object(video, "MAX_BYTES", 16), self.assertRaisesRegex(ValueError, "64 MiB"):
            vision.extract_images(history, True)

    def test_mixed_limits(self):
        body = request(video.PREFIX + "AAAA")
        parts = body["messages"][0]["content"]
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}})
        with patch.object(video, "MAX_BYTES", 5):
            self.assertEqual(len(video.find_media(body, True)), 2)
        with patch.object(video, "MAX_BYTES", 4), self.assertRaisesRegex(ValueError, "64 MiB"):
            video.find_media(body, True)
        parts.extend([parts[0]] * 13)
        self.assertEqual(len(video.find_media(body, True)), 15)
        parts.append(parts[0])
        with self.assertRaisesRegex(ValueError, "15"):
            video.find_media(body, True)

    def test_visual_accounting_and_retry(self):
        server = srv.Server.__new__(srv.Server)
        server.mmproj = "model"
        server.eng = Mock(has_multi_image=True, n_ctx=131072)
        server.render = Mock(return_value="prompt")
        server.image_pad = 7
        server.tok = Mock()
        server.tok.encode.return_value.ids = [1, 2]
        server.args = SimpleNamespace()
        server.vision = Mock()
        server.vision.process.return_value = (6, 4, np.empty(1))
        server._generate = Mock(side_effect=lambda *a, **kw: {"timing": {}})
        body = dict(request(video.PREFIX + "AAAA"), session_id="first")
        parts = body["messages"][0]["content"]
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        parts.append(image)
        with patch.object(video, "decode", return_value=pairs_for(RED * 4)) as decode:
            for _ in range(2):
                timing = server.generate(body, None)["timing"]
                self.assertEqual(timing["visual_tokens"], 72)
                self.assertEqual(timing["image_tokens"], 24)
                self.assertEqual(timing["video_tokens"], 48)
                self.assertEqual(decode.call_args.kwargs["budget"], 98304 - 24)
            parts.append(dict(image, attachment_id="new"))
            server._generate.side_effect = RuntimeError("failed prefill")
            with self.assertRaises(RuntimeError):
                server.generate(body, None)
            server._generate.side_effect = lambda *a, **kw: {"timing": {}}
            text = dict(body, messages=[{"role": "user", "content": "hello"}])
            self.assertEqual(server.generate(text, None)["timing"]["visual_tokens"], 72)
            self.assertEqual(server.generate(body, None)["timing"]["visual_tokens"], 96)

    def test_session_limit(self):
        server = srv.Server.__new__(srv.Server)
        server.mmproj = "model"
        server.eng = Mock(has_multi_image=True, n_ctx=131072)
        server.render = Mock(return_value="prompt")
        server.tok = Mock()
        server.tok.encode.return_value.ids = [1, 2]
        server.args = SimpleNamespace()
        server.vision_cache = vision.VisionCache()
        server.vision = Mock()
        server.vision.process.return_value = (32, 32, np.empty(1))
        server._generate = Mock(side_effect=lambda *a, **kw: {"timing": {}})
        body = dict(request(video.PREFIX + "AAAA"), session_id="first")
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        with patch.object(video, "decode", return_value=pairs_for(RED * 192)) as decode:
            self.assertEqual(server.generate(body, None)["timing"]["visual_tokens"], 98304)
            self.assertEqual(decode.call_args.kwargs["budget"], 98304)
            body["messages"].append({"role": "user", "content": "Explain"})
            self.assertEqual(server.generate(body, None)["timing"]["video_tokens"], 98304)
            self.assertEqual(decode.call_count, 1)
            for part in (image, body["messages"][0]["content"][0]):
                with self.assertRaisesRegex(ValueError, "96K"):
                    server.generate(dict(body, messages=body["messages"] + [{"role": "user", "content": [part]}]), None)
            other = dict(body, messages=[{"role": "user", "content": [image]}])
            with self.assertRaisesRegex(ValueError, "96K"):
                server.generate(other, None)
            self.assertEqual(server.generate(dict(other, session_id="new"), None)["timing"]["visual_tokens"], 1024)
            self.assertEqual(server.generate(dict(body, messages=body["messages"][1:]), None)["timing"]["visual_tokens"], 98304)

    def test_generate(self):
        body = request(video.PREFIX + "AAAA")
        server = srv.Server.__new__(srv.Server)
        server.mmproj = "model"
        server.eng = Mock(has_multi_image=True, n_ctx=32768)
        server.render = Mock(return_value="prompt")
        server.tok = Mock()
        server.tok.encode.return_value.ids = [1, 2]
        server.args = SimpleNamespace(video_token_budget=32768)
        server.vision_cache = vision.VisionCache()
        server.vision = Mock()
        server.vision.process.return_value = (6, 4, np.ones((24, 2048), np.float32))
        server._generate = Mock(return_value={"timing": {}})
        with patch.object(video, "decode", return_value=pairs_for(RED + BLUE + RED)) as decode:
            server.generate(body, None)
            server.generate(body, None)
            self.assertEqual(decode.call_count, 1)
            server.generate(dict(body, video_token_budget=4096), None)
            self.assertEqual(decode.call_count, 2)
            self.assertEqual(decode.call_args.kwargs["budget"], 4096)
            server.generate(request(video.PREFIX + "BBBB"), None)
            self.assertEqual(decode.call_count, 3)
        for invalid in (True, 0, 32769, "4096", 256.5):
            with self.assertRaises(video.VideoInputError):
                server.generate(dict(body, video_token_budget=invalid), None)
        with self.assertRaises(video.VideoInputError):
            server.generate(dict(body, max_tokens=32768), None)
        self.assertEqual(server.vision.process.call_count, 2)
        self.assertTrue(server._generate.call_args.kwargs["media_pads"])
        parts = server._generate.call_args.args[0]["messages"][0]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "video", "text", "video", "text"])
        self.assertEqual(parts[0]["text"], "<0.25 seconds>")
        self.assertEqual(parts[2]["text"], "<1.0 seconds>")
        self.assertEqual(body, request(video.PREFIX + "AAAA"))

    @unittest.skipUnless(os.getenv("QWEN4_IMAGE_MODEL") and os.getenv("QWEN4_IMAGE_PROJECTOR"),
                         "requires vocabulary and F16 projector")
    def test_native_pairs(self):
        from test_qwen4_image import solid_png
        with vision.Vision(os.environ["QWEN4_IMAGE_MODEL"], os.environ["QWEN4_IMAGE_PROJECTOR"],
                           lib=os.getenv("QWEN4_VISION_LIB")) as enc:
            aa, ab, ba = pairs_for(RED * 3 + BLUE * 2 + RED)
            still = enc.process(solid_png(192, 128, b"\xff\0\0"))[2]
            np.testing.assert_allclose(enc.process(aa)[2], still, atol=1e-5, rtol=1e-5)
            self.assertFalse(np.allclose(enc.process(ab)[2], enc.process(ba)[2]))
            with self.assertRaises(RuntimeError):
                enc.process(video.FramePair(192, 128, b"bad"))

    @unittest.skipUnless(os.getenv("QWEN4_IMAGE_MODEL"), "requires a Qwen4 GGUF vocabulary")
    def test_video_token_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            srv.build_qwen4_assets(os.environ["QWEN4_IMAGE_MODEL"], assets)
            server = srv.Server.__new__(srv.Server)
            server.tok = srv.Tokenizer.from_file(str(assets / "tokenizer.json"))
            server.tmpl = srv.load_template_qwen4(assets / "chat_template.jinja")
            server.qwen4 = True
            server.args = SimpleNamespace(reasoning_effort="low", max_tokens=8, temperature=0)
            server.mmproj = "model"
            server.eng = Mock(has_multi_image=True, n_ctx=4096)
            # Inspect exactly what would reach the language engine without loading GPU weights.
            server.eng.load_prompt.side_effect = StopIteration
            server.vision = Mock()
            server.vision.process.return_value = (6, 4, np.zeros((24, 2048), np.float32))
            with patch.object(video, "decode", return_value=pairs_for(RED * 2 + BLUE * 2)):
                with self.assertRaises(StopIteration):
                    server.generate(request(video.PREFIX + "AAAA"), None)
            toks, = server.eng.load_prompt.call_args.args
            spans = server.eng.load_prompt.call_args.kwargs["images"]
            self.assertEqual(len(spans), 2)
            self.assertNotEqual(spans[0][3], spans[1][3])
            for start, w, h, _, _ in spans:
                self.assertEqual(toks[start:start+w*h], [server.tok.token_to_id("<|video_pad|>")] * 24)
                self.assertEqual(toks[start-1], server.tok.token_to_id("<|vision_start|>"))
                self.assertEqual(toks[start+w*h], server.tok.token_to_id("<|vision_end|>"))

            server.image_pad = server.tok.token_to_id("<|image_pad|>")
            body = request(video.PREFIX + "AAAA")
            parts = body["messages"][0]["content"]
            parts.extend([{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}, parts[0]])
            with patch.object(video, "decode", return_value=pairs_for(RED * 2 + BLUE * 2)):
                with self.assertRaises(StopIteration):
                    server.generate(body, None)
            toks, = server.eng.load_prompt.call_args.args
            spans = server.eng.load_prompt.call_args.kwargs["images"]
            vpad = server.tok.token_to_id("<|video_pad|>")
            self.assertEqual([toks[s[0]] for s in spans], [vpad, vpad, server.image_pad, vpad, vpad])

    @unittest.skipUnless(os.getenv("QWEN4_VIDEO_GPU"), "requires a built SYCL engine and full model")
    def test_gpu_pairs(self):
        from qwen4_video_parity import check_pairs
        check_pairs(os.environ["QWEN4_IMAGE_MODEL"], os.environ["QWEN4_IMAGE_PROJECTOR"])
