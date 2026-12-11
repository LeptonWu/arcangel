#!/usr/bin/env python3
"""Unit and handler tests for Tavily web search and Mode B tool-calling (no GPU/.so required)."""
import http.client
import http.server
import json
import os
import socket
import socketserver
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from server import inkling_server as srv
from server import web_search as ws


class _UnixHTTPConn(http.client.HTTPConnection):
    """HTTPConnection over a local AF_UNIX socket for testing make_handler."""

    def __init__(self, sock_path, timeout=5.0):
        super().__init__("localhost", timeout=timeout)
        self.sock_path = str(sock_path)

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.sock_path)
        self.sock = s


class _UnixThreadingHTTPServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    server_name = "localhost"
    server_port = 0


def _make_self_signed_cert(dirpath):
    cert = Path(dirpath) / "cert.pem"
    key = Path(dirpath) / "key.pem"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", str(key), "-out", str(cert),
            "-days", "2", "-nodes", "-subj", "/CN=api.tavily.com",
            "-addext", "subjectAltName=DNS:api.tavily.com",
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


class _MockServer:
    """Minimal Server stub exercised by make_handler for Mode B web search tests."""

    def __init__(self, args, tavily, gen_fn):
        self.args = args
        self.version = "test"
        self.model_info = {"id": args.name, "object": "model"}
        self.eng = SimpleNamespace(n_ctx=65536, tokens=[])
        self.sched = srv.PriorityTurn()
        self.stats = {"started": 0, "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "gen_s": 0.0, "last": None, "last_at": None}
        self.tavily = tavily
        self._gen_fn = gen_fn
        self.generate_calls = []

    def web_search_available(self, public=False, pub_guard=None):
        if self.tavily is None:
            return False
        if public and (pub_guard is None or not getattr(pub_guard, "search_enabled", False)):
            return False
        return self.tavily.is_available()

    def generate(self, body, emit, gone=None, preempt=None):
        snapshot = json.loads(json.dumps(body))
        self.generate_calls.append(snapshot)
        return self._gen_fn(len(self.generate_calls) - 1, snapshot, emit)


def _base_args(**overrides):
    defaults = dict(
        name="qwen4-35b-a3b",
        kv_bits=4,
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
        public_priority="auto",
        max_web_searches=2,
        public_max_web_searches=1,
        public_search_per_min=6.0,
        public_search_burst=3,
        no_public_search=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _parse_sse(raw_bytes):
    comments = []
    events = []
    for block in raw_bytes.decode("utf-8").split("\n\n"):
        line = block.strip()
        if not line:
            continue
        if line.startswith(":"):
            comments.append(line[1:].strip())
        elif line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                events.append("[DONE]")
            else:
                events.append(json.loads(payload))
    return comments, events


class WebSearchClientTests(unittest.TestCase):
    def test_key_loading_variants_and_lazy_reload(self):
        with tempfile.TemporaryDirectory() as td:
            key_path = Path(td) / "sk"
            missing_sock = Path(td) / "tavily.sock"
            with patch.dict(os.environ, {}, clear=True):
                c = ws.TavilyClient(key_files=[key_path], unix_socket=str(missing_sock))
                self.assertFalse(c.is_available())
                self.assertEqual(c._load_key(), "")

                # Key file created lazily after init
                key_path.write_text("# comment\nTAVILY_API_KEY='tvly-secret-123'\n", encoding="utf-8")
                self.assertEqual(c._load_key(), "tvly-secret-123")
                # Socket still missing
                self.assertFalse(c.is_available())

            # Env var takes precedence if empty cache
            with patch.dict(os.environ, {"TAVILY_API_KEY": "tvly-env-999"}, clear=True):
                c2 = ws.TavilyClient(key_files=[key_path])
                self.assertEqual(c2._load_key(), "tvly-env-999")
                self.assertTrue(c2.is_available())

    def test_unix_tls_sni_sanitization_cache_and_daily_cap(self):
        with tempfile.TemporaryDirectory() as td:
            cert, key = _make_self_signed_cert(td)
            sock_path = Path(td) / "tavily.sock"
            seen_sni = []
            seen_requests = []
            status_queue = [200, 200]

            class TavilyMockHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_POST(self):
                    clen = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(clen).decode("utf-8"))
                    seen_requests.append({
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "host": self.headers.get("Host"),
                        "body": body,
                    })
                    st = status_queue.pop(0) if status_queue else 200
                    resp = {
                        "query": body.get("query", ""),
                        "results": [
                            {"title": "  Nvidia   News ", "url": "https://example.com/nvda", "content": "Price rose 2%.", "published_date": "2026-12-11"},
                            {"title": "Bad JS URL", "url": "javascript:alert(1)", "content": "bad"},
                            {"title": "Bad FTP", "url": "ftp://example.com/f", "content": "bad"},
                            {"title": "Second", "url": "http://sub.example.org/a?x=1", "content": "Valid http snippet"},
                        ],
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(st)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            srv_ctx.load_cert_chain(certfile=str(cert), keyfile=str(key))

            def sni_cb(sock_obj, server_name, _ctx):
                seen_sni.append(server_name)

            srv_ctx.sni_callback = sni_cb

            httpd = _UnixThreadingHTTPServer(str(sock_path), TavilyMockHandler)
            orig_get_request = httpd.get_request

            def tls_get_request():
                conn, addr = orig_get_request()
                return srv_ctx.wrap_socket(conn, server_side=True), addr

            httpd.get_request = tls_get_request
            threading.Thread(target=httpd.serve_forever, daemon=True).start()

            cli_ctx = ssl.create_default_context(cafile=str(cert))
            client = ws.TavilyClient(
                api_key="tvly-test-key-xyz",
                unix_socket=str(sock_path),
                ssl_context=cli_ctx,
                daily_cap=2,
                cache_ttl=60.0,
            )
            try:
                self.assertTrue(client.is_available())
                r1 = client.search("  nvda   stock price  ")
                self.assertIsNone(r1["error"])
                self.assertFalse(r1["cached"])
                self.assertEqual(r1["query"], "nvda stock price")
                self.assertEqual(seen_sni, ["api.tavily.com"])
                self.assertEqual(seen_requests[0]["auth"], "Bearer tvly-test-key-xyz")
                self.assertEqual(seen_requests[0]["body"]["search_depth"], "basic")
                self.assertEqual(seen_requests[0]["body"]["include_answer"], False)
                self.assertEqual(len(r1["results"]), 2)
                self.assertEqual(r1["results"][0]["title"], "Nvidia News")
                self.assertEqual(r1["results"][1]["url"], "http://sub.example.org/a?x=1")

                # Cache hit does NOT make another request and does NOT burn daily cap
                r1_cached = client.search("NVDA STOCK PRICE")
                self.assertTrue(r1_cached["cached"])
                self.assertEqual(len(seen_requests), 1)
                self.assertEqual(len(r1_cached["results"]), 2)

                # Second distinct query uses daily_cap slot 2/2
                r2 = client.search("amd stock price")
                self.assertIsNone(r2["error"])
                self.assertEqual(len(seen_requests), 2)

                # Third distinct query blocked cleanly by daily_cap=2
                r3 = client.search("intel stock price")
                self.assertIn("daily web search limit reached", r3["error"])
                self.assertEqual(len(seen_requests), 2)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_error_codes_and_key_redaction(self):
        client = ws.TavilyClient(api_key="tvly-super-secret", cache_ttl=0.0, daily_cap=0)

        class FakeResp:
            def __init__(self, status, body=b"{}"):
                self.status = status
                self._body = body

            def read(self, _n=None):
                return self._body

        class FakeConn:
            def __init__(self, status=200, exc=None):
                self._status = status
                self._exc = exc

            def request(self, *a, **kw):
                if self._exc:
                    raise self._exc

            def getresponse(self):
                return FakeResp(self._status)

            def close(self):
                pass

        for code, expected in (
            (432, "monthly quota exhausted"),
            (429, "rate limit exceeded"),
            (401, "Invalid Tavily API key"),
            (503, "Tavily HTTP 503"),
        ):
            with patch("server.web_search.http.client.HTTPSConnection", return_value=FakeConn(status=code)):
                res = client.search("test query")
                self.assertIn(expected, res["error"])
                self.assertNotIn("tvly-super-secret", res["error"])

        with patch(
            "server.web_search.http.client.HTTPSConnection",
            return_value=FakeConn(exc=OSError("bad header Bearer tvly-super-secret")),
        ):
            res = client.search("test query")
            self.assertIn("connection error", res["error"])
            self.assertNotIn("tvly-super-secret", res["error"])

    def test_format_tool_result_bounds_and_limit_note(self):
        big = {
            "query": "q",
            "results": [
                {"title": f"Title {i}", "url": f"https://ex.com/{i}", "snippet": "A" * 350}
                for i in range(5)
            ],
        }
        txt = ws.format_tool_result(big, limit_reached=True, max_chars=900)
        self.assertLessEqual(len(txt), 900)
        self.assertIn("[Search limit reached for this turn.", txt)


class HandlerModeBTests(unittest.TestCase):
    def _start_handler(self, server, public=False):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        sock_path = Path(td.name) / ("pub.sock" if public else "int.sock")
        httpd, _, _ = srv.create_unix_http_server(str(sock_path), srv.make_handler(server, public=public))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        return sock_path

    def test_dynamic_body_injection_and_public_disable(self):
        with tempfile.TemporaryDirectory() as td:
            sock_path = Path(td) / "tavily.sock"
            tavily = ws.TavilyClient(api_key="tvly-k", unix_socket=str(sock_path))
            ms = _MockServer(_base_args(), tavily, lambda i, b, emit: None)
            int_sock = self._start_handler(ms, public=False)
            pub_off_sock = self._start_handler(
                _MockServer(_base_args(no_public_search=True), tavily, lambda i, b, emit: None),
                public=True,
            )
            pub_zero_rate_sock = self._start_handler(
                _MockServer(_base_args(public_search_per_min=0.0), tavily, lambda i, b, emit: None),
                public=True,
            )

            # Initially tavily.sock doesn't exist -> data-web-search="0"
            c = _UnixHTTPConn(int_sock)
            c.request("GET", "/")
            html0 = c.getresponse().read().decode("utf-8")
            c.close()
            self.assertIn('data-web-search="0"', html0)

            # Bind tavily.sock -> flips to "1" dynamically without restarting server!
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.bind(str(sock_path))
            self.addCleanup(s.close)

            c = _UnixHTTPConn(int_sock)
            c.request("GET", "/")
            html1 = c.getresponse().read().decode("utf-8")
            c.close()
            self.assertIn('data-web-search="1"', html1)

            # Public socket respects --no-public-search and --public-search-per-min 0
            for psock in (pub_off_sock, pub_zero_rate_sock):
                cp = _UnixHTTPConn(psock)
                cp.request("GET", "/")
                phtml = cp.getresponse().read().decode("utf-8")
                cp.close()
                self.assertIn('data-web-search="0"', phtml)

    def test_mode_b_skips_search_when_model_answers_directly(self):
        tavily = ws.TavilyClient(api_key="tvly-k")
        tavily.search = lambda q: (_ for _ in ()).throw(AssertionError("should not search"))

        def gen(idx, body, emit):
            self.assertEqual(len(body["tools"]), 1)
            self.assertEqual(body["tools"][0]["function"]["name"], "web_search")
            emit("content", "2 + 2 = 4.")
            return {
                "finish": "stop",
                "tool_calls": [],
                "timing": {"prompt_tokens": 50, "prompt_processed": 50, "prompt_s": 0.1, "completion_tokens": 6, "gen_s": 0.1, "gen_tok_s": 60.0},
            }

        ms = _MockServer(_base_args(), tavily, gen)
        sock = self._start_handler(ms, public=False)
        c = _UnixHTTPConn(sock)
        c.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "2+2?"}], "stream": True, "stream_options": {"include_usage": True}, "web_search": True}),
            headers={"Content-Type": "application/json"},
        )
        raw = c.getresponse().read()
        c.close()
        comments, events = _parse_sse(raw)
        self.assertEqual(comments, [])
        self.assertEqual(len(ms.generate_calls), 1)
        data_events = [e for e in events if isinstance(e, dict)]
        self.assertFalse(any("web_search" in e for e in data_events))
        text = "".join(e["choices"][0]["delta"].get("content", "") for e in data_events)
        self.assertEqual(text, "2 + 2 = 4.")

    def test_mode_b_tool_loop_streaming_and_cap(self):
        queries_run = []

        class StubTavily(ws.TavilyClient):
            def search(self, q, max_results=None):
                queries_run.append(q)
                return {
                    "query": q,
                    "results": [{"title": "NVDA", "url": "https://example.com/nvda", "snippet": "NVDA closed at $142"}],
                    "cached": False,
                    "error": None,
                }

        def gen(idx, body, emit):
            if idx == 0:
                emit("reasoning", "Need live price.")
                emit("tool", {"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "NVDA stock price"}'}})
                return {
                    "finish": "tool_calls",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "NVDA stock price"}'}}],
                    "timing": {"prompt_tokens": 100, "prompt_processed": 100, "prompt_s": 0.1, "completion_tokens": 20, "gen_s": 0.2, "gen_tok_s": 100.0},
                }
            # Round 2 keeps same tools schema for KV prefix cache reuse
            self.assertEqual(body["tools"][0]["function"]["name"], "web_search")
            self.assertEqual(body["messages"][-1]["role"], "tool")
            self.assertIn("NVDA closed at $142", body["messages"][-1]["content"])
            emit("reasoning", "Got the snippet.")
            emit("content", "NVDA is $142 [1].")
            # Even if stubborn model asks for web_search again on round 2 with public cap=1, server stops cleanly!
            if idx == 1 and len(queries_run) == 1:
                return {
                    "finish": "stop",
                    "tool_calls": [],
                    "timing": {"prompt_tokens": 180, "prompt_processed": 80, "prompt_s": 0.08, "completion_tokens": 12, "gen_s": 0.15, "gen_tok_s": 80.0},
                }
            raise AssertionError("unexpected extra round")

        ms = _MockServer(_base_args(max_web_searches=2), StubTavily(api_key="tvly-k"), gen)
        sock = self._start_handler(ms, public=False)
        c = _UnixHTTPConn(sock)
        c.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({
                "model": "m",
                "messages": [{"role": "user", "content": "NVDA price?"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "web_search": True,
            }),
            headers={"Content-Type": "application/json"},
        )
        raw = c.getresponse().read()
        c.close()
        comments, events = _parse_sse(raw)
        self.assertEqual(comments, ["searching NVDA stock price"])
        self.assertEqual(queries_run, ["NVDA stock price"])
        dicts = [e for e in events if isinstance(e, dict)]
        # Never leaks raw delta.tool_calls to chat UI
        self.assertFalse(any(e["choices"][0]["delta"].get("tool_calls") for e in dicts))
        ws_ev = [e["web_search"] for e in dicts if "web_search" in e]
        self.assertEqual(len(ws_ev), 1)
        self.assertEqual(ws_ev[0]["results"][0]["title"], "NVDA")
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in dicts)
        reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in dicts)
        self.assertEqual(content, "NVDA is $142 [1].")
        self.assertEqual(reasoning, "Need live price.\n\nGot the snippet.")
        self.assertEqual(dicts[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(dicts[-1]["usage"]["completion_tokens"], 32)
        self.assertEqual(dicts[-1]["timings"]["prompt_tokens"], 180)
        self.assertEqual(dicts[-1]["timings"]["prompt_processed"], 180)

    def test_public_cap_rate_limit_and_non_streaming(self):
        calls = []

        class StubTavily(ws.TavilyClient):
            def search(self, q, max_results=None):
                calls.append(q)
                return {"query": q, "results": [{"title": "Res", "url": "https://ex.com", "snippet": "info"}], "cached": False, "error": None}

        def gen_cap(idx, body, emit):
            tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
            # First pass of either request emits 2 parallel web_search tool calls
            if not tool_msgs:
                return {
                    "finish": "tool_calls",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "q1"}'}},
                        {"id": "c2", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "q2"}'}},
                    ],
                    "timing": {"prompt_tokens": 80, "prompt_processed": 80, "prompt_s": 0.1, "completion_tokens": 10, "gen_s": 0.1, "gen_tok_s": 100.0},
                }
            # Both tool messages attached in order
            self.assertEqual(len(tool_msgs), 2)
            self.assertIn("[Search limit reached", tool_msgs[0]["content"])
            self.assertIn("[Search limit reached", tool_msgs[1]["content"])
            emit("content", "Final public answer.")
            return {
                "finish": "tool_calls",  # stubbornly returns tool_calls again -> server converts to stop
                "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "q3"}'}}],
                "timing": {"prompt_tokens": 120, "prompt_processed": 40, "prompt_s": 0.05, "completion_tokens": 8, "gen_s": 0.1, "gen_tok_s": 80.0},
            }

        ms = _MockServer(
            _base_args(public_max_web_searches=1, public_search_burst=1, public_search_per_min=0.01),
            StubTavily(api_key="tvly-k"),
            gen_cap,
        )
        pub_sock = self._start_handler(ms, public=True)

        # Request 1 uses the single burst token and caps at 1 Tavily call despite 3 tool requests
        c = _UnixHTTPConn(pub_sock)
        c.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "test"}], "stream": False, "web_search": True}),
            headers={"Content-Type": "application/json"},
        )
        resp1 = json.loads(c.getresponse().read().decode("utf-8"))
        c.close()
        self.assertEqual(calls, ["q1"])
        self.assertEqual(resp1["choices"][0]["finish_reason"], "stop")
        self.assertEqual(resp1["choices"][0]["message"]["content"], "Final public answer.")
        self.assertNotIn("tool_calls", resp1["choices"][0]["message"])
        self.assertEqual(len(resp1["web_search"]), 1)

        # Request 2 hits search rate limit gracefully without calling Tavily again
        c2 = _UnixHTTPConn(pub_sock)
        c2.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "test 2"}], "stream": False, "web_search": True}),
            headers={"Content-Type": "application/json"},
        )
        r2 = c2.getresponse()
        self.assertEqual(r2.status, 200)
        resp2 = json.loads(r2.read().decode("utf-8"))
        c2.close()
        self.assertEqual(calls, ["q1"])
        self.assertIn("search rate limit exceeded", resp2["web_search"][0]["error"])


if __name__ == "__main__":
    unittest.main()
