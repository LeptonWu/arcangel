#!/usr/bin/env python3
"""Unit and HTTP-handler tests for optional client-filtered system prompt injection."""
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "server") not in sys.path:
    sys.path.insert(0, str(REPO / "server"))

import inkling_server as srv  # noqa: E402
import prompt_filter as pf  # noqa: E402


class DetectionTests(unittest.TestCase):
    def test_detect_os_and_browser_real_user_agents(self):
        cases = [
            (
                {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                },
                "windows",
                "chrome",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
                },
                "windows",
                "edge",
            ),
            (
                {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0"},
                "windows",
                "firefox",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
                    "(KHTML, like Gecko) Version/18.1 Safari/605.1.15"
                },
                "macos",
                "safari",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                },
                "macos",
                "chrome",
            ),
            # iOS UA includes "like Mac OS X": must detect ios, not macos.
            (
                {
                    "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
                    "(KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1"
                },
                "ios",
                "safari",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
                    "(KHTML, like Gecko) CriOS/131.0.6778.73 Mobile/15E148 Safari/604.1"
                },
                "ios",
                "chrome",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (iPad; CPU OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
                    "(KHTML, like Gecko) FxiOS/133.0 Mobile/15E148 Safari/605.1.15"
                },
                "ios",
                "firefox",
            ),
            # Android UA includes "Linux": must detect android, not linux.
            (
                {
                    "User-Agent": "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
                },
                "android",
                "chrome",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (Linux; Android 14; SM-S918B) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) SamsungBrowser/27.0 Chrome/125.0.0.0 Mobile Safari/537.36"
                },
                "android",
                "samsung",
            ),
            (
                {"User-Agent": "Mozilla/5.0 (Android 15; Mobile; rv:133.0) Gecko/133.0 Firefox/133.0"},
                "android",
                "firefox",
            ),
            # ChromeOS UA includes "X11; CrOS": must detect chromeos, not linux.
            (
                {
                    "User-Agent": "Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                },
                "chromeos",
                "chrome",
            ),
            (
                {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0"},
                "linux",
                "firefox",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 OPR/115.0.0.0"
                },
                "linux",
                "opera",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Vivaldi/7.0"
                },
                "linux",
                "vivaldi",
            ),
            (
                {
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
                    "Sec-CH-UA": '"Brave";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
                },
                "linux",
                "brave",
            ),
            ({"User-Agent": "curl/8.5.0"}, "unknown", "unknown"),
            ({}, "unknown", "unknown"),
            (None, "unknown", "unknown"),
        ]
        for hdrs, exp_os, exp_browser in cases:
            with self.subTest(hdrs=hdrs):
                self.assertEqual(pf.detect_os(hdrs), exp_os)
                self.assertEqual(pf.detect_browser(hdrs), exp_browser)

    def test_sec_ch_ua_platform_overrides_reduced_ua(self):
        # Frozen/reduced Windows UA or generic Linux Android guard
        hdrs = {
            "User-Agent": "CustomClient/1.0",
            "Sec-CH-UA-Platform": '"Windows"',
            "Sec-CH-UA": '"Microsoft Edge";v="131"',
        }
        self.assertEqual(pf.detect_os(hdrs), "windows")
        self.assertEqual(pf.detect_browser(hdrs), "edge")

        hdrs_mac = {"User-Agent": "CustomClient/1.0", "Sec-CH-UA-Platform": '"macOS"'}
        self.assertEqual(pf.detect_os(hdrs_mac), "macos")

        # Android guard even when Sec-CH-UA-Platform says Linux
        hdrs_android = {
            "User-Agent": "Mozilla/5.0 (Linux; Android 14) Chrome/131.0.0.0 Mobile",
            "Sec-CH-UA-Platform": '"Linux"',
        }
        self.assertEqual(pf.detect_os(hdrs_android), "android")


class PromptFilterRuleTests(unittest.TestCase):
    def test_resolve_config_path_default_and_sentinels(self):
        self.assertEqual(
            pf.model_config_path("/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"),
            Path("/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q2_K_XL.prompt_filter.json"),
        )
        self.assertEqual(
            pf.model_config_path("/models/single.gguf"),
            Path("/models/single.prompt_filter.json"),
        )

        cands = pf.default_config_candidates("/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf")
        self.assertEqual(
            cands,
            [
                Path("/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q2_K_XL.prompt_filter.json"),
                Path("/models/Qwen4-35B-A3B/prompt_filter.json"),
                Path("/models/prompt_filter.json"),
            ],
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sub = root / "Qwen4-35B-A3B"
            sub.mkdir()
            model_a = sub / "ModelA-00001-of-00002.gguf"
            model_b = sub / "ModelB-00001-of-00002.gguf"
            model_a_cfg = sub / "ModelA.prompt_filter.json"
            model_b_cfg = sub / "ModelB.prompt_filter.json"
            root_cfg = root / "prompt_filter.json"
            sub_cfg = sub / "prompt_filter.json"
            fallback = root / "other_missing.json"

            # Neither candidate exists -> None
            self.assertIsNone(pf.resolve_config_path(None, default_paths=[model_a_cfg, sub_cfg, root_cfg]))

            # Only ModelA config exists -> ModelA loads it, ModelB stays None
            model_a_cfg.write_text('{"rules": []}', encoding="utf-8")
            self.assertEqual(pf.resolve_config_path(None, default_paths=[model_a_cfg, sub_cfg, root_cfg]), model_a_cfg)
            self.assertIsNone(pf.resolve_config_path(None, default_paths=[model_b_cfg, sub_cfg, root_cfg]))

            # Remove ModelA config; test parent/dir fallback then per-model precedence
            model_a_cfg.unlink()
            root_cfg.write_text('{"rules": []}', encoding="utf-8")
            self.assertEqual(pf.resolve_config_path(None, default_paths=[model_a_cfg, sub_cfg, root_cfg]), root_cfg)

            sub_cfg.write_text('{"rules": []}', encoding="utf-8")
            self.assertEqual(pf.resolve_config_path(None, default_paths=[model_a_cfg, sub_cfg, root_cfg]), sub_cfg)

            model_a_cfg.write_text('{"rules": []}', encoding="utf-8")
            self.assertEqual(pf.resolve_config_path(None, default_paths=[model_a_cfg, sub_cfg, root_cfg]), model_a_cfg)
            self.assertEqual(pf.resolve_config_path("", default_paths=[model_a_cfg, sub_cfg, root_cfg]), model_a_cfg)

            # Verify default_config_candidates preserves exact precedence for sharded models
            a_cands = pf.default_config_candidates(model_a)
            self.assertEqual(a_cands[:3], [model_a_cfg.resolve(), sub_cfg.resolve(), root_cfg.resolve()])
            b_cands = pf.default_config_candidates(model_b)
            self.assertEqual(b_cands[:3], [model_b_cfg.resolve(), sub_cfg.resolve(), root_cfg.resolve()])

            for sentinel in ("off", "none", "0", "false", "OFF"):
                self.assertIsNone(pf.resolve_config_path(sentinel, default_paths=[model_a_cfg, sub_cfg, root_cfg]))

            explicit = root / "custom.json"
            self.assertEqual(pf.resolve_config_path(str(explicit), default_paths=[model_a_cfg, sub_cfg, root_cfg]), explicit)
            self.assertIsNone(pf.resolve_config_path(None, default_paths=[fallback]))

    def test_from_file_none_or_missing_disables(self):
        self.assertIsNone(pf.PromptFilter.from_file(None))
        self.assertIsNone(pf.PromptFilter.from_file(""))
        self.assertIsNone(pf.PromptFilter.from_file("/nonexistent/path/prompt_filter.json"))

    def test_sample_example_config_validates(self):
        sample = REPO / "server" / "prompt_filter.example.json"
        flt = pf.PromptFilter.from_file(sample)
        self.assertIsNotNone(flt)
        self.assertTrue(flt.active)

        win_chrome = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0 Safari/537.36"
        }
        out = flt.apply({"messages": [{"role": "user", "content": "hi"}]}, win_chrome)
        self.assertEqual(out["messages"][0]["role"], "system")
        self.assertIn("Windows desktop web browser", out["messages"][0]["content"])

    def test_and_or_wildcard_scope_and_ua_substring(self):
        flt = pf.PromptFilter.from_dict({
            "mode": "first",
            "rules": [
                {
                    "name": "disabled-rule",
                    "enabled": False,
                    "match": {"os": "windows"},
                    "system_prompt": "SHOULD NOT APPEAR",
                },
                {
                    "name": "public-win-chromium",
                    "match": {"os": "windows", "browser": ["chrome", "edge"], "scope": "public"},
                    "system_prompt": "PUBLIC_WIN_CHROMIUM",
                },
                {
                    "name": "internal-win-firefox",
                    "match": {"os": "windows", "browser": "firefox", "scope": "internal"},
                    "system_prompt": "INTERNAL_WIN_FF",
                },
                {
                    "name": "any-os-ipad-token",
                    "match": {"os": "*", "user_agent_contains": "ipad"},
                    "system_prompt": "IPAD_SPECIAL",
                },
            ],
        })

        win_edge = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/131.0.0.0 Edg/131.0.0.0"}
        # Internal request does not match scope=public rule
        body = {"messages": [{"role": "user", "content": "hello"}]}
        self.assertIs(flt.apply(body, win_edge, public=False), body)
        # Public request matches scope=public rule
        out = flt.apply(body, win_edge, public=True)
        self.assertEqual(out["messages"][0], {"role": "system", "content": "PUBLIC_WIN_CHROMIUM"})
        # Original input body was not mutated
        self.assertEqual(len(body["messages"]), 1)

        win_ff = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; rv:133.0) Gecko/20100101 Firefox/133.0"}
        out_int = flt.apply(body, win_ff, public=False)
        self.assertEqual(out_int["messages"][0]["content"], "INTERNAL_WIN_FF")
        self.assertIs(flt.apply(body, win_ff, public=True), body)

        ipad = {"User-Agent": "Mozilla/5.0 (iPad; CPU OS 18_1 like Mac OS X) Safari/605.1.15"}
        out_ipad = flt.apply(body, ipad)
        self.assertEqual(out_ipad["messages"][0]["content"], "IPAD_SPECIAL")

    def test_positions_mode_all_dedup_and_non_string_system(self):
        flt_all = pf.PromptFilter.from_dict({
            "mode": "all",
            "rules": [
                {"name": "os", "match": {"os": "linux"}, "position": "prepend", "system_prompt": "OS=Linux"},
                {"name": "br", "match": {"browser": "firefox"}, "position": "append", "system_prompt": "BR=Firefox"},
            ],
        })
        linux_ff = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Firefox/133.0"}
        body = {"messages": [{"role": "system", "content": "Base."}, {"role": "user", "content": "q"}]}
        out = flt_all.apply(body, linux_ff)
        self.assertEqual(out["messages"][0]["content"], "OS=Linux\n\nBase.\n\nBR=Firefox")
        # Applying again deduplicates both rules
        out2 = flt_all.apply(out, linux_ff)
        self.assertEqual(out2["messages"][0]["content"], "OS=Linux\n\nBase.\n\nBR=Firefox")

        # Replace position
        flt_rep = pf.PromptFilter.from_dict({
            "rules": [{"match": {"os": "linux"}, "position": "replace", "system_prompt": "REPLACED"}],
        })
        out_rep = flt_rep.apply(body, linux_ff)
        self.assertEqual(out_rep["messages"][0]["content"], "REPLACED")

        # Non-string system content preserves existing block and prepends new string system message
        non_str = {"messages": [{"role": "system", "content": [{"type": "text", "text": "x"}]}, {"role": "user", "content": "q"}]}
        out_ns = flt_rep.apply(
            {"messages": [{"role": "system", "content": [{"type": "text", "text": "x"}]}, {"role": "user", "content": "q"}]},
            linux_ff,
        )
        self.assertEqual(out_ns["messages"][0]["content"], "REPLACED")
        flt_app = pf.PromptFilter.from_dict({
            "rules": [{"match": {"os": "linux"}, "position": "append", "system_prompt": "APPENDED"}],
        })
        out_ns2 = flt_app.apply(non_str, linux_ff)
        self.assertEqual(out_ns2["messages"][0], {"role": "system", "content": "APPENDED"})
        self.assertEqual(len(out_ns2["messages"]), 3)

    def test_skip_compaction_toggle(self):
        req = {"messages": [{"role": "user", "content": "  [Context compaction]\nsummarize"}]}
        win = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/131.0.0.0 Safari/537.36"}

        flt_skip = pf.PromptFilter.from_dict({
            "skip_compaction": True,
            "rules": [{"match": {"os": "windows"}, "system_prompt": "WIN"}],
        })
        self.assertIs(flt_skip.apply(req, win), req)

        flt_noskip = pf.PromptFilter.from_dict({
            "skip_compaction": False,
            "rules": [{"match": {"os": "windows"}, "system_prompt": "WIN"}],
        })
        out = flt_noskip.apply(req, win)
        self.assertEqual(out["messages"][0], {"role": "system", "content": "WIN"})

    def test_top_level_disabled_and_schema_validation_errors(self):
        flt_off = pf.PromptFilter.from_dict({
            "enabled": False,
            "rules": [{"match": {"os": "*"}, "system_prompt": "NOPE"}],
        })
        self.assertFalse(flt_off.active)
        body = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertIs(flt_off.apply(body, {"User-Agent": "Windows"}), body)

        bad_configs = [
            {"mode": "invalid", "rules": []},
            {"enabled": "yes", "rules": []},
            {"rules": [{"match": {"unknown_key": "x"}, "system_prompt": "ok"}]},
            {"rules": [{"match": {"scope": "dmz"}, "system_prompt": "ok"}]},
            {"rules": [{"match": {"os": "windows"}, "position": "middle", "system_prompt": "ok"}]},
            {"rules": [{"match": {"os": "windows"}, "system_prompt": 123}]},
            {"rules": [{"match": {"os": "windows"}, "system_prompt": None}]},
        ]
        for cfg in bad_configs:
            with self.subTest(cfg=cfg):
                with self.assertRaises(ValueError):
                    pf.PromptFilter.from_dict(cfg)

        with tempfile.NamedTemporaryFile("w", suffix=".json") as tf:
            tf.write(json.dumps({"rules": [{"match": {"os": "windows"}, "system_prompt": 123}]}))
            tf.flush()
            with self.assertRaisesRegex(ValueError, tf.name):
                pf.PromptFilter.from_file(tf.name)

        with tempfile.NamedTemporaryFile("w", suffix=".json") as tf:
            tf.write("{bad json")
            tf.flush()
            with self.assertRaises(ValueError):
                pf.PromptFilter.from_file(tf.name)

    def test_empty_system_prompt_is_noop_and_stops_first_mode(self):
        flt_first = pf.PromptFilter.from_dict({
            "mode": "first",
            "rules": [
                {"name": "win-noop", "match": {"os": "windows"}, "system_prompt": ""},
                {"name": "mac-ws", "match": {"os": "macos"}, "system_prompt": "   "},
                {"name": "fallback", "match": {"os": "*"}, "system_prompt": "FALLBACK"},
            ],
        })
        self.assertTrue(flt_first.active)
        win = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/131.0.0.0 Safari/537.36"}
        mac = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Safari/605.1.15"}
        linux = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Firefox/133.0"}
        body = {"messages": [{"role": "user", "content": "hi"}]}

        # Matched empty rule injects nothing AND suppresses fallback in mode="first"
        self.assertIs(flt_first.apply(body, win), body)
        self.assertIs(flt_first.apply(body, mac), body)
        # Non-matching client falls through to fallback rule
        out_linux = flt_first.apply(body, linux)
        self.assertEqual(out_linux["messages"][0], {"role": "system", "content": "FALLBACK"})

        # In mode="all", empty rule is ignored while non-empty matching rules still apply
        flt_all = pf.PromptFilter.from_dict({
            "mode": "all",
            "rules": [
                {"name": "win-noop", "match": {"os": "windows"}, "system_prompt": ""},
                {"name": "win-chrome", "match": {"browser": "chrome"}, "system_prompt": "CHROME_OK"},
            ],
        })
        out_all = flt_all.apply(body, win)
        self.assertEqual(out_all["messages"][0], {"role": "system", "content": "CHROME_OK"})

    def test_accept_language_contains_matching(self):
        flt = pf.PromptFilter.from_dict({
            "mode": "first",
            "rules": [
                {
                    "name": "android17-ff-zh",
                    "match": {
                        "os": "android",
                        "browser": "firefox",
                        "user_agent_contains": "Android 17; Mobile",
                        "accept_language_contains": ["zh-cn", "zh-tw"],
                        "scope": "public",
                    },
                    "system_prompt": "",
                },
                {
                    "name": "fallback",
                    "match": {"accept_language_contains": "*"},
                    "system_prompt": "RESTRICTED",
                },
            ],
        })
        body = {"messages": [{"role": "user", "content": "hi"}]}
        zh_phone = {
            "User-Agent": "Mozilla/5.0 (Android 17; Mobile; rv:162.0) Gecko/162.0 Firefox/162.0",
            "Accept-Language": "zh-CN,en-US;q=0.9",
        }
        en_phone = {
            "User-Agent": "Mozilla/5.0 (Android 17; Mobile; rv:162.0) Gecko/162.0 Firefox/162.0",
            "Accept-Language": "en-US,en;q=0.9",
        }
        no_lang_phone = {
            "User-Agent": "Mozilla/5.0 (Android 17; Mobile; rv:162.0) Gecko/162.0 Firefox/162.0",
        }

        # Case-insensitive zh-CN match skips fallback on public socket
        self.assertIs(flt.apply(body, zh_phone, public=True), body)
        # Same UA on English phone or missing Accept-Language falls through to fallback
        self.assertEqual(flt.apply(body, en_phone, public=True)["messages"][0]["content"], "RESTRICTED")
        self.assertEqual(flt.apply(body, no_lang_phone, public=True)["messages"][0]["content"], "RESTRICTED")
        # Wildcard accept_language_contains="*" matches even with no Accept-Language header
        self.assertEqual(flt.apply(body, {}, public=True)["messages"][0]["content"], "RESTRICTED")

        # Non-string / invalid accept_language_contains raises ValueError
        with self.assertRaises(ValueError):
            pf.PromptFilter.from_dict({
                "rules": [{"match": {"accept_language_contains": 123}, "system_prompt": "ok"}],
            })


class HandlerIntegrationTests(unittest.TestCase):
    def _run_http_post(self, prompt_filter_obj, headers, public=False):
        recorded = []

        class _FakeSched:
            def acquire(self, prio, gone):
                return object()

            def release(self, ticket):
                pass

            def take_stale_stashes(self):
                return []

            def stats(self):
                return {"busy": False, "queued_high": 0, "queued_low": 0, "suspended": False}

        fake_server = SimpleNamespace(
            args=SimpleNamespace(name="qwen4-test", kv_bits=4),
            version="test",
            eng=SimpleNamespace(n_ctx=32768, tokens=[], stash_budget=0),
            model_info={"id": "qwen4-test"},
            stats={"started": 0, "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "gen_s": 0.0, "last": None, "last_at": None},
            sched=_FakeSched(),
            prompt_filter=prompt_filter_obj,
            web_search_available=lambda **kw: False,
            generate=lambda body, emit, gone, preempt=None: (
                recorded.append(body),
                emit("content", "ok"),
                {"finish": "stop", "tool_calls": [], "timing": {"prompt_tokens": 2, "completion_tokens": 1}},
            )[-1],
        )
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(fake_server, public=public))
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            port = httpd.server_address[1]
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode(),
                headers={"Content-Type": "application/json", **headers},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                resp.read()
        finally:
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=2)
        return recorded[0]

    def test_handler_disabled_when_prompt_filter_none(self):
        sent = self._run_http_post(
            None,
            {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0 Safari/537.36"},
        )
        self.assertEqual(sent["messages"], [{"role": "user", "content": "hello"}])

    def test_handler_injects_on_matching_browser_and_os(self):
        flt = pf.PromptFilter.from_dict({
            "rules": [
                {
                    "name": "win-edge",
                    "match": {"os": "windows", "browser": "edge"},
                    "system_prompt": "HELLO_WIN_EDGE",
                }
            ]
        })
        sent_match = self._run_http_post(
            flt,
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0",
            },
        )
        self.assertEqual(sent_match["messages"][0], {"role": "system", "content": "HELLO_WIN_EDGE"})
        self.assertEqual(sent_match["messages"][1], {"role": "user", "content": "hello"})

        sent_nomatch = self._run_http_post(
            flt,
            {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Firefox/133.0"},
        )
        self.assertEqual(sent_nomatch["messages"], [{"role": "user", "content": "hello"}])


if __name__ == "__main__":
    unittest.main()
