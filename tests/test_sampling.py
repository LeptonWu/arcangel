#!/usr/bin/env python3
"""Unit tests for mode-specific sampling defaults, logging, presence_penalty, and chat UI presets."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "server") not in sys.path:
    sys.path.insert(0, str(REPO / "server"))

import inkling_server as srv  # noqa: E402


class _StubTokenizer:
    def __init__(self):
        self.specials = {
            1: "<|im_end|>",
            2: "<|endoftext|>",
            3: "</think>",
            4: "<tool_call>",
            5: "</tool_call>",
        }
        self.tok_to_id = {v: k for k, v in self.specials.items()}

    def token_to_id(self, s):
        return self.tok_to_id.get(s)

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[100 + b for b in text.encode("utf-8")])

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.specials.get(tid, f"t{tid}") for tid in ids)


class _SamplingMockEngine:
    def __init__(self, *, n_vocab=256, n_ctx=512, gpu_sample_pen=False, gpu_sample_ex=False, has_mtp=False):
        self.n_vocab = n_vocab
        self.n_ctx = n_ctx
        self.gpu_sample = False
        self.gpu_sample_ex = gpu_sample_ex
        self.gpu_sample_pen = gpu_sample_pen
        self.has_dspark = False
        self.has_dflash2 = False
        self.has_mtp = has_mtp
        self.max_check = 4
        self.logits = np.full(n_vocab, -20.0, dtype=np.float32)
        self.tokens = []
        self.calls = []
        self.penalty_events = []
        self.mtp_script = []
        self.verify_script = []
        self.step_script = []
        self.first_logit_tok = 110

    def load_prompt(self, toks):
        self.tokens = list(toks)
        self.logits.fill(-20.0)
        self.logits[self.first_logit_tok] = 10.0
        return len(toks)

    def penalty_reset(self):
        self.penalty_events.append(("reset", None))

    def penalty_add(self, toks):
        self.penalty_events.append(("add", list(toks)))

    def mtp_draft(self, last_tok, pos, k):
        if self.mtp_script:
            return list(self.mtp_script.pop(0))
        return []

    def step_argmax(self, tok, pos):
        self.calls.append(("step_argmax", tok, pos))
        return self.step_script.pop(0) if self.step_script else 1

    def verify_argmax(self, batch, pos0):
        self.calls.append(("verify_argmax", list(batch), pos0))
        return [batch[1] if len(batch) > 1 else 1, 1]

    def step_sample_ex(self, tok, pos, temp, top_p, top_k, seed):
        self.calls.append(("step_sample_ex", tok, pos, temp, top_p, top_k))
        return self.step_script.pop(0) if self.step_script else 1

    def verify_sample_ex(self, batch, pos0, temp, top_p, top_k, seed):
        self.calls.append(("verify_sample_ex", list(batch), pos0, temp, top_p, top_k))
        return self.verify_script.pop(0) if self.verify_script else (0, 1)

    def step_sample_pen(self, tok, pos, temp, top_p, top_k, presence_penalty, seed):
        self.calls.append(("step_sample_pen", tok, pos, temp, top_p, top_k, presence_penalty))
        return self.step_script.pop(0) if self.step_script else 1

    def verify_sample_pen(self, batch, pos0, temp, top_p, top_k, presence_penalty, seed):
        self.calls.append(("verify_sample_pen", list(batch), pos0, temp, top_p, top_k, presence_penalty))
        return self.verify_script.pop(0) if self.verify_script else (0, 1)

    def step(self, tok, pos):
        self.calls.append(("step", tok, pos))
        self.logits.fill(-20.0)
        nxt = self.step_script.pop(0) if self.step_script else 1
        self.logits[nxt] = 10.0

    def verify(self, batch, pos0):
        self.calls.append(("verify", list(batch), pos0))
        out = np.full((len(batch), self.n_vocab), -20.0, dtype=np.float32)
        for r in range(len(batch)):
            out[r, 111 + r] = 10.0
        return out

    def commit(self, keep):
        self.calls.append(("commit", keep))

    def drafter_inject(self, n, pos0):
        pass


def _make_server(eng, *, cli_temperature=None, spec_copy=False, reasoning_effort="off"):
    tok = _StubTokenizer()
    s = object.__new__(srv.Server)
    s.qwen4 = True
    s.args = SimpleNamespace(
        reasoning_effort=reasoning_effort,
        max_tokens=32,
        temperature=cli_temperature,
        spec_copy=spec_copy,
        spec_dspark=None,
        spec_dflash2=None,
        spec_draft_k=3,
        spec_min_match=8,
        no_loop_guard=True,
    )
    s.tok = tok
    rendered_efforts = []
    def _render(**kw):
        rendered_efforts.append(kw.get("reasoning_effort"))
        return "prompt"
    s.tmpl = SimpleNamespace(render=_render)
    s.rendered_efforts = rendered_efforts
    s.ids = {srv.T_STOP: tok.token_to_id("<|im_end|>")}
    s.eos_id = tok.token_to_id("<|endoftext|>")
    s.eng = eng
    s.stats = {
        "started": 0, "requests": 0, "prompt_tokens": 0,
        "completion_tokens": 0, "gen_s": 0.0, "last": None, "last_at": None,
    }
    return s


class TestResolveReasoningEffort(unittest.TestCase):
    def test_defaults_and_mappings(self):
        self.assertEqual(srv.resolve_reasoning_effort({}, "off"), ("off", False, True))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "high"}, "off"), ("high", True, False))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "medium"}, "off"), ("high", True, False))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "low"}, "off"), ("low", True, False))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "xhigh"}, "off"), ("xhigh", True, False))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "off"}, "low"), ("off", False, False))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "none"}, "low"), ("off", False, False))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "minimal"}, "low"), ("off", False, False))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "auto"}, "low"), ("off", False, False))
        self.assertEqual(srv.resolve_reasoning_effort({"reasoning_effort": "unknown_level"}, "low"), ("off", False, False))

    def test_enable_thinking_flags(self):
        # enable_thinking=True promotes off -> high (works for both chat_template_kwargs and top-level)
        self.assertEqual(
            srv.resolve_reasoning_effort({"chat_template_kwargs": {"enable_thinking": True}}, "off"),
            ("high", True, False),
        )
        self.assertEqual(
            srv.resolve_reasoning_effort({"enable_thinking": True}, "off"),
            ("high", True, False),
        )
        # enable_thinking=True preserves an explicit non-off level such as low
        self.assertEqual(
            srv.resolve_reasoning_effort({"reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": True}}, "off"),
            ("low", True, False),
        )
        # enable_thinking=False forces off even when reasoning_effort is high
        self.assertEqual(
            srv.resolve_reasoning_effort({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}}, "off"),
            ("off", False, False),
        )

    def test_cli_default_is_off(self):
        src = (REPO / "server" / "inkling_server.py").read_text(encoding="utf-8")
        self.assertIn('ap.add_argument("--reasoning-effort", default="off")', src)
        self.assertIn('ap.add_argument("--temperature", type=float, default=None', src)


class TestResolveSampling(unittest.TestCase):
    def test_think_defaults_and_log(self):
        temp, top_p, top_k, pres, log = srv.resolve_sampling({}, thinking=True)
        self.assertEqual((temp, top_p, top_k, pres), (1.0, 0.95, 20, 0.0))
        self.assertEqual(log, "sampling: temp=1(def), top_p=0.95(def), top_k=20(def), pres=0(def), thinking=on")
        self.assertNotIn("sent=", log)
        self.assertNotIn("ignored=", log)

    def test_nonthink_defaults_and_log(self):
        temp, top_p, top_k, pres, log = srv.resolve_sampling({}, thinking=False)
        self.assertEqual((temp, top_p, top_k, pres), (0.7, 0.80, 20, 1.5))
        self.assertEqual(log, "sampling: temp=0.7(def), top_p=0.8(def), top_k=20(def), pres=1.5(def), thinking=off")

    def test_explicit_overrides_including_topk_zero_seed_and_ignored(self):
        body = {
            "temperature": 0.6,
            "top_k": 0,
            "min_p": 0.05,
            "repetition_penalty": 1.1,
            "frequency_penalty": None,
            "seed": 42,
        }
        temp, top_p, top_k, pres, log = srv.resolve_sampling(body, thinking=True)
        self.assertEqual((temp, top_p, top_k, pres), (0.6, 0.95, 0, 0.0))
        self.assertEqual(
            log,
            "sampling: temp=0.6, top_p=0.95(def), top_k=0, pres=0(def), thinking=on, seed=42, "
            "ignored={'min_p': 0.05, 'repetition_penalty': 1.1}",
        )

    def test_cli_temperature_override(self):
        temp, top_p, top_k, pres, log = srv.resolve_sampling({}, thinking=False, cli_temperature=0.45)
        self.assertEqual((temp, top_p, top_k, pres), (0.45, 0.80, 20, 1.5))
        self.assertIn("temp=0.45(def)", log)

    def test_greedy_protects_default_presence_penalty(self):
        temp, top_p, top_k, pres, log = srv.resolve_sampling({"temperature": 0.0}, thinking=False)
        self.assertEqual((temp, top_p, top_k, pres), (0.0, 0.80, 20, 0.0))
        self.assertEqual(log, "sampling: temp=0, top_p=0.8(def), top_k=20(def), pres=0(def), thinking=off")

        temp2, _, _, pres2, log2 = srv.resolve_sampling(
            {"temperature": 0.0, "presence_penalty": 1.5}, thinking=False,
        )
        self.assertEqual((temp2, pres2), (0.0, 1.5))
        self.assertIn("pres=1.5,", log2)


class TestPresencePenaltyMath(unittest.TestCase):
    def test_no_mutation_and_deduplicated_subtraction(self):
        orig = np.array([10.0, 9.2, 8.0, -5.0], dtype=np.float32)
        snapshot = orig.copy()
        # Token 0 appears in both seen and extra -> must only subtract 1.5 once (10.0 - 1.5 = 8.5 < 9.2)
        out = srv._apply_presence_penalty(orig, 1.5, seen={0, 2}, extra=(0, 2, 99, -1))
        np.testing.assert_array_equal(orig, snapshot)
        self.assertAlmostEqual(float(out[0]), 8.5, places=6)
        self.assertAlmostEqual(float(out[1]), 9.2, places=6)
        self.assertAlmostEqual(float(out[2]), 6.5, places=6)
        self.assertEqual(srv.sample(orig, 0.0, 1.0, 20, np.random.default_rng(0), presence_penalty=1.5, seen={0}, extra=(0,)), 1)

    def test_verify_accept_probabilistic_row_prefix_dedup(self):
        # Row 0 receives first_tok=0 (seen={0}), Row 1 sees {0, draft[0]}, Bonus row sees {0, draft[0], draft[1]}.
        # Logits peak on 0 (10.0), 1 (9.0), 2 (8.2).
        # With penalty=1.5:
        #   Row 0: 0->8.5, 1->9.0, 2->8.2  (1 wins overwhelmingly at low T=0.05)
        #   Row 1 (after accepting 1): 0->8.5, 1->7.5, 2->8.2 (0 wins overwhelmingly -> draft[1]=0 accepted)
        #   Bonus (after accepting repeated draft[1]=0, still seen only once!): 0->8.5, 1->7.5, 2->8.2 (0 wins)
        row = np.full(16, -20.0, dtype=np.float32)
        row[0], row[1], row[2] = 10.0, 9.0, 8.2
        vlogits = np.stack([row, row, row])
        a, nxt = srv.verify_accept_probabilistic(
            [1, 0], vlogits, temperature=0.05, top_p=0.80, top_k=20,
            rng=np.random.default_rng(7), presence_penalty=1.5, seen=set(), first_tok=0,
        )
        self.assertEqual((a, nxt), (2, 0))

    def test_verify_probabilistic_matches_step_by_step_distribution(self):
        logits = np.array([2.4, 2.1, 1.5, 0.8, -10.0], dtype=np.float32)
        seen = {0}
        first_tok = 1
        # Exact target marginal distribution at step 0 is filtered_probs(logits, ..., seen={0}, extra=(1,))
        idx, p = srv.filtered_probs(logits, 0.7, 0.80, 20, presence_penalty=1.5, seen=seen, extra=(first_tok,))
        expected = np.zeros(5, dtype=np.float64)
        for tid, prob in zip(idx, p):
            expected[tid] = prob

        vlogits = np.stack([logits, logits])
        rng = np.random.default_rng(2027)
        counts = np.zeros(5, dtype=np.int64)
        trials = 100000
        for i in range(trials):
            d = i % 5
            a, nxt = srv.verify_accept_probabilistic(
                [d], vlogits, 0.7, 0.80, 20, rng, presence_penalty=1.5, seen=seen, first_tok=first_tok,
            )
            counts[d if a == 1 else nxt] += 1
        max_err = float(np.max(np.abs(counts / trials - expected)))
        self.assertLess(max_err, 0.008)


class TestServerSamplingRouting(unittest.TestCase):
    def test_gpu_pen_verify_commit_reject_and_preempt_restore(self):
        eng = _SamplingMockEngine(gpu_sample_pen=True, gpu_sample_ex=True, has_mtp=True)
        # Flow with default mtp_cur=2:
        #   n_gen=0: preempt() #1 -> None; verify [110, 102, 199] -> a=1, next=103 (commits [110, 102], rejects 199)
        #   n_gen=2: verify [103, 104, 198] -> a=1, next=105 (commits [103, 104], rejects 198)
        #   n_gen=4: verify [105, 106, 197] -> a=1, next=107 (commits [105, 106], rejects 197)
        #   n_gen=6: verify [107, 108, 196] -> a=1, next=109 (commits [107, 108], rejects 196)
        #   n_gen=8 (8-token preempt cadence): preempt() #2 -> ("resumed", 0.25) -> penalty_reset + penalty_add(sorted seen)
        #   n_gen=8: mtp=[] -> step_sample_pen(109, ...) -> 1 (stop)
        eng.mtp_script = [[102, 199], [104, 198], [106, 197], [108, 196], []]
        eng.verify_script = [(1, 103), (1, 105), (1, 107), (1, 109)]
        eng.step_script = [1]
        s = _make_server(eng, reasoning_effort="off")

        preempt_calls = [0]

        def preempt():
            preempt_calls[0] += 1
            if preempt_calls[0] == 2:
                return "resumed", 0.25
            return None, 0.0

        with contextlib.redirect_stdout(io.StringIO()):
            res = s.generate({"messages": [], "reasoning_effort": "off", "seed": 9}, lambda k, v: None, preempt=preempt)

        self.assertEqual(res["finish"], "stop")
        self.assertEqual(preempt_calls[0], 2)
        self.assertEqual(
            eng.calls,
            [
                ("verify_sample_pen", [110, 102, 199], 6, 0.7, 0.80, 20, 1.5),
                ("commit", 2),
                ("verify_sample_pen", [103, 104, 198], 8, 0.7, 0.80, 20, 1.5),
                ("commit", 2),
                ("verify_sample_pen", [105, 106, 197], 10, 0.7, 0.80, 20, 1.5),
                ("commit", 2),
                ("verify_sample_pen", [107, 108, 196], 12, 0.7, 0.80, 20, 1.5),
                ("commit", 2),
                ("step_sample_pen", 109, 14, 0.7, 0.80, 20, 1.5),
            ],
        )
        # Rejected drafts (199, 198, 197, 196) must NEVER be added to penalty_add.
        self.assertEqual(
            eng.penalty_events,
            [
                ("reset", None),
                ("add", [110, 102]),
                ("add", [103, 104]),
                ("add", [105, 106]),
                ("add", [107, 108]),
                ("reset", None),
                ("add", [102, 103, 104, 105, 106, 107, 108, 110]),
                ("add", [109]),
            ],
        )

    def test_stale_so_without_gpu_pen_falls_back_to_host_instead_of_gpu_ex(self):
        # Old libinkling.so: gpu_sample_ex=True, gpu_sample_pen=False
        eng = _SamplingMockEngine(gpu_sample_pen=False, gpu_sample_ex=True, has_mtp=False)
        eng.step_script = [1]
        s = _make_server(eng, reasoning_effort="off")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = s.generate({"messages": [], "reasoning_effort": "off", "seed": 5}, lambda k, v: None)
        self.assertEqual(res["finish"], "stop")
        # Must use host step(), NOT step_sample_ex (which lacks presence_penalty!)
        self.assertEqual([c[0] for c in eng.calls], ["step"])
        self.assertEqual(
            buf.getvalue().splitlines()[0],
            "sampling: temp=0.7(def), top_p=0.8(def), top_k=20(def), pres=1.5(def), thinking=off, seed=5",
        )

    def test_think_mode_uses_gpu_ex_when_pres_zero(self):
        eng = _SamplingMockEngine(gpu_sample_pen=False, gpu_sample_ex=True, has_mtp=False)
        eng.step_script = [1]
        s = _make_server(eng, reasoning_effort="off")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = s.generate({"messages": [], "reasoning_effort": "medium", "seed": 5}, lambda k, v: None)
        self.assertEqual(res["finish"], "stop")
        self.assertEqual(s.rendered_efforts, ["high"])
        self.assertEqual(eng.calls, [("step_sample_ex", 110, 6, 1.0, 0.95, 20)])
        self.assertEqual(
            buf.getvalue().splitlines()[0],
            "sampling: temp=1(def), top_p=0.95(def), top_k=20(def), pres=0(def), thinking=high, seed=5",
        )

    def test_default_effort_off_and_enable_thinking_log(self):
        eng = _SamplingMockEngine(gpu_sample_pen=True, gpu_sample_ex=True, has_mtp=False)
        eng.step_script = [1]
        s = _make_server(eng, reasoning_effort="off")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s.generate({"messages": []}, lambda k, v: None)
        self.assertEqual(s.rendered_efforts[-1], "off")
        self.assertEqual(
            buf.getvalue().splitlines()[0],
            "sampling: temp=0.7(def), top_p=0.8(def), top_k=20(def), pres=1.5(def), thinking=off(def)",
        )

        eng2 = _SamplingMockEngine(gpu_sample_pen=True, gpu_sample_ex=True, has_mtp=False)
        eng2.step_script = [1]
        s2 = _make_server(eng2, reasoning_effort="off")
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            s2.generate({"messages": [], "chat_template_kwargs": {"enable_thinking": True}}, lambda k, v: None)
        self.assertEqual(s2.rendered_efforts[-1], "high")
        self.assertEqual(
            buf2.getvalue().splitlines()[0],
            "sampling: temp=1(def), top_p=0.95(def), top_k=20(def), pres=0(def), thinking=high",
        )

    def test_greedy_temp_zero_in_nonthink_uses_argmax(self):
        eng = _SamplingMockEngine(gpu_sample_pen=True, gpu_sample_ex=True, has_mtp=False)
        eng.step_script = [1]
        s = _make_server(eng, reasoning_effort="off")
        with contextlib.redirect_stdout(io.StringIO()):
            res = s.generate({"messages": [], "reasoning_effort": "off", "temperature": 0.0}, lambda k, v: None)
        self.assertEqual(res["finish"], "stop")
        self.assertEqual(eng.calls, [("step_argmax", 110, 6)])
        self.assertEqual(eng.penalty_events, [])


class TestChatHtmlPresets(unittest.TestCase):
    def test_chat_html_sampling_presets(self):
        html = (REPO / "server" / "chat.html").read_text(encoding="utf-8")
        self.assertIn('<option value="high" selected>Think: High</option>', html)
        self.assertIn('<option value="low">Think: Low</option>', html)
        self.assertIn("const DEFAULT_RANDOMNESS_THINK = 0.50;", html)
        self.assertIn("const DEFAULT_RANDOMNESS_NOTHINK = 0.35;", html)
        self.assertIn("body.top_p = thinking ? 0.95 : 0.80;", html)
        self.assertIn("body.top_k = 20;", html)
        self.assertIn("body.presence_penalty = thinking ? 0.0 : 1.5;", html)
        self.assertIn("if (nowThinking !== prevThinking) {\n          cfgEls.randomness.value = String(defaultRandomnessFor());", html)
        self.assertNotIn("prevDef", html)


if __name__ == "__main__":
    unittest.main()
