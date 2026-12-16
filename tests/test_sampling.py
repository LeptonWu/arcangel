#!/usr/bin/env python3
"""Unit tests for server presence_penalty GPU and host fallback sampling."""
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
        self.specials = {1: "<|im_end|>", 2: "<|endoftext|>"}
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


def _make_server(eng, *, temperature=1.0, spec_copy=False, reasoning_effort="off"):
    tok = _StubTokenizer()
    s = object.__new__(srv.Server)
    s.qwen4 = True
    s.args = SimpleNamespace(
        reasoning_effort=reasoning_effort,
        max_tokens=32,
        temperature=temperature,
        spec_copy=spec_copy,
        spec_dspark=None,
        spec_dflash2=None,
        spec_draft_k=3,
        spec_min_match=8,
        no_loop_guard=True,
    )
    s.tok = tok
    s.tmpl = SimpleNamespace(render=lambda **kw: "prompt")
    s.ids = {srv.T_STOP: tok.token_to_id("<|im_end|>")}
    s.eos_id = tok.token_to_id("<|endoftext|>")
    s.eng = eng
    s.stats = {
        "started": 0, "requests": 0, "prompt_tokens": 0,
        "completion_tokens": 0, "gen_s": 0.0, "last": None, "last_at": None,
    }
    return s


class TestPresencePenaltyMath(unittest.TestCase):
    def test_no_mutation_and_deduplicated_subtraction(self):
        orig = np.array([10.0, 9.2, 8.0, -5.0], dtype=np.float32)
        snapshot = orig.copy()
        out = srv._apply_presence_penalty(orig, 1.5, seen={0, 2}, extra=(0, 2, 99, -1))
        np.testing.assert_array_equal(orig, snapshot)
        self.assertAlmostEqual(float(out[0]), 8.5, places=6)
        self.assertAlmostEqual(float(out[1]), 9.2, places=6)
        self.assertAlmostEqual(float(out[2]), 6.5, places=6)
        self.assertEqual(srv.sample(orig, 0.0, 1.0, 20, np.random.default_rng(0), presence_penalty=1.5, seen={0}, extra=(0,)), 1)

    def test_verify_accept_probabilistic_row_prefix_dedup(self):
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
        self.assertLess(float(np.max(np.abs(counts / trials - expected))), 0.008)


class TestPresencePenaltyRouting(unittest.TestCase):
    def test_gpu_pen_verify_commit_reject_and_preempt_restore(self):
        eng = _SamplingMockEngine(gpu_sample_pen=True, gpu_sample_ex=True, has_mtp=True)
        eng.mtp_script = [[102, 199], [104, 198], [106, 197], [108, 196], []]
        eng.verify_script = [(1, 103), (1, 105), (1, 107), (1, 109)]
        eng.step_script = [1]
        s = _make_server(eng)

        preempt_calls = [0]

        def preempt():
            preempt_calls[0] += 1
            if preempt_calls[0] == 2:
                return "resumed", 0.25
            return None, 0.0

        body = {"messages": [], "temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5, "seed": 9}
        res = s.generate(body, lambda k, v: None, preempt=preempt)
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

    def test_stale_so_without_gpu_pen_falls_back_to_host(self):
        eng = _SamplingMockEngine(gpu_sample_pen=False, gpu_sample_ex=True, has_mtp=False)
        eng.step_script = [1]
        s = _make_server(eng)
        body = {"messages": [], "temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5, "seed": 5}
        res = s.generate(body, lambda k, v: None)
        self.assertEqual(res["finish"], "stop")
        self.assertEqual([c[0] for c in eng.calls], ["step"])


if __name__ == "__main__":
    unittest.main()
