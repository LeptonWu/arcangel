#!/usr/bin/env python3
"""Unit tests for server-side repetition-loop detection and recovery (no GPU/.so required)."""
import random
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
    """Minimal tokenizer stub supporting Qwen4Parser and PromptLookupDrafter."""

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
        buf = bytearray()
        out = []
        for tid in ids:
            if tid in self.specials:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special_tokens:
                    out.append(self.specials[tid])
            elif 100 <= tid < 356:
                buf.append(tid - 100)
            else:
                buf.extend(b"?")
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


class _MockEngine:
    """Deterministic engine mock checking commit/verify/drafter invariants."""

    def __init__(self, n_vocab, n_ctx, next_fn):
        self.n_vocab = n_vocab
        self.n_ctx = n_ctx
        self.next_fn = next_fn
        self.logits = np.zeros(n_vocab, dtype=np.float32)
        self.tokens = []
        self.committed_hist = []
        self.uncommitted_verify = False
        self.has_dspark = False
        self.has_dflash2 = False
        self.has_mtp = False
        self.gpu_sample = False
        self.gpu_sample_ex = False

    def _fill_logits(self, seq):
        self.logits.fill(-10.0)
        self.logits[self.next_fn(seq)] = 10.0

    def load_prompt(self, toks):
        self.tokens = list(toks)
        self.committed_hist = list(toks)
        self._fill_logits(self.committed_hist)
        return len(toks)

    def step_argmax(self, tok, pos):
        assert not self.uncommitted_verify
        assert pos == len(self.committed_hist)
        self.committed_hist.append(tok)
        self._fill_logits(self.committed_hist)
        return int(np.argmax(self.logits))

    def verify_argmax(self, toks, pos0):
        assert not self.uncommitted_verify
        assert pos0 == len(self.committed_hist)
        assert pos0 + len(toks) <= self.n_ctx
        self.uncommitted_verify = True
        self._pending = list(toks)
        seq = list(self.committed_hist)
        preds = []
        for tok in toks:
            seq.append(tok)
            preds.append(self.next_fn(seq))
        return preds

    def commit(self, keep):
        assert self.uncommitted_verify
        assert 0 <= keep <= len(self._pending)
        self.committed_hist.extend(self._pending[:keep])
        self.uncommitted_verify = False

    def drafter_inject(self, n, pos0):
        assert pos0 + n <= len(self.committed_hist)


def _make_qwen4_server(prompt_ids, eng, *, spec_copy=False, no_loop_guard=False, max_tokens=2048):
    tok = _StubTokenizer()
    tok.encode = lambda _p, add_special_tokens=False: SimpleNamespace(ids=list(prompt_ids))
    s = object.__new__(srv.Server)
    s.qwen4 = True
    s.args = SimpleNamespace(
        reasoning_effort="low",
        max_tokens=max_tokens,
        temperature=0.0,
        spec_copy=spec_copy,
        spec_dspark=None,
        spec_dflash2=None,
        spec_draft_k=3,
        spec_min_match=8,
        no_loop_guard=no_loop_guard,
    )
    s.tok = tok
    s.tmpl = SimpleNamespace(render=lambda **kw: "")
    s.ids = {srv.T_STOP: tok.token_to_id("<|im_end|>")}
    s.eos_id = tok.token_to_id("<|endoftext|>")
    s.eng = eng
    s.stats = {
        "started": 0,
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "gen_s": 0.0,
        "last": None,
        "last_at": None,
    }
    return s


class LoopGuardUnitTests(unittest.TestCase):
    def test_exact_loop_thresholds(self):
        # in_think=True: p=1 (256 hits, 255 misses), p=16 (256 hits), p=300 (900 hits, 600 misses)
        self.assertIsNone(srv.detect_repetition_loop([42] * 255, in_think=True))
        hit_p1 = srv.detect_repetition_loop([42] * 256, in_think=True)
        self.assertEqual(hit_p1["kind"], "exact")
        self.assertEqual(hit_p1["period"], 1)

        p16 = list(range(100, 116))
        hit_p16 = srv.detect_repetition_loop(p16 * 16, in_think=True)
        self.assertEqual(hit_p16["kind"], "exact")
        self.assertEqual(hit_p16["period"], 16)

        p300 = list(range(1000, 1300))
        self.assertIsNone(srv.detect_repetition_loop(p300 * 2, in_think=True))
        hit_p300 = srv.detect_repetition_loop(p300 * 3, in_think=True)
        self.assertEqual(hit_p300["kind"], "exact")
        self.assertEqual(hit_p300["period"], 300)

        # in_think=False: p=16 (320 misses, 384 hits), p=160 (480 misses, 640 hits)
        self.assertIsNone(srv.detect_repetition_loop(p16 * 20, in_think=False))
        hit_out_16 = srv.detect_repetition_loop(p16 * 24, in_think=False)
        self.assertEqual(hit_out_16["kind"], "exact")
        self.assertEqual(hit_out_16["period"], 16)

        p160 = list(range(2000, 2160))
        self.assertIsNone(srv.detect_repetition_loop(p160 * 3, in_think=False))
        hit_out_160 = srv.detect_repetition_loop(p160 * 4, in_think=False)
        self.assertEqual(hit_out_160["kind"], "exact")
        self.assertEqual(hit_out_160["period"], 160)

    def test_no_false_positives(self):
        # Diverse stream
        diverse = list(range(1000, 3048))
        self.assertIsNone(srv.detect_repetition_loop(diverse, in_think=True))
        self.assertIsNone(srv.detect_repetition_loop(diverse, in_think=False))

        # Repetitive numbered table rows with varying row indices
        rows = []
        for idx in range(25):
            rows.extend([100 + idx, 500, 501, 502, 503, 504, 505, 506, 507, 508,
                         509, 510, 511, 512, 513, 514, 515, 516, 517, 518])
        self.assertIsNone(srv.detect_repetition_loop(rows, in_think=True))
        self.assertIsNone(srv.detect_repetition_loop(rows, in_think=False))

        # Short repeated separator (100 identical tokens)
        self.assertIsNone(srv.detect_repetition_loop([77] * 100, in_think=True))
        self.assertIsNone(srv.detect_repetition_loop([77] * 100, in_think=False))

    def test_ngram_oscillating_think_loop(self):
        sentences = [
            list(range(1000, 1040)),
            list(range(2000, 2040)),
            list(range(3000, 3040)),
        ]
        rng = random.Random(2026)
        toks = []
        while len(toks) < 1536:
            toks.extend(sentences[rng.randrange(3)])
        toks = toks[:1536]

        hit = srv.detect_repetition_loop(toks, in_think=True)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["kind"], "ngram")
        self.assertLessEqual(hit["unique_ratio"], 0.15)
        self.assertIsNone(srv.detect_repetition_loop(toks, in_think=False))

    def test_generate_forces_think_exit_and_recovers_answer(self):
        prompt = [100 + b for b in b"Solve x+1=43."]
        loop_phrase = [100 + b for b in b"Wait...\n"]
        answer = [100 + b for b in b"Final answer: 42"] + [1]

        def oracle(seq):
            tail = seq[len(prompt):]
            if 3 not in tail:
                return loop_phrase[len(tail) % len(loop_phrase)]
            after = tail[tail.index(3) + 1:]
            return answer[len(after)] if len(after) < len(answer) else 1

        for spec_copy in (False, True):
            with self.subTest(spec_copy=spec_copy):
                eng = _MockEngine(512, 4096, oracle)
                srv_obj = _make_qwen4_server(prompt, eng, spec_copy=spec_copy, max_tokens=2048)
                events = []
                res = srv_obj.generate({"messages": [], "temperature": 0.0}, lambda k, v: events.append((k, v)))
                content = "".join(v for k, v in events if k == "content")
                self.assertEqual(res["finish"], "stop")
                self.assertTrue(res["timing"].get("think_loop_broken"))
                self.assertNotIn("loop_broken", res["timing"])
                self.assertEqual(content, "Final answer: 42")
                self.assertLess(res["timing"]["completion_tokens"], 400)
                self.assertFalse(eng.uncommitted_verify)
                self.assertEqual(eng.tokens, eng.committed_hist)

    def test_generate_hard_stops_if_loop_continues_after_think_exit(self):
        prompt = [100 + b for b in b"Hard question"]
        think_phrase = [100 + b for b in b"Think...\n"]
        text_phrase = [100 + b for b in b"Answer: "]

        def oracle(seq):
            tail = seq[len(prompt):]
            if 3 not in tail:
                return think_phrase[len(tail) % len(think_phrase)]
            after = tail[tail.index(3) + 1:]
            return text_phrase[len(after) % len(text_phrase)]

        eng = _MockEngine(512, 4096, oracle)
        srv_obj = _make_qwen4_server(prompt, eng, spec_copy=True, max_tokens=2048)
        res = srv_obj.generate({"messages": [], "temperature": 0.0}, lambda _k, _v: None)
        self.assertEqual(res["finish"], "length")
        self.assertTrue(res["timing"].get("think_loop_broken"))
        self.assertTrue(res["timing"].get("loop_broken"))
        self.assertLess(res["timing"]["completion_tokens"], 900)
        self.assertFalse(eng.uncommitted_verify)
        self.assertEqual(eng.tokens, eng.committed_hist)

    def test_generate_hard_stops_text_loop_when_thinking_off(self):
        prompt = [100 + b for b in b"No think"]
        loop_phrase = [100 + b for b in b"Repeat! "]

        def oracle(seq):
            tail = seq[len(prompt):]
            return loop_phrase[len(tail) % len(loop_phrase)]

        eng = _MockEngine(512, 4096, oracle)
        srv_obj = _make_qwen4_server(prompt, eng, spec_copy=False, max_tokens=2000)
        res = srv_obj.generate(
            {"messages": [], "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 2000},
            lambda _k, _v: None,
        )
        self.assertEqual(res["finish"], "length")
        self.assertNotIn("think_loop_broken", res["timing"])
        self.assertTrue(res["timing"].get("loop_broken"))
        self.assertLess(res["timing"]["completion_tokens"], 500)

    def test_no_loop_guard_flag_disables_guard(self):
        prompt = [100 + b for b in b"Unbounded"]
        loop_phrase = [100 + b for b in b"Wait...\n"]

        def oracle(seq):
            tail = seq[len(prompt):]
            return loop_phrase[len(tail) % len(loop_phrase)]

        eng = _MockEngine(512, 4096, oracle)
        srv_obj = _make_qwen4_server(prompt, eng, spec_copy=False, no_loop_guard=True, max_tokens=600)
        res = srv_obj.generate(
            {"messages": [], "temperature": 0.0, "max_tokens": 600},
            lambda _k, _v: None,
        )
        self.assertEqual(res["finish"], "length")
        self.assertEqual(res["timing"]["completion_tokens"], 600)
        self.assertNotIn("think_loop_broken", res["timing"])
        self.assertNotIn("loop_broken", res["timing"])


if __name__ == "__main__":
    unittest.main()
