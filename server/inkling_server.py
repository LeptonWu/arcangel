#!/usr/bin/env python3
"""OpenAI-compatible server for ArcAngel, the engine in libinkling.so (Inkling 2 Mini, Qwen4-35B-A3B).

    inkling_server.py --model MODEL.gguf [--n-ctx 32768] [--port 8082 | --unix-socket PATH] [--reasoning-effort off]

Endpoints: GET / (web chat UI), GET /health, GET /v1/models, POST /v1/chat/completions (streaming and not, reasoning in
`reasoning_content`, OpenAI tool calls), POST /exit (localhost-only clean shutdown). One request at a time; the engine keeps the last conversation, so a
request that extends it only processes the new tokens. When a request diverges from what the engine holds
(for example the previous answer re-sent without its reasoning), the engine rolls back to the snapshot taken
at the end of the last prompt and continues from there.
"""
import argparse
import ctypes
import hashlib
import ipaddress
import json
import math
import os
import re
import select
import socket
import socketserver
import stat
import struct
import subprocess
import tempfile
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from contextlib import closing
from itertools import groupby
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

try:
    from . import prompt_filter, web_search, qwen4_image, qwen4_video
except ImportError:
    import qwen4_image, qwen4_video
    import prompt_filter
    import web_search

HERE = Path(__file__).resolve().parent

# The release: stable releases are tagged vX.Y.Z on main; the nightly branch carries the next version with "-dev".
__version__ = "1.2.1"


def version_string():
    """The release, plus the commit and branch when the server runs from a git checkout (not in the Docker image)."""
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True, timeout=2)
        out, br = git("rev-parse", "--short", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
        sha = out.stdout.strip() if out.returncode == 0 else None
        branch = br.stdout.strip() if br.returncode == 0 else "?"
    except (OSError, subprocess.SubprocessError, ValueError):
        sha = branch = None
    return f"{__version__} ({branch} {sha})" if sha else __version__

TEMPLATE_SHA256 = (HERE / "chat_template.sha256").read_text(encoding="ascii").strip()

APP_ICON_SVG_BYTES = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 192 192">'
    b'<rect width="192" height="192" rx="42" fill="#2563eb"/>'
    b'<path d="M96 34 48 152h22l10-26h32l10 26h22L96 34zm-9 74 9-26 9 26H87z" fill="#ffffff"/>'
    b'</svg>\n'
)

WEB_MANIFEST_BYTES = (json.dumps({
    "name": "ArcAngel Chat",
    "short_name": "ArcAngel",
    "description": "Local AI chat with live thinking, math, and HTML/SVG previews",
    "start_url": "/",
    "scope": "/",
    "display": "standalone",
    "background_color": "#f6f8fa",
    "theme_color": "#ffffff",
    "icons": [
        {"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any maskable"},
    ],
}) + "\n").encode("utf-8")

# special tokens of the Inkling 2 vocabulary
T_MODEL = "<|message_model|>"
T_THINK = "<|content_thinking|>"
T_TEXT = "<|content_text|>"
T_TOOL = "<|content_invoke_tool_json|>"
T_END = "<|end_message|>"
T_STOP = "<|content_model_end_sampling|>"


# --------------------------------------------------------------------------------------------------
# engine

class Engine:
    SNAP_PROMPT, SUSPEND_TMP, SUSPEND_ID, SNAP_ZERO = 0, 7, 8, 9

    def __init__(self, lib_path, model, n_ctx, chunk, kv_bits=8, stash_ram_gb=None, dspark_path=None, dflash2_dir=None):
        self.lib = ctypes.CDLL(str(lib_path))
        L = self.lib
        L.ink_open.restype = ctypes.c_void_p
        L.ink_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.ink_error.restype = ctypes.c_char_p
        L.ink_n_vocab.argtypes = [ctypes.c_void_p]
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        L.ink_prefill.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
        if hasattr(L, "ink_prefill_image"):
            L.ink_prefill_image.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_int, f32p, f32p]
        self.has_multi_image = hasattr(L, "ink_prefill_images")
        self.max_image_spans = L.ink_max_image_spans() if hasattr(L, "ink_max_image_spans") else 16
        if self.has_multi_image:
            L.ink_prefill_images.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int,
                                             i32p, i32p, i32p, ctypes.c_int, f32p, f32p]
        self.has_gpu_vision = hasattr(L, "ink_qwen4_vision_load") and hasattr(L, "ink_qwen4_vision_encode")
        if self.has_gpu_vision:
            u32p = ctypes.POINTER(ctypes.c_uint32)
            L.ink_qwen4_vision_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_qwen4_vision_load.restype = ctypes.c_int
            L.ink_qwen4_vision_encode.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags=("C_CONTIGUOUS", "WRITEABLE")),
                ctypes.c_size_t, u32p, u32p,
            ]
            L.ink_qwen4_vision_encode.restype = ctypes.c_int
            if hasattr(L, "ink_qwen4_vision_encode_pair"):
                types = L.ink_qwen4_vision_encode.argtypes
                L.ink_qwen4_vision_encode_pair.argtypes = types[:3] + [ctypes.c_uint32] * 2 + types[3:]
                L.ink_qwen4_vision_encode_pair.restype = ctypes.c_int
        L.ink_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, f32p]
        L.ink_step_argmax.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int]
        L.ink_step_argmax.restype = ctypes.c_int
        L.ink_verify.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
        L.ink_commit.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(L, "ink_verify_argmax"):
            L.ink_verify_argmax.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, i32p]
        if hasattr(L, "ink_dspark_open"):
            L.ink_dspark_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_dspark_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.ink_dspark_draft_greedy.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p]
            L.ink_dspark_backbone.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int]
            L.ink_dspark_markov_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, f32p]
        if hasattr(L, "ink_step_sample"):
            L.ink_step_sample.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_float, ctypes.c_uint64]
            L.ink_verify_sample.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64, i32p]
        if hasattr(L, "ink_step_sample_ex"):
            L.ink_step_sample_ex.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64]
            L.ink_verify_sample_ex.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64, i32p]
        if hasattr(L, "ink_penalty_reset"):
            L.ink_penalty_reset.argtypes = [ctypes.c_void_p]
        if hasattr(L, "ink_penalty_add"):
            L.ink_penalty_add.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int]
        if hasattr(L, "ink_step_sample_pen"):
            L.ink_step_sample_pen.argtypes = [
                ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_float,
                ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
            ]
            L.ink_verify_sample_pen.argtypes = [
                ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_uint64, i32p,
            ]
        self.gpu_sample = hasattr(L, "ink_step_sample") and os.environ.get("ARCANGEL_GPU_SAMPLE", "1") != "0"
        self.gpu_sample_ex = hasattr(L, "ink_step_sample_ex") and os.environ.get("ARCANGEL_GPU_SAMPLE", "1") != "0"
        self.gpu_sample_pen = (
            self.gpu_sample_ex
            and hasattr(L, "ink_step_sample_pen")
            and hasattr(L, "ink_penalty_reset")
            and hasattr(L, "ink_penalty_add")
        )
        if hasattr(L, "ink_dflash2_open"):
            L.ink_dflash2_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_dflash2_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.ink_dflash2_draft.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p, ctypes.c_int, i32p, f32p]
        L.ink_save.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ink_restore.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.ink_stash.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ink_drop.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if dflash2_dir:  # the drafter's needs while the engine plans (265 MiB of weights, 91 MiB of state, ~57 MiB of the
            os.environ["INK_RESERVE_MB"] = "420"  # engine's tap buffers); the safety margin is the engine's (vram_margin_bytes)
        self.h = L.ink_open(model.encode(), n_ctx, chunk, kv_bits)
        os.environ.pop("INK_RESERVE_MB", None)
        if not self.h:
            raise RuntimeError("engine: " + L.ink_error().decode())
        self.n_ctx = n_ctx
        self.kv_bits = kv_bits
        self.n_vocab = L.ink_n_vocab(self.h)
        # 0: Inkling 2 Mini, 1: Qwen4 (its own engine: MTP drafts, host sampling, suspend stash supported)
        self.arch = 0
        if hasattr(L, "ink_arch"):
            L.ink_arch.argtypes = [ctypes.c_void_p]
            self.arch = L.ink_arch(self.h)
        self.has_mtp = False
        if self.arch == 1:
            L.ink_mtp_draft.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p]
            self.has_mtp = True
            self.STASH_MIN = 1 << 30
            self._mtp_out = (ctypes.c_int32 * 16)()
        L.ink_chunk.argtypes = [ctypes.c_void_p]
        self.chunk = L.ink_chunk(self.h)
        self.max_check = 8  # tokens a check runs on the fast path (older libraries: 8)
        if hasattr(L, "ink_max_check"):
            L.ink_max_check.argtypes = [ctypes.c_void_p]
            self.max_check = L.ink_max_check(self.h)
        self.logits = np.zeros(self.n_vocab, dtype=np.float32)
        self.lp = self.logits.ctypes.data_as(f32p)
        self._vlogits = None
        self._dlogits = None
        self.has_dspark = False
        if dspark_path:
            if not hasattr(L, "ink_dspark_open"):
                raise RuntimeError("libinkling.so does not support --spec-dspark")
            self.check(L.ink_dspark_open(self.h, str(dspark_path).encode()))
            self.has_dspark = True
            self._dlogits = np.zeros(self.n_vocab, dtype=np.float32)
            self._dlp = self._dlogits.ctypes.data_as(f32p)
        self.has_dflash2 = False
        if dflash2_dir:
            if not hasattr(L, "ink_dflash2_open"):
                raise RuntimeError("libinkling.so does not support --spec-dflash2")
            mib = L.ink_dflash2_open(self.h, str(dflash2_dir).encode())
            if mib < 0:  # e.g. too little VRAM next to this context: serve without it
                print(f"DFlash2 drafter: not loaded ({L.ink_error().decode()}); speculative decoding without it", flush=True)
            else:
                print(f"DFlash2 drafter: {mib} MiB ({dflash2_dir})", flush=True)
                self.has_dflash2 = True
                self._d2tok = (ctypes.c_int32 * 7)()
        self.tokens = []  # what the engine has processed, in order
        self.image_spans = []  # [(start, width, height, sha256), ...] in self.tokens
        # host RAM per stashed prompt token: 8 full-attention slots x K and V x 8 heads x 128 dims (+1 slot if dspark),
        # plus the f16 scale per 32 values (the sliding-window slots add a fixed ~10-20 MB per stash)
        n_full_stash = 8 + (1 if self.has_dspark else 0)
        self.stash_bpt = n_full_stash * 2 * 1024 * (kv_bits / 8 + 2 / 32)
        if stash_ram_gb is None:  # default: a quarter of the machine's RAM
            try:
                kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
                stash_ram_gb = kb / 2**20 / 4
            except (OSError, StopIteration, ValueError):
                stash_ram_gb = 4.0
        self.stash_budget = stash_ram_gb * 2**30
        self.check(L.ink_save(self.h, self.SNAP_ZERO, 0))  # the empty state (zero convolution history)

    def close(self):
        if getattr(self, "h", None):
            if hasattr(self.lib, "ink_close"):
                self.lib.ink_close.argtypes = [ctypes.c_void_p]
                self.lib.ink_close(self.h)
            self.h = None

    def check(self, rc):
        if rc < 0:
            raise RuntimeError("engine: " + self.lib.ink_error().decode())
        return rc

    def prefill(self, toks, pos0):
        arr = (ctypes.c_int32 * len(toks))(*toks)
        self.check(self.lib.ink_prefill(self.h, arr, len(toks), pos0, self.lp))

    def step(self, tok, pos):
        self.check(self.lib.ink_step(self.h, tok, pos, self.lp))

    def step_argmax(self, tok, pos):
        return self.check(self.lib.ink_step_argmax(self.h, tok, pos))

    def verify(self, toks, pos0):
        n = len(toks)
        if self._vlogits is None or self._vlogits.shape[0] < n:
            self._vlogits = np.zeros((max(n, 8), self.n_vocab), dtype=np.float32)
        arr = (ctypes.c_int32 * n)(*toks)
        vp = self._vlogits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.check(self.lib.ink_verify(self.h, arr, n, pos0, vp))
        return self._vlogits[:n]

    def verify_argmax(self, toks, pos0):
        n = len(toks)
        if hasattr(self.lib, "ink_verify_argmax"):
            arr = (ctypes.c_int32 * n)(*toks)
            out = (ctypes.c_int32 * n)()
            self.check(self.lib.ink_verify_argmax(self.h, arr, n, pos0, out))
            return [int(out[i]) for i in range(n)]
        vl = self.verify(toks, pos0)
        return [int(np.argmax(vl[i])) for i in range(n)]

    def commit(self, keep):
        self.check(self.lib.ink_commit(self.h, keep))

    def step_sample(self, tok, pos, temp, seed):
        return self.check(self.lib.ink_step_sample(self.h, tok, pos, temp, seed))

    def verify_sample(self, toks, pos0, temp, seed):
        """Check toks[1:] as drafts with sampling on the GPU: (accepted count, next token)."""
        arr = (ctypes.c_int32 * len(toks))(*toks)
        nxt = ctypes.c_int32(0)
        a = self.check(self.lib.ink_verify_sample(self.h, arr, len(toks), pos0, temp, seed, ctypes.byref(nxt)))
        return a, int(nxt.value)

    def step_sample_ex(self, tok, pos, temp, top_p, top_k, seed):
        return self.check(self.lib.ink_step_sample_ex(self.h, tok, pos, temp, top_p, top_k, seed))

    def verify_sample_ex(self, toks, pos0, temp, top_p, top_k, seed):
        """Check toks[1:] as drafts with top-p/top-k GPU sampling: (accepted count, next token)."""
        arr = (ctypes.c_int32 * len(toks))(*toks)
        nxt = ctypes.c_int32(0)
        a = self.check(self.lib.ink_verify_sample_ex(self.h, arr, len(toks), pos0, temp, top_p, top_k, seed, ctypes.byref(nxt)))
        return a, int(nxt.value)

    def penalty_reset(self):
        self.check(self.lib.ink_penalty_reset(self.h))

    def penalty_add(self, toks):
        if not toks:
            return
        arr = (ctypes.c_int32 * len(toks))(*toks)
        self.check(self.lib.ink_penalty_add(self.h, arr, len(toks)))

    def step_sample_pen(self, tok, pos, temp, top_p, top_k, presence_penalty, seed):
        return self.check(self.lib.ink_step_sample_pen(self.h, tok, pos, temp, top_p, top_k, presence_penalty, seed))

    def verify_sample_pen(self, toks, pos0, temp, top_p, top_k, presence_penalty, seed):
        """Check toks[1:] as drafts with top-p/top-k and presence_penalty GPU sampling: (accepted count, next token)."""
        arr = (ctypes.c_int32 * len(toks))(*toks)
        nxt = ctypes.c_int32(0)
        a = self.check(self.lib.ink_verify_sample_pen(
            self.h, arr, len(toks), pos0, temp, top_p, top_k, presence_penalty, seed, ctypes.byref(nxt),
        ))
        return a, int(nxt.value)

    def dflash2_draft(self, last_tok, pos, max_k):
        """DFlash2 draft after last_tok and the number of its tokens worth checking (the engine's policy)."""
        rec = self.tokens[-7:]
        arr = (ctypes.c_int32 * max(1, len(rec)))(*rec)
        n = self.check(self.lib.ink_dflash2_draft(self.h, last_tok, pos, max_k, arr, len(rec), self._d2tok, None))
        return [int(self._d2tok[i]) for i in range(n)]

    def mtp_draft(self, last_tok, pos, k):
        """Qwen4: k greedy draft tokens from the MTP block after last_tok (the next check's first token) at pos."""
        n = self.check(self.lib.ink_mtp_draft(self.h, last_tok, pos, k, self._mtp_out))
        return [int(self._mtp_out[i]) for i in range(n)]

    def drafter_inject(self, n, pos0):
        """Give the draft model (DSpark or DFlash2) the target's hidden states of the n tokens just committed at pos0."""
        if self.has_dspark:
            self.check(self.lib.ink_dspark_inject(self.h, n, pos0))
        if self.has_dflash2:
            self.check(self.lib.ink_dflash2_inject(self.h, n, pos0))

    def dspark_draft_greedy(self, last_tok, pos0, k):
        out = (ctypes.c_int32 * k)()
        self.check(self.lib.ink_dspark_draft_greedy(self.h, last_tok, pos0, k, out))
        return [int(out[i]) for i in range(k)]

    def dspark_backbone(self, last_tok, pos0, k):
        self.check(self.lib.ink_dspark_backbone(self.h, last_tok, pos0, k))

    def dspark_markov_step(self, slot, prev_tok):
        self.check(self.lib.ink_dspark_markov_step(self.h, slot, prev_tok, self._dlp))
        return self._dlogits

    # Whole conversations stashed in host RAM (full KV up to their prompt end), so a short unrelated request
    # (opencode's titles and summaries) does not cost the main conversation a full re-read.
    STASH_MIN = 1024  # only conversations with prompts at least this long are worth stashing
    STASH_MAX = 2
    stash = None
    prompt_len = 0

    @staticmethod
    def lcp(a, b):
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    @staticmethod
    def lcp_mm(toks_a, spans_a, toks_b, spans_b):
        """Longest common prefix matching both token IDs and multimodal image spans."""
        n = Engine.lcp(toks_a, toks_b)
        sa = spans_a or ()
        sb = spans_b or ()
        i = 0
        while i < len(sa) and i < len(sb):
            a_s, a_w, a_h, a_sha = sa[i]
            b_s, b_w, b_h, b_sha = sb[i]
            if a_s >= n and b_s >= n:
                break
            if (a_s, a_w, a_h, a_sha) != (b_s, b_w, b_h, b_sha):
                return min(n, a_s, b_s)
            if a_s + a_w * a_h > n:
                return min(n, a_s)
            i += 1
        if i < len(sa) and sa[i][0] < n:
            return min(n, sa[i][0])
        if i < len(sb) and sb[i][0] < n:
            return min(n, sb[i][0])
        return n

    def _stash_active(self):
        if self.stash is None:
            self.stash, self.next_id = [], 10
        if self.prompt_len < self.STASH_MIN:
            return
        ptoks = self.tokens[:self.prompt_len]
        pspans = [sp for sp in getattr(self, "image_spans", ()) if sp[0] + sp[1] * sp[2] <= self.prompt_len]
        if any(item[1] == ptoks and (item[2] if len(item) > 2 else []) == pspans for item in self.stash):
            return
        sid = self.next_id
        self.next_id += 1
        self.check(self.lib.ink_stash(self.h, self.SNAP_PROMPT, sid))
        self.stash.append((sid, ptoks, pspans))
        self._trim_stash()

    def _trim_stash(self, keep=0):
        """Keep at most STASH_MAX stashes and within the host RAM budget (oldest go first); never drops the
        newest `keep` entries."""
        while len(self.stash) > keep and (len(self.stash) > self.STASH_MAX or
                              sum(len(item[1]) for item in self.stash) * self.stash_bpt > self.stash_budget):
            old = self.stash.pop(0)[0]
            self.lib.ink_drop(self.h, old)

    def load_image_prompt(self, toks, start, width, height, rows):
        # Legacy single-image path when libinkling.so lacks ink_prefill_images.
        self._stash_active()
        self.clear_image_prompt()
        arr = (ctypes.c_int32 * len(toks))(*toks)
        data = rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.check(self.lib.ink_prefill_image(self.h, arr, len(toks), start, width, height, data, self.lp))
        self.tokens = list(toks)
        self.image_spans = []
        return len(toks)

    def prefill_images(self, toks, pos0, images):
        """Prefill `toks` starting at `pos0` containing image spans `[(start, w, h, sha, rows), ...]`."""
        arr = (ctypes.c_int32 * len(toks))(*toks)
        n_img = len(images)
        starts = (ctypes.c_int32 * n_img)(*(s for s, _, _, _, _ in images))
        widths = (ctypes.c_int32 * n_img)(*(w for _, w, _, _, _ in images))
        heights = (ctypes.c_int32 * n_img)(*(h for _, _, h, _, _ in images))
        stacked = (np.ascontiguousarray(images[0][4], dtype=np.float32) if n_img == 1
                   else np.ascontiguousarray(np.concatenate([rows for _, _, _, _, rows in images], axis=0), dtype=np.float32))
        data = stacked.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.check(self.lib.ink_prefill_images(self.h, arr, len(toks), pos0, starts, widths, heights, n_img, data, self.lp))

    def clear_image_prompt(self):
        self.check(self.lib.ink_restore(self.h, self.SNAP_ZERO))
        self.lib.ink_drop(self.h, self.SNAP_PROMPT)
        self.tokens, self.image_spans, self.prompt_len = [], [], 0

    def load_vision(self, mmproj):
        if not getattr(self, "has_gpu_vision", False):
            raise RuntimeError("libinkling.so was built without GPU vision support")
        self.check(self.lib.ink_qwen4_vision_load(self.h, os.fsencode(mmproj)))

    def encode_image(self, image):
        rows = np.empty((1024, 2048), dtype=np.float32)
        width, height = ctypes.c_uint32(), ctypes.c_uint32()
        out = rows, rows.size, ctypes.byref(width), ctypes.byref(height)
        if isinstance(image, qwen4_video.FramePair):
            if not hasattr(self.lib, "ink_qwen4_vision_encode_pair"):
                raise ValueError("rebuild libinkling.so for video input")
            self.check(self.lib.ink_qwen4_vision_encode_pair(
                self.h, image.rgb, len(image.rgb), image.width, image.height, *out))
        else:
            self.check(self.lib.ink_qwen4_vision_encode(self.h, image, len(image), *out))
        count = int(width.value) * int(height.value)
        if not 0 < count <= len(rows):
            raise ValueError("invalid image embedding shape")
        # A short view would retain the full 8 MiB scratch allocation per video grid.
        result = rows[:count]
        return int(width.value), int(height.value), result.copy() if count < len(rows) else result

    def load_prompt(self, toks, images=None):
        """Bring the engine to the state after `toks` (and optional `images`), reusing KV when safe."""
        if len(toks) >= self.n_ctx:
            raise ValueError(f"prompt of {len(toks)} tokens does not fit the {self.n_ctx}-token context")
        want_spans = [(s, w, h, sha) for s, w, h, sha, _ in (images or ())]
        have_spans = getattr(self, "image_spans", [])
        lcp = self.lcp_mm(self.tokens, have_spans, toks, want_spans)
        best, best_l = None, 0
        for i, item in enumerate(self.stash or []):
            ptoks = item[1]
            pspans = item[2] if len(item) > 2 else ()
            l = self.lcp_mm(ptoks, pspans, toks, want_spans)
            if l > best_l:
                best, best_l = i, l
        if best is not None and best_l > lcp and best_l >= self.STASH_MIN:
            # an earlier conversation fits better: stash the live one, bring that one back
            picked = self.stash.pop(best)  # take it out first so stashing cannot evict it
            sid, ptoks = picked[0], picked[1]
            pspans = list(picked[2]) if len(picked) > 2 else []
            self._stash_active()
            self.stash.append((sid, ptoks, pspans))  # most recently used last
            self._trim_stash(keep=1)  # it is restored next
            pos = self.check(self.lib.ink_restore(self.h, sid))
            self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, pos))
            self.tokens, self.image_spans, self.prompt_len = list(ptoks), pspans, pos
            have_spans = self.image_spans
            lcp = self.lcp_mm(self.tokens, have_spans, toks, want_spans)
            print(f"cache: switched to a stashed conversation ({pos} tokens)", flush=True)
        elif lcp < self.STASH_MIN and self.prompt_len >= self.STASH_MIN:
            self._stash_active()  # about to overwrite a long conversation
        have = self.tokens
        if lcp == len(have) and lcp < len(toks):
            start = lcp  # the prompt extends what the engine holds
        else:
            # diverged (or nothing new): roll back to the prompt snapshot if it lies inside the shared prefix
            # (strictly before the prompt end, so there is at least one token to process), else start over
            pos = self.lib.ink_restore(self.h, self.SNAP_PROMPT)  # -1: no snapshot yet
            valid_spans = all(sp[0] + sp[1] * sp[2] <= pos for sp in have_spans if sp[0] < pos)
            if 0 < pos <= lcp and pos < len(toks) and valid_spans:
                start = pos
            else:
                self.check(self.lib.ink_restore(self.h, self.SNAP_ZERO))
                self.image_spans = []
                start = 0
        suffix_images = [img for img in (images or ()) if img[0] >= start]
        if suffix_images:
            self.prefill_images(toks[start:], start, suffix_images)
        else:
            self.prefill(toks[start:], start)
        self.tokens = list(toks)
        self.image_spans = list(want_spans)
        self.prompt_len = len(toks)
        self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, len(toks)))
        return len(toks) - start

    def estimate_stash_bytes(self, pos):
        """Approximate host RAM bytes needed to stash a conversation of `pos` tokens."""
        if self.arch == 1:
            kv_rb = 512 if self.kv_bits == 16 else 272 if self.kv_bits == 8 else 144
            return 64 * 1024 * 1024 + pos * (11 * 2 * 2 * kv_rb + 11 * 128)
        return 24 * 1024 * 1024 + int(pos * self.stash_bpt)

    def stash_live(self, slot_id=SUSPEND_ID):
        """Snapshot the active conversation + KV state to host RAM under `slot_id` and return its token/image state."""
        pos = len(self.tokens)
        self.check(self.lib.ink_save(self.h, self.SUSPEND_TMP, pos))
        self.check(self.lib.ink_stash(self.h, self.SUSPEND_TMP, slot_id))
        self.lib.ink_drop(self.h, self.SUSPEND_TMP)
        return (list(self.tokens), list(getattr(self, "image_spans", ())))

    def restore_stash(self, slot_id, saved_state):
        """Restore a stashed conversation from `slot_id`, dropping `slot_id` and stale `SNAP_PROMPT`."""
        if isinstance(saved_state, tuple):
            saved_tokens, saved_spans = saved_state
        else:
            saved_tokens, saved_spans = saved_state, []
        pos = self.check(self.lib.ink_restore(self.h, slot_id))
        if pos != len(saved_tokens):
            raise RuntimeError(f"stash restore position mismatch: {pos} != {len(saved_tokens)}")
        self.lib.ink_drop(self.h, slot_id)
        self.lib.ink_drop(self.h, self.SNAP_PROMPT)
        self.tokens = list(saved_tokens)
        self.image_spans = list(saved_spans)
        self.prompt_len = 0

    def drop_stash(self, slot_id):
        """Free a host-RAM stash slot."""
        self.lib.ink_drop(self.h, slot_id)


# --------------------------------------------------------------------------------------------------
# chat template

def _tojson(value, indent=None, sort_keys=False, separators=None, ensure_ascii=False):
    return json.dumps(value, indent=indent, sort_keys=sort_keys, separators=separators, ensure_ascii=ensure_ascii)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def load_template(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise ValueError(f"SHA-256 checksum mismatch for chat template: {path}")
    # the Hugging Face {% generation %} block only marks assistant text for training; render its contents
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", raw.decode("utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals = {"namespace": env.globals["namespace"], "raise_exception": _raise}
    env.filters = {name: env.filters[name] for name in ("dictsort", "float", "trim")}
    env.filters["tojson"] = _tojson
    return env.from_string(src)


def gguf_arch(path):
    """general.architecture of a GGUF file ("" when it cannot be read)."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            f.read(4 + 8)
            nkv = int.from_bytes(f.read(8), "little")
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            for _ in range(min(nkv, 64)):
                k = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
                t = int.from_bytes(f.read(4), "little")
                if t == 8:
                    v = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
                    if k == "general.architecture":
                        return v
                elif t in sizes:
                    f.read(sizes[t])
                else:
                    return ""  # an array before the architecture key: not expected
    except OSError:
        pass
    return ""


def load_template_qwen4(path):
    """The Qwen4 template as the GGUF carries it (qwen4_assets); rendered in the same sandbox."""
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", Path(path).read_text(encoding="utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals = {"namespace": env.globals["namespace"], "raise_exception": _raise}
    env.filters = {name: env.filters[name] for name in ("default", "trim", "items", "sort", "string", "dictsort")}
    env.filters["tojson"] = _tojson
    return env.from_string(src)


# Qwen4: tokenizer.json (byte-level BPE, llama.cpp's "qwen4" pre-tokenizer: the Qwen3.5 split, whole-word vocabulary
# hits before merges) and chat_template.jinja come from the model's own GGUF metadata
QWEN4_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
               r"|\s+(?!\S)|\s+")
_GGUF_T = {0: ('B', 1), 1: ('b', 1), 2: ('H', 2), 3: ('h', 2), 4: ('I', 4), 5: ('i', 4), 6: ('f', 4), 7: ('?', 1),
           10: ('Q', 8), 11: ('q', 8), 12: ('d', 8)}


def gguf_meta(path, want):
    """The metadata keys in `want` of a GGUF file."""
    out = {}
    with open(path, 'rb') as f:
        def rd(fmt, n):
            return struct.unpack('<' + fmt, f.read(n))[0]

        def rstr():
            return f.read(rd('Q', 8)).decode('utf-8', 'surrogatepass')

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                at, n = rd('I', 4), rd('Q', 8)
                return [rval(at) for _ in range(n)]
            fmt, n = _GGUF_T[t]
            return rd(fmt, n)

        if f.read(4) != b'GGUF':
            raise ValueError(f"{path}: not a GGUF file")
        rd('I', 4)
        rd('Q', 8)
        nkv = rd('Q', 8)
        for _ in range(nkv):
            k = rstr()
            v = rval(rd('I', 4))
            if k in want:
                out[k] = v
    return out


def build_qwen4_assets(gguf, out):
    meta = gguf_meta(gguf, {"tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
                            "tokenizer.ggml.merges", "tokenizer.chat_template"})
    if meta.get("tokenizer.ggml.model") != "gpt2" or meta.get("tokenizer.ggml.pre") != "qwen4":
        raise ValueError("expected a gpt2 / qwen4 tokenizer in the GGUF")
    toks, types, merges = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"], meta["tokenizer.ggml.merges"]
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
              "special": True} for i, (t, ty) in enumerate(zip(toks, types)) if ty in (3, 4)]
    tj = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN4_SPLIT}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "", "end_of_word_suffix": "",
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": {t: i for i, t in enumerate(toks)}, "merges": [m.split(" ", 1) for m in merges]},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    (out / "chat_template.jinja").write_text(meta["tokenizer.chat_template"], encoding="utf-8")


def qwen4_assets(model):
    """tokenizer.json and chat_template.jinja for a Qwen4 GGUF, built from its metadata once (cached by file) in
    $XDG_CACHE_HOME/arcangel (else ~/.cache/arcangel; the temporary directory when neither is writable, e.g. in a
    container)."""
    st = os.stat(model)
    key = hashlib.sha256(f"{Path(model).resolve()}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:16]
    bases = [Path(os.environ["XDG_CACHE_HOME"])] if os.environ.get("XDG_CACHE_HOME") else []
    bases += [Path.home() / ".cache", Path(tempfile.gettempdir())]
    err = None
    for base in bases:
        out = base / "arcangel" / f"qwen4-{key}"
        if (out / "tokenizer.json").exists() and (out / "chat_template.jinja").exists():
            return out
        try:
            build_qwen4_assets(model, out)
            return out
        except OSError as e:  # not writable: the next place
            err = e
    raise RuntimeError(f"could not write the Qwen4 tokenizer and chat template: {err}")


def normalise_messages(messages):
    """OpenAI messages -> what the Inkling template expects (tool call arguments as objects)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                tcs.append(tc)
            m["tool_calls"] = tcs
        if m.get("role") == "developer":
            m["role"] = "system"
        out.append(m)
    return out


# --------------------------------------------------------------------------------------------------
# sampling and output parsing

def resolve_reasoning_effort(body, default_effort="off", qwen4=True):
    """Resolve client reasoning_effort / enable_thinking with Qwen4 normalization."""
    kw = dict(body.get("chat_template_kwargs") or {})
    raw_effort = body.get("reasoning_effort") or kw.get("reasoning_effort")
    enable_thinking = kw.get("enable_thinking")
    if enable_thinking is None:
        enable_thinking = body.get("enable_thinking")
    effort_def = (raw_effort is None or raw_effort == "") and (enable_thinking is None)
    effort = raw_effort if raw_effort else default_effort
    if qwen4:
        if isinstance(effort, str):
            effort = effort.strip().lower()
        if effort not in ("xhigh", "high", "low", "off"):
            effort = "high" if effort == "medium" else "off"
        if enable_thinking is False:
            effort = "off"
        elif enable_thinking is True and effort == "off":
            effort = "high"
        thinking = effort != "off"
    else:
        thinking = True
    return effort, thinking, effort_def


def resolve_sampling(body, thinking, cli_temperature=None, effort=None, effort_def=False):
    """Resolve mode-aware sampling defaults, greedy guard, and concise request log line."""
    if thinking:
        def_temp, def_top_p, def_top_k, def_pres = 1.0, 0.95, 20, 0.0
    else:
        def_temp, def_top_p, def_top_k, def_pres = 0.7, 0.80, 20, 1.5
    if cli_temperature is not None:
        def_temp = float(cli_temperature)

    temp_def = body.get("temperature") is None
    top_p_def = body.get("top_p") is None
    top_k_def = body.get("top_k") is None
    pres_def = body.get("presence_penalty") is None

    temp = def_temp if temp_def else float(body["temperature"])
    top_p = def_top_p if top_p_def else float(body["top_p"])
    top_k = def_top_k if top_k_def else int(body["top_k"])
    presence_penalty = def_pres if pres_def else float(body["presence_penalty"])
    if pres_def and temp <= 0:
        presence_penalty = 0.0

    ignored = {
        k: body[k]
        for k in ("min_p", "repetition_penalty", "repeat_penalty", "frequency_penalty")
        if body.get(k) is not None
    }
    think_str = f"thinking={effort}{'(def)' if effort_def else ''}" if effort is not None else f"thinking={'on' if thinking else 'off'}"
    parts = [
        f"temp={temp:g}{'(def)' if temp_def else ''}",
        f"top_p={top_p:g}{'(def)' if top_p_def else ''}",
        f"top_k={top_k}{'(def)' if top_k_def else ''}",
        f"pres={presence_penalty:g}{'(def)' if pres_def else ''}",
        think_str,
    ]
    if body.get("seed") is not None:
        parts.append(f"seed={body['seed']}")
    if ignored:
        parts.append(f"ignored={ignored}")
    return temp, top_p, top_k, presence_penalty, "sampling: " + ", ".join(parts)


def _apply_presence_penalty(logits, presence_penalty, seen=None, extra=()):
    if not presence_penalty:
        return logits
    ids = {int(tid) for tid in (seen or ())}
    if extra:
        ids.update(int(tid) for tid in extra)
    n_vocab = logits.size
    ids = [tid for tid in ids if 0 <= tid < n_vocab]
    if not ids:
        return logits
    out = logits.copy()
    out[ids] -= float(presence_penalty)
    return out


def filtered_probs(logits, temperature, top_p, top_k, presence_penalty=0.0, seen=None, extra=()):
    logits = _apply_presence_penalty(logits, presence_penalty, seen=seen, extra=extra)
    k = top_k if top_k and top_k > 0 else 4096
    k = min(k, logits.size)
    idx = np.argpartition(logits, -k)[-k:]
    vals = logits[idx].astype(np.float64) / temperature
    order = np.argsort(-vals)
    idx, vals = idx[order], vals[order]
    p = np.exp(vals - vals[0])
    p /= p.sum()
    if 0 < top_p < 1:
        keep = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        idx, p = idx[:keep], p[:keep] / p[:keep].sum()
    return idx, p


def sample(logits, temperature, top_p, top_k, rng, presence_penalty=0.0, seen=None, extra=()):
    if temperature <= 0:
        logits = _apply_presence_penalty(logits, presence_penalty, seen=seen, extra=extra)
        return int(np.argmax(logits))
    idx, p = filtered_probs(logits, temperature, top_p, top_k, presence_penalty=presence_penalty, seen=seen, extra=extra)
    return int(rng.choice(idx, p=p))


def verify_accept_greedy(draft, pred):
    for a, d in enumerate(draft):
        if pred[a] != d:
            return a, int(pred[a])
    return len(draft), int(pred[len(draft)])


def verify_accept_probabilistic(draft, vlogits, temperature, top_p, top_k, rng,
                                presence_penalty=0.0, seen=None, first_tok=None):
    prefix = [] if first_tok is None else [first_tok]
    for a, d in enumerate(draft):
        idx, p = filtered_probs(
            vlogits[a], temperature, top_p, top_k,
            presence_penalty=presence_penalty, seen=seen, extra=prefix,
        )
        matches = np.nonzero(idx == d)[0]
        pd = float(p[matches[0]]) if matches.size else 0.0
        if pd >= 1.0 or (pd > 0.0 and rng.random() < pd):
            prefix.append(d)
            continue
        if matches.size:
            p = p.copy()
            p[matches[0]] = 0.0
            s = float(p.sum())
            p = p / s if s > 0.0 else np.ones_like(p) / p.size
        return a, int(rng.choice(idx, p=p))
    return len(draft), sample(
        vlogits[len(draft)], temperature, top_p, top_k, rng,
        presence_penalty=presence_penalty, seen=seen, extra=prefix,
    )


def verify_accept_spec_probabilistic(draft, draft_q, vlogits, temperature, top_p, top_k, rng,
                                     presence_penalty=0.0, seen=None, first_tok=None):
    """Lossless speculative rejection sampling given draft distribution q per slot (idx, probs)."""
    prefix = [] if first_tok is None else [first_tok]
    for a, d in enumerate(draft):
        idx_p, p = filtered_probs(
            vlogits[a], temperature, top_p, top_k,
            presence_penalty=presence_penalty, seen=seen, extra=prefix,
        )
        idx_q, q = draft_q[a]
        mp = np.nonzero(idx_p == d)[0]
        p_d = float(p[mp[0]]) if mp.size else 0.0
        mq = np.nonzero(idx_q == d)[0]
        q_d = float(q[mq[0]]) if mq.size else 0.0
        if q_d > 0.0 and rng.random() < min(1.0, p_d / q_d):
            prefix.append(d)
            continue
        q_map = dict(zip(idx_q.tolist(), q.tolist()))
        q_on_p = np.array([q_map.get(int(tid), 0.0) for tid in idx_p], dtype=np.float64)
        res = np.maximum(0.0, p - q_on_p)
        s = float(res.sum())
        if s > 0.0:
            return a, int(rng.choice(idx_p, p=res / s))
        return a, int(rng.choice(idx_p, p=p))
    return len(draft), sample(
        vlogits[len(draft)], temperature, top_p, top_k, rng,
        presence_penalty=presence_penalty, seen=seen, extra=prefix,
    )


class PromptLookupDrafter:
    """N-gram suffix matcher over prompt + accepted tokens (never matches the live suffix itself)."""

    def __init__(self, seq=(), min_match=8, n_grams=(16, 8)):
        self.min_match = min_match
        self.n_grams = tuple(sorted({n for n in n_grams if n >= min_match} | {min_match}, reverse=True))
        self.seq = []
        self.idx = {}
        self.reset(seq)

    def _index_at(self, end):
        for n in self.n_grams:
            if end >= n:
                self.idx[(n, tuple(self.seq[end - n:end]))] = end

    def reset(self, seq):
        self.seq = list(seq)
        self.idx = {}
        for end in range(1, len(self.seq)):
            self._index_at(end)

    def append(self, tok):
        self.seq.append(tok)
        if len(self.seq) > 1:
            self._index_at(len(self.seq) - 1)

    def propose(self, max_k):
        if max_k <= 0:
            return []
        for n in self.n_grams:
            if len(self.seq) >= n:
                j = self.idx.get((n, tuple(self.seq[-n:])))
                if j is not None:
                    return list(self.seq[j:j + max_k])
        return []


class OutputParser:
    """Turns generated token ids into reasoning / text deltas and tool calls, as they arrive."""

    def __init__(self, tok, ids):
        self.tok = tok
        self.ids = ids
        self.mode = None  # None (between blocks), "header", "think", "text", "tool"
        self.block = []   # token ids of the current block's body
        self.sent = ""    # text of the current block already emitted
        self.anchor_ids = []
        self.anchor_text = ""
        self.pending = []
        self.header = []  # token ids of a tool header (the tool's name)
        self.tool_calls = []
        self.events = []  # (kind, value): ("reasoning", str) / ("content", str) / ("tool", dict)

    def _reset_block(self, mode, tok_list=None):
        self.mode = mode
        self.block = list(tok_list) if tok_list else []
        self.sent = ""
        self.anchor_ids = []
        self.anchor_text = ""
        self.pending = list(tok_list) if tok_list else []

    def _set_anchor(self):
        cand = self.pending[-1:]
        cand_txt = self.tok.decode(cand, skip_special_tokens=False)
        if not cand_txt.endswith("\ufffd") and not cand_txt.startswith("\ufffd"):
            self.anchor_ids, self.anchor_text = cand, cand_txt
            return
        cand = (self.anchor_ids + self.pending)[-4:]
        cand_txt = self.tok.decode(cand, skip_special_tokens=False)
        if not cand_txt.endswith("\ufffd") and not cand_txt.startswith("\ufffd"):
            self.anchor_ids, self.anchor_text = cand, cand_txt
        else:
            self.anchor_ids, self.anchor_text = [], ""

    def _flush(self, final=False):
        if not self.pending:
            return
        chunk = self.tok.decode(self.anchor_ids + self.pending, skip_special_tokens=False)
        if not final and chunk.endswith("\ufffd"):
            return  # a multi-byte character is not complete yet
        if chunk.startswith(self.anchor_text):
            new = chunk[len(self.anchor_text):]
            if new and self.mode in ("think", "text"):
                self.events.append(("reasoning" if self.mode == "think" else "content", new))
            self.sent += new
            self._set_anchor()
            self.pending = []
            return
        # Fallback if a token alters the decoded anchor boundary
        text = self.tok.decode(self.block, skip_special_tokens=False)
        if not final and text.endswith("\ufffd"):
            return
        new = text[len(self.sent):]
        if new and self.mode in ("think", "text"):
            self.events.append(("reasoning" if self.mode == "think" else "content", new))
        self.sent = text
        self._set_anchor()
        self.pending = []

    def feed(self, t):
        i = self.ids
        if t == i[T_MODEL]:
            self._reset_block("header")
            self.header = []
        elif self.mode == "header" and t == i[T_THINK]:
            self.mode = "think"
        elif self.mode == "header" and t == i[T_TEXT]:
            self.mode = "text"
        elif self.mode == "header" and t == i[T_TOOL]:
            self.mode = "tool"
        elif t == i[T_END]:
            if self.mode in ("think", "text"):
                self._flush(final=True)
            elif self.mode == "tool":
                self._close_tool()
            self._reset_block(None)
        elif self.mode == "header":
            self.header.append(t)
        elif self.mode in ("think", "text", "tool"):
            self.block.append(t)
            if self.mode != "tool":
                self.pending.append(t)
                self._flush()
        else:
            # text outside any block (should not happen): treat as content
            self._reset_block("text", [t])
            self._flush()

    def _close_tool(self):
        name = self.tok.decode(self.header, skip_special_tokens=False).strip()
        body = self.tok.decode(self.block, skip_special_tokens=False)
        try:
            obj = json.loads(body)
            args = obj.get("args", {})
            name = obj.get("name", name) or name
        except json.JSONDecodeError:
            args = {"_raw": body}
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(call)
        self.events.append(("tool", call))

    def take(self):
        ev, self.events = self.events, []
        return ev


class Qwen4Parser:
    """Qwen4 output: reasoning until </think> (the prompt opens <think>), then text; tool calls as
    <tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>."""

    def __init__(self, tok, thinking):
        self.tok = tok
        self.think_end = tok.token_to_id("</think>")
        self.tool_start = tok.token_to_id("<tool_call>")
        self.tool_end = tok.token_to_id("</tool_call>")
        self.mode = "think" if thinking else "text"
        self.block = []    # token ids of the current block (tool bodies are parsed whole)
        self.pending = []  # ids not yet emitted
        self.anchor = []   # the last emitted ids, decoded with the pending ones so multi-token characters join up
        self.started = False  # something emitted in this block (leading newlines are dropped before that)
        self.tool_calls = []
        self.events = []

    def _flush(self, final=False):
        if self.mode not in ("think", "text") or not self.pending:
            return
        a = self.tok.decode(self.anchor, skip_special_tokens=False) if self.anchor else ""
        full = self.tok.decode(self.anchor + self.pending, skip_special_tokens=False)
        if not final and full.endswith("\ufffd"):
            return  # a multi-byte character is not complete yet
        new = full[len(a):] if full.startswith(a) else full
        if not self.started:
            new = new.lstrip("\n")
        if new:
            self.events.append(("reasoning" if self.mode == "think" else "content", new))
            self.started = True
        self.anchor = (self.anchor + self.pending)[-3:]
        self.pending = []

    def _switch(self, mode):
        self._flush(final=True)
        self.mode, self.block, self.pending, self.anchor, self.started = mode, [], [], [], False

    def feed(self, t):
        if t == self.think_end and self.mode == "think":
            self._switch("text")
        elif t == self.tool_start:
            self._switch("tool")
        elif t == self.tool_end and self.mode == "tool":
            self._close_tool()
            self._switch("text")
        elif self.mode == "tool":
            self.block.append(t)
        else:
            self.pending.append(t)
            self._flush()

    def _close_tool(self):
        body = self.tok.decode(self.block, skip_special_tokens=False)
        m = re.search(r"<function=([^>\n]+)>", body)
        name = m.group(1).strip() if m else ""
        args = {}
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            val = pm.group(2)
            try:
                args[pm.group(1).strip()] = json.loads(val)
            except (json.JSONDecodeError, ValueError):
                args[pm.group(1).strip()] = val
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(call)
        self.events.append(("tool", call))

    def take(self):
        ev, self.events = self.events, []
        return ev


def detect_repetition_loop(tokens, in_think=False):
    """Detect degenerate repeating suffix or collapsed n-gram diversity in generated tokens."""
    min_span = 256 if in_think else 384
    if len(tokens) < min_span:
        return None
    rev = tokens[-2048:][::-1]
    n = len(rev)
    limit = min(512, n // 2)
    z = [0] * (limit + 1)
    l = r = 0
    for i in range(1, limit + 1):
        zi = min(r - i + 1, z[i - l]) if i <= r else 0
        while i + zi < n and rev[zi] == rev[i + zi]:
            zi += 1
        z[i] = zi
        if i + zi - 1 > r:
            l, r = i, i + zi - 1
        span = i + zi
        reps = span / i
        if in_think:
            if (span >= 256 and reps >= 4.0) or (i > 256 and span >= 768 and reps >= 3.0):
                return {"kind": "exact", "period": i, "span": span, "repeats": round(reps, 2)}
        else:
            if (span >= 384 and reps >= 6.0) or (i >= 128 and span >= 512 and reps >= 4.0):
                return {"kind": "exact", "period": i, "span": span, "repeats": round(reps, 2)}

    if in_think and len(tokens) >= 1536:
        w = tokens[-1536:]
        total = len(w) - 7
        uniq = len(set(zip(w, w[1:], w[2:], w[3:], w[4:], w[5:], w[6:], w[7:])))
        if uniq / total <= 0.15:
            return {"kind": "ngram", "window": 1536, "unique_ratio": round(uniq / total, 3)}
    return None


# --------------------------------------------------------------------------------------------------
# HTTP

class _Ticket:
    def __init__(self, priority):
        self.priority = priority


class PriorityTurn:
    """Two-tier FIFO scheduler: high-priority requests preempt active low-priority generation."""

    def __init__(self):
        self.cond = threading.Condition(threading.Lock())
        self.high_q = deque()
        self.low_q = deque()
        self.active = None
        self.suspended_low = None
        self.closing = False
        self.stale_stashes = []

    def _can_run(self, ticket):
        if self.active is not None:
            return False
        if ticket.priority == "high":
            return bool(self.high_q) and self.high_q[0] is ticket
        return not self.high_q and self.suspended_low is None and bool(self.low_q) and self.low_q[0] is ticket

    def _queue_pos(self, ticket):
        if ticket.priority == "high":
            return list(self.high_q).index(ticket) + 1
        return len(self.high_q) + (1 if self.suspended_low is not None else 0) + list(self.low_q).index(ticket) + 1

    def acquire(self, priority, gone_fn, on_wait=None):
        """Join the priority queue and wait until holding exclusive GPU access, or return None if gone/closing."""
        ticket = _Ticket(priority)
        q = self.high_q if priority == "high" else self.low_q
        with self.cond:
            if self.closing or gone_fn():
                return None
            q.append(ticket)
            self.cond.notify_all()
        while True:
            with self.cond:
                if self.closing or gone_fn():
                    try:
                        q.remove(ticket)
                    except ValueError:
                        pass
                    self.cond.notify_all()
                    return None
                if self._can_run(ticket):
                    q.popleft()
                    self.active = ticket
                    self.cond.notify_all()
                    return ticket
                pos = self._queue_pos(ticket)
            if on_wait is not None:
                on_wait(pos)
            with self.cond:
                if self.closing or self._can_run(ticket):
                    continue
                self.cond.wait(timeout=1.0)

    def should_preempt(self, ticket):
        with self.cond:
            return not self.closing and ticket.priority == "low" and bool(self.high_q)

    def yield_to_high(self, ticket, gone_fn, on_wait=None):
        """Park a stashed low-priority ticket until all high-priority requests finish, then re-acquire."""
        with self.cond:
            self.suspended_low = ticket
            if self.active is ticket:
                self.active = None
            self.cond.notify_all()
        while True:
            if on_wait is not None:
                on_wait()
            with self.cond:
                if self.closing or gone_fn():
                    if self.suspended_low is ticket:
                        self.suspended_low = None
                    self.cond.notify_all()
                    return "cancelled"
                if self.active is None and not self.high_q and not self.closing:
                    self.suspended_low = None
                    self.active = ticket
                    self.cond.notify_all()
                    return "resumed"
                self.cond.wait(timeout=1.0)

    def release(self, ticket):
        with self.cond:
            if self.active is ticket:
                self.active = None
            if self.suspended_low is ticket:
                self.suspended_low = None
            self.cond.notify_all()

    def mark_stale_stash(self, slot_id):
        with self.cond:
            self.stale_stashes.append(slot_id)

    def take_stale_stashes(self):
        with self.cond:
            out, self.stale_stashes = self.stale_stashes, []
            return out

    def stats(self):
        with self.cond:
            return {
                "busy": self.active is not None,
                "queued_high": len(self.high_q),
                "queued_low": len(self.low_q),
                "suspended": self.suspended_low is not None,
            }

    def acquire_shutdown(self, timeout=15.0):
        deadline = time.monotonic() + timeout
        with self.cond:
            self.closing = True
            self.cond.notify_all()
            while self.active is not None and time.monotonic() < deadline:
                self.cond.wait(timeout=0.2)


class Server:
    qwen4 = False  # set by __init__ for a Qwen4 GGUF (tests build a Server without it)

    def __init__(self, args):
        self.args = args
        self.qwen4 = gguf_arch(args.model) == "qwen4exp"
        lib = Path(args.lib) if args.lib else HERE.parent / "build" / "libinkling.so"
        self.mmproj = getattr(args, "mmproj", None)
        self.vision = None
        self.vision_cache = None
        if self.mmproj:
            if not self.qwen4:
                raise ValueError("--mmproj requires a Qwen4 model")
            meta = gguf_meta(self.mmproj, {"general.name", "clip.vision.projection_dim",
                                         "clip.projector_type", "clip.vision.is_deepstack_layers"})
            if (meta.get("general.name") != "Qwen4-35B-A3B" or meta.get("clip.vision.projection_dim") != 2048
                    or meta.get("clip.projector_type") != "qwen3vl_merger"
                    or any(meta.get("clip.vision.is_deepstack_layers", []))):
                raise ValueError("expected a matching Qwen4-35B-A3B projector")
        if self.qwen4:
            assets = Path(args.assets) if args.assets else qwen4_assets(args.model)
            self.tmpl = load_template_qwen4(assets / "chat_template.jinja")
            self.tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
            self.ids = {T_STOP: self.tok.token_to_id("<|im_end|>")}
            if self.mmproj:
                meta = gguf_meta(args.model, {"qwen4exp.ple.image_token_id", "qwen4exp.rope.dimension_sections"})
                self.image_pad = self.tok.token_to_id("<|image_pad|>")
                if (self.image_pad is None or meta.get("qwen4exp.ple.image_token_id") != self.image_pad
                        or meta.get("qwen4exp.rope.dimension_sections") != [11, 11, 10, 0]):
                    raise ValueError("incompatible Qwen4 image token or RoPE layout")
            if args.name == "inkling-2-mini":
                args.name = "qwen4-35b-a3b"
        else:
            assets = Path(args.assets) if args.assets else HERE
            self.tmpl = load_template(assets / "chat_template.jinja")
            self.tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
            self.ids = {s: self.tok.token_to_id(s) for s in (T_MODEL, T_THINK, T_TEXT, T_TOOL, T_END, T_STOP)}
        self.eos_id = self.tok.token_to_id("<|endoftext|>")
        dspark_path = getattr(args, "spec_dspark", None)
        dflash2_dir = None if getattr(args, "no_spec_dflash2", False) else getattr(args, "spec_dflash2", None)
        if dspark_path and bool(getattr(args, "spec_copy", False)):
            raise ValueError("--spec-dspark and --spec-copy are mutually exclusive")
        if dspark_path and dflash2_dir:
            raise ValueError("--spec-dspark and --spec-dflash2 are mutually exclusive")
        # With expert offloading, checks run the offloaded layers' experts on the CPU, batched over the check's tokens
        # (CpuExperts::run_batch), next to the cached ones on the GPU: copy drafting and DFlash2 work there too
        # (B580, UD-Q4_K_XL offload: +5% prose, +21% new code, +64% a file rewrite). ARCANGEL_OFFLOAD_SPEC=0 turns them
        # off there; DSpark stays off with offloading.
        offload = os.environ.get("INK_OFFLOAD", "none") not in ("", "none")
        if offload and (dspark_path or dflash2_dir or getattr(args, "spec_copy", False)):
            if os.environ.get("ARCANGEL_OFFLOAD_SPEC", "") == "0":
                print("speculative decoding: off with expert offloading (ARCANGEL_OFFLOAD_SPEC=0)", flush=True)
                dflash2_dir = None
                args.spec_dflash2 = None
                args.spec_copy = False
            elif dspark_path:
                print("speculative decoding: DSpark is not used with expert offloading", flush=True)
            dspark_path = None
            args.spec_dspark = None
        t0 = time.time()
        self.eng = Engine(lib, args.model, args.n_ctx, args.chunk, args.kv_bits, args.stash_ram_gb, dspark_path=dspark_path,
                          dflash2_dir=dflash2_dir)
        if self.mmproj and not hasattr(self.eng.lib, "ink_prefill_image"):
            raise RuntimeError("rebuild libinkling.so with Qwen4 image support")
        if self.mmproj:
            use_cpu_vision = os.environ.get("ARCANGEL_VISION_CPU", "") == "1"
            if not use_cpu_vision and getattr(self.eng, "has_gpu_vision", False):
                self.eng.load_vision(self.mmproj)
                self.vision = qwen4_image.GpuVision(
                    self.eng.encode_image, supports_video=hasattr(self.eng.lib, "ink_qwen4_vision_encode_pair"))
                print("vision: GPU encoder active", flush=True)
            else:
                vision_lib = lib.absolute().with_name("libqwen4_vision.so")
                if not vision_lib.is_file():
                    raise ValueError(f"missing {vision_lib}, build the inkling-vision target")
                self.vision = qwen4_image.Vision(args.model, self.mmproj, lib=vision_lib)
                print("vision: CPU encoder active", flush=True)
            self.vision_cache = qwen4_image.VisionCache(max_entries=qwen4_video.MAX_GROUPS + 16, max_bytes=768 * 1024 ** 2)
            try:
                self.video_decoder = qwen4_video.decoder(lib.absolute().with_name("libqwen4_video.so"))
            except (OSError, AttributeError) as exc:
                self.video_decoder = None
                print(f"video disabled: {exc}", flush=True)
            self.video_enabled = bool(self.eng.has_multi_image and self.video_decoder
                                      and self.eng.max_image_spans >= qwen4_video.MAX_GROUPS + 16
                                      and self.tok.token_to_id("<|video_pad|>") is not None
                                      and self.vision.supports_video)
        self.version = version_string()
        tp = os.environ.get("ARCANGEL_TP", "")
        tp_note = f", tensor parallel over devices {os.environ.get('ARCANGEL_TP_DEVS') or 'auto'} (EXPERIMENTAL)" if tp not in ("", "0", "1") else ""
        print(f"ArcAngel {self.version}: engine ready in {time.time() - t0:.1f} s: context {args.n_ctx}, {args.kv_bits}-bit KV cache, prompt chunk {self.eng.chunk}, vocab {self.eng.n_vocab}{tp_note}", flush=True)
        self.model_info = {
            "id": args.name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "arcangel",
            "aliases": [args.name],
            "tags": [],
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "context_length": self.eng.n_ctx,
            "meta": {"n_ctx": self.eng.n_ctx, "n_vocab": self.eng.n_vocab},
        }
        self.sched = PriorityTurn()
        key_arg = getattr(args, "tavily_key_file", None)
        key_files = [key_arg] if key_arg else [HERE.parent / "build" / "sk", Path("/models/sk")]
        tavily_sock = getattr(args, "tavily_unix_socket", None) or None
        daily_cap = int(getattr(args, "tavily_daily_cap", 35))
        self.tavily = web_search.TavilyClient(key_files=key_files, unix_socket=tavily_sock, daily_cap=daily_cap)
        pf_cfg = getattr(args, "prompt_filter_config", None) or None
        pf_path = prompt_filter.resolve_config_path(pf_cfg, model_path=getattr(args, "model", None))
        self.prompt_filter = prompt_filter.PromptFilter.from_file(pf_path)
        if self.prompt_filter is not None and self.prompt_filter.active:
            n_active = sum(1 for r in self.prompt_filter.rules if r.enabled)
            print(f"prompt_filter: loaded {n_active} active rule(s) (mode={self.prompt_filter.mode}) from {pf_path}", flush=True)
        elif pf_path is not None:
            if self.prompt_filter is None:
                print(f"prompt_filter: config not found at {pf_path}; disabled", flush=True)
            else:
                print(f"prompt_filter: disabled in {pf_path}", flush=True)
        # running totals for GET /stats (the Omarchy panel's speed line); written only while holding GPU turn
        self.stats = {"started": int(time.time()), "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "gen_s": 0.0, "last": None, "last_at": None}

    def web_search_available(self, public=False, pub_guard=None):
        tavily = getattr(self, "tavily", None)
        if tavily is None:
            return False
        if public and (pub_guard is None or not getattr(pub_guard, "search_enabled", False)):
            return False
        return tavily.is_available()

    def _render_prompt(self, body):
        effort, thinking, effort_def = resolve_reasoning_effort(body, self.args.reasoning_effort, qwen4=self.qwen4)
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":
            tools = None
        prompt = self.tmpl.render(messages=normalise_messages(body.get("messages", [])), tools=tools,
                                  reasoning_effort=effort, add_generation_prompt=True)
        return prompt, thinking, effort, effort_def

    def render(self, body):
        return self._render_prompt(body)[0]

    def encode_image_with_status(self, raw):
        cache = getattr(self, "vision_cache", None)
        if cache is not None:
            return cache.get_or_encode(raw, self.vision.process)
        return self.vision.process(raw), False

    def _session_ledger(self, body):
        sid = body.get("session_id")
        if sid is not None and (not isinstance(sid, str) or not 1 <= len(sid) <= 128):
            raise qwen4_video.VideoInputError("invalid session_id")
        if not hasattr(self, "_visual_sessions"):
            self._visual_sessions = OrderedDict()
        if sid:
            sid = (body.get("_public_session", False), sid)
        return sid, self._visual_sessions.get(sid, {})

    def preencode_video(self, body, media, gone):
        """Warm the same sampling and embedding caches as chat without committing a turn."""
        _, ledger = self._session_ledger(body)
        keys = qwen4_video.attachment_keys(body, media)
        details = []
        self._prepare_media(body, media, keys, None, gone, ledger.copy(), details=details)
        return {"attachments": details, "tokens": sum(item["tokens"] for item in details),
                "cached": all(item["cached"] for item in details)}

    def _prepare_media(self, body, media, keys, emit, gone, ledger, *, details=None):
        """Keep earlier turns' video plans stable. Share free tokens within each new turn."""
        ceiling = getattr(self.args, "video_token_budget", qwen4_video.MAX_TOKENS)
        budget = body.get("video_token_budget", ceiling)
        if type(budget) is not int or not 256 <= budget <= ceiling:
            raise qwen4_video.VideoInputError(f"video_token_budget must be an integer from 256 to {ceiling}")
        clips = [m for m in media if qwen4_video.is_video(m[2])]
        base = body
        for clip in reversed(clips):
            base = qwen4_video.replace_clip(base, clip, [])
        text_tokens = len(self.tok.encode(self.render(base), add_special_tokens=False).ids)
        requested = body.get("max_completion_tokens") or body.get("max_tokens")
        try:
            reserve = max(1, int(requested)) if requested else min(2048, self.eng.n_ctx // 4)
        except (TypeError, ValueError, OverflowError) as exc:
            raise qwen4_video.VideoInputError("invalid completion token count") from exc
        available = self.eng.n_ctx - text_tokens - reserve - 1
        slots = qwen4_video.MAX_GROUPS + 16
        prepared, times, hits = {}, {}, {}
        if not hasattr(self, "_video_plans"):
            self._video_plans = OrderedDict()
        used = sum(entry[0] for entry in ledger.values())
        for i, turn in groupby(media, key=lambda m: m[0]):
            items = list(turn)
            # Charge stills first, but keep prompt and embedding order identical.
            items.sort(key=lambda m: (keys[m[:2]] not in ledger, qwen4_video.is_video(m[2])))
            new_clips = sum(qwen4_video.is_video(uri) and keys[i, j] not in ledger
                            for _, j, uri in items)
            for item in items:
                _, j, uri = item
                key = keys[i, j]
                previous = ledger.get(key)
                remaining = qwen4_video.SESSION_TOKENS - used
                if not previous and remaining <= 0:
                    raise qwen4_video.VideoInputError("96K visual token limit reached, start a new chat")
                is_clip = qwen4_video.is_video(uri)
                rows = []
                plan = None
                if is_clip:
                    if previous:
                        plan = previous[1]
                    else:
                        share = min(budget, remaining // new_clips, 128 * (slots // new_clips))
                        room = min(available // new_clips, share + 16 * qwen4_video.MAX_GROUPS)
                        new_clips -= 1
                        if share < 18 or room < 50:
                            raise qwen4_video.VideoInputError("insufficient visual tokens or context for video")
                        plan = share, room
                    cache_key = (key[0], plan)
                    # A draft can have slightly more context than the final prompt.
                    # Reuse its exact plan only if the actual grids and markers still fit.
                    if not previous and cache_key not in self._video_plans:
                        for candidate, (stamps, _, tokens) in reversed(self._video_plans.items()):
                            digest, prior = candidate
                            # Reuse when the prior room was at least as large, or provably non-binding
                            # (every group could take the full 1024+16 ceiling with room to spare).
                            room_ok = prior[1] >= plan[1] or (len(stamps) + 1) * (1024 + 16) <= prior[1]
                            if (digest == key[0] and prior[0] == plan[0] and room_ok
                                    and tokens + 16 * len(stamps) <= plan[1]):
                                cache_key, plan = candidate, prior
                                break
                    last = self._video_plans.get(cache_key)
                    if last:
                        rows = self.vision_cache.lookup_video(last[1]) or []
                    if rows:
                        hits[i, j] = True
                        times[i, j] = last[0]
                    elif isinstance(uri, qwen4_video.MediaRef):
                        raise qwen4_video.ReferenceMiss()
                    else:
                        with closing(qwen4_video.stream_pairs(
                            uri, budget=plan[0], available=plan[1],
                            native=getattr(self, "video_decoder", None), gone=gone,
                            progress=(lambda n: emit("video_progress", n)) if emit else None,
                        )) as pairs:
                            stamps = []
                            for pair in pairs:
                                stamps.append(pair.midpoint)
                                rows.append(self._encode_grid(pair, gone))
                            times[i, j] = tuple(stamps)
                elif isinstance(uri, qwen4_video.MediaRef):
                    rows = self.vision_cache.lookup_video([uri.image_key])
                    if not rows:
                        raise qwen4_video.ReferenceMiss()
                    hits[i, j] = True
                else:
                    raw = qwen4_image.decode_image_data_uri(uri, max_uri=qwen4_video.MAX_URI)
                    if details is not None and getattr(self, "vision_cache", None) is not None:
                        hits[i, j] = self.vision_cache.peek(raw) is not None
                    rows = [self._encode_grid(raw, gone)]
                cost = sum(w * h for _, w, h, _ in rows)
                if is_clip:
                    if cost > plan[0]:
                        raise qwen4_video.VideoInputError("video exceeds its token budget")
                    if getattr(self, "vision_cache", None) is not None:
                        # The LRU holds timestamps and digests only. Embeddings keep their own byte limit and TTL.
                        self._video_plans[cache_key] = times[i, j], tuple(v[0] for v in rows), cost
                        self._video_plans.move_to_end(cache_key)
                        if len(self._video_plans) > 64:
                            self._video_plans.popitem(last=False)
                if previous and previous[0] != cost:
                    raise qwen4_video.VideoInputError("attachment token count changed")
                if not previous:
                    used += cost
                    ledger[key] = cost, plan
                if used > qwen4_video.SESSION_TOKENS:
                    raise qwen4_video.VideoInputError("attachments exceed 96K visual tokens")
                prepared[i, j] = rows
                slots -= len(rows)
                available -= cost + (16 * len(rows) if is_clip else -1)
        for clip in reversed(clips):
            body = qwen4_video.with_timestamps(body, clip, times[clip[:2]])
        visions, pads = [], []
        for i, j, uri in media:
            rows = prepared[i, j]
            visions.extend(rows)
            if details is not None:
                source = uri if isinstance(uri, qwen4_video.MediaRef) else qwen4_video.MediaRef(
                    keys[i, j][0], qwen4_video.media_size(uri), None if qwen4_video.is_video(uri) else rows[0][0])
                ref = self.vision_cache.issue_ref(body.get("_public_session", False), body.get("session_id"), source)
                details.append({"ref": ref, "tokens": sum(w * h for _, w, h, _ in rows), "groups": len(rows),
                                "cached": hits.get((i, j), False)})
            pad = self.tok.token_to_id("<|video_pad|>") if qwen4_video.is_video(uri) else self.image_pad
            pads.extend([pad] * len(rows))
        prompt_tokens = len(self.tok.encode(self.render(body), add_special_tokens=False).ids)
        prompt_tokens += sum(w * h - 1 for _, w, h, _ in visions)
        if slots < 0 or prompt_tokens + (reserve if clips else 0) >= self.eng.n_ctx:
            raise qwen4_video.VideoInputError("media and text exceed the context for the requested reply")
        return body, visions, pads if clips else None

    def _encode_grid(self, raw, gone):
        if gone and gone():
            raise ValueError("media request disconnected")
        (w, h, rows), _ = self.encode_image_with_status(raw)
        return qwen4_image.media_digest(raw), w, h, rows

    def generate(self, body, emit, gone=None, preempt=None):
        enabled = getattr(self, "mmproj", None)
        started = time.time()
        media = qwen4_video.find_media(body, getattr(self, "video_enabled", enabled), getattr(self, "vision_cache", None))
        sid, original = self._session_ledger(body)
        ledger = original.copy()
        pads = None
        if not media:
            raws = qwen4_image.extract_images(body, enabled)
            if not raws and not ledger:
                return self._generate(body, emit, gone, preempt, None)
        sources = media or qwen4_video.image_parts(body)
        keys = qwen4_video.attachment_keys(body, sources)
        refresh = (sid and emit and body.get("return_media_refs") is True
                   and any(isinstance(src, str) for _, _, src in sources))
        details = [] if refresh else None
        if sum(entry[0] for entry in ledger.values()) >= qwen4_video.SESSION_TOKENS and any(
                key not in ledger for key in keys.values()):
            raise qwen4_video.VideoInputError("96K visual token limit reached, start a new chat")
        if media:
            try:
                body, visions, pads = self._prepare_media(body, media, keys, emit, gone, ledger, details=details)
            except qwen4_video.ReferenceMiss:
                raise
            except ValueError as exc:
                raise qwen4_video.VideoInputError(str(exc)) from exc
        else:
            visions = [self._encode_grid(raw, gone) for raw in raws]
            for key, (digest, w, h, _), raw in zip(keys.values(), visions, raws):
                ledger[key] = w * h, None
                if refresh:
                    source = qwen4_video.MediaRef(key[0], len(raw), digest)
                    details.append({"ref": self.vision_cache.issue_ref(*sid, source)})
        total = sum(entry[0] for entry in ledger.values())
        if total > qwen4_video.SESSION_TOKENS:
            raise qwen4_video.VideoInputError("attachments exceed 96K visual tokens")
        video_tokens = sum(cost for cost, plan in ledger.values() if plan)
        print(f"vision: images={total - video_tokens} video={video_tokens} total={total}/{qwen4_video.SESSION_TOKENS}", flush=True)
        has_multi = getattr(self.eng, "has_multi_image", False)
        if (media or len(visions) > 1) and not has_multi:
            raise RuntimeError("rebuild libinkling.so with multi-image support")
        legacy = bool(visions) and not has_multi
        # Reserve before generation can yield to a higher-priority turn.
        if sid and visions:
            self._visual_sessions[sid] = ledger
            self._visual_sessions.move_to_end(sid)
            if len(self._visual_sessions) > 256:
                self._visual_sessions.popitem(last=False)
        try:
            result = self._generate(body, emit, gone, None if legacy else preempt,
                                    visions[0] if legacy else visions or None, started, media_pads=pads)
        except Exception:
            if sid and self._visual_sessions.get(sid) is ledger:
                if original:
                    self._visual_sessions[sid] = original
                else:
                    del self._visual_sessions[sid]
            if has_multi:
                self.eng.clear_image_prompt()
            raise
        finally:
            if legacy:
                self.eng.clear_image_prompt()
        result["timing"].update(visual_tokens=total, visual_token_limit=qwen4_video.SESSION_TOKENS,
                                image_tokens=total-video_tokens, video_tokens=video_tokens)
        if refresh:
            emit("media_refs", {key[1]: info["ref"] for key, info in zip(keys.values(), details) if key[1]})
        if hasattr(self, "stats"):
            self.stats["last"] = dict(result["timing"], finish=result["finish"])
        return result

    def _generate(self, body, emit, gone, preempt, visions, started=None, *, media_pads=None):
        rendered = self._render_prompt(body)
        if len(rendered) == 4:
            prompt, thinking, effort, effort_def = rendered
        else:
            prompt, thinking = rendered
            effort, effort_def = None, False
        toks = self.tok.encode(prompt, add_special_tokens=False).ids
        images = None
        if visions is not None:
            if isinstance(visions, tuple):
                _, width, height, rows = visions
                toks, start = qwen4_image.expand(toks, self.image_pad, width, height, self.eng.n_ctx)
            else:
                toks, spans = qwen4_image.expand_images(
                    toks, media_pads or self.image_pad,
                    [(w, h) for _, w, h, _ in visions], self.eng.n_ctx
                )
                images = [(s, w, h, sha, rows) for (s, w, h), (sha, _, _, rows) in zip(spans, visions)]
        max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or self.args.max_tokens)
        max_new = max(1, min(max_new, self.eng.n_ctx - len(toks) - 1))
        temp, top_p, top_k, presence_penalty, sampling_log = resolve_sampling(
            body, thinking, getattr(self.args, "temperature", None),
            effort=effort, effort_def=effort_def,
        )
        rng = np.random.default_rng(body["seed"]) if body.get("seed") is not None else np.random.default_rng()
        print(sampling_log, flush=True)
        parser = Qwen4Parser(self.tok, thinking) if self.qwen4 else OutputParser(self.tok, self.ids)
        prefill_start = time.time()
        t0 = started if started is not None else prefill_start
        if visions is not None and isinstance(visions, tuple):
            processed = self.eng.load_image_prompt(toks, start, width, height, rows)
        elif images:
            processed = self.eng.load_prompt(toks, images=images)
        else:
            processed = self.eng.load_prompt(toks)
        t1 = time.time()
        pos = len(toks)
        stop_id = self.ids[T_STOP]
        eos_id = self.eos_id
        spec_copy = bool(getattr(self.args, "spec_copy", False))
        spec_dspark = bool(getattr(self.args, "spec_dspark", None)) or bool(getattr(self.eng, "has_dspark", False))
        spec_dflash2 = bool(getattr(self.eng, "has_dflash2", False))
        spec_mtp = bool(getattr(self.eng, "has_mtp", False)) and os.environ.get("ARCANGEL_MTP", "1") != "0"
        if visions is not None and isinstance(visions, tuple):
            spec_copy = spec_dspark = spec_dflash2 = spec_mtp = False
        elif images:
            spec_dspark = spec_dflash2 = False
        draft_k = int(getattr(self.args, "spec_draft_k", 3))
        mtp_env = os.environ.get("ARCANGEL_MTP_K", "").strip().lower()
        mtp_auto = mtp_env in ("", "auto")
        mtp_k = 2 if mtp_auto else int(mtp_env)
        mtp_cur = mtp_k
        mtp_hit = 0
        mtp_used = False
        copy_k = 7 if spec_dflash2 else draft_k  # with DFlash2 the copy matches get a full check of 8
        # a copy run that was kept whole earns a long draft next (a check of up to 16 tokens), a poor one goes back to
        # copy_k (an edited file copies long stretches; elsewhere matches end soon and a long check costs more)
        copy_long = min(15, getattr(self.eng, "max_check", 8) - 1)
        copy_cur = copy_k
        min_match = int(getattr(self.args, "spec_min_match", 8))
        drafter = PromptLookupDrafter(toks, min_match=min_match) if spec_copy else None
        spec_steps = spec_drafted = spec_accepted = 0
        last_gone_check = 0
        last_preempt_check = -16
        paused_s = 0.0
        n_gen, finish = 0, "length"
        gen = []
        next_tok = sample(self.eng.logits, temp, top_p, top_k, rng)
        # sampling on the GPU (temperature only, exact top_k/top_p, or presence_penalty on Qwen4): only token ids cross to the host
        gpu_pen = (
            self.qwen4
            and temp > 0
            and presence_penalty != 0.0
            and getattr(self.eng, "gpu_sample_pen", False)
            and not spec_dspark
            and top_k <= 512
        )
        gpu = (
            temp > 0
            and presence_penalty == 0.0
            and not (0 < top_p < 1)
            and top_k <= 0
            and getattr(self.eng, "gpu_sample", False)
            and not spec_dspark
        )
        gpu_ex = (
            self.qwen4
            and temp > 0
            and presence_penalty == 0.0
            and getattr(self.eng, "gpu_sample_ex", False)
            and not spec_dspark
            and top_k <= 512
            and (0 < top_p < 1 or top_k > 0)
        )
        seen_set = set()
        if gpu_pen:
            self.eng.penalty_reset()
        _prof = {"copy": 0.0, "mtp": 0.0, "verify": 0.0, "step": 0.0, "commit": 0.0}
        loop_guard = not bool(getattr(self.args, "no_loop_guard", False))
        phase_start = 0
        last_mode = parser.mode
        last_loop_check = 0
        forced_think_exit = False
        skip_draft_once = False
        loop_broken = False
        while n_gen < max_new:
            if preempt is not None and (n_gen == 0 or n_gen - last_preempt_check >= 8):
                last_preempt_check = n_gen
                p_state, p_dt = preempt()
                paused_s += p_dt
                if p_state == "cancelled":
                    finish = "cancelled"
                    break
                if p_state == "resumed" and gpu_pen:
                    self.eng.penalty_reset()
                    if seen_set:
                        self.eng.penalty_add(sorted(seen_set))
            t = next_tok
            n_gen += 1
            gen.append(t)
            if t == stop_id or t == eos_id:
                finish = "stop"
                break
            parser.feed(t)
            for kind, val in parser.take():
                emit(kind, val)
            if parser.mode != last_mode:
                last_mode = parser.mode
                phase_start = len(gen)
                last_loop_check = n_gen
            if pos + 1 >= self.eng.n_ctx or n_gen >= max_new:
                break
            if gone is not None and n_gen - last_gone_check >= 16:
                last_gone_check = n_gen
                if gone():
                    finish = "cancelled"
                    break
            draft = []
            draft_q = None
            copy_draft = False
            skip_draft = skip_draft_once
            skip_draft_once = False
            _p0 = time.perf_counter()
            if drafter is not None:
                drafter.append(t)
                if not skip_draft:
                    max_draft = min(copy_cur, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                    draft = drafter.propose(max_draft)
                    copy_draft = bool(draft)
            _p1 = time.perf_counter()
            _prof["copy"] += _p1 - _p0
            mtp_used = False
            if not skip_draft and not draft and spec_mtp:
                max_draft = min(mtp_cur, getattr(self.eng, "max_check", 4) - 1, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    draft = self.eng.mtp_draft(t, pos, max_draft)
                    mtp_used = bool(draft)
                _prof["mtp"] += time.perf_counter() - _p1
            elif not skip_draft and not draft and spec_dflash2:
                max_draft = min(7, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    draft = self.eng.dflash2_draft(t, pos, max_draft)
            elif not skip_draft and not draft and spec_dspark:
                max_draft = min(draft_k, 7, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    if temp <= 0:
                        draft = self.eng.dspark_draft_greedy(t, pos, max_draft)
                    else:
                        self.eng.dspark_backbone(t, pos, max_draft)
                        draft_q = []
                        prev = t
                        for s_i in range(max_draft):
                            dlogits = self.eng.dspark_markov_step(s_i, prev)
                            idx_q, q_p = filtered_probs(dlogits, temp, top_p, top_k)
                            prev = int(rng.choice(idx_q, p=q_p))
                            draft.append(prev)
                            draft_q.append((idx_q, q_p))
            if not draft:
                _p_step = time.perf_counter()
                if temp <= 0 and presence_penalty == 0.0:
                    next_tok = self.eng.step_argmax(t, pos)
                elif gpu_pen:
                    next_tok = self.eng.step_sample_pen(t, pos, temp, top_p, top_k, presence_penalty, int(rng.integers(1 << 63)))
                elif gpu_ex:
                    next_tok = self.eng.step_sample_ex(t, pos, temp, top_p, top_k, int(rng.integers(1 << 63)))
                elif gpu:
                    next_tok = self.eng.step_sample(t, pos, temp, int(rng.integers(1 << 63)))
                else:
                    self.eng.step(t, pos)
                    next_tok = sample(self.eng.logits, temp, top_p, top_k, rng,
                                      presence_penalty=presence_penalty, seen=seen_set, extra=(t,))
                _prof["step"] += time.perf_counter() - _p_step
                if presence_penalty != 0.0:
                    seen_set.add(t)
                    if gpu_pen:
                        self.eng.penalty_add([t])
                self.eng.drafter_inject(1, pos)
                self.eng.tokens.append(t)
                pos += 1
            else:
                batch = [t] + draft
                if temp <= 0 and presence_penalty == 0.0:
                    _p2 = time.perf_counter()
                    pred = self.eng.verify_argmax(batch, pos)
                    _prof["verify"] += time.perf_counter() - _p2
                    a, next_tok = verify_accept_greedy(draft, pred)
                elif temp <= 0:
                    _p2 = time.perf_counter()
                    vlogits = self.eng.verify(batch, pos)
                    _prof["verify"] += time.perf_counter() - _p2
                    pred = [
                        int(np.argmax(_apply_presence_penalty(vlogits[r], presence_penalty, seen=seen_set, extra=batch[:r + 1])))
                        for r in range(len(batch))
                    ]
                    a, next_tok = verify_accept_greedy(draft, pred)
                elif gpu_pen:
                    _p2 = time.perf_counter()
                    a, next_tok = self.eng.verify_sample_pen(batch, pos, temp, top_p, top_k, presence_penalty, int(rng.integers(1 << 63)))
                    _prof["verify"] += time.perf_counter() - _p2
                elif gpu_ex:
                    _p2 = time.perf_counter()
                    a, next_tok = self.eng.verify_sample_ex(batch, pos, temp, top_p, top_k, int(rng.integers(1 << 63)))
                    _prof["verify"] += time.perf_counter() - _p2
                elif gpu:
                    _p2 = time.perf_counter()
                    a, next_tok = self.eng.verify_sample(batch, pos, temp, int(rng.integers(1 << 63)))
                    _prof["verify"] += time.perf_counter() - _p2
                else:
                    vlogits = self.eng.verify(batch, pos)
                    if spec_dspark:
                        a, next_tok = verify_accept_spec_probabilistic(
                            draft, draft_q, vlogits, temp, top_p, top_k, rng,
                            presence_penalty=presence_penalty, seen=seen_set, first_tok=t,
                        )
                    else:
                        a, next_tok = verify_accept_probabilistic(
                            draft, vlogits, temp, top_p, top_k, rng,
                            presence_penalty=presence_penalty, seen=seen_set, first_tok=t,
                        )
                spec_steps += 1
                spec_drafted += len(draft)
                spec_accepted += a
                if copy_draft:
                    copy_cur = copy_long if a == len(draft) else copy_k if 2 * a < len(draft) else copy_cur
                if mtp_auto and mtp_used and len(draft) == mtp_cur:
                    # Adapt MTP lookahead (1 <-> 2 <-> 3): promote 1 -> 2 on full accept, 2 -> 3 on 2 consecutive full accepts;
                    # step down immediately on miss (3 -> 2 on a in (1, 2), 3/2 -> 1 on a == 0) to avoid wider checks on prose.
                    if a == len(draft):
                        mtp_hit += 1
                        if mtp_cur == 1:
                            mtp_cur, mtp_hit = 2, 0
                        elif mtp_cur == 2 and mtp_hit >= 2:
                            mtp_cur, mtp_hit = 3, 0
                    else:
                        mtp_hit = 0
                        if a == 0:
                            mtp_cur = 1
                        elif mtp_cur == 3:
                            mtp_cur = 2
                stop_i = next((i for i, dt in enumerate(draft[:a]) if dt == stop_id or dt == eos_id), None)
                if stop_i is not None:
                    self.eng.commit(stop_i + 1)
                    self.eng.drafter_inject(stop_i + 1, pos)
                    self.eng.tokens.extend(batch[:stop_i + 1])
                    pos += stop_i + 1
                    for dt in draft[:stop_i]:
                        n_gen += 1
                        gen.append(dt)
                        if drafter is not None:
                            drafter.append(dt)
                        parser.feed(dt)
                        for kind, val in parser.take():
                            emit(kind, val)
                    n_gen += 1
                    gen.append(draft[stop_i])
                    finish = "stop"
                    break
                _p3 = time.perf_counter()
                self.eng.commit(a + 1)
                self.eng.drafter_inject(a + 1, pos)
                _prof["commit"] += time.perf_counter() - _p3
                if presence_penalty != 0.0:
                    committed = batch[:a + 1]
                    seen_set.update(committed)
                    if gpu_pen:
                        self.eng.penalty_add(committed)
                self.eng.tokens.extend(batch[:a + 1])
                pos += a + 1
                for dt in draft[:a]:
                    n_gen += 1
                    gen.append(dt)
                    if drafter is not None:
                        drafter.append(dt)
                    parser.feed(dt)
                    for kind, val in parser.take():
                        emit(kind, val)
                    if parser.mode != last_mode:
                        last_mode = parser.mode
                        phase_start = len(gen)
                        last_loop_check = n_gen
            if loop_guard and n_gen < max_new and pos + 1 < self.eng.n_ctx and n_gen - last_loop_check >= 32:
                last_loop_check = n_gen
                in_think = parser.mode == "think"
                hit = detect_repetition_loop(gen[phase_start:], in_think=in_think)
                if hit is not None:
                    think_end = getattr(parser, "think_end", None)
                    if (
                        in_think
                        and not forced_think_exit
                        and self.qwen4
                        and think_end is not None
                        and n_gen + 1 < max_new
                    ):
                        if next_tok not in (think_end, stop_id, eos_id):
                            forced_think_exit = True
                            next_tok = think_end
                            skip_draft_once = True
                            print(
                                f"loop_guard: detected {hit['kind']} repetition in think ({hit}); forcing </think> at {n_gen} tokens",
                                flush=True,
                            )
                    else:
                        loop_broken = True
                        finish = "length"
                        print(
                            f"loop_guard: detected {hit['kind']} repetition in {parser.mode or 'output'} ({hit}); stopping at {n_gen} tokens",
                            flush=True,
                        )
                        break
        t2 = time.time()
        if os.environ.get("ARCANGEL_PROF"):  # developer aid: where the generation time went
            print("gen profile (s): " + ", ".join(f"{k} {v:.2f}" for k, v in _prof.items()) + f", total {t2 - t1:.2f}", flush=True)
        if os.environ.get("ARCANGEL_TRACE"):  # developer aid: the token ids of every request, one JSON line each
            with open(os.environ["ARCANGEL_TRACE"], "a") as f:
                f.write(json.dumps({"prompt": toks, "gen": gen, "temp": temp}) + "\n")
        if parser.mode in ("think", "text"):
            parser._flush(final=True)
            for kind, val in parser.take():
                emit(kind, val)
        if parser.tool_calls and finish == "stop":
            finish = "tool_calls"
        active_gen_s = max((t2 - t1) - paused_s, 1e-9)
        timing = {"prompt_tokens": len(toks), "prompt_processed": processed, "prompt_s": round(t1 - t0, 3),
                  "completion_tokens": n_gen, "gen_s": round(active_gen_s, 3),
                  "gen_tok_s": round(n_gen / active_gen_s, 2)}
        if media_pads:
            timing["video_groups"] = media_pads.count(self.tok.token_to_id("<|video_pad|>"))
            timing["prefill_s"] = round(t1 - prefill_start, 3)
        if paused_s > 0:
            timing["paused_s"] = round(paused_s, 3)
        if spec_copy or spec_dspark or spec_dflash2 or spec_mtp:
            timing["spec_steps"] = spec_steps
            timing["spec_drafted"] = spec_drafted
            timing["spec_accepted"] = spec_accepted
        if forced_think_exit:
            timing["think_loop_broken"] = True
        if loop_broken:
            timing["loop_broken"] = True
        spec_note = ""
        if spec_steps:
            spec_note = f", {spec_accepted} of {spec_drafted} drafted tokens kept in {spec_steps} checks"
        print(f"request: prompt {len(toks)} ({processed} new, {t1 - t0:.2f} s), generated {n_gen} "
              f"at {timing['gen_tok_s']} tok/s{spec_note}, finish {finish}", flush=True)
        st = self.stats
        st["requests"] += 1
        st["prompt_tokens"] += len(toks)
        st["completion_tokens"] += n_gen
        st["gen_s"] += active_gen_s
        st["last"] = dict(timing, finish=finish)
        st["last_at"] = int(t2)
        return {"finish": finish, "tool_calls": parser.tool_calls, "timing": timing}


def _is_localhost(addr):
    try:
        ip = ipaddress.ip_address(addr)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return ip.is_loopback
    except ValueError:
        return False


def _msg_char_len(msg):
    """Count text characters in one chat message (string or list content)."""
    if not isinstance(msg, dict):
        return 0
    c = msg.get("content")
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):
        return sum(len(p.get("text", "")) for p in c if isinstance(p, dict) and isinstance(p.get("text"), str))
    return 0


class TokenBucket:
    """Thread-unsafe monotonic token bucket; callers must hold a lock."""

    def __init__(self, capacity, rate_per_sec):
        self.capacity = max(0.0, float(capacity))
        self.rate = max(0.0, float(rate_per_sec))
        self.tokens = self.capacity
        self.last = time.monotonic()

    def _refill(self, now):
        if self.capacity <= 0.0:
            return
        dt = max(0.0, now - self.last)
        self.last = now
        if self.rate > 0.0 and dt > 0.0:
            self.tokens = min(self.capacity, self.tokens + dt * self.rate)

    def check(self, cost, now):
        if self.capacity <= 0.0 and self.rate <= 0.0:
            return True, 0.0
        self._refill(now)
        need = min(float(cost), self.capacity) if self.capacity > 0.0 else float(cost)
        if self.tokens >= need:
            return True, 0.0
        deficit = need - self.tokens
        wait_s = (deficit / self.rate) if self.rate > 0.0 else 60.0
        return False, wait_s

    def consume(self, cost):
        if self.capacity <= 0.0 and self.rate <= 0.0:
            return
        need = min(float(cost), self.capacity) if self.capacity > 0.0 else float(cost)
        self.tokens = max(0.0, self.tokens - need)


class PublicGuard:
    """Rate limits, input-bandwidth shaping, and max-waiting cap for --public-unix-socket."""

    def __init__(self, args):
        self.lock = threading.Lock()
        self.max_waiting = max(0, int(getattr(args, "public_max_queue", 3)))
        self.max_in_flight = self.max_waiting + 1  # 1 active + max_waiting queued
        self.in_flight = 0
        self.get_bucket = TokenBucket(
            int(getattr(args, "public_get_burst", 120)),
            float(getattr(args, "public_get_per_min", 180.0)) / 60.0,
        )
        self.req_bucket = TokenBucket(
            int(getattr(args, "public_req_burst", 10)),
            float(getattr(args, "public_req_per_min", 20.0)) / 60.0,
        )
        self.input_chars_bucket = TokenBucket(
            int(getattr(args, "public_input_chars_burst", 24576)),
            float(getattr(args, "public_input_chars_per_min", 18000.0)) / 60.0,
        )
        self.body_bytes_bucket = TokenBucket(
            int(getattr(args, "public_body_bytes_burst", 524288)),
            float(getattr(args, "public_body_bytes_per_min", 393216.0)) / 60.0,
        )
        search_rate = float(getattr(args, "public_search_per_min", 6.0))
        self.search_enabled = (not bool(getattr(args, "no_public_search", False))) and search_rate > 0.0
        self.search_bucket = (
            TokenBucket(max(1, int(getattr(args, "public_search_burst", 3))), search_rate / 60.0)
            if self.search_enabled
            else None
        )

    def allow_get(self):
        with self.lock:
            now = time.monotonic()
            ok, wait_s = self.get_bucket.check(1, now)
            if not ok:
                return False, max(1, math.ceil(wait_s))
            self.get_bucket.consume(1)
            return True, 0

    def allow_body_bytes(self, n_bytes):
        if n_bytes <= 0:
            return True, 0
        with self.lock:
            now = time.monotonic()
            ok, wait_s = self.body_bytes_bucket.check(n_bytes, now)
            if not ok:
                return False, max(1, math.ceil(wait_s))
            self.body_bytes_bucket.consume(n_bytes)
            return True, 0

    def allow_chat_input(self, input_chars):
        cost_chars = max(1, int(input_chars))
        with self.lock:
            now = time.monotonic()
            ok_req, wait_req = self.req_bucket.check(1, now)
            ok_chr, wait_chr = self.input_chars_bucket.check(cost_chars, now)
            if not ok_req or not ok_chr:
                if not ok_chr and wait_chr >= wait_req:
                    return False, max(1, math.ceil(wait_chr)), "input bandwidth"
                return False, max(1, math.ceil(wait_req)), "request rate"
            self.req_bucket.consume(1)
            self.input_chars_bucket.consume(cost_chars)
            return True, 0, ""

    def try_acquire_slot(self, queued_waiting):
        with self.lock:
            if queued_waiting >= self.max_waiting or self.in_flight >= self.max_in_flight:
                return False
            self.in_flight += 1
            return True

    def release_slot(self):
        with self.lock:
            self.in_flight = max(0, self.in_flight - 1)

    def allow_search(self):
        if not self.search_enabled or self.search_bucket is None:
            return False, 60
        with self.lock:
            now = time.monotonic()
            ok, wait_s = self.search_bucket.check(1, now)
            if not ok:
                return False, max(1, math.ceil(wait_s))
            self.search_bucket.consume(1)
            return True, 0

    def stats(self):
        with self.lock:
            return {
                "public_in_flight": self.in_flight,
                "public_max_waiting": self.max_waiting,
            }


def make_handler(server, public=False):
    pub_guard = PublicGuard(server.args) if public else None
    video_enabled = bool(getattr(server, "video_enabled", False))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 15 if public else None

        def log_message(self, fmt, *a):
            pass

        def address_string(self):
            if self.connection.family == socket.AF_UNIX:
                return "unix"
            return super().address_string()

        def gone(self):
            """The client closed the connection (readable with no data = EOF)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _json(self, code, obj, close=False, headers=None):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if headers:
                for k, v in headers.items():
                    self.send_header(k, str(v))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if pub_guard is not None:
                ok, retry_s = pub_guard.allow_get()
                if not ok:
                    return self._json(
                        429,
                        {"error": {"message": f"rate limit exceeded: please wait {retry_s}s"}},
                        close=True,
                        headers={"Retry-After": str(retry_s)},
                    )
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                ui = HERE / "chat.html"
                if ui.is_file():
                    data = ui.read_bytes()
                    max_in = int(getattr(server.args, "public_max_input_chars", 8192))
                    max_tot = int(getattr(server.args, "public_max_total_chars", 65536))
                    max_tok = int(getattr(server.args, "public_max_tokens", 16384))
                    ws_flag = "1" if server.web_search_available(public=public, pub_guard=pub_guard) else "0"
                    img_flag = "1" if getattr(server, "mmproj", None) else "0"
                    tag = (
                        f'<body data-max-input-chars="{max_in}" '
                        f'data-max-total-chars="{max_tot}" data-max-tokens="{max_tok}" '
                        f'data-web-search="{ws_flag}" data-image-input="{img_flag}" data-video-input="{int(video_enabled)}">'
                    ).encode()
                    data = data.replace(b"<body>", tag, 1)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            if path == "/manifest.webmanifest":
                self.send_response(200)
                self.send_header("Content-Type", "application/manifest+json; charset=utf-8")
                self.send_header("Content-Length", str(len(WEB_MANIFEST_BYTES)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(WEB_MANIFEST_BYTES)
                return
            if path in ("/icon.svg", "/favicon.svg"):
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Content-Length", str(len(APP_ICON_SVG_BYTES)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(APP_ICON_SVG_BYTES)
                return
            if path == "/health":
                return self._json(200, {"status": "ok"} if public else {"status": "ok", "version": server.version})
            if path.rstrip("/") == "/v1/models":
                info = server.model_info
                if getattr(server, "mmproj", None):
                    modalities = ["text", "image"] + (["video"] if video_enabled else [])
                    info = dict(info, architecture=dict(info["architecture"], input_modalities=modalities))
                return self._json(200, {"object": "list", "data": [info]})
            if path.rstrip("/") == "/stats":
                if public:
                    st = {
                        "n_ctx": server.eng.n_ctx,
                        "kv_bits": server.args.kv_bits,
                        "name": server.args.name,
                        **server.sched.stats(),
                        **pub_guard.stats(),
                    }
                    return self._json(200, st)
                st = dict(server.stats)
                st["gen_tok_s"] = round(st["completion_tokens"] / st["gen_s"], 2) if st["gen_s"] > 0 else None
                st["gen_s"] = round(st["gen_s"], 3)
                st.update(n_ctx=server.eng.n_ctx, ctx_used=len(server.eng.tokens),
                          kv_bits=server.args.kv_bits, name=server.args.name, version=server.version,
                          **server.sched.stats())
                return self._json(200, st)
            self._json(404, {"error": {"message": "not found"}})

        def _check_public_non_image_bytes(self, clen, raw_imgs, max_body):
            img_b64_bytes = sum((((len(r) + 2) // 3) * 4 + 23) for r in raw_imgs)
            non_img_bytes = max(0, clen - img_b64_bytes)
            if non_img_bytes > max_body:
                self._json(413, {"error": {"message": f"request body too large (limit {max_body} bytes)"}}, close=True)
                return False
            ok_bw, retry_bw = pub_guard.allow_body_bytes(non_img_bytes)
            if not ok_bw:
                self._json(
                    429,
                    {"error": {"message": f"input bandwidth limit exceeded: please wait {retry_bw}s"}},
                    close=True,
                    headers={"Retry-After": str(retry_bw)},
                )
                return False
            return True

        def _reference_miss(self, exc):
            return self._json(409, {"error": {"message": str(exc), "code": "media_cache_miss"}})

        def _preencode_video(self, request, clen, max_body):
            parts = request.get("attachments")
            if parts is None:
                field = request.get("video_url")
                parts = [{"type": "video_url", "video_url": {"url": field} if isinstance(field, str) else field,
                          "attachment_id": request.get("attachment_id", "")}]
            if not isinstance(parts, list) or not all(isinstance(p, dict) and p.get("type") in
                                                      ("video_url", "image_url") for p in parts):
                return self._json(400, {"error": {"message": "expected a list of image and video attachments"}})
            body = {"messages": [{"role": "user", "content": parts}],
                    "session_id": request.get("session_id"), "_public_session": public}
            if "video_token_budget" in request:
                body["video_token_budget"] = request["video_token_budget"]
            try:
                media = qwen4_video.find_media(body, video_enabled, getattr(server, "vision_cache", None))
                if not any(qwen4_video.is_video(src) for _, _, src in media):
                    raise ValueError("expected at least one video_url")
            except qwen4_video.ReferenceMiss as exc:
                return self._reference_miss(exc)
            except ValueError as exc:
                return self._json(400, {"error": {"message": str(exc)}})
            if public:
                if not self._check_public_non_image_bytes(clen - qwen4_video.inline_bytes(media), [], max_body):
                    return
                ok, wait, reason = pub_guard.allow_chat_input(1)
                if not ok:
                    return self._json(429, {"error": {"message": f"rate limit exceeded ({reason})"}},
                                      headers={"Retry-After": str(wait)})
                body["max_tokens"] = int(getattr(server.args, "public_max_tokens", 16384))
            # Serialize with chat even on CPU. A send during pre-encoding then sees the completed cache.
            ticket = server.sched.acquire("low", self.gone)
            if ticket is None:
                return
            try:
                start = time.monotonic()
                result = server.preencode_video(body, media, self.gone)
                result["encode_s"] = round(time.monotonic() - start, 3)
            except qwen4_video.ReferenceMiss as exc:
                return self._reference_miss(exc)
            except ValueError as exc:
                if not self.gone():
                    return self._json(400, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                return self._json(500, {"error": {"message": str(exc)}})
            finally:
                server.sched.release(ticket)
            print(f"vision: video pre-encode {result['tokens']} tokens, cached={result['cached']}, "
                  f"{result['encode_s']}s", flush=True)
            if not self.gone():
                self._json(200, result)

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/exit":
                if public:
                    return self._json(403, {"error": {"message": "forbidden: /exit is disabled on public socket"}}, close=True)
                is_local = (
                    self.connection.family == socket.AF_UNIX
                    or (isinstance(self.client_address, tuple) and bool(self.client_address) and _is_localhost(self.client_address[0]))
                )
                if not is_local:
                    return self._json(403, {"error": {"message": "forbidden: /exit is restricted to localhost"}})
                n = int(self.headers.get("Content-Length", 0) or 0)
                if n > 0:
                    self.rfile.read(min(n, 4096))
                self._json(200, {"status": "shutting_down"}, close=True)
                self.wfile.flush()
                print("shutdown requested via /exit", flush=True)
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if path in ("/tokenize", "/v1/tokenize") and public:
                return self._json(403, {"error": {"message": "forbidden: /tokenize is disabled on public socket"}}, close=True)
            if path not in ("/v1/chat/completions", "/v1/vision/preencode", "/tokenize", "/v1/tokenize"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                clen = int(self.headers.get("Content-Length", 0))
            except (TypeError, ValueError):
                return self._json(400, {"error": {"message": "invalid Content-Length"}}, close=True)
            if clen < 0:
                return self._json(400, {"error": {"message": "invalid Content-Length"}}, close=True)
            has_mmproj = bool(getattr(server, "mmproj", None))
            max_body = int(getattr(server.args, "public_max_body_bytes", 524288)) if public else 0
            if public:
                img_cap = qwen4_image.MAX_IMAGES_PER_REQUEST * 12 * 1024 * 1024 if has_mmproj else 0
                read_limit = max_body + img_cap
                if clen > read_limit:
                    return self._json(413, {"error": {"message": f"request body too large (limit {read_limit} bytes)"}}, close=True)
                if not has_mmproj:
                    ok_bw, retry_bw = pub_guard.allow_body_bytes(clen)
                    if not ok_bw:
                        return self._json(
                            429,
                            {"error": {"message": f"input bandwidth limit exceeded: please wait {retry_bw}s"}},
                            close=True,
                            headers={"Retry-After": str(retry_bw)},
                        )
            try:
                raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
            except (socket.timeout, TimeoutError):
                return self._json(408, {"error": {"message": "request body read timed out"}}, close=True)
            try:
                body = json.loads(raw_body or b"{}")
            except json.JSONDecodeError as e:
                return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
            if not isinstance(body, dict):
                return self._json(400, {"error": {"message": "request body must be a JSON object"}})
            if path == "/v1/vision/preencode":
                if not has_mmproj:
                    return self._json(400, {"error": {"message": "image input requires Qwen4 with --mmproj"}})
                if "video_url" in body or "attachments" in body:
                    return self._preencode_video(body, clen, max_body)
                field = body.get("image_url")
                url = field.get("url") if isinstance(field, dict) else (field if isinstance(field, str) else body.get("url"))
                try:
                    raw_img = qwen4_image.decode_image_data_uri(url)
                except ValueError as e:
                    return self._json(400, {"error": {"message": str(e)}})
                if public:
                    if not self._check_public_non_image_bytes(clen, [raw_img], max_body):
                        return
                    ok_in, retry_in, reason = pub_guard.allow_chat_input(1)
                    if not ok_in:
                        return self._json(
                            429,
                            {"error": {"message": f"rate limit exceeded ({reason}): please wait {retry_in}s before sending another message"}},
                            close=True,
                            headers={"Retry-After": str(retry_in)},
                        )
                t0 = time.monotonic()
                cache = getattr(server, "vision_cache", None)
                hit = cache.peek(raw_img) if cache is not None else None
                if hit is not None:
                    (w, h, _rows), cached = hit, True
                else:
                    use_gpu_sched = bool(getattr(getattr(server, "vision", None), "uses_gpu", False))
                    ticket = server.sched.acquire("high", self.gone) if use_gpu_sched else None
                    if use_gpu_sched and ticket is None:
                        return
                    try:
                        (w, h, _rows), cached = server.encode_image_with_status(raw_img)
                    except Exception as e:
                        return self._json(500, {"error": {"message": str(e)}})
                    finally:
                        if ticket is not None:
                            server.sched.release(ticket)
                dt = time.monotonic() - t0
                print(f"vision: pre-encode {'hit' if cached else 'done'} {w}x{h} ({w * h} tok) in {dt:.2f}s", flush=True)
                result = {"cached": cached, "grid": [int(w), int(h)], "tokens": int(w * h), "encode_s": round(dt, 3)}
                if cache is not None and body.get("session_id"):
                    source = qwen4_video.MediaRef(hashlib.sha256(url.encode()).digest(), len(raw_img),
                                                  qwen4_image.media_digest(raw_img))
                    result["ref"] = cache.issue_ref(public, body["session_id"], source)
                return self._json(200, result)
            if path != "/v1/chat/completions":
                # plain text to token ids with the model's tokenizer (no chat template), for clients that count
                # tokens themselves: {"prompt": text} or {"content": text} -> {"tokens": [...], "count": n}
                text = body.get("prompt", body.get("content", ""))
                if not isinstance(text, str):
                    return self._json(400, {"error": {"message": "prompt must be a string"}})
                ids = server.tok.encode(text, add_special_tokens=False).ids
                return self._json(200, {"tokens": ids, "count": len(ids)})
            body["_public_session"] = public
            try:
                video = qwen4_video.find_media(body, video_enabled, getattr(server, "vision_cache", None))
                raw_imgs = [] if video else qwen4_image.extract_images(body, has_mmproj)
            except qwen4_video.ReferenceMiss as exc:
                return self._reference_miss(exc)
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})
            if public and has_mmproj:
                if not self._check_public_non_image_bytes(clen - qwen4_video.inline_bytes(video), raw_imgs, max_body):
                    return
            if public:
                msgs = body.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    return self._json(400, {"error": {"message": "messages must be a non-empty list"}})
                max_in = int(getattr(server.args, "public_max_input_chars", 8192))
                max_tot = int(getattr(server.args, "public_max_total_chars", 65536))
                total_chars = sum(_msg_char_len(m) for m in msgs)
                if total_chars > max_tot:
                    return self._json(400, {"error": {"message": f"conversation too long ({total_chars} > {max_tot} chars)"}})
                last_user = next((m for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user"), None)
                last_user_chars = _msg_char_len(last_user) if last_user is not None else 0
                if last_user is not None and last_user_chars > max_in:
                    return self._json(400, {"error": {"message": f"input too long ({last_user_chars} > {max_in} chars)"}})
                max_tok_cap = int(getattr(server.args, "public_max_tokens", 16384))
                req_max = body.get("max_completion_tokens") or body.get("max_tokens")
                try:
                    clamped = max(1, min(int(req_max), max_tok_cap)) if req_max is not None else max_tok_cap
                except (TypeError, ValueError):
                    return self._json(400, {"error": {"message": "invalid max_tokens"}})
                body = dict(body)
                body["max_tokens"] = clamped
                body.pop("max_completion_tokens", None)
                ok_in, retry_in, reason = pub_guard.allow_chat_input(last_user_chars)
                if not ok_in:
                    return self._json(
                        429,
                        {"error": {"message": f"rate limit exceeded ({reason}): please wait {retry_in}s before sending another message"}},
                        close=True,
                        headers={"Retry-After": str(retry_in)},
                    )
                qst = server.sched.stats()
                if not pub_guard.try_acquire_slot(qst["queued_high"]):
                    return self._json(
                        503,
                        {"error": {"message": f"Server is busy right now ({pub_guard.max_waiting} users already waiting). Please try again later."}},
                        close=True,
                        headers={"Retry-After": "5"},
                    )
            try:
                self._serve_chat_completion(body)
            finally:
                if pub_guard is not None:
                    pub_guard.release_slot()

        def _parse_web_search_query(self, tc, fallback):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "")
            args = {}
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        args = parsed
                except (json.JSONDecodeError, ValueError):
                    pass
            q = args.get("query") or args.get("q") or args.get("keywords") or fallback
            return " ".join(str(q or "").split())[:300]

        def _run_web_search_rounds(self, body, emit, client_gone, preempt, on_searching=None, on_search_result=None):
            max_searches = max(
                1,
                int(getattr(server.args, "public_max_web_searches", 1) if public else getattr(server.args, "max_web_searches", 2)),
            )
            msgs = list(body.get("messages") or [])
            fallback_q = next(
                (m.get("content", "") for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)),
                "",
            )
            work_body = dict(body)
            work_body["messages"] = msgs
            work_body["tools"] = [web_search.web_search_tool_schema()]
            orig_max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or getattr(server.args, "max_tokens", None)

            searches_done = 0
            agg_gen_tokens = 0
            agg_gen_s = 0.0
            agg_prompt_processed = 0
            agg_prompt_s = 0.0
            agg_paused_s = 0.0
            agg_spec_steps = 0
            agg_spec_drafted = 0
            agg_spec_accepted = 0
            agg_think_loop_broken = False
            agg_loop_broken = False
            last_timing = {}
            had_prev_reasoning = False
            had_prev_content = False
            final_res = None

            for round_idx in range(max_searches + 1):
                if orig_max_tokens is not None and round_idx > 0:
                    work_body["max_tokens"] = max(1, int(orig_max_tokens) - agg_gen_tokens)
                    work_body.pop("max_completion_tokens", None)

                round_reasoning = []
                round_content = []
                first_r = [True]
                first_c = [True]

                def round_emit(kind, val):
                    if kind == "tool":
                        return
                    if kind == "reasoning":
                        prefix = "\n\n" if (first_r[0] and had_prev_reasoning and val) else ""
                        if val:
                            first_r[0] = False
                        round_reasoning.append(val)
                        emit("reasoning", prefix + val)
                    elif kind == "content":
                        prefix = "\n\n" if (first_c[0] and had_prev_content and val) else ""
                        if val:
                            first_c[0] = False
                        round_content.append(val)
                        emit("content", prefix + val)
                    else:
                        emit(kind, val)

                res = server.generate(work_body, round_emit, client_gone, preempt=preempt)
                final_res = res
                t = res.get("timing") or {}
                last_timing = t
                agg_gen_tokens += int(t.get("completion_tokens", 0) or 0)
                agg_gen_s += float(t.get("gen_s", 0.0) or 0.0)
                agg_prompt_processed += int(t.get("prompt_processed", 0) or 0)
                agg_prompt_s += float(t.get("prompt_s", 0.0) or 0.0)
                agg_paused_s += float(t.get("paused_s", 0.0) or 0.0)
                agg_spec_steps += int(t.get("spec_steps", 0) or 0)
                agg_spec_drafted += int(t.get("spec_drafted", 0) or 0)
                agg_spec_accepted += int(t.get("spec_accepted", 0) or 0)
                agg_think_loop_broken = agg_think_loop_broken or bool(t.get("think_loop_broken"))
                agg_loop_broken = agg_loop_broken or bool(t.get("loop_broken"))

                if round_reasoning:
                    had_prev_reasoning = True
                if round_content:
                    had_prev_content = True

                if res.get("finish") == "cancelled":
                    break

                ws_calls = [tc for tc in (res.get("tool_calls") or []) if (tc.get("function") or {}).get("name") == "web_search"]
                if not ws_calls or round_idx >= max_searches or searches_done >= max_searches:
                    if final_res.get("finish") == "tool_calls":
                        final_res = dict(final_res, finish="stop", tool_calls=[])
                    break

                asst_msg = {
                    "role": "assistant",
                    "content": "".join(round_content),
                    "tool_calls": ws_calls,
                }
                if round_reasoning:
                    asst_msg["reasoning_content"] = "".join(round_reasoning)
                work_body["messages"].append(asst_msg)

                cancelled_mid_search = False
                for tc in ws_calls:
                    if client_gone():
                        final_res = dict(final_res, finish="cancelled")
                        cancelled_mid_search = True
                        break
                    if searches_done >= max_searches:
                        work_body["messages"].append({
                            "role": "tool",
                            "tool_call_id": tc.get("id", ""),
                            "name": "web_search",
                            "content": "[Search limit reached for this turn. Answer using the search results already provided.]",
                        })
                        continue

                    query = self._parse_web_search_query(tc, fallback_q)
                    searches_done += 1
                    limit_now = searches_done >= max_searches
                    sres = None
                    if public and pub_guard is not None:
                        ok_s, retry_s = pub_guard.allow_search()
                        if not ok_s:
                            sres = {
                                "query": query,
                                "results": [],
                                "cached": False,
                                "error": f"search rate limit exceeded (wait {retry_s}s)",
                            }
                    if sres is None:
                        if on_searching is not None:
                            on_searching(query)
                        sres = server.tavily.search(query)
                    if on_search_result is not None:
                        on_search_result(sres)
                    work_body["messages"].append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "name": "web_search",
                        "content": web_search.format_tool_result(sres, limit_reached=limit_now),
                    })
                if cancelled_mid_search:
                    break

            if final_res is None:
                return {"finish": "stop", "tool_calls": [], "timing": {"prompt_tokens": 0, "prompt_processed": 0, "prompt_s": 0.0, "completion_tokens": 0, "gen_s": 0.0, "gen_tok_s": 0.0}}
            agg_timing = {
                "prompt_tokens": int(last_timing.get("prompt_tokens", 0) or 0),
                "prompt_processed": agg_prompt_processed,
                "prompt_s": round(agg_prompt_s, 3),
                "completion_tokens": agg_gen_tokens,
                "gen_s": round(agg_gen_s, 3),
                "gen_tok_s": round(agg_gen_tokens / max(agg_gen_s, 1e-9), 2),
            }
            for key in ("visual_tokens", "visual_token_limit", "image_tokens", "video_tokens", "video_groups"):
                if key in last_timing:
                    agg_timing[key] = last_timing[key]
            if agg_paused_s > 0:
                agg_timing["paused_s"] = round(agg_paused_s, 3)
            if agg_spec_steps > 0:
                agg_timing["spec_steps"] = agg_spec_steps
                agg_timing["spec_drafted"] = agg_spec_drafted
                agg_timing["spec_accepted"] = agg_spec_accepted
            if agg_think_loop_broken:
                agg_timing["think_loop_broken"] = True
            if agg_loop_broken:
                agg_timing["loop_broken"] = True
            return {"finish": final_res.get("finish", "stop"), "tool_calls": final_res.get("tool_calls", []), "timing": agg_timing}

        def _serve_chat_completion(self, body):
            pf = getattr(server, "prompt_filter", None)
            if pf is not None:
                body = pf.apply(body, self.headers, public=public)
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(body.get("stream"))
            use_web_search = bool(body.get("web_search")) and not body.get("tools") and server.web_search_available(public=public, pub_guard=pub_guard)
            if public:
                pub_prio = str(getattr(server.args, "public_priority", "auto")).strip().lower()
                if pub_prio in ("high", "low"):
                    priority = pub_prio
                else:
                    p_hdr = (self.headers.get("X-Priority") or str(body.get("priority") or "")).strip().lower()
                    priority = "high" if p_hdr == "high" else "low"
            else:
                p_hdr = (self.headers.get("X-Priority") or str(body.get("priority") or "")).strip().lower()
                priority = "high" if p_hdr == "high" else "low"

            def drain_stale():
                for sid in server.sched.take_stale_stashes():
                    server.eng.drop_stash(sid)

            def make_preempt(ticket, client_gone, on_pause):
                if priority != "low":
                    return None
                def _preempt():
                    if not server.sched.should_preempt(ticket):
                        return None, 0.0
                    pos = len(server.eng.tokens)
                    if server.eng.estimate_stash_bytes(pos) > server.eng.stash_budget:
                        return None, 0.0
                    t_p0 = time.time()
                    saved_toks = server.eng.stash_live(server.eng.SUSPEND_ID)
                    print(f"preempt: paused low-priority job at {pos} tokens for incoming high-priority chat", flush=True)
                    st = server.sched.yield_to_high(ticket, client_gone, on_wait=on_pause)
                    if st == "cancelled":
                        server.sched.mark_stale_stash(server.eng.SUSPEND_ID)
                        return "cancelled", time.time() - t_p0
                    drain_stale()
                    server.eng.restore_stash(server.eng.SUSPEND_ID, saved_toks)
                    dt = time.time() - t_p0
                    print(f"preempt: resumed low-priority job at {pos} tokens after {dt:.2f}s", flush=True)
                    return "resumed", dt
                return _preempt

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                n_tools = [0]
                stream_broken = [False]

                def write_chunk(raw_bytes):
                    try:
                        self.wfile.write(f"{len(raw_bytes):X}\r\n".encode() + raw_bytes + b"\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        stream_broken[0] = True

                def send(obj):
                    data = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode()
                    write_chunk(data)

                def send_comment(txt):
                    write_chunk(f": {txt}\n\n".encode())

                def chunk(delta, finish=None, usage=None, timings=None):
                    c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": server.args.name,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                    if usage is not None:
                        c["usage"] = usage
                    if timings is not None:
                        c["timings"] = timings
                    send(c)

                def emit(kind, val):
                    if kind == "media_refs":
                        send({"media_refs": val})
                    elif kind == "video_progress":
                        send_comment(f"video frames={val}")
                    elif kind == "content":
                        chunk({"content": val})
                    elif kind == "reasoning":
                        chunk({"reasoning_content": val})
                    elif kind == "tool":
                        chunk({"tool_calls": [{"index": n_tools[0], **val}]})
                        n_tools[0] += 1

                client_gone = lambda: stream_broken[0] or self.gone()
                ticket = server.sched.acquire(priority, client_gone, on_wait=lambda pos: send_comment(f"queued pos={pos}"))
                if ticket is None:
                    print("client went away while queued", flush=True)
                    return
                try:
                    drain_stale()
                    chunk({"role": "assistant", "content": ""})
                    if use_web_search:
                        def on_searching(q):
                            send_comment(f"searching {q[:120]}")

                        def on_search_result(sres):
                            send({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": server.args.name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                                "web_search": sres,
                            })

                        res = self._run_web_search_rounds(
                            body, emit, client_gone,
                            make_preempt(ticket, client_gone, lambda: send_comment("paused")),
                            on_searching=on_searching,
                            on_search_result=on_search_result,
                        )
                    else:
                        res = server.generate(body, emit, client_gone, preempt=make_preempt(ticket, client_gone, lambda: send_comment("paused")))
                    if res["finish"] == "cancelled":
                        print("client went away: generation stopped", flush=True)
                        return
                    t = res["timing"]
                    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
                    usage = {"prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
                             "total_tokens": t["prompt_tokens"] + t["completion_tokens"]}
                    chunk({}, res["finish"], usage if include_usage else None, t if include_usage else None)
                    send("[DONE]")
                    if not stream_broken[0]:
                        try:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass
                except (BrokenPipeError, ConnectionResetError):
                    print("client went away", flush=True)
                except Exception as e:  # report inside the stream
                    print(f"error: {e}", flush=True)
                    try:
                        error = {"message": str(e)}
                        if isinstance(e, qwen4_video.ReferenceMiss):
                            error["code"] = "media_cache_miss"
                        elif isinstance(e, qwen4_video.VideoInputError):
                            error["code"] = "invalid_media"
                        send({"error": error})
                        self.wfile.write(b"0\r\n\r\n")
                    except Exception:
                        pass
                finally:
                    server.sched.release(ticket)
                return

            ticket = server.sched.acquire(priority, self.gone)
            if ticket is None:
                return
            try:
                drain_stale()
                parts = {"content": [], "reasoning": []}
                search_events = []

                def emit(kind, val):
                    if kind in parts:
                        parts[kind].append(val)

                try:
                    if use_web_search:
                        res = self._run_web_search_rounds(
                            body, emit, self.gone,
                            make_preempt(ticket, self.gone, None),
                            on_search_result=search_events.append,
                        )
                    else:
                        res = server.generate(body, emit, self.gone, preempt=make_preempt(ticket, self.gone, None))
                    if res["finish"] == "cancelled":
                        print("client went away: generation stopped", flush=True)
                        return
                except qwen4_video.ReferenceMiss as e:
                    return self._reference_miss(e)
                except qwen4_video.VideoInputError as e:
                    return self._json(400, {"error": {"message": str(e)}})
                except Exception as e:
                    print(f"error: {e}", flush=True)
                    return self._json(500, {"error": {"message": str(e)}})
                msg = {"role": "assistant", "content": "".join(parts["content"]) or (None if res["tool_calls"] else "")}
                if parts["reasoning"]:
                    msg["reasoning_content"] = "".join(parts["reasoning"])
                if res["tool_calls"]:
                    msg["tool_calls"] = res["tool_calls"]
                t = res["timing"]
                resp_obj = {"id": cid, "object": "chat.completion", "created": created, "model": server.args.name,
                            "choices": [{"index": 0, "message": msg, "finish_reason": res["finish"]}],
                            "usage": {"prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
                                      "total_tokens": t["prompt_tokens"] + t["completion_tokens"]},
                            "timings": t}
                if search_events:
                    resp_obj["web_search"] = search_events
                self._json(200, resp_obj)
            finally:
                server.sched.release(ticket)

    return Handler


def create_unix_http_server(socket_path, handler_cls):
    """Create a ThreadingUnixStreamServer on `socket_path` (0600 permissions, safe stale-socket unlink)."""
    class _QuietUnix(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True
        server_name = "localhost"
        server_port = 0

        def handle_error(self, request, client_address):
            if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
                return
            super().handle_error(request, client_address)

    sock_path = Path(socket_path)
    try:
        st = os.lstat(sock_path)
    except FileNotFoundError:
        st = None
    if st is not None:
        if not stat.S_ISSOCK(st.st_mode):
            raise RuntimeError(f"refusing to overwrite non-socket path: {sock_path}")
        os.unlink(sock_path)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    old_umask = os.umask(0o177)
    try:
        httpd = _QuietUnix(str(sock_path), handler_cls)
    finally:
        os.umask(old_umask)
    os.chmod(sock_path, 0o600)
    return httpd, f"unix://{sock_path}", sock_path


def create_http_server(args, handler_cls):
    """Create the primary TCP or Unix domain socket HTTP server configured by CLI args."""
    if args.unix_socket:
        return create_unix_http_server(args.unix_socket, handler_cls)

    class QuietTCP(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):
            if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
                return  # a client hung up mid-request: nothing to report
            super().handle_error(request, client_address)

    httpd = QuietTCP((args.host, args.port), handler_cls)
    return httpd, f"http://{args.host}:{args.port}", None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", default=os.environ.get("ARCANGEL_MMPROJ"),
                    help="Qwen4 vision projector GGUF for images and MP4 videos (ARCANGEL_MMPROJ)")
    ap.add_argument("--lib", default=None, help="libinkling.so (default: ../build/libinkling.so)")
    ap.add_argument("--assets", default=None, help="directory with tokenizer.json and chat_template.jinja (default: next to this file)")
    ap.add_argument("--n-ctx", type=int, default=32768)
    ap.add_argument("--video-token-budget", type=int, default=qwen4_video.MAX_TOKENS,
                    help="maximum visual tokens per MP4 (256-98304, default 98304)")
    ap.add_argument("--chunk", type=int, default=0, help="prompt chunk size (0: the largest of 1024/512/256/128 that fits the free VRAM)")
    ap.add_argument("--kv-bits", type=int, default=8, choices=(8, 4), help="K/V cache precision")
    ap.add_argument("--stash-ram-gb", type=float, default=None,
                    help="host RAM for stashed conversations (default: a quarter of the machine's RAM)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--unix-socket", default=os.environ.get("ARCANGEL_UNIX_SOCKET") or None,
                    help="listen on an internal Unix domain socket path instead of TCP --host/--port")
    ap.add_argument("--public-unix-socket", default=os.environ.get("ARCANGEL_PUBLIC_UNIX_SOCKET") or None,
                    help="also listen on a restricted public Unix domain socket (disables /exit and /tokenize, enforces limits)")
    ap.add_argument("--public-max-body-bytes", type=int, default=524288,
                    help="max HTTP POST body bytes accepted on --public-unix-socket (default: 524288)")
    ap.add_argument("--public-max-input-chars", type=int, default=8192,
                    help="max characters in the latest user message on --public-unix-socket (default: 8192)")
    ap.add_argument("--public-max-total-chars", type=int, default=65536,
                    help="max total characters across all messages on --public-unix-socket (default: 65536)")
    ap.add_argument("--public-max-tokens", type=int, default=16384,
                    help="max completion tokens per request on --public-unix-socket (default: 16384)")
    ap.add_argument("--public-max-queue", type=int, default=3,
                    help="max waiting users in queue before returning 503 busy on --public-unix-socket (default: 3)")
    ap.add_argument("--public-req-per-min", type=float, default=20.0,
                    help="sustained chat requests per minute on --public-unix-socket (default: 20)")
    ap.add_argument("--public-req-burst", type=int, default=10,
                    help="burst chat requests allowed on --public-unix-socket (default: 10)")
    ap.add_argument("--public-input-chars-per-min", type=float, default=18000.0,
                    help="sustained new user input chars per minute on --public-unix-socket (default: 18000)")
    ap.add_argument("--public-input-chars-burst", type=int, default=24576,
                    help="burst new user input chars allowed on --public-unix-socket (default: 24576)")
    ap.add_argument("--public-body-bytes-per-min", type=float, default=393216.0,
                    help="sustained POST body bytes per minute on --public-unix-socket (default: 393216)")
    ap.add_argument("--public-body-bytes-burst", type=int, default=524288,
                    help="burst POST body bytes allowed on --public-unix-socket (default: 524288)")
    ap.add_argument("--public-priority", choices=("auto", "high", "low"), default="auto",
                    help="scheduling priority policy on --public-unix-socket (default: auto)")
    ap.add_argument("--tavily-key-file", default=os.environ.get("ARCANGEL_TAVILY_KEY_FILE") or None,
                    help="path to file containing Tavily API key (default: build/sk or /models/sk)")
    ap.add_argument("--tavily-unix-socket", default=os.environ.get("ARCANGEL_TAVILY_UNIX_SOCKET") or None,
                    help="Unix domain socket forwarding to api.tavily.com:443 (default: direct HTTPS)")
    ap.add_argument("--tavily-daily-cap", type=int, default=35,
                    help="max Tavily API calls per UTC day (0: unlimited, default: 35)")
    ap.add_argument("--max-web-searches", type=int, default=2,
                    help="max web_search tool calls per turn on internal socket (default: 2)")
    ap.add_argument("--public-max-web-searches", type=int, default=1,
                    help="max web_search tool calls per turn on --public-unix-socket (default: 1)")
    ap.add_argument("--public-search-per-min", type=float, default=6.0,
                    help="sustained web searches per minute on --public-unix-socket (0 disables public search, default: 6)")
    ap.add_argument("--public-search-burst", type=int, default=3,
                    help="burst web searches allowed on --public-unix-socket (default: 3)")
    ap.add_argument("--no-public-search", action="store_true",
                    help="disable web_search on --public-unix-socket")
    ap.add_argument(
        "--prompt-filter-config",
        default=os.environ.get("ARCANGEL_PROMPT_FILTER_CONFIG") or None,
        help="optional JSON config file for client-filtered system prompt injection (default: <model>.prompt_filter.json or prompt_filter.json in model dir; set 'off' to disable)",
    )
    ap.add_argument("--name", default="inkling-2-mini")
    ap.add_argument("--reasoning-effort", default="off")
    ap.add_argument("--temperature", type=float, default=None,
                    help="override default temperature (default: 1.0 in think mode, 0.7 in non-think mode)")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument(
        "--no-loop-guard",
        action="store_true",
        default=os.environ.get("ARCANGEL_LOOP_GUARD", "1") == "0",
        help="disable server-side repetition-loop detection/recovery (default: enabled, or ARCANGEL_LOOP_GUARD=0)",
    )
    # speculative decoding defaults from the environment (ARCANGEL_SPEC: copy or a DSpark GGUF; ARCANGEL_DFLASH2: the
    # drafter's folder or off), so a container's env file can set them; run.sh passes them as flags
    env_spec = os.environ.get("ARCANGEL_SPEC", "")
    env_d2 = os.environ.get("ARCANGEL_DFLASH2", "")
    env_d2 = None if env_d2.lower() in ("", "off", "none", "0", "no", "false") else env_d2
    ap.add_argument("--spec-copy", action="store_true", default=env_spec == "copy",
                    help="enable prompt-lookup copy-drafting speculative decoding (default: ARCANGEL_SPEC=copy)")
    ap.add_argument("--spec-dspark", default=env_spec if env_spec.endswith(".gguf") else None,
                    help="path to dspark-Inkling-2-Mini GGUF for native speculative decoding")
    ap.add_argument("--spec-dflash2", default=env_d2,
                    help="folder with the DFlash2 drafter (config.json + model.safetensors of incoai/Inkling-2-Mini-DFlash2); "
                         "combines with --spec-copy (copy matches first); default: ARCANGEL_DFLASH2")
    ap.add_argument("--no-spec-dflash2", action="store_true", help="do not use the DFlash2 drafter (overrides --spec-dflash2)")
    ap.add_argument("--spec-draft-k", type=int, default=int(os.environ.get("ARCANGEL_SPEC_K", "3")), choices=range(1, 8), help="max draft tokens per speculative step (1..7)")
    ap.add_argument("--spec-min-match", type=int, default=8, help="minimum suffix match length for copy drafting")
    args = ap.parse_args()
    if not 256 <= args.video_token_budget <= qwen4_video.MAX_TOKENS:
        ap.error("--video-token-budget must be between 256 and 98304")
    if args.unix_socket and args.public_unix_socket:
        if Path(args.unix_socket).resolve() == Path(args.public_unix_socket).resolve():
            ap.error("--unix-socket and --public-unix-socket must be different paths")
    server = Server(args)
    httpd, listen_desc, sock_path = create_http_server(args, make_handler(server, public=False))
    print(f"listening (internal) on {listen_desc}", flush=True)
    pub_httpd, pub_sock_path = None, None
    if args.public_unix_socket:
        pub_httpd, pub_desc, pub_sock_path = create_unix_http_server(
            args.public_unix_socket, make_handler(server, public=True)
        )
        threading.Thread(target=pub_httpd.serve_forever, daemon=True).start()
        print(f"listening (public) on {pub_desc}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if pub_httpd is not None:
            try:
                pub_httpd.shutdown()
            except Exception:
                pass
            pub_httpd.server_close()
            if pub_sock_path is not None:
                try:
                    os.unlink(pub_sock_path)
                except FileNotFoundError:
                    pass
        httpd.server_close()
        if sock_path is not None:
            try:
                os.unlink(sock_path)
            except FileNotFoundError:
                pass
        server.sched.acquire_shutdown()
        for sid in server.sched.take_stale_stashes():
            server.eng.drop_stash(sid)
        if server.vision is not None:
            server.vision.close()
        server.eng.close()


if __name__ == "__main__":
    main()
