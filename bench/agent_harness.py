#!/usr/bin/env python3
"""Real-world coding-agent harness benchmark for any OpenAI-compatible LLM server.

Exercises the exact patterns that stress long-context coding agents (works with
ArcAngel, llama-server, vLLM, SGLang, Ollama, LM Studio, Strata, etc.):

  1. agent       - 6-turn coding-agent loop (system + tool schemas + growing repo context
                   from ~3k -> ~22k tokens, appending realistic file reads / diffs / logs).
                   Measures prefix-cache hit rate, incremental append prefill, decode rate
                   vs context depth, and real MTP acceptance on reasoning + tool calls.
  2. code        - Novel code generation in three sampling modes:
                   * greedy (temp=0, argmax)
                   * gpu_sample (temp=0.7)
                   * topp_sample (temp=0.7, top_p=0.95, top_k=20 — OpenCode-style sampling)
  3. edit        - Copy-heavy code refactoring on a real source file from this repo
                   (tests best-case speculative decoding + copy drafting).
  4. needle      - ~22k-token real-code multi-needle retrieval (4 scattered facts).
                   Measures long full-chunk prefill, high-depth decode, and recall accuracy.

Also supports `--dump-tokens DIR` to save real tokenized repo prompts (256, 2048, 10240, 20480
tokens) via the server's `/tokenize` endpoint for deterministic `bench-qwen4` profiling with
`Q4_PROMPT_TOKENS=...`.

Usage:
  python3 bench/agent_harness.py http://127.0.0.1:8080 [--suites agent,code,edit,needle]
                                 [--model MODEL] [--reasoning low] [--max-ctx 32768]
                                 [--api-key KEY] [--no-top-k] [--no-tools] [--out harness.json]
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

_CFG = {
    "api_key": "",
    "has_stats": None,
    "allow_top_k": True,
    "allow_tools": True,
    "tok_mode": None,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a range of lines from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path in the repo"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based end line"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search repository files for a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "Optional subdirectory or file"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact text target in a file with new content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are an expert GPU performance engineer working on ArcAngel, a SYCL / Level Zero "
    "LLM inference engine for Intel Arc GPUs. Be concise, precise, and ground every claim in "
    "the source files provided. When you need to inspect more code or apply a change, call the "
    "available tools; when you have enough context, summarize the root cause and exact fix."
)


def normalize_base_url(url):
    u = url.strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if u.endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
            break
    return u


def _auth_headers(extra=None):
    hdrs = dict(extra or {})
    if _CFG["api_key"]:
        hdrs["Authorization"] = f"Bearer {_CFG['api_key']}"
    return hdrs


def http_json(url, payload=None, timeout=60):
    if payload is None:
        req = urllib.request.Request(url, headers=_auth_headers())
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=_auth_headers({"Content-Type": "application/json"}),
        )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def try_http_json(url, payload=None, timeout=15):
    try:
        return http_json(url, payload=payload, timeout=timeout)
    except Exception:
        return None


def probe_max_ctx(base_url, models):
    props = try_http_json(f"{base_url}/props", timeout=10) or {}
    if isinstance(props, dict):
        dgs = props.get("default_generation_settings") or {}
        if dgs.get("n_ctx"):
            return int(dgs["n_ctx"])
        if props.get("n_ctx"):
            return int(props["n_ctx"])
    data = (models or {}).get("data") or []
    if data and isinstance(data[0], dict):
        for k in ("max_model_len", "context_length", "n_ctx"):
            if data[0].get(k):
                return int(data[0][k])
        meta = data[0].get("meta") or {}
        if meta.get("n_ctx_train"):
            return int(meta["n_ctx_train"])
    return 32768


def count_tokens(base_url, text):
    mode = _CFG["tok_mode"]
    if mode is None:
        for m, body in (("arcangel", {"prompt": text}), ("llamacpp", {"content": text})):
            try:
                resp = http_json(f"{base_url}/tokenize", body, timeout=60)
                if isinstance(resp, dict) and ("count" in resp or "tokens" in resp):
                    _CFG["tok_mode"] = m
                    return int(resp["count"]) if "count" in resp else len(resp["tokens"])
            except Exception:
                pass
        _CFG["tok_mode"] = "approx"
        return max(1, int(len(text) / 3.4))
    if mode == "arcangel":
        try:
            resp = http_json(f"{base_url}/tokenize", {"prompt": text}, timeout=60)
            return int(resp["count"]) if "count" in resp else len(resp["tokens"])
        except Exception:
            _CFG["tok_mode"] = "approx"
    elif mode == "llamacpp":
        try:
            resp = http_json(f"{base_url}/tokenize", {"content": text}, timeout=60)
            return int(resp["count"]) if "count" in resp else len(resp["tokens"])
        except Exception:
            _CFG["tok_mode"] = "approx"
    return max(1, int(len(text) / 3.4))


def trim_to_tokens(base_url, text, max_tokens):
    if max_tokens <= 0:
        return ""
    n = count_tokens(base_url, text)
    if n <= max_tokens:
        return text
    lines = text.splitlines()
    for _ in range(4):
        if len(lines) <= 1:
            break
        keep = max(1, int(len(lines) * (max_tokens * 0.92) / max(1, n)))
        if keep >= len(lines):
            keep = len(lines) - 1
        lines = lines[:keep]
        candidate = "\n".join(lines)
        n = count_tokens(base_url, candidate)
        if n <= max_tokens:
            return candidate
    candidate = "\n".join(lines)
    while len(candidate) > 64 and count_tokens(base_url, candidate) > max_tokens:
        candidate = candidate[: int(len(candidate) * 0.85)]
    return candidate


def read_slice(rel_path, start_line, end_line):
    p = REPO / rel_path
    lines = p.read_text(errors="replace").splitlines()
    s = max(1, start_line)
    e = min(len(lines), end_line)
    body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
    return f"=== {rel_path} (lines {s}-{e}) ===\n{body}\n"


def repo_corpus(target_chars):
    """Deterministic source-code corpus assembled from this repo's own files."""
    files = [
        "src/qwen4.cpp",
        "src/qwen4.h",
        "src/device.cpp",
        "src/capi.cpp",
        "CMakeLists.txt",
        "src/prefill.cpp",
        "src/verify.cpp",
        "server/inkling_server.py",
    ]
    parts = []
    total = 0
    for rel in files:
        p = REPO / rel
        if not p.exists():
            continue
        txt = f"// === FILE: {rel} ===\n" + p.read_text(errors="replace") + "\n"
        parts.append(txt)
        total += len(txt)
        if total >= target_chars:
            break
    return "".join(parts)[:target_chars]


def stream_chat(base_url, model, messages, *, max_tokens, temperature=0.0, top_p=None, top_k=None,
                seed=1234, tools=None, reasoning=None, timeout=1800):
    if not _CFG["allow_top_k"]:
        top_k = None
    if not _CFG["allow_tools"]:
        tools = None
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0:
        body["seed"] = seed
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
    if tools:
        body["tools"] = tools
    if reasoning is not None and reasoning != "":
        body["reasoning_effort"] = reasoning

    t0 = time.perf_counter()
    t_first = None
    t_last = None
    content_parts = []
    reasoning_parts = []
    tool_calls_map = {}
    usage = {}
    timings = {}
    finish = None
    chunks = 0

    def _open_stream(payload):
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=_auth_headers({"Content-Type": "application/json"}),
        )
        return urllib.request.urlopen(req, timeout=timeout)

    try:
        resp_cm = _open_stream(body)
    except urllib.error.HTTPError as e:
        if e.code in (400, 422):
            err_msg = e.read().decode("utf-8", "replace")[:160]
            stripped = [k for k in ("top_k", "reasoning_effort", "stream_options", "seed") if k in body]
            for k in stripped:
                body.pop(k, None)
            print(f"  [compat] HTTP {e.code} ({err_msg}); retrying without {stripped}", flush=True)
            t0 = time.perf_counter()
            resp_cm = _open_stream(body)
        else:
            raise

    with resp_cm as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if "error" in ev:
                raise RuntimeError(f"server stream error: {ev['error']}")
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                d = ch.get("delta") or {}
                c = d.get("content") or ""
                rc = d.get("reasoning_content") or d.get("reasoning") or ""
                tcs = d.get("tool_calls") or []
                if c or rc or tcs:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
                if c:
                    content_parts.append(c)
                if rc:
                    reasoning_parts.append(rc)
                for tc in tcs:
                    idx = tc.get("index", 0)
                    cur = tool_calls_map.setdefault(
                        idx,
                        {
                            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        cur["function"]["arguments"] += fn["arguments"]

    t_end = time.perf_counter()
    content = "".join(content_parts)
    reasoning_text = "".join(reasoning_parts)
    tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]

    # Fetch server's authoritative timings (ArcAngel /stats -> llama.cpp timings -> OpenAI usage/client)
    srv_last = {}
    if _CFG["has_stats"] is not False:
        st = try_http_json(f"{base_url}/stats", timeout=15)
        if st:
            srv_last = st.get("last") or {}

    ttft = (t_first or t_end) - t0
    client_dec_s = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 0.0
    if srv_last:
        pt = srv_last.get("prompt_tokens", usage.get("prompt_tokens", 0))
        pproc = srv_last.get("prompt_processed", pt)
        pcached = max(0, pt - pproc)
        ct = srv_last.get("completion_tokens", usage.get("completion_tokens", chunks))
        client_dec_tps = (ct - 1) / client_dec_s if ct > 1 and client_dec_s > 0 else 0.0
        prompt_s = srv_last.get("prompt_s", round(ttft, 3))
        prompt_tps = pproc / prompt_s if pproc > 0 and prompt_s > 0 else 0.0
        gen_s = srv_last.get("gen_s", t_end - (t_first or t0))
        srv_gen_tps = srv_last.get("gen_tok_s", client_dec_tps)
        spec_steps = srv_last.get("spec_steps", 0)
        spec_drafted = srv_last.get("spec_drafted", 0)
        spec_accepted = srv_last.get("spec_accepted", 0)
    elif timings:
        pproc = int(timings.get("prompt_n", 0) or 0)
        pcached = int(timings.get("cache_n", 0) or 0)
        pt = int(usage.get("prompt_tokens", 0) or (pproc + pcached))
        if pproc == 0 and pt > 0:
            pproc = max(0, pt - pcached)
        ct = int(timings.get("predicted_n", usage.get("completion_tokens", chunks)) or chunks)
        client_dec_tps = (ct - 1) / client_dec_s if ct > 1 and client_dec_s > 0 else 0.0
        prompt_s = (timings["prompt_ms"] / 1000.0) if timings.get("prompt_ms") else round(ttft, 3)
        prompt_tps = timings.get("prompt_per_second") or (pproc / prompt_s if pproc > 0 and prompt_s > 0 else 0.0)
        gen_s = (timings["predicted_ms"] / 1000.0) if timings.get("predicted_ms") else (t_end - (t_first or t0))
        srv_gen_tps = timings.get("predicted_per_second") or client_dec_tps
        spec_steps = spec_drafted = spec_accepted = 0
    else:
        pt = int(usage.get("prompt_tokens", 0) or 0)
        pcached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
        pproc = max(0, pt - pcached)
        ct = int(usage.get("completion_tokens", chunks) or chunks)
        client_dec_tps = (ct - 1) / client_dec_s if ct > 1 and client_dec_s > 0 else 0.0
        prompt_s = round(ttft, 3)
        prompt_tps = pproc / prompt_s if pproc > 0 and prompt_s > 0 else 0.0
        gen_s = t_end - (t_first or t0)
        srv_gen_tps = client_dec_tps
        spec_steps = spec_drafted = spec_accepted = 0

    spec_acc_pct = (100.0 * spec_accepted / spec_drafted) if spec_drafted > 0 else None

    rec = {
        "prompt_tokens": pt,
        "prompt_processed": pproc,
        "prompt_cached": pcached,
        "prompt_s": round(prompt_s, 3),
        "prompt_tok_s": round(prompt_tps, 1),
        "ttft_s": round(ttft, 3),
        "completion_tokens": ct,
        "gen_s": round(gen_s, 3),
        "client_decode_tok_s": round(client_dec_tps, 2),
        "server_decode_tok_s": round(srv_gen_tps, 2),
        "total_s": round(t_end - t0, 3),
        "spec_steps": spec_steps,
        "spec_drafted": spec_drafted,
        "spec_accepted": spec_accepted,
        "spec_acc_pct": round(spec_acc_pct, 1) if spec_acc_pct is not None else None,
        "reasoning_chars": len(reasoning_text),
        "content_chars": len(content),
        "n_tool_calls": len(tool_calls),
        "finish": srv_last.get("finish", finish),
    }
    assistant_msg = {"role": "assistant", "content": content}
    if reasoning_text:
        assistant_msg["reasoning_content"] = reasoning_text
    if tool_calls:
        assistant_msg["tool_calls"] = tool_calls
    return rec, assistant_msg, content


def fmt_row(label, r):
    spec_s = "-"
    if r["spec_drafted"] > 0:
        spec_s = f"{r['spec_accepted']}/{r['spec_drafted']} ({r['spec_acc_pct']:.0f}%)"
    p_info = f"{r['prompt_tokens']:5d} ({r['prompt_processed']:5d} new)"
    return (
        f"  {label:<18s} | ctx {p_info} | prefill {r['prompt_tok_s']:6.1f} t/s ({r['prompt_s']:5.2f}s) "
        f"| TTFT {r['ttft_s']:5.2f}s | out {r['completion_tokens']:4d} @ {r['server_decode_tok_s']:5.1f} t/s "
        f"(cli {r['client_decode_tok_s']:5.1f}) | spec {spec_s:<15s} | {r['finish']}"
    )


def run_agent_suite(base_url, model, max_ctx, reasoning):
    print("\n=== Suite 1: Multi-turn Coding-Agent Session (growing context + prefix cache) ===", flush=True)
    # Build realistic tool payloads from this repo; scale sizes gently if max_ctx < 28000
    scale = min(1.0, max(0.35, (max_ctx - 4096) / 22000.0))

    def lines_scaled(start, count):
        return start, start + max(30, int(count * scale))

    session_tag = uuid.uuid4().hex[:10]
    messages = [
        {"role": "system", "content": f"[session {session_tag}]\n{SYSTEM_PROMPT}"},
        {
            "role": "user",
            "content": (
                "We are optimizing Qwen4-35B-A3B on Intel Arc A580 (8 GB VRAM, 78/256 cached experts, "
                "32k context). At pos=256 decode is 57 tok/s, but at pos=10240 it drops to 42.8 tok/s. "
                "Here is the CMake config and device init. First inspect the relevant QSA indexer and "
                "MoE cache code using read_file before proposing optimizations.\n\n"
                + read_slice("CMakeLists.txt", *lines_scaled(1, 120))
                + "\n"
                + read_slice("src/device.cpp", *lines_scaled(1, 100))
            ),
        },
    ]

    # Realistic progressive tool outputs for turns 2..6 (~1.5k -> ~3.5k tokens each)
    followups = [
        (
            "turn2_idx_code",
            "Tool result — QSA sparse indexer implementation in src/qwen4.cpp:\n\n"
            + read_slice("src/qwen4.cpp", *lines_scaled(4080, 140))
            + "\nAnalyze the indexer kernels and identify the top bottleneck at pos=10240. "
            "Call read_file if you want to inspect the fused decode loop next.",
            320,
        ),
        (
            "turn3_fforward",
            "Tool result — fused decode loop and graph replay in src/qwen4.cpp:\n\n"
            + read_slice("src/qwen4.cpp", *lines_scaled(7780, 150))
            + "\nNotice how `sel` affects graph splitting and `index_step`. Explain what happens "
            "at pos > 2048 and ask for the MoE router / cache admission code next.",
            320,
        ),
        (
            "turn4_moe_cache",
            "Tool result — router_topk, cache admission gating, and k_fgu5 in src/qwen4.cpp:\n\n"
            + read_slice("src/qwen4.cpp", *lines_scaled(6520, 160))
            + "\nEvaluate whether 78/256 cached experts with `gate_admit=1` has any thrashing or "
            "PCIe stalls under real workloads. Request the prefill XMX code next.",
            320,
        ),
        (
            "turn5_prefill_xmx",
            "Tool result — Alchemist SIMD8 XMX prefill (`k_xmm` and `k_xmm8`) in src/qwen4.cpp:\n\n"
            + read_slice("src/qwen4.cpp", *lines_scaled(920, 160))
            + "\nCompare `k_xmm` vs `k_xmm8` on Xe-HPG (128 GRF/EU, SIMD8 8x8). Request the "
            "sampling/speculative loop in server/inkling_server.py next.",
            320,
        ),
        (
            "turn6_final_plan",
            "Tool result — speculative decoding and sampling loop in server/inkling_server.py:\n\n"
            + read_slice("server/inkling_server.py", *lines_scaled(870, 160))
            + "\nYou now have all context. Do NOT call any more tools. Give a concise, prioritized "
            "4-point optimization plan ranked by expected speedup on Arc A580.",
            450,
        ),
    ]

    results = []
    # Turn 1
    r, amsg, _ = stream_chat(
        base_url, model, messages, max_tokens=280, temperature=0.0, tools=TOOLS, reasoning=reasoning
    )
    r["name"] = "agent_t1_cold"
    results.append(r)
    print(fmt_row(r["name"], r), flush=True)
    messages.append(amsg)

    for label, payload, max_tok in followups:
        # Budget remaining context based on previous prompt + generated tokens + headroom for chat template
        budget = max_ctx - r["prompt_tokens"] - r["completion_tokens"] - max_tok - 1024
        if budget < 512:
            print(f"  stopping agent loop early before {label}: remaining budget {budget} < 512", flush=True)
            break
        payload = trim_to_tokens(base_url, payload, budget)

        # Match OpenAI tool-response protocol if the model emitted tool_calls, else user follow-up
        tcs = amsg.get("tool_calls") or []
        if tcs:
            for i, tc in enumerate(tcs):
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": payload if i == 0 else "OK (merged into first tool output).",
                })
        else:
            messages.append({"role": "user", "content": payload})

        r, amsg, _ = stream_chat(
            base_url, model, messages, max_tokens=max_tok, temperature=0.0, tools=TOOLS, reasoning=reasoning
        )
        r["name"] = f"agent_{label}"
        results.append(r)
        print(fmt_row(r["name"], r), flush=True)
        messages.append(amsg)

    return results


def run_code_suite(base_url, model, reasoning):
    print("\n=== Suite 2: Novel Code Generation (greedy vs GPU sample vs OpenCode top_p/top_k) ===", flush=True)
    prompt = (
        "Write a complete, production-quality Python module implementing an async rate-limited "
        "token-bucket HTTP client pool with per-host concurrency limits, exponential backoff with "
        "jitter, and clean shutdown. Include full type hints, docstrings, and a pytest test suite "
        "covering normal bursts, 429 retries, and cancellation. Output code only."
    )
    configs = [
        ("code_greedy", 0.0, None, None),
        ("code_gpu_temp07", 0.7, None, None),
        ("code_topp_topk", 0.7, 0.95, 20),
    ]
    results = []
    for name, temp, top_p, top_k in configs:
        tag = uuid.uuid4().hex[:10]
        msgs = [{"role": "user", "content": f"[run {tag}]\n{prompt}"}]
        r, _, _ = stream_chat(
            base_url,
            model,
            msgs,
            max_tokens=768,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            reasoning=reasoning,
        )
        r["name"] = name
        results.append(r)
        print(fmt_row(name, r), flush=True)
    return results


def run_edit_suite(base_url, model, reasoning):
    print("\n=== Suite 3: Copy-Heavy Code Refactoring (best-case speculative / copy drafting) ===", flush=True)
    src = (REPO / "src/device.cpp").read_text(errors="replace")
    tag = uuid.uuid4().hex[:10]
    prompt = (
        f"[run {tag}]\nHere is `src/device.cpp`:\n\n```cpp\n{src}\n```\n\n"
        "Rename `level_zero_gpus` to `enumerate_l0_gpus` and `make_queue` to `create_l0_queue` "
        "everywhere they appear in this file (definitions and all internal calls). Keep all other "
        "code, comments, and formatting verbatim. Return the complete updated file in one ```cpp "
        "code block and nothing else."
    )
    r, _, content = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=1800,
        temperature=0.0,
        reasoning=reasoning,
    )
    ok = ("enumerate_l0_gpus" in content) and ("create_l0_queue" in content)
    r["name"] = "edit_refactor"
    r["check_ok"] = ok
    print(fmt_row(r["name"], r) + f" | rename_ok={ok}", flush=True)
    return [r]


def run_needle_suite(base_url, model, max_ctx, reasoning):
    print("\n=== Suite 4: Long-Context Real-Code Multi-Needle (scaled to context) ===", flush=True)
    # Target ~22k tokens for 32k ctx (leaves plenty of headroom for template + generation)
    target_tok = min(22000, max(6000, int(max_ctx * 0.68)))
    haystack = trim_to_tokens(base_url, repo_corpus(int(target_tok * 3.2)), target_tok)
    lines = haystack.splitlines()
    needles = [
        (0.10, "A580_KEY_ALPHA", "COPPER-FALCON-8319"),
        (0.35, "A580_KEY_BRAVO", "COBALT-HERON-2047"),
        (0.65, "A580_KEY_CHARLIE", "AMBER-OSPREY-5912"),
        (0.90, "A580_KEY_DELTA", "QUARTZ-KESTREL-7460"),
    ]
    # Insert from bottom to top so line indices don't shift
    for frac, k, v in reversed(needles):
        idx = int(len(lines) * frac)
        lines.insert(idx, f"// CONFIG_RECORD: {k} = {v}")

    tag = uuid.uuid4().hex[:10]
    prompt = (
        f"[run {tag}]\n"
        + "\n".join(lines)
        + "\n\nFind the four `CONFIG_RECORD` values for A580_KEY_ALPHA, A580_KEY_BRAVO, "
        "A580_KEY_CHARLIE, and A580_KEY_DELTA in the source code above. Output them as four "
        "lines `KEY=VALUE` and nothing else."
    )
    r, _, content = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.0,
        reasoning=reasoning,
    )
    norm = content.replace(" ", "")
    hits = sum(1 for _, k, v in needles if f"{k}={v}" in norm or v in norm)
    r["name"] = f"needle_{target_tok // 1000}k"
    r["needle_hits"] = hits
    r["needle_total"] = len(needles)
    print(fmt_row(r["name"], r) + f" | recall {hits}/{len(needles)}", flush=True)
    if hits < len(needles):
        print(f"    answer preview: {content.strip().replace(chr(10), ' ')[:160]}", flush=True)
    return [r]


def dump_real_tokens(base_url, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Dumping real tokenized code prompts to {out} ===", flush=True)
    # Grab enough repo source to easily exceed 20,480 tokens
    corpus = repo_corpus(120000)
    resp = http_json(f"{base_url}/tokenize", {"prompt": corpus}, timeout=120)
    toks = resp["tokens"]
    print(f"  tokenized repo corpus: {len(toks)} tokens", flush=True)
    for n in (256, 2048, 10240, 20480):
        if len(toks) < n:
            print(f"  skip {n}: corpus only has {len(toks)} tokens", flush=True)
            continue
        path = out / f"real_{n}.tok"
        path.write_text(" ".join(str(t) for t in toks[:n]) + "\n")
        print(f"  wrote {path} ({n} tokens)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="Server base URL, e.g. http://127.0.0.1:8080 or http://127.0.0.1:8080/v1")
    ap.add_argument("--suites", default="agent,code,edit,needle", help="Comma list: agent,code,edit,needle")
    ap.add_argument("--model", default="", help="Model name (auto-detected from /v1/models if empty)")
    ap.add_argument("--reasoning", default="low", help="reasoning_effort to send ('' = omit / server default)")
    ap.add_argument("--max-ctx", type=int, default=0, help="Max context override (0 = auto-detect, fallback 32768)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="Optional Bearer API key")
    ap.add_argument("--no-top-k", action="store_true", help="Do not send top_k parameter")
    ap.add_argument("--no-tools", action="store_true", help="Do not send tool schemas in agent suite")
    ap.add_argument("--out", default="", help="Write full JSON report to this path")
    ap.add_argument("--dump-tokens", default="", help="Dump real tokenized repo prompts for bench-qwen4")
    args = ap.parse_args()

    _CFG["api_key"] = args.api_key
    _CFG["allow_top_k"] = not args.no_top_k
    _CFG["allow_tools"] = not args.no_tools

    base_url = normalize_base_url(args.url)
    health = try_http_json(f"{base_url}/health", timeout=10) or {}
    stats = try_http_json(f"{base_url}/stats", timeout=10) or {}
    _CFG["has_stats"] = bool(stats)
    models = try_http_json(f"{base_url}/v1/models", timeout=10) or {}
    model = args.model or ((models.get("data") or [{}])[0].get("id")) or stats.get("name") or "default"
    max_ctx = args.max_ctx or int(stats.get("n_ctx", 0) or probe_max_ctx(base_url, models) or 32768)

    print(
        f"Bench harness | url={base_url} | model={model} | n_ctx={max_ctx} | kv_bits={stats.get('kv_bits', 'n/a')} "
        f"| version={health.get('version', 'openai')} | reasoning={args.reasoning or 'default'}",
        flush=True,
    )

    if args.dump_tokens:
        dump_real_tokens(base_url, args.dump_tokens)

    want = [s.strip() for s in args.suites.split(",") if s.strip()]
    all_results = []
    suite_runners = {
        "agent": lambda: run_agent_suite(base_url, model, max_ctx, args.reasoning),
        "code": lambda: run_code_suite(base_url, model, args.reasoning),
        "edit": lambda: run_edit_suite(base_url, model, args.reasoning),
        "needle": lambda: run_needle_suite(base_url, model, max_ctx, args.reasoning),
    }
    for name in want:
        fn = suite_runners.get(name)
        if not fn:
            print(f"  WARN: unknown suite '{name}', skipping", flush=True)
            continue
        try:
            all_results.extend(fn())
        except Exception as e:
            print(f"  ERROR in suite {name}: {e}", flush=True)

    # Summary
    print("\n=== Summary ===", flush=True)
    tot_p = sum(r["prompt_processed"] for r in all_results)
    tot_c = sum(r["prompt_cached"] for r in all_results)
    tot_g = sum(r["completion_tokens"] for r in all_results)
    tot_s = sum(r["total_s"] for r in all_results)
    tot_draft = sum(r["spec_drafted"] for r in all_results)
    tot_acc = sum(r["spec_accepted"] for r in all_results)
    acc_str = f"{tot_acc}/{tot_draft} ({100.0 * tot_acc / tot_draft:.1f}%)" if tot_draft else "n/a"
    print(
        f"  requests={len(all_results)} | prompt_new={tot_p} cached={tot_c} | generated={tot_g} "
        f"| wall={tot_s:.1f}s | overall spec acceptance={acc_str}",
        flush=True,
    )

    if args.out:
        report = {
            "meta": {
                "url": base_url,
                "model": model,
                "n_ctx": max_ctx,
                "kv_bits": stats.get("kv_bits"),
                "version": health.get("version"),
                "reasoning": args.reasoning,
            },
            "results": all_results,
        }
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"  wrote JSON report: {args.out}", flush=True)


if __name__ == "__main__":
    main()
