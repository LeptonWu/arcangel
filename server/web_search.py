"""Stdlib-only Tavily web search client and Mode B tool-calling helpers."""
import http.client
import json
import os
import socket
import ssl
import stat
import threading
import time
import urllib.parse
from pathlib import Path


class _UnixHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection tunneled over a local Unix domain socket with TLS SNI."""

    def __init__(self, host, unix_socket_path, port=443, timeout=8.0, context=None):
        super().__init__(host, port=port, timeout=timeout, context=context)
        self.unix_socket_path = str(unix_socket_path)

    def connect(self):
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            if isinstance(self.timeout, (int, float)):
                raw.settimeout(self.timeout)
            raw.connect(self.unix_socket_path)
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            try:
                raw.close()
            except OSError:
                pass
            raise


class TavilyClient:
    """Thread-safe Tavily REST API client supporting direct HTTPS or a Unix-socket TLS tunnel."""

    def __init__(
        self,
        api_key="",
        key_files=(),
        unix_socket=None,
        timeout=8.0,
        max_results=5,
        cache_ttl=600.0,
        cache_max=100,
        daily_cap=35,
        host="api.tavily.com",
        port=443,
        ssl_context=None,
    ):
        self._lock = threading.Lock()
        self._api_key = str(api_key or "").strip()
        self.key_files = tuple(Path(p) for p in (key_files or ()) if p)
        self.unix_socket = str(unix_socket).strip() if unix_socket else None
        self.timeout = float(timeout)
        self.max_results = max(1, min(10, int(max_results)))
        self.cache_ttl = max(0.0, float(cache_ttl))
        self.cache_max = max(0, int(cache_max))
        self.daily_cap = max(0, int(daily_cap))
        self.host = str(host or "api.tavily.com")
        self.port = int(port)
        self.ssl_context = ssl_context
        self._cache = {}
        self._daily_date = time.strftime("%Y-%m-%d", time.gmtime())
        self._daily_count = 0

    @staticmethod
    def _parse_key_file(path):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if line.startswith("TAVILY_API_KEY="):
                line = line.split("=", 1)[1].strip()
            if len(line) >= 2 and line[0] == line[-1] and line[0] in ("'", '"'):
                line = line[1:-1].strip()
            if line:
                return line
        return ""

    def _load_key(self):
        with self._lock:
            if self._api_key:
                return self._api_key
            env_key = os.environ.get("TAVILY_API_KEY", "").strip()
            if env_key:
                self._api_key = env_key
                return self._api_key
            for p in self.key_files:
                val = self._parse_key_file(p)
                if val:
                    self._api_key = val
                    return self._api_key
            return ""

    def socket_ready(self):
        if not self.unix_socket:
            return True
        try:
            return stat.S_ISSOCK(os.stat(self.unix_socket).st_mode)
        except OSError:
            return False

    def is_available(self):
        return bool(self._load_key()) and self.socket_ready()

    @staticmethod
    def _sanitize_results(raw_results, limit):
        clean = []
        if not isinstance(raw_results, list):
            return clean
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            try:
                parsed = urllib.parse.urlsplit(url)
            except ValueError:
                continue
            if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
                continue
            title = " ".join(str(item.get("title") or "").split())[:160] or parsed.netloc
            snippet = " ".join(str(item.get("content") or item.get("snippet") or "").split())[:420]
            rec = {"title": title, "url": url, "snippet": snippet}
            pub = " ".join(str(item.get("published_date") or "").split())[:40]
            if pub:
                rec["published_date"] = pub
            clean.append(rec)
            if len(clean) >= limit:
                break
        return clean

    @staticmethod
    def _redact(msg, api_key):
        s = str(msg)
        if api_key:
            s = s.replace(api_key, "***")
        return s

    def search(self, query, max_results=None):
        norm_query = " ".join(str(query or "").split())[:300]
        if not norm_query:
            return {"query": "", "results": [], "cached": False, "error": "empty search query"}

        eff_max = max(1, min(10, int(max_results if max_results is not None else self.max_results)))
        cache_key = (norm_query.lower(), eff_max)
        now = time.monotonic()

        with self._lock:
            if self.cache_ttl > 0.0 and cache_key in self._cache:
                ts, cached_entry = self._cache[cache_key]
                if now - ts < self.cache_ttl:
                    return {
                        "query": cached_entry["query"],
                        "results": [dict(r) for r in cached_entry["results"]],
                        "cached": True,
                        "error": None,
                    }
                del self._cache[cache_key]

            if self.daily_cap > 0:
                today = time.strftime("%Y-%m-%d", time.gmtime())
                if today != self._daily_date:
                    self._daily_date = today
                    self._daily_count = 0
                if self._daily_count >= self.daily_cap:
                    return {
                        "query": norm_query,
                        "results": [],
                        "cached": False,
                        "error": f"daily web search limit reached ({self.daily_cap}/day)",
                    }

        api_key = self._load_key()
        if not api_key:
            return {"query": norm_query, "results": [], "cached": False, "error": "Tavily API key not configured"}
        if self.unix_socket and not self.socket_ready():
            return {"query": norm_query, "results": [], "cached": False, "error": "search proxy socket unavailable"}

        payload = json.dumps({
            "query": norm_query,
            "search_depth": "basic",
            "max_results": eff_max,
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        ctx = self.ssl_context or ssl.create_default_context()
        conn = None
        try:
            if self.unix_socket:
                conn = _UnixHTTPSConnection(self.host, self.unix_socket, port=self.port, timeout=self.timeout, context=ctx)
            else:
                conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout, context=ctx)
            conn.request("POST", "/search", body=payload, headers=headers)
            resp = conn.getresponse()
            raw_body = resp.read(262144)
            status = resp.status
        except (TimeoutError, socket.timeout):
            return {"query": norm_query, "results": [], "cached": False, "error": "Tavily request timed out"}
        except ssl.SSLError as e:
            return {"query": norm_query, "results": [], "cached": False, "error": f"Tavily TLS error: {self._redact(e, api_key)}"}
        except (OSError, http.client.HTTPException) as e:
            return {"query": norm_query, "results": [], "cached": False, "error": f"Tavily connection error: {self._redact(e, api_key)}"}
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        if status == 432:
            return {"query": norm_query, "results": [], "cached": False, "error": "Tavily monthly quota exhausted"}
        if status == 429:
            return {"query": norm_query, "results": [], "cached": False, "error": "Tavily rate limit exceeded"}
        if status in (401, 403):
            return {"query": norm_query, "results": [], "cached": False, "error": "Invalid Tavily API key"}
        if status != 200:
            return {"query": norm_query, "results": [], "cached": False, "error": f"Tavily HTTP {status}"}

        try:
            data = json.loads(raw_body.decode("utf-8", errors="replace"))
        except (json.JSONDecodeError, ValueError):
            return {"query": norm_query, "results": [], "cached": False, "error": "Invalid JSON from Tavily"}
        if not isinstance(data, dict):
            return {"query": norm_query, "results": [], "cached": False, "error": "Unexpected response from Tavily"}

        clean_results = self._sanitize_results(data.get("results"), eff_max)
        with self._lock:
            today = time.strftime("%Y-%m-%d", time.gmtime())
            if today != self._daily_date:
                self._daily_date = today
                self._daily_count = 0
            self._daily_count += 1

            if self.cache_ttl > 0.0 and self.cache_max > 0:
                now2 = time.monotonic()
                expired = [k for k, (ts, _) in self._cache.items() if now2 - ts >= self.cache_ttl]
                for k in expired:
                    del self._cache[k]
                while len(self._cache) >= self.cache_max:
                    oldest_key = next(iter(self._cache))
                    del self._cache[oldest_key]
                self._cache[cache_key] = (
                    now2,
                    {"query": norm_query, "results": [dict(r) for r in clean_results]},
                )

        return {"query": norm_query, "results": clean_results, "cached": False, "error": None}


def web_search_tool_schema(today_utc=None):
    """OpenAI-compatible web_search tool definition with today's UTC date in description."""
    date_str = today_utc or time.strftime("%Y-%m-%d", time.gmtime())
    return {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                f"Search the live web via Tavily (today UTC is {date_str}). Use ONLY when up-to-date facts, "
                "recent news, current prices, release versions, or external documentation are needed. "
                "Do NOT call for general knowledge, math, or pure coding tasks. Cite sources as [1], [2]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise standalone web search query (include key entities or dates if relevant).",
                    }
                },
                "required": ["query"],
            },
        },
    }


def format_tool_result(search_res, limit_reached=False, max_chars=2500):
    """Format Tavily search results or errors into a bounded role=tool content string."""
    err = search_res.get("error")
    query = search_res.get("query", "")
    results = search_res.get("results") or []
    footer = (
        "\n[Search limit reached for this turn. Answer the user's question directly now without calling web_search again.]"
        if limit_reached
        else ""
    )

    if err:
        body = (
            f"Web search unavailable ({err}). Answer the user's question directly using what you already know, "
            "and clearly note that live web search was unavailable."
        )
    elif not results:
        body = f'No web results found for query "{query}".'
    else:
        chunks = [f'Web search results for "{query}":']
        budget = max(200, int(max_chars) - len(footer))
        used = len(chunks[0])
        for idx, r in enumerate(results, start=1):
            pub = f" ({r['published_date']})" if r.get("published_date") else ""
            entry = f"\n[{idx}] {r.get('title', '')}{pub}\nURL: {r.get('url', '')}"
            snip = r.get("snippet", "")
            if snip:
                entry += f"\n{snip}"
            if used + len(entry) > budget:
                if idx == 1:
                    entry = entry[: max(0, budget - used - 3)] + "..."
                    chunks.append(entry)
                break
            chunks.append(entry)
            used += len(entry)
        body = "".join(chunks)

    if footer:
        body = body[: max(0, int(max_chars) - len(footer))] + footer
    return body
