"""Optional client-filtered system prompt injection for ArcAngel server.

Matches incoming HTTP requests by client metadata (v1: OS and browser parsed
from User-Agent and Sec-CH-UA* headers, plus optional user_agent_contains and
socket scope) against rules loaded from a JSON config file. When no config file
is provided or found, the feature stays completely disabled.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_MODES = ("first", "all")
VALID_POSITIONS = ("append", "prepend", "replace")
VALID_SCOPES = ("all", "public", "internal")
VALID_MATCH_KEYS = frozenset({"os", "browser", "user_agent_contains", "accept_language_contains", "scope"})
SANDBOX_MODELS_CONFIG = Path("/models/prompt_filter.json")
DISABLE_SENTINELS = frozenset({"off", "none", "0", "false", "no"})
_SHARD_SUFFIX_RE = re.compile(r"-\d+-of-\d+$", re.IGNORECASE)


def model_config_path(model_path: str | Path) -> Path:
    """Return <model_base>.prompt_filter.json in the model's directory (stripping .gguf and -NNNNN-of-NNNNN)."""
    p = Path(os.path.abspath(os.path.expanduser(str(model_path))))
    stem = p.stem if p.suffix.lower() == ".gguf" else p.name
    base = _SHARD_SUFFIX_RE.sub("", stem)
    return p.parent / f"{base}.prompt_filter.json"


def default_config_candidates(model_path: str | Path | None = None) -> list[Path]:
    """Return default prompt filter search paths (<model>.prompt_filter.json, prompt_filter.json in model/parent dir, /models)."""
    candidates: list[Path] = []
    def _add(path: Path) -> None:
        if path not in candidates:
            candidates.append(path)

    if model_path:
        mcfg = model_config_path(model_path)
        _add(mcfg)
        resolved = Path(model_path).expanduser().resolve()
        if str(resolved) != os.path.abspath(os.path.expanduser(str(model_path))):
            _add(model_config_path(resolved))
        mdir = mcfg.parent
        _add(mdir / "prompt_filter.json")
        if mdir.parent != mdir:
            _add(mdir.parent / "prompt_filter.json")
    _add(SANDBOX_MODELS_CONFIG)
    return candidates


def resolve_config_path(
    configured: str | Path | None,
    *,
    model_path: str | Path | None = None,
    default_paths: Sequence[Path] | None = None,
) -> Path | None:
    """Resolve explicit config path, disable sentinel, or default model-dir config if present."""
    if configured is not None:
        raw = str(configured).strip()
        if raw:
            if raw.lower() in DISABLE_SENTINELS:
                return None
            return Path(configured)
    candidates = default_paths if default_paths is not None else default_config_candidates(model_path)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _get_header(headers: Any, name: str) -> str:
    if headers is None:
        return ""
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
    if isinstance(headers, Mapping):
        target = name.lower()
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == target and v is not None:
                return str(v)
    return ""


def _strip_ch_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s.strip().lower()


def detect_os(headers: Any) -> str:
    """Detect canonical client OS name from HTTP headers."""
    plat = _strip_ch_quotes(_get_header(headers, "Sec-CH-UA-Platform"))
    ua = _get_header(headers, "User-Agent")
    ual = ua.lower()

    # Check Sec-CH-UA-Platform first when present and recognized (Chromium Client Hints).
    if plat:
        if plat == "windows":
            return "windows"
        if plat in ("macos", "mac os x", "mac os"):
            return "macos"
        if plat == "ios":
            return "ios"
        if plat == "android":
            return "android"
        if plat in ("chrome os", "chromeos", "chromium os"):
            return "chromeos"
        if plat == "linux":
            return "android" if "android" in ual else "linux"

    # Fall back to User-Agent parsing (order matters: iOS contains "Mac OS X", Android/CrOS contain "Linux").
    if not ual:
        return "unknown"
    if "iphone" in ual or "ipad" in ual or "ipod" in ual or "cpu os " in ual:
        return "ios"
    if "android" in ual:
        return "android"
    if "cros" in ual:
        return "chromeos"
    if "windows" in ual or "win64" in ual or "win32" in ual or "wow64" in ual:
        return "windows"
    if "macintosh" in ual or "mac os x" in ual:
        return "macos"
    if "linux" in ual or "x11" in ual:
        return "linux"
    return "unknown"


def detect_browser(headers: Any) -> str:
    """Detect canonical client browser name from HTTP headers."""
    ch_ua = _get_header(headers, "Sec-CH-UA").lower()
    ua = _get_header(headers, "User-Agent")
    ual = ua.lower()

    # Check specific Chromium derivatives before generic Chrome/Safari.
    if "microsoft edge" in ch_ua or re.search(r"\b(edg|edga|edgios|edge)/", ual):
        return "edge"
    if '"opera"' in ch_ua or re.search(r"\b(opr|opera)/", ual):
        return "opera"
    if '"brave"' in ch_ua or "brave/" in ual:
        return "brave"
    if "vivaldi/" in ual:
        return "vivaldi"
    if "samsungbrowser/" in ual:
        return "samsung"
    if re.search(r"\b(firefox|fxios)/", ual):
        return "firefox"
    if (
        '"google chrome"' in ch_ua
        or '"chromium"' in ch_ua
        or re.search(r"\b(chrome|crios|chromium)/", ual)
    ):
        return "chrome"
    if "safari/" in ual and "applewebkit/" in ual:
        return "safari"
    return "unknown"


def detect_client(headers: Any) -> dict[str, str]:
    """Return canonical client metadata dict extracted from HTTP request headers."""
    return {
        "os": detect_os(headers),
        "browser": detect_browser(headers),
        "user_agent": _get_header(headers, "User-Agent"),
        "accept_language": _get_header(headers, "Accept-Language"),
    }


def _norm_str_list(val: Any, field: str) -> tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, str):
        items = [val]
    elif isinstance(val, list) and all(isinstance(x, str) for x in val):
        items = val
    else:
        raise ValueError(f"prompt_filter: match.{field} must be a string or list of strings")
    norm = tuple(x.strip().lower() for x in items if x.strip())
    if "*" in norm or "any" in norm:
        return ()
    return norm


@dataclass(frozen=True)
class PromptRule:
    name: str
    enabled: bool
    os_values: tuple[str, ...]
    browser_values: tuple[str, ...]
    ua_substrings: tuple[str, ...]
    scope: str
    position: str
    system_prompt: str
    lang_substrings: tuple[str, ...] = ()

    def matches(self, client: Mapping[str, str], *, public: bool = False) -> bool:
        if not self.enabled:
            return False
        if self.scope == "public" and not public:
            return False
        if self.scope == "internal" and public:
            return False
        if self.os_values and client.get("os", "unknown") not in self.os_values:
            return False
        if self.browser_values and client.get("browser", "unknown") not in self.browser_values:
            return False
        if self.ua_substrings:
            ual = (client.get("user_agent") or "").lower()
            if not any(sub in ual for sub in self.ua_substrings):
                return False
        if self.lang_substrings:
            langl = (client.get("accept_language") or "").lower()
            if not any(sub in langl for sub in self.lang_substrings):
                return False
        return True


def _is_compaction_request(messages: list[Any]) -> bool:
    last_user = next(
        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"),
        None,
    )
    if last_user is None:
        return False
    content = last_user.get("content")
    return isinstance(content, str) and content.lstrip().startswith("[Context compaction]")


def _apply_system_prompt(messages: list[Any], prompt: str, position: str) -> list[Any]:
    out = [dict(m) if isinstance(m, dict) else m for m in messages]
    if out and isinstance(out[0], dict) and out[0].get("role") == "system":
        if position == "replace":
            out[0]["content"] = prompt
            return out
        cur = out[0].get("content")
        if isinstance(cur, str):
            if prompt in cur:
                return out
            if not cur:
                out[0]["content"] = prompt
            elif position == "prepend":
                out[0]["content"] = f"{prompt}\n\n{cur}"
            else:
                out[0]["content"] = f"{cur}\n\n{prompt}"
            return out
    out.insert(0, {"role": "system", "content": prompt})
    return out


class PromptFilter:
    """Evaluates configured client filter rules and injects matching system prompts."""

    def __init__(
        self,
        rules: list[PromptRule],
        *,
        enabled: bool = True,
        mode: str = "first",
        skip_compaction: bool = True,
        source: str | None = None,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"prompt_filter: invalid mode {mode!r} (expected one of {VALID_MODES})")
        self.rules = list(rules)
        self.enabled = bool(enabled)
        self.mode = mode
        self.skip_compaction = bool(skip_compaction)
        self.source = source

    @property
    def active(self) -> bool:
        return self.enabled and any(r.enabled for r in self.rules)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, source: str | None = None) -> "PromptFilter":
        prefix = f"prompt_filter ({source})" if source else "prompt_filter"
        if not isinstance(data, Mapping):
            raise ValueError(f"{prefix}: top-level JSON must be an object")
        enabled = data.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"{prefix}: 'enabled' must be a boolean")
        mode = str(data.get("mode", "first")).strip().lower()
        if mode not in VALID_MODES:
            raise ValueError(f"{prefix}: 'mode' must be one of {VALID_MODES}, got {mode!r}")
        skip_compaction = data.get("skip_compaction", True)
        if not isinstance(skip_compaction, bool):
            raise ValueError(f"{prefix}: 'skip_compaction' must be a boolean")

        raw_rules = data.get("rules", [])
        if not isinstance(raw_rules, list):
            raise ValueError(f"{prefix}: 'rules' must be a list")

        rules: list[PromptRule] = []
        for idx, item in enumerate(raw_rules):
            if not isinstance(item, Mapping):
                raise ValueError(f"{prefix}: rules[{idx}] must be an object")
            name = str(item.get("name") or f"rule-{idx + 1}")
            rule_enabled = item.get("enabled", True)
            if not isinstance(rule_enabled, bool):
                raise ValueError(f"{prefix}: rules[{idx}].enabled must be a boolean")
            match = item.get("match", {})
            if not isinstance(match, Mapping):
                raise ValueError(f"{prefix}: rules[{idx}].match must be an object")
            unknown_keys = set(match.keys()) - VALID_MATCH_KEYS
            if unknown_keys:
                raise ValueError(
                    f"{prefix}: rules[{idx}].match has unknown key(s): {sorted(unknown_keys)}"
                )
            scope = str(match.get("scope", "all")).strip().lower()
            if scope not in VALID_SCOPES:
                raise ValueError(
                    f"{prefix}: rules[{idx}].match.scope must be one of {VALID_SCOPES}, got {scope!r}"
                )
            position = str(item.get("position", "append")).strip().lower()
            if position not in VALID_POSITIONS:
                raise ValueError(
                    f"{prefix}: rules[{idx}].position must be one of {VALID_POSITIONS}, got {position!r}"
                )
            prompt = item.get("system_prompt")
            if not isinstance(prompt, str):
                raise ValueError(f"{prefix}: rules[{idx}].system_prompt must be a string")
            prompt_text = prompt.strip()

            rules.append(
                PromptRule(
                    name=name,
                    enabled=rule_enabled,
                    os_values=_norm_str_list(match.get("os"), "os"),
                    browser_values=_norm_str_list(match.get("browser"), "browser"),
                    ua_substrings=_norm_str_list(match.get("user_agent_contains"), "user_agent_contains"),
                    scope=scope,
                    position=position,
                    system_prompt=prompt_text,
                    lang_substrings=_norm_str_list(match.get("accept_language_contains"), "accept_language_contains"),
                )
            )
        return cls(
            rules,
            enabled=enabled,
            mode=mode,
            skip_compaction=skip_compaction,
            source=source,
        )

    @classmethod
    def from_file(cls, path: str | Path | None) -> "PromptFilter | None":
        """Load PromptFilter from a JSON file path. Returns None if unset or file does not exist."""
        if not path:
            return None
        p = Path(path)
        if not p.is_file():
            return None
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"prompt_filter: invalid JSON in {p}: {e}") from e
        return cls.from_dict(raw, source=str(p))

    def match_rules(self, headers: Any, *, public: bool = False) -> list[PromptRule]:
        if not self.enabled or not self.rules:
            return []
        client = detect_client(headers)
        matched: list[PromptRule] = []
        for rule in self.rules:
            if rule.matches(client, public=public):
                matched.append(rule)
                if self.mode == "first":
                    break
        return matched

    def apply(self, body: dict[str, Any], headers: Any, *, public: bool = False) -> dict[str, Any]:
        """Return a request body with matching system prompt(s) injected, or original body if none match."""
        if not self.enabled or not self.rules:
            return body
        msgs = body.get("messages")
        if not isinstance(msgs, list):
            return body
        if self.skip_compaction and _is_compaction_request(msgs):
            return body
        matched = self.match_rules(headers, public=public)
        non_empty = [r for r in matched if r.system_prompt]
        if not non_empty:
            return body
        new_msgs = msgs
        for rule in non_empty:
            new_msgs = _apply_system_prompt(new_msgs, rule.system_prompt, rule.position)
        out = dict(body)
        out["messages"] = new_msgs
        return out
