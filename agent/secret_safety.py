"""Credential redaction and secret-free diagnostics.

##20261220 qing.zhou [PROJECT-ONLY] [SECURITY]
Official MatCurvs does not run an Agent trace/artifact layer.  This module is
the single boundary used before errors, traces, job payloads and artifact
metadata are persisted or returned.  It redacts both known runtime secrets and
common credential-shaped strings; scanners report locations only, never values.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable, Iterator


REDACTED = "[REDACTED]"
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(?:^|[_-])(api[_-]?key|secret|token|password|passwd|authorization|"
    r"x-api-key|credential)(?:$|[_-])"
)
_ENV_SECRET_RE = re.compile(
    r"(?i)(?:API[_-]?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL)$"
)
_KEY_VALUE_RE = re.compile(
    r"(?i)(?P<prefix>(?<![A-Za-z0-9])[A-Z0-9_.-]*(?:API[_-]?KEY|"
    r"ACCESS[_-]?TOKEN|AUTH[_-]?TOKEN|SECRET|PASSWORD|PASSWD|X-API-KEY)"
    r"[ \t]*[:=][ \t]*['\"]?)"
    r"(?P<value>[A-Za-z0-9._~+/=-]{8,})"
)
_BEARER_RE = re.compile(
    r"(?i)(?P<prefix>\bBearer\s+)(?P<value>[A-Za-z0-9._~+/=-]{8,})"
)
_URL_CREDENTIAL_RE = re.compile(
    r"(?P<prefix>://[^:/\s]+:)(?P<value>[^@\s]+)(?=@)"
)
_TOKEN_LIKE_RE = re.compile(r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{32,128}(?![A-Za-z0-9_-])")
_PLACEHOLDER_TOKENS = {
    "already_configured", "changeme", "change-me", "change_me",
    "configured", "disabled", "example", "false", "local-development-only",
    "long-random-token", "none", "null", "placeholder", "redacted",
    "replace-with-your-key", "test", "true", "unit-secret-key", "your-key",
    "your_key",
}


def _looks_like_placeholder(token: str) -> bool:
    normalized = str(token or "").strip().strip("'\"").lower()
    if normalized in _PLACEHOLDER_TOKENS:
        return True
    # Python environment lookups are common assignment values, not credentials.
    if normalized in {"os.getenv", "os.environ", "os.environ.get"}:
        return True
    if normalized.startswith(("replace-", "your-", "example-", "dummy-")):
        return True
    # Shell default expansion fragments such as ${PASSWORD:-local-...}.
    if normalized.startswith(("-", "$")):
        return True
    # Python-like helper identifiers such as `_api_key` are code, not values.
    if re.fullmatch(r"_[a-z][a-z0-9_]{2,}", normalized):
        return True
    # Environment-variable references and documentation placeholders such as
    # YOUR_KEY or POSTGRES_PASSWORD are identifiers, not secret literals.
    if re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", normalized):
        return True
    return False


def configured_secret_values() -> tuple[str, ...]:
    """Return non-trivial secret values present in the current environment.

    The values are held only in memory.  They are never returned by scanners or
    included in logs; this helper is private to redaction.
    """
    values: set[str] = set()
    for name, value in os.environ.items():
        if not _ENV_SECRET_RE.search(name):
            continue
        stripped = str(value or "").strip()
        if len(stripped) >= 8 and stripped.lower() not in {
            "changeme", "development", "example", "disabled", "none",
        }:
            values.add(stripped)
    return tuple(sorted(values, key=len, reverse=True))


def _replace_known_secrets(text: str, values: Iterable[str] | None = None) -> str:
    output = text
    for value in values if values is not None else configured_secret_values():
        if value and value in output:
            output = output.replace(value, REDACTED)
    return output


def redact_text(value: Any, *, known_values: Iterable[str] | None = None) -> str:
    """Redact known runtime secrets and credential-shaped substrings."""
    text = str(value if value is not None else "")
    text = _replace_known_secrets(text, known_values)
    text = _KEY_VALUE_RE.sub(
        lambda match: f"{match.group('prefix')}{REDACTED}",
        text,
    )
    text = _BEARER_RE.sub(
        lambda match: f"{match.group('prefix')}{REDACTED}",
        text,
    )
    text = _URL_CREDENTIAL_RE.sub(
        lambda match: f"{match.group('prefix')}{REDACTED}",
        text,
    )
    return text


def sanitize_value(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 12,
    max_items: int = 2000,
    known_values: Iterable[str] | None = None,
) -> Any:
    """Return a JSON-safe structure with secrets removed.

    Strings are redacted, mapping keys that look like credentials have their
    values replaced, and cycles/depth are bounded to keep trace persistence
    predictable.
    """
    if depth > max_depth:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, bytes):
        return redact_text(value.decode("utf-8", errors="replace"), known_values=known_values)
    if isinstance(value, str):
        return redact_text(value, known_values=known_values)
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= max_items:
                output["__truncated__"] = True
                break
            key_text = redact_text(key, known_values=known_values)
            if _SENSITIVE_KEY_RE.search(str(key)) and item not in (None, "", False):
                output[key_text] = REDACTED
            else:
                output[key_text] = sanitize_value(
                    item,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_items=max_items,
                    known_values=known_values,
                )
        return output
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if len(items) > max_items:
            items = items[:max_items]
        return [
            sanitize_value(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                known_values=known_values,
            )
            for item in items
        ]
    return redact_text(value, known_values=known_values)


def scan_text_for_secrets(
    text: str,
    *,
    known_values: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Return secret finding locations/types without echoing the secret value."""
    findings: list[dict[str, Any]] = []
    values = tuple(
        known_values if known_values is not None else configured_secret_values()
    )
    for value in values:
        start = 0
        while value and len(findings) < 200:
            index = text.find(value, start)
            if index < 0:
                break
            findings.append({
                "kind": "configured_secret_value",
                "offset": index,
                "length": len(value),
            })
            start = index + len(value)
    for name, pattern in (
        ("credential_key_value", _KEY_VALUE_RE),
        ("bearer_token", _BEARER_RE),
        ("url_credential", _URL_CREDENTIAL_RE),
    ):
        for match in pattern.finditer(text):
            token = match.group("value")
            if token in {REDACTED, "<redacted>"} or _looks_like_placeholder(token):
                continue
            # Reject ordinary dictionary identifiers and short placeholders.
            if token.upper() in {"TRUE", "FALSE", "NULL", "EXAMPLE", "DISABLED"}:
                continue
            findings.append({
                "kind": name,
                "offset": match.start("value"),
                "length": len(token),
            })
            if len(findings) >= 200:
                break
    return findings[:200]


_SCAN_SUFFIXES = {
    ".env", ".json", ".jsonl", ".log", ".txt", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".py", ".js", ".md", ".sh",
}
_SKIP_DIR_NAMES = {
    ".git", ".ipynb_checkpoints", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "__pycache__", "node_modules", "blobs", "models",
    "matcurvs_repo", "dist",
}


def iter_secret_findings(
    roots: Iterable[str | Path],
    *,
    max_file_bytes: int = 4 * 1024 * 1024,
    allow_hidden: bool = False,
) -> Iterator[dict[str, Any]]:
    """Walk project files and yield redacted finding metadata only."""
    values = configured_secret_values()
    for root_value in roots:
        root = Path(root_value).expanduser().resolve()
        scanner_path = Path(__file__).resolve()
        if root.is_file():
            candidates = [root]
        elif root.is_dir():
            candidates = root.rglob("*")
        else:
            continue
        for path in candidates:
            if not path.is_file() or path.is_symlink():
                continue
            if path.resolve() == scanner_path:
                continue
            if any(part in _SKIP_DIR_NAMES for part in path.parts):
                continue
            if not allow_hidden and path.name.startswith(".") and path.name != ".env":
                continue
            if path.suffix.lower() not in _SCAN_SUFFIXES and path.name != ".env":
                continue
            try:
                if path.stat().st_size > max_file_bytes:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for finding in scan_text_for_secrets(text, known_values=values):
                line = text.count("\n", 0, int(finding["offset"])) + 1
                yield {
                    "path": str(path),
                    "line": line,
                    "kind": finding["kind"],
                    "length": finding["length"],
                }

