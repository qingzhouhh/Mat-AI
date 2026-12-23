#!/usr/bin/env python3
"""Check repository release hygiene without printing credential values."""
from __future__ import annotations

import json
import re
import stat
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "LICENSE",
    "README.md",
    "AGENTS.md",
    "SKILLS.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "docs/README.md",
    ".gitignore",
    "deploy/security.env.example",
    ".github/workflows/ci.yml",
)
FORBIDDEN_EXACT = {
    ".env",
    "config.json",
    "his.md",
    "security.env",
    "data/runtime/security.env",
}
FORBIDDEN_PREFIXES = (
    ".claude/",
    ".codex/",
    "data/",
    "blobs/",
    "dist/",
    "eval/",
    "matcurvs_repo/",
    "models/",
    "outputs/",
    "training_runs/",
)
FORBIDDEN_SUFFIXES = (
    ".ckpt",
    ".crt",
    ".gguf",
    ".key",
    ".pem",
    ".pt",
    ".pth",
    ".onnx",
    ".safetensors",
)
SECRET_PATTERNS = (
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    (
        "materials_project_api_key",
        re.compile(
            r"(?i)\b(?:mp|materials[_-]?project)[_-]?api[_-]?key"
            r"\b\s*[:=]\s*['\"]?"
            r"(?!(?:replace|your|example|dummy|placeholder|test|"
            r"local-development|changeme)[-_])"
            r"[A-Za-z0-9_-]{16,}"
        ),
    ),
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
        ),
    ),
)
SENSITIVE_RUNTIME_FILES = (
    "config.json",
    "his.md",
    "data/runtime/security.env",
)
MAX_SCAN_BYTES = 2 * 1024 * 1024


def _repository_paths() -> tuple[list[str], str | None]:
    """Return tracked plus safe untracked source paths.

    ``--others --exclude-standard`` keeps ignored runtime data and credentials
    out while still checking new source files before the first Git commit.
    """
    try:
        completed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    except Exception as exc:
        return [], f"git_ls_files_failed: {type(exc).__name__}: {exc}"
    raw = completed.stdout.decode("utf-8", errors="replace")
    return sorted({item for item in raw.split("\0") if item}), None


def _is_forbidden(path: str) -> bool:
    return (
        path in FORBIDDEN_EXACT
        or (path.startswith(".env.") and "/" not in path)
        or path.startswith(FORBIDDEN_PREFIXES)
        or path.endswith(FORBIDDEN_SUFFIXES)
        or Path(path).name in {"his.md", "security.env"}
    )


def main() -> int:
    failures: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []

    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            failures.append({"kind": "required_file_missing", "path": relative})

    for relative in SENSITIVE_RUNTIME_FILES:
        path = ROOT / relative
        if not path.exists():
            continue
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            failures.append({
                "kind": "sensitive_file_permissions",
                "path": relative,
                "mode": oct(mode),
                "required": "0600",
            })

    tracked, git_error = _repository_paths()
    if git_error:
        warnings.append({"kind": "git_check_skipped", "message": git_error})
    for path in tracked:
        if _is_forbidden(path):
            failures.append({"kind": "forbidden_tracked_path", "path": path})

    for path_text in tracked:
        path = ROOT / path_text
        if not path.is_file() or path.is_symlink():
            continue
        try:
            if path.stat().st_size > MAX_SCAN_BYTES:
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\0" in raw:
            continue
        text = raw.decode("utf-8", errors="ignore")
        for kind, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                failures.append({
                    "kind": kind,
                    "path": path_text,
                    "line": line,
                    "value_printed": False,
                })

    payload = {
        "schema_version": "materials-agent/release-security/v1",
        "ok": not failures,
        "failure_count": len(failures),
        "failures": failures,
        "warnings": warnings,
        "tracked_files_checked": len(tracked),
        "values_printed": False,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
