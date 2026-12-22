#!/usr/bin/env python3
"""Scan source/config/log trees for credentials without printing their values."""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.secret_safety import iter_secret_findings  # noqa: E402


DEFAULT_ROOTS = (
    ROOT / "agent",
    ROOT / "mcp_servers",
    ROOT / "matcurvs_patch",
    ROOT / "scripts",
    ROOT / "deploy",
    ROOT / "docs",
    ROOT / "config.json",
    ROOT / "data" / "runtime",
    ROOT / "data" / "logs",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path, default=list(DEFAULT_ROOTS))
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="glob pattern to exclude (relative or absolute path); repeatable",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fail-on-findings", action="store_true")
    args = parser.parse_args()

    exclude_patterns = list(args.exclude)

    def _excluded(path_value: str) -> bool:
        path = Path(path_value)
        candidates = {str(path), path.as_posix()}
        try:
            candidates.add(path.resolve().relative_to(ROOT).as_posix())
        except (OSError, ValueError):
            pass
        return any(
            fnmatch.fnmatch(candidate, pattern)
            for candidate in candidates
            for pattern in exclude_patterns
        )

    findings = [
        finding
        for finding in iter_secret_findings(args.roots)
        if not _excluded(str(finding.get("path") or ""))
    ]
    payload = {
        "schema_version": "materials-agent/secret-scan/v1",
        "roots": [str(path) for path in args.roots],
        "exclude": exclude_patterns,
        "finding_count": len(findings),
        "findings": findings,
        "values_printed": False,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.fail_on_findings and findings:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
