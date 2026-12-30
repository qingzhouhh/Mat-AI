#!/usr/bin/env python3
"""Validate release evidence, immutable digest, file hashes and rollback target."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.release_manifest import (  # noqa: E402
    validate_release_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--verify-files", action="store_true")
    parser.add_argument("--require-rollback", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--check-git", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        source = args.input if args.input.is_absolute() else Path.cwd() / args.input
        manifest = json.loads(source.read_text(encoding="utf-8"))
        result = validate_release_manifest(
            manifest,
            root=args.root,
            verify_files=args.verify_files,
            require_rollback=args.require_rollback,
            require_complete=args.require_complete,
            check_git=args.check_git,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        result = {
            "schema_version": "materials-agent/release-check/v1",
            "ok": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "warnings": [],
        }

    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            f"ok={result.get('ok')} release={result.get('release_id')} "
            f"errors={len(result.get('errors') or [])} "
            f"warnings={len(result.get('warnings') or [])}"
        )
        for error in result.get("errors") or []:
            print(f"ERROR {error}", file=sys.stderr)
        for warning in result.get("warnings") or []:
            print(f"WARN {warning}", file=sys.stderr)
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
