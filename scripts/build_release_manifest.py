#!/usr/bin/env python3
"""Build a machine-checkable release record from existing repository files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.release_manifest import (  # noqa: E402
    ReleaseManifestError,
    build_release_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--config", type=Path, default=Path("config.example.json"))
    parser.add_argument(
        "--model-manifest",
        type=Path,
        default=Path("deploy/model_assets.manifest.json"),
    )
    parser.add_argument("--data-manifest", type=Path, action="append", default=[])
    parser.add_argument("--evaluation-report", type=Path, action="append", default=[])
    parser.add_argument("--dependency-manifest", type=Path, action="append", default=[])
    parser.add_argument("--previous-manifest", type=Path)
    parser.add_argument(
        "--known-issue",
        action="append",
        default=[],
        metavar="JSON",
        help='Example: {"id":"ld","severity":"medium","description":"..."}',
    )
    parser.add_argument("--git-commit")
    parser.add_argument("--config-version")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    project_root = args.root.resolve()
    dependency_paths = list(args.dependency_manifest)
    if not dependency_paths:
        dependency_paths = [
            path.relative_to(project_root)
            for path in sorted((project_root / "deploy").glob("requirements*.txt"))
            if path.is_file()
        ]
    try:
        known_issues = [json.loads(item) for item in args.known_issue]
        manifest = build_release_manifest(
            project_root,
            release_id=args.release_id,
            config_path=args.config,
            model_manifest_path=args.model_manifest,
            data_manifest_paths=args.data_manifest,
            evaluation_report_paths=args.evaluation_report,
            dependency_paths=dependency_paths,
            previous_manifest_path=args.previous_manifest,
            known_issues=known_issues,
            git_commit=args.git_commit,
            config_version=args.config_version,
        )
        output = args.output if args.output.is_absolute() else project_root / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, ReleaseManifestError) as exc:
        code = getattr(exc, "code", "release_manifest_build_failed")
        payload = {"ok": False, "error": {"code": code, "detail": str(exc)}}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2

    if args.as_json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    else:
        print(
            f"release={manifest['release_id']} commit={manifest['git_commit']} "
            f"digest={manifest['manifest_digest']} output={output}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
