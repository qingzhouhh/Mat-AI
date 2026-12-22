#!/usr/bin/env python3
"""Report or remove reproducible build/cache artifacts.

This script never touches uploads, registered artifacts, parsed documents,
ELN databases, training checkpoints or experiment reports.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.retention import plan_file_cleanup, remove_selected_files  # noqa: E402

DIST = ROOT / "dist"
EVAL_CACHE = ROOT / "eval" / "cache"
JOB_RESULTS = ROOT / "data" / "runtime" / "job-results"


def _size(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    return sum(
        item.lstat().st_size
        for item in path.rglob("*")
        if item.is_file() or item.is_symlink()
    )


def _remove(path: Path, apply: bool) -> int:
    if not path.exists() and not path.is_symlink():
        return 0
    size = _size(path)
    print(f"{'REMOVE' if apply else 'WOULD REMOVE':<14} {size:>12} {path}")
    if apply:
        if path.is_symlink() or path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--keep-dist", type=int, default=1)
    parser.add_argument("--job-result-days", type=int, default=7)
    parser.add_argument("--include-eval-cache", action="store_true")
    parser.add_argument(
        "--matcurvs-output-days",
        type=int,
        default=0,
        help="clean data/matcurvs_outputs files older than N days (minimum 7; 0 disables)",
    )
    parser.add_argument(
        "--pseudo-label-days",
        type=int,
        default=0,
        help="clean data/pseudo_labels files older than N days (minimum 7; 0 disables)",
    )
    parser.add_argument(
        "--artifact-days",
        type=int,
        default=0,
        help="clean registered artifact blobs older than N days; requires explicit flag",
    )
    parser.add_argument(
        "--allow-artifact-delete",
        action="store_true",
        help="confirm registered artifact retention deletion (default: never delete artifacts)",
    )
    parser.add_argument(
        "--max-delete-gb",
        type=float,
        default=8.0,
        help="maximum bytes to remove per cache family in one run",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable plan")
    args = parser.parse_args()

    if args.artifact_days and not args.allow_artifact_delete:
        parser.error("--artifact-days requires --allow-artifact-delete")

    max_delete_bytes = int(max(0.0, args.max_delete_gb) * 1024 ** 3)
    cache_families = {
        "matcurvs_outputs": (ROOT / "data" / "matcurvs_outputs", args.matcurvs_output_days),
        "pseudo_labels": (ROOT / "data" / "pseudo_labels", args.pseudo_label_days),
        "artifacts": (ROOT / "data" / "artifacts", args.artifact_days),
    }
    cache_reports = []
    for name, (root, days) in cache_families.items():
        if days <= 0 or not root.is_dir():
            continue
        if name == "artifacts" and not args.allow_artifact_delete:
            continue
        plan = plan_file_cleanup(
            root,
            older_than_days=days,
            max_delete_bytes=max_delete_bytes,
        )
        result = remove_selected_files(plan, root=root) if args.apply else None
        cache_reports.append({
            "family": name,
            **{key: value for key, value in plan.items() if key != "files"},
            "applied": bool(args.apply),
            "removal": result,
        })

    if cache_reports and args.json:
        print(json.dumps({
            "dry_run": not args.apply,
            "cache_retention": cache_reports,
        }, ensure_ascii=False, indent=2))
        if not args.apply:
            print("Run again with --apply to delete these reproducible files.", file=sys.stderr)
        return

    candidates: list[Path] = [
        ROOT / ".pytest_cache",
        *sorted(ROOT.rglob("__pycache__")),
    ]
    if args.include_eval_cache:
        candidates.append(EVAL_CACHE)

    if DIST.is_dir():
        latest = DIST / "latest"
        latest_target = latest.resolve() if latest.is_symlink() else None
        releases = sorted(
            (
                path for path in DIST.iterdir()
                if path.is_dir()
                and not path.is_symlink()
                and path.name.startswith("20")
            ),
            key=lambda path: path.name,
            reverse=True,
        )
        keep = {
            path.resolve()
            for path in releases[: max(0, args.keep_dist)]
        }
        if latest_target is not None:
            keep.add(latest_target)
        candidates.extend(path for path in releases if path.resolve() not in keep)

    cutoff = datetime.now(timezone.utc) - timedelta(
        days=max(0, args.job_result_days)
    )
    if JOB_RESULTS.is_dir():
        for path in JOB_RESULTS.glob("*.json"):
            modified = datetime.fromtimestamp(
                path.stat().st_mtime,
                tz=timezone.utc,
            )
            if modified < cutoff:
                candidates.append(path)

    total = 0
    seen = set()
    for path in candidates:
        try:
            resolved = path.resolve()
            resolved.relative_to(ROOT)
        except ValueError:
            print(f"SKIP outside root: {path}")
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        total += _remove(path, args.apply)
    print(
        f"{'FREED' if args.apply else 'RECLAIMABLE'}: "
        f"{total / (1024 ** 3):.2f} GiB"
    )
    if not args.apply:
        print("Run again with --apply to delete these reproducible files.")
    for report in cache_reports:
        print(
            f"RETENTION {report['family']}: selected={report['selected_count']} "
            f"bytes={report['selected_bytes']} applied={report['applied']}"
        )


if __name__ == "__main__":
    main()
