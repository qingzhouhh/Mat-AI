#!/usr/bin/env python3
"""Verify model asset presence, size, and optional SHA-256 without loading weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "deploy" / "model_assets.manifest.json"
HASH_BLOCK_BYTES = 4 * 1024 * 1024


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest root must be a JSON object")
    assets = payload.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError("manifest must contain a non-empty assets list")
    return payload


def _safe_project_relative(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    return relative.as_posix()


def _resolve_candidate(
    root: str | Path,
    relative: str,
    *,
    external_models_dir: str | Path | None = None,
) -> Path | None:
    parts = Path(relative).parts
    if external_models_dir is not None and parts and parts[0] == "models":
        if len(parts) == 1:
            return None
        return Path(external_models_dir).joinpath(*parts[1:])
    return Path(root) / relative


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(HASH_BLOCK_BYTES)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _tree_size(path: Path) -> int:
    if path.is_file():
        return int(path.stat().st_size)
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            try:
                total += int(child.stat().st_size)
            except OSError:
                continue
    return total


def verify_asset(
    asset: dict[str, Any],
    root: str | Path = ROOT,
    *,
    external_models_dir: str | Path | None = None,
    verify_hash: bool = False,
) -> dict[str, Any]:
    """Resolve the first existing project-relative path and verify metadata."""

    root_path = Path(root)
    candidate_paths = asset.get("paths") or []
    checked_paths: list[str] = []
    invalid_paths: list[str] = []
    resolved_relative: str | None = None
    resolved: Path | None = None

    for raw_value in candidate_paths:
        relative = _safe_project_relative(raw_value)
        if relative is None:
            invalid_paths.append(str(raw_value))
            continue
        checked_paths.append(relative)
        candidate = _resolve_candidate(
            root_path,
            relative,
            external_models_dir=external_models_dir,
        )
        if candidate is None:
            invalid_paths.append(str(raw_value))
            continue
        if candidate.exists():
            resolved_relative = relative
            resolved = candidate
            break

    base = {
        "id": str(asset.get("id") or ""),
        "role": str(asset.get("role") or ""),
        "paths_checked": checked_paths,
    }
    if invalid_paths:
        base["invalid_paths"] = invalid_paths
    if resolved is None:
        return {
            **base,
            "status": "missing",
            "path": None,
            "detail": "no configured project-relative path exists",
        }

    base["path"] = resolved_relative
    if not resolved.is_file() and not resolved.is_dir():
        return {
            **base,
            "status": "unsupported_file_type",
            "detail": "resolved path is neither a regular file nor a directory",
        }

    expected_bytes = asset.get("bytes")
    if isinstance(expected_bytes, int) and expected_bytes >= 0:
        actual_bytes = _tree_size(resolved)
        if actual_bytes != expected_bytes:
            return {
                **base,
                "status": "size_mismatch",
                "expected_bytes": expected_bytes,
                "actual_bytes": actual_bytes,
            }

    expected_sha256 = asset.get("sha256")
    if verify_hash and expected_sha256:
        expected = str(expected_sha256).lower()
        if not resolved.is_file():
            return {
                **base,
                "status": "hash_requires_single_file",
                "detail": "directory-level SHA-256 is not defined for this asset",
            }
        actual = _sha256_file(resolved)
        if actual != expected:
            return {
                **base,
                "status": "hash_mismatch",
                "expected_sha256": expected,
                "actual_sha256": actual,
            }
        base["sha256_verified"] = True

    return {
        **base,
        "status": "ok",
    }


def select_assets(
    manifest: dict[str, Any],
    profile: str,
) -> list[dict[str, Any]]:
    assets = [item for item in manifest.get("assets", []) if isinstance(item, dict)]
    if profile == "all":
        return assets
    return [
        asset for asset in assets
        if profile in (asset.get("profiles") or [])
    ]


def verify_manifest(
    manifest: dict[str, Any],
    *,
    profile: str = "all",
    root: str | Path = ROOT,
    external_models_dir: str | Path | None = None,
    verify_hash: bool = False,
) -> dict[str, Any]:
    profiles = manifest.get("profiles") or {}
    if profile != "all" and profile not in profiles:
        raise ValueError(f"unknown model profile: {profile}")
    assets = select_assets(manifest, profile)
    results = [
        verify_asset(
            asset,
            root,
            external_models_dir=external_models_dir,
            verify_hash=verify_hash,
        )
        for asset in assets
    ]
    summary: dict[str, int] = {}
    for result in results:
        status = str(result.get("status") or "unknown")
        summary[status] = summary.get(status, 0) + 1
    return {
        "schema_version": "materials-agent/model-assets-check/v1",
        "profile": profile,
        "external_models_dir": str(external_models_dir) if external_models_dir else None,
        "verify_hash": bool(verify_hash),
        "asset_count": len(results),
        "ok": all(result.get("status") == "ok" for result in results),
        "summary": summary,
        "assets": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="path to model_assets.manifest.json",
    )
    parser.add_argument(
        "--profile",
        default="all",
        help="asset profile to verify, or 'all' (default: all)",
    )
    parser.add_argument(
        "--verify-hash",
        action="store_true",
        help="compute SHA-256 for single-file assets that declare one",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="return success when the only failures are missing optional assets",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="project root used to resolve relative asset paths",
    )
    parser.add_argument(
        "--external-models-dir",
        type=Path,
        help=(
            "external directory used in place of project paths under models/; "
            "other paths remain relative to --root"
        ),
    )
    args = parser.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    manifest = load_manifest(manifest_path)
    result = verify_manifest(
        manifest,
        profile=args.profile,
        root=args.root,
        external_models_dir=args.external_models_dir,
        verify_hash=args.verify_hash,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for item in result["assets"]:
            path = item.get("path") or ", ".join(item.get("paths_checked") or [])
            print(f"{item['status']:>20}  {item['id']}  {path}")
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))

    only_missing = bool(result["assets"]) and all(
        item.get("status") == "missing" for item in result["assets"]
    )
    if result["ok"] or (args.allow_missing and only_missing):
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
