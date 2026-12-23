#!/usr/bin/env python3
"""Download and verify Mat-AI model assets declared in the asset manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "deploy" / "model_assets.manifest.json"
HASH_BLOCK_BYTES = 4 * 1024 * 1024
SUCCESS_STATUSES = {"ok", "already_present", "planned"}
TOLERATED_STATUSES = {"missing_source", "unavailable"}
UNRECORDED_REVISIONS = {"", "unrecorded-local-snapshot"}


class ModelAssetError(RuntimeError):
    """Raised when an asset cannot be downloaded or verified safely."""


class UnsafeAssetPath(ValueError):
    """Raised when a manifest path can escape its configured root."""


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


def resolve_within_root(root: str | Path, relative: str) -> Path:
    """Resolve a manifest-relative path and reject traversal or symlink escape."""

    safe_relative = _safe_project_relative(relative)
    if safe_relative is None:
        raise UnsafeAssetPath(f"unsafe project-relative path: {relative!r}")
    root_resolved = Path(root).resolve()
    candidate = (root_resolved / safe_relative).resolve()
    if candidate == root_resolved or root_resolved not in candidate.parents:
        raise UnsafeAssetPath(f"path escapes configured root: {relative!r}")
    return candidate


def resolve_asset_destination(
    root: str | Path,
    relative: str,
    *,
    external_models_dir: str | Path | None = None,
) -> Path:
    """Resolve a destination, optionally mapping ``models/`` to an external root."""

    safe_relative = _safe_project_relative(relative)
    if safe_relative is None:
        raise UnsafeAssetPath(f"unsafe project-relative path: {relative!r}")
    parts = Path(safe_relative).parts
    if external_models_dir is not None and parts and parts[0] == "models":
        if len(parts) == 1:
            raise UnsafeAssetPath("external models mapping requires a path below models/")
        mapped_relative = Path(*parts[1:]).as_posix()
        return resolve_within_root(external_models_dir, mapped_relative)
    return resolve_within_root(root, safe_relative)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(HASH_BLOCK_BYTES)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _is_hf_cache(relative: Path) -> bool:
    # snapshot_download stores transient metadata under .cache/.
    return bool(relative.parts) and relative.parts[0] == ".cache"


def _tree_size(path: Path) -> int:
    if path.is_file():
        return int(path.stat().st_size)
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            if _is_hf_cache(child.relative_to(path)):
                continue
            total += int(child.stat().st_size)
    return total


def _verify_path(
    path: Path,
    asset: dict[str, Any],
    *,
    verify_hash: bool,
) -> dict[str, Any]:
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    if not path.is_file() and not path.is_dir():
        return {"status": "unsupported_file_type", "path": str(path)}

    expected_bytes = asset.get("bytes")
    actual_bytes = _tree_size(path)
    if (
        isinstance(expected_bytes, int)
        and expected_bytes >= 0
        and actual_bytes != expected_bytes
    ):
        return {
            "status": "size_mismatch",
            "path": str(path),
            "expected_bytes": expected_bytes,
            "actual_bytes": actual_bytes,
        }

    expected_sha256 = asset.get("sha256")
    if verify_hash and expected_sha256:
        if not path.is_file():
            return {
                "status": "hash_requires_single_file",
                "path": str(path),
                "detail": "directory-level SHA-256 is not defined for this asset",
            }
        actual_sha256 = _sha256_file(path)
        expected = str(expected_sha256).lower()
        if actual_sha256 != expected:
            return {
                "status": "hash_mismatch",
                "path": str(path),
                "expected_sha256": expected,
                "actual_sha256": actual_sha256,
            }
        return {
            "status": "ok",
            "path": str(path),
            "actual_bytes": actual_bytes,
            "sha256_verified": True,
        }

    return {"status": "ok", "path": str(path), "actual_bytes": actual_bytes}


def _destination_candidates(
    asset: dict[str, Any],
    *,
    root: str | Path,
    external_models_dir: str | Path | None,
) -> list[tuple[str, Path]]:
    candidates: list[tuple[str, Path]] = []
    for value in asset.get("paths") or []:
        relative = _safe_project_relative(value)
        if relative is None:
            continue
        try:
            destination = resolve_asset_destination(
                root,
                relative,
                external_models_dir=external_models_dir,
            )
        except UnsafeAssetPath:
            continue
        candidates.append((relative, destination))
    if not candidates:
        raise UnsafeAssetPath(
            f"asset {asset.get('id')!r} has no safe project-relative path"
        )
    return candidates


def _download_source(asset: dict[str, Any]) -> dict[str, Any]:
    """Return an explicit download source, separate from scientific provenance."""

    download = asset.get("download")
    if isinstance(download, dict) and download:
        return download
    source = asset.get("source")
    if isinstance(source, dict) and source.get("kind") == "huggingface-model":
        return source
    return {}


def _validate_revision(revision: Any, *, label: str) -> str:
    value = str(revision or "").strip()
    if value.lower() in UNRECORDED_REVISIONS:
        raise ModelAssetError(
            f"{label} revision is not pinned; replace 'unrecorded-local-snapshot' "
            "with an immutable upstream revision before downloading"
        )
    return value


def _copy_tree_without_hf_cache(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for child in source.rglob("*"):
        relative = child.relative_to(source)
        if _is_hf_cache(relative):
            continue
        if child.is_symlink():
            raise ModelAssetError(f"downloaded asset contains unsupported symlink: {relative}")
        target = destination / relative
        if child.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif child.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(child, target)


def _install_staged_path(staged: Path, destination: Path, *, force: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    install_source = staged
    copied_near_destination = False
    if staged.stat().st_dev != destination.parent.stat().st_dev:
        install_source = destination.with_name(
            f".{destination.name}.install-{uuid.uuid4().hex}"
        )
        if staged.is_dir():
            shutil.copytree(staged, install_source)
        else:
            shutil.copy2(staged, install_source)
        copied_near_destination = True

    if not destination.exists():
        os.replace(install_source, destination)
        return
    if not force:
        if copied_near_destination and install_source.exists():
            if install_source.is_dir():
                shutil.rmtree(install_source)
            else:
                install_source.unlink()
        raise ModelAssetError(f"refusing to replace existing path without --force: {destination}")

    backup = destination.with_name(f".{destination.name}.backup-{uuid.uuid4().hex}")
    os.replace(destination, backup)
    try:
        os.replace(install_source, destination)
    except Exception:
        if not destination.exists() and backup.exists():
            os.replace(backup, destination)
        if copied_near_destination and install_source.exists():
            if install_source.is_dir():
                shutil.rmtree(install_source)
            else:
                install_source.unlink()
        raise
    if backup.is_dir():
        shutil.rmtree(backup)
    elif backup.exists():
        backup.unlink()


def _snapshot_download_fn(override: Callable[..., str] | None) -> Callable[..., str]:
    if override is not None:
        return override
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ModelAssetError(
            "huggingface_hub is not installed; run "
            "'python -m pip install huggingface_hub' before downloading remote assets"
        ) from exc
    return snapshot_download


def _download_from_hf(
    *,
    asset: dict[str, Any],
    repository: str,
    revision: str,
    destination: Path,
    allow_patterns: list[str] | None,
    snapshot_download_fn: Callable[..., str] | None,
    force: bool,
) -> dict[str, Any]:
    downloader = _snapshot_download_fn(snapshot_download_fn)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".mat-ai-download-", dir=destination.parent
    ) as temp:
        temp_root = Path(temp)
        download_dir = temp_root / "snapshot"
        downloader(
            repo_id=repository,
            revision=revision,
            local_dir=str(download_dir),
            allow_patterns=allow_patterns,
        )

        if allow_patterns and len(allow_patterns) == 1:
            staged = download_dir / allow_patterns[0]
        else:
            staged = download_dir
        if not staged.exists():
            raise ModelAssetError(
                f"download completed but expected path is missing: {staged.name!r}"
            )
        verification = _verify_path(staged, asset, verify_hash=True)
        if verification["status"] != "ok":
            raise ModelAssetError(f"downloaded asset failed integrity check: {verification}")

        if staged.is_file():
            _install_staged_path(staged, destination, force=force)
        else:
            payload = temp_root / "payload"
            _copy_tree_without_hf_cache(staged, payload)
            verification = _verify_path(payload, asset, verify_hash=True)
            if verification["status"] != "ok":
                raise ModelAssetError(f"staged directory failed integrity check: {verification}")
            _install_staged_path(payload, destination, force=force)

    return {"bytes": _tree_size(destination), "sha256_verified": bool(asset.get("sha256"))}


def select_assets(manifest: dict[str, Any], profile: str) -> list[dict[str, Any]]:
    profiles = manifest.get("profiles") or {}
    if profile != "all" and profile not in profiles:
        raise ValueError(f"unknown model profile: {profile}")
    assets = [item for item in manifest.get("assets", []) if isinstance(item, dict)]
    if profile == "all":
        return assets
    return [asset for asset in assets if profile in (asset.get("profiles") or [])]


def download_asset(
    asset: dict[str, Any],
    *,
    root: str | Path = ROOT,
    external_models_dir: str | Path | None = None,
    force: bool = False,
    verify_hash: bool = False,
    dry_run: bool = False,
    snapshot_download_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Download one manifest asset and return a structured result."""

    result: dict[str, Any] = {
        "id": str(asset.get("id") or ""),
        "role": str(asset.get("role") or ""),
    }
    try:
        candidates = _destination_candidates(
            asset,
            root=root,
            external_models_dir=external_models_dir,
        )
    except (UnsafeAssetPath, ValueError) as exc:
        return {**result, "status": "invalid_path", "detail": str(exc)}
    destination_relative, destination = candidates[0]

    existing: dict[str, Any] = {"status": "missing", "path": str(destination)}
    if not force:
        for candidate_relative, candidate in candidates:
            verification = _verify_path(
                candidate,
                asset,
                verify_hash=verify_hash,
            )
            if verification["status"] == "missing":
                continue
            existing = verification
            destination_relative = candidate_relative
            destination = candidate
            break

    result["path"] = destination_relative

    if existing["status"] == "ok" and not force:
        return {
            **result,
            "status": "already_present",
            "bytes": existing["actual_bytes"],
            "sha256_verified": bool(existing.get("sha256_verified")),
        }
    if existing["status"] not in {"ok", "missing"} and not force:
        return {
            **result,
            "status": "conflict",
            "detail": "existing asset does not match the manifest; use --force after review",
            "verification": existing,
        }

    source = _download_source(asset)
    if not source:
        return {
            **result,
            "status": "missing_source",
            "detail": "asset has no public or approved Hugging Face download source",
        }
    source_kind = str(source.get("kind") or "")
    if source_kind != "huggingface-model":
        return {
            **result,
            "status": "missing_source",
            "detail": f"unsupported download source kind: {source_kind or 'empty'}",
        }

    repository = str(source.get("repository") or "").strip()
    if not repository:
        raise ModelAssetError(f"asset {result['id']} has no Hugging Face repository")
    revision = _validate_revision(
        source.get("revision"), label=f"asset {result['id']}"
    )
    artifacts = [str(item) for item in (source.get("artifacts") or [])]
    result["source"] = {
        "kind": "huggingface-model",
        "repository": repository,
        "revision": revision,
        "artifacts": artifacts,
    }
    if dry_run:
        return {**result, "status": "planned"}

    installed = _download_from_hf(
        asset=asset,
        repository=repository,
        revision=revision,
        destination=destination,
        allow_patterns=artifacts or None,
        snapshot_download_fn=snapshot_download_fn,
        force=force,
    )
    return {**result, "status": "ok", **installed}


def download_assets(
    manifest: dict[str, Any],
    *,
    profile: str = "chat",
    root: str | Path = ROOT,
    external_models_dir: str | Path | None = None,
    force: bool = False,
    verify_hash: bool = False,
    dry_run: bool = False,
    allow_missing: bool = False,
    snapshot_download_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    assets = select_assets(manifest, profile)
    results: list[dict[str, Any]] = []
    for asset in assets:
        try:
            results.append(
                download_asset(
                    asset,
                    root=root,
                    external_models_dir=external_models_dir,
                    force=force,
                    verify_hash=verify_hash,
                    dry_run=dry_run,
                    snapshot_download_fn=snapshot_download_fn,
                )
            )
        except Exception as exc:
            results.append(
                {
                    "id": str(asset.get("id") or ""),
                    "role": str(asset.get("role") or ""),
                    "status": "error",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )

    summary: dict[str, int] = {}
    for item in results:
        status = str(item.get("status") or "unknown")
        summary[status] = summary.get(status, 0) + 1
    all_successful = bool(results) and all(
        item.get("status") in SUCCESS_STATUSES for item in results
    )
    hard_failures = [
        item
        for item in results
        if item.get("status") not in SUCCESS_STATUSES | TOLERATED_STATUSES
    ]
    accepted = all_successful or (allow_missing and not hard_failures)
    return {
        "schema_version": "materials-agent/model-assets-download/v1",
        "profile": profile,
        "dry_run": bool(dry_run),
        "asset_count": len(results),
        "ok": all_successful,
        "accepted": accepted,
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
        default="chat",
        help=(
            "asset profile to download: chat, full_demo, project_models, "
            "rag, or all (default: chat)"
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="project root used to resolve destination paths (default: repository root)",
    )
    parser.add_argument(
        "--external-models-dir",
        type=Path,
        help=(
            "external directory that stores manifest paths under models/; "
            "other project paths remain relative to --root"
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="validate and print the plan only")
    parser.add_argument("--force", action="store_true", help="replace an existing or mismatched asset")
    parser.add_argument(
        "--verify-hash",
        action="store_true",
        help="verify declared SHA-256 for assets that already exist",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="accept assets whose approved download source is not yet available",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    try:
        manifest = load_manifest(manifest_path)
        result = download_assets(
            manifest,
            profile=args.profile,
            root=args.root,
            external_models_dir=args.external_models_dir,
            force=args.force,
            verify_hash=args.verify_hash,
            dry_run=args.dry_run,
            allow_missing=args.allow_missing,
        )
    except (OSError, ValueError, ModelAssetError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for item in result["assets"]:
            source = item.get("source")
            detail = source.get("repository") if isinstance(source, dict) else None
            suffix = f"  {detail}" if detail else ""
            print(f"{item['status']:>16}  {item['id']:<34}  {item.get('path', '-')}{suffix}")
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
