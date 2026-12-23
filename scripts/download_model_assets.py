#!/usr/bin/env python3
"""Download and verify Mat-AI model assets declared in the asset manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "deploy" / "model_assets.manifest.json"
HASH_BLOCK_BYTES = 4 * 1024 * 1024
PROJECT_SOURCE_KINDS = {
    "project-trained-checkpoint",
    "project-trained-json-model",
    "project-trained-model-artifact",
}
PUBLIC_UPSTREAM_KINDS = {"huggingface-model"}
UNVERIFIED_UPSTREAM_KINDS = {"project-adapted-upstream-checkpoint"}
SUCCESS_STATUSES = {"ok", "already_present", "planned"}
TOLERATED_STATUSES = {"missing_source", "unavailable"}
UNRECORDED_REVISIONS = {"", "unrecorded-local-snapshot"}


class ModelAssetError(RuntimeError):
    """Raised when an asset cannot be downloaded or verified safely."""


class UnsafeAssetPath(ValueError):
    """Raised when a manifest path could escape the configured root."""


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


def _safe_archive_member_name(value: Any) -> str | None:
    """Return a normalized tar member name, rejecting traversal and absolute paths."""

    if not isinstance(value, str) or not value.strip():
        return None
    name = value.strip()
    if name.startswith("./"):
        name = name[2:]
    if not name or name.startswith("/") or "\\" in name:
        return None
    raw_parts = name.split("/")
    if any(part in {"", ".", ".."} for part in raw_parts):
        return None
    return _safe_project_relative(name)


def resolve_within_root(root: str | Path, relative: str) -> Path:
    """Resolve a manifest-relative path and reject any root escape."""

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
    """Resolve an asset destination, optionally keeping ``models/`` externally."""

    safe_relative = _safe_project_relative(relative)
    if safe_relative is None:
        raise UnsafeAssetPath(f"unsafe project-relative path: {relative!r}")
    parts = Path(safe_relative).parts
    if external_models_dir is not None and parts and parts[0] == "models":
        if len(parts) == 1:
            raise UnsafeAssetPath("external models mapping requires a path below models/")
        external_root = Path(external_models_dir).resolve()
        mapped_relative = Path(*parts[1:]).as_posix()
        return resolve_within_root(external_root, mapped_relative)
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
    # Hugging Face snapshot_download stores transient metadata under .cache/.
    # Model directories do not need these files at runtime.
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
    if isinstance(expected_bytes, int) and expected_bytes >= 0 and actual_bytes != expected_bytes:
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

    result = {
        "status": "ok",
        "path": str(path),
        "actual_bytes": actual_bytes,
    }
    if verify_hash and expected_sha256:
        result["sha256_verified"] = True
    return result


def _first_destination(asset: dict[str, Any]) -> str:
    for value in asset.get("paths") or []:
        relative = _safe_project_relative(value)
        if relative is not None:
            return relative
    raise UnsafeAssetPath(f"asset {asset.get('id')!r} has no safe project-relative path")


def _bundle_settings(manifest: dict[str, Any]) -> dict[str, Any] | None:
    release_package = manifest.get("release_package")
    if not isinstance(release_package, dict):
        return None
    bundle = release_package.get("bundle")
    if not isinstance(bundle, dict) or not bundle:
        return None

    bundle_format = str(bundle.get("format") or "tar.gz").lower()
    if bundle_format != "tar.gz":
        raise ModelAssetError(f"unsupported model bundle format: {bundle_format}")
    archive_path = _safe_project_relative(
        bundle.get("archive_path") or "bundle/Mat-AI-model-assets-v2.tar.gz"
    )
    if archive_path is None:
        raise ModelAssetError("model bundle archive path must stay inside the repository")

    raw_kinds = bundle.get("members_from_source_kinds")
    if raw_kinds is None:
        raw_kinds = release_package.get("included_source_kinds")
    if raw_kinds is None:
        raw_kinds = sorted(PROJECT_SOURCE_KINDS)
    if not isinstance(raw_kinds, list) or not raw_kinds:
        raise ModelAssetError("model bundle must declare at least one member source kind")
    source_kinds = {str(value) for value in raw_kinds if str(value)}
    if not source_kinds:
        raise ModelAssetError("model bundle must declare at least one member source kind")
    include_public = bool(bundle.get("include_public_upstream_models", False))
    include_unverified = bool(
        bundle.get("include_unverified_upstream_weights", False)
    )
    if not include_public and source_kinds & PUBLIC_UPSTREAM_KINDS:
        raise ModelAssetError(
            "model bundle includes public upstream models while "
            "include_public_upstream_models is false"
        )
    if not include_unverified and source_kinds & UNVERIFIED_UPSTREAM_KINDS:
        raise ModelAssetError(
            "model bundle includes unverified upstream weights while "
            "include_unverified_upstream_weights is false"
        )

    return {
        "format": bundle_format,
        "archive_path": archive_path,
        "source_kinds": source_kinds,
        "include_public_upstream_models": include_public,
        "include_unverified_upstream_weights": include_unverified,
    }


def _extract_bundle_archive(archive_path: Path, target_root: Path) -> dict[str, Path]:
    """Safely extract regular bundle files and reject traversal or links."""

    if not archive_path.is_file():
        raise ModelAssetError(f"model bundle archive does not exist: {archive_path}")
    target_root.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, Path] = {}
    seen_members: set[str] = set()
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            for member in archive.getmembers():
                member_name = _safe_archive_member_name(member.name)
                if member_name is None:
                    raise ModelAssetError(
                        f"unsafe model bundle member path: {member.name!r}"
                    )
                if member_name in seen_members:
                    raise ModelAssetError(
                        f"duplicate model bundle member path: {member_name!r}"
                    )
                seen_members.add(member_name)
                if member.isdir():
                    continue
                if member.issym() or member.islnk() or not member.isfile():
                    raise ModelAssetError(
                        f"unsupported model bundle member type: {member.name!r}"
                    )
                if member.size < 0:
                    raise ModelAssetError(
                        f"invalid model bundle member size: {member.name!r}"
                    )
                destination = resolve_within_root(target_root, member_name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                source_handle = archive.extractfile(member)
                if source_handle is None:
                    raise ModelAssetError(
                        f"cannot read model bundle member: {member.name!r}"
                    )
                with source_handle, destination.open("wb") as output_handle:
                    shutil.copyfileobj(source_handle, output_handle, length=HASH_BLOCK_BYTES)
                extracted[member_name] = destination
    except (OSError, tarfile.TarError) as exc:
        raise ModelAssetError(f"cannot extract model bundle: {exc}") from exc
    if not extracted:
        raise ModelAssetError("model bundle contains no regular files")
    return extracted


def _sha256_from_checksums(checksums_path: Path, archive_relative: str) -> str:
    if not checksums_path.is_file():
        raise ModelAssetError(
            f"model release is missing SHA256SUMS: {checksums_path.name}"
        )
    matches: list[str] = []
    for raw_line in checksums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, relative = parts
        relative = relative.lstrip("*").strip()
        if relative == archive_relative:
            matches.append(digest.lower())
    if not matches:
        raise ModelAssetError(
            f"SHA256SUMS has no entry for model bundle {archive_relative!r}"
        )
    if len(set(matches)) != 1 or len(matches[0]) != 64:
        raise ModelAssetError(
            f"SHA256SUMS entry for model bundle {archive_relative!r} is invalid or duplicated"
        )
    if any(char not in "0123456789abcdef" for char in matches[0]):
        raise ModelAssetError(
            f"SHA256SUMS entry for model bundle {archive_relative!r} is not hexadecimal"
        )
    return matches[0]


def _validate_bundle_files(
    manifest: dict[str, Any],
    bundle_files: dict[str, Path],
    settings: dict[str, Any],
) -> None:
    source_kinds = set(settings["source_kinds"])
    expected: dict[str, dict[str, Any]] = {}
    for asset in manifest.get("assets") or []:
        if not isinstance(asset, dict):
            continue
        source = asset.get("source") if isinstance(asset.get("source"), dict) else {}
        if str(source.get("kind") or "") not in source_kinds:
            continue
        relative = _first_destination(asset)
        if relative in expected:
            raise ModelAssetError(f"duplicate manifest bundle path: {relative}")
        expected[relative] = asset

    missing = sorted(set(expected) - set(bundle_files))
    unexpected = sorted(set(bundle_files) - set(expected))
    if missing:
        raise ModelAssetError(
            "model bundle is missing manifest members: " + ", ".join(missing)
        )
    if unexpected:
        raise ModelAssetError(
            "model bundle contains unregistered members: " + ", ".join(unexpected)
        )
    for relative, asset in expected.items():
        verification = _verify_path(bundle_files[relative], asset, verify_hash=True)
        if verification["status"] != "ok":
            raise ModelAssetError(
                f"model bundle member failed integrity check for {asset.get('id')}: "
                f"{verification}"
            )


def _prepare_bundle_from_archive(
    archive_path: Path,
    *,
    manifest: dict[str, Any],
    settings: dict[str, Any],
    temp_root: Path,
) -> dict[str, Path]:
    bundle_files = _extract_bundle_archive(archive_path, temp_root / "unpacked")
    _validate_bundle_files(manifest, bundle_files, settings)
    return bundle_files


def _download_and_prepare_remote_bundle(
    *,
    manifest: dict[str, Any],
    settings: dict[str, Any],
    repository: str,
    revision: str,
    snapshot_download_fn: Callable[..., str] | None,
    temp_root: Path,
) -> tuple[dict[str, Path], dict[str, Any]]:
    downloader = _snapshot_download_fn(snapshot_download_fn)
    snapshot_dir = temp_root / "snapshot"
    archive_relative = str(settings["archive_path"])
    downloader(
        repo_id=repository,
        revision=revision,
        local_dir=str(snapshot_dir),
        allow_patterns=[archive_relative, "SHA256SUMS"],
    )
    archive_path = resolve_within_root(snapshot_dir, archive_relative)
    if not archive_path.is_file():
        raise ModelAssetError(
            f"downloaded model release is missing bundle {archive_relative!r}"
        )
    expected_sha256 = _sha256_from_checksums(snapshot_dir / "SHA256SUMS", archive_relative)
    actual_sha256 = _sha256_file(archive_path)
    if actual_sha256 != expected_sha256:
        raise ModelAssetError(
            "downloaded model bundle SHA-256 mismatch: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )
    bundle_files = _prepare_bundle_from_archive(
        archive_path,
        manifest=manifest,
        settings=settings,
        temp_root=temp_root,
    )
    return bundle_files, {
        "archive": archive_relative,
        "bytes": int(archive_path.stat().st_size),
        "sha256": actual_sha256,
        "sha256_verified": True,
    }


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
    destination_relative: str,
    allow_patterns: list[str] | None,
    stage: str,
    snapshot_download_fn: Callable[..., str] | None,
    force: bool,
) -> dict[str, Any]:
    downloader = _snapshot_download_fn(snapshot_download_fn)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mat-ai-download-", dir=destination.parent) as temp:
        temp_root = Path(temp)
        download_dir = temp_root / "snapshot"
        downloader(
            repo_id=repository,
            revision=revision,
            local_dir=str(download_dir),
            allow_patterns=allow_patterns,
        )

        if stage == "project-release":
            staged = download_dir / destination_relative
        elif allow_patterns and len(allow_patterns) == 1:
            staged = download_dir / allow_patterns[0]
        else:
            staged = download_dir

        if not staged.exists():
            raise ModelAssetError(
                f"download completed but expected path is missing: {staged.name!r}"
            )

        verification = _verify_path(staged, asset, verify_hash=True)
        if verification["status"] != "ok":
            raise ModelAssetError(
                f"downloaded asset failed integrity check: {verification}"
            )

        if staged.is_file():
            _install_staged_path(staged, destination, force=force)
        else:
            payload = temp_root / "payload"
            _copy_tree_without_hf_cache(staged, payload)
            verification = _verify_path(payload, asset, verify_hash=True)
            if verification["status"] != "ok":
                raise ModelAssetError(
                    f"staged directory failed integrity check: {verification}"
                )
            _install_staged_path(payload, destination, force=force)

    return {
        "bytes": _tree_size(destination),
        "sha256_verified": bool(asset.get("sha256")),
    }


def _download_from_local_release(
    *,
    asset: dict[str, Any],
    source: Path,
    destination: Path,
    force: bool,
) -> dict[str, Any]:
    verification = _verify_path(source, asset, verify_hash=True)
    if verification["status"] != "ok":
        raise ModelAssetError(f"local release asset failed integrity check: {verification}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mat-ai-local-", dir=destination.parent) as temp:
        staged = Path(temp) / "asset"
        if source.is_dir():
            _copy_tree_without_hf_cache(source, staged)
        else:
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, staged)
        verification = _verify_path(staged, asset, verify_hash=True)
        if verification["status"] != "ok":
            raise ModelAssetError(f"staged local asset failed integrity check: {verification}")
        _install_staged_path(staged, destination, force=force)

    return {
        "bytes": _tree_size(destination),
        "sha256_verified": bool(asset.get("sha256")),
    }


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
    manifest: dict[str, Any],
    *,
    root: str | Path = ROOT,
    external_models_dir: str | Path | None = None,
    force: bool = False,
    verify_hash: bool = False,
    dry_run: bool = False,
    local_release_dir: str | Path | None = None,
    release_repo: str | None = None,
    release_revision: str | None = None,
    snapshot_download_fn: Callable[..., str] | None = None,
    bundle_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Download one manifest asset and return a structured result."""

    asset_id = str(asset.get("id") or "")
    result: dict[str, Any] = {
        "id": asset_id,
        "role": str(asset.get("role") or ""),
    }
    try:
        destination_relative = _first_destination(asset)
        destination = resolve_asset_destination(
            root,
            destination_relative,
            external_models_dir=external_models_dir,
        )
    except (UnsafeAssetPath, ValueError) as exc:
        return {**result, "status": "invalid_path", "detail": str(exc)}
    result["path"] = destination_relative

    existing = _verify_path(destination, asset, verify_hash=verify_hash)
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

    source = asset.get("source") if isinstance(asset.get("source"), dict) else {}
    source_kind = str(source.get("kind") or "")

    if local_release_dir is not None:
        release_root = Path(local_release_dir).resolve()
        if not release_root.is_dir():
            raise ModelAssetError(f"local release directory does not exist: {release_root}")
        local_source: Path | None = None
        for candidate_relative in asset.get("paths") or []:
            safe_relative = _safe_project_relative(candidate_relative)
            if safe_relative is None:
                continue
            candidate = resolve_within_root(release_root, safe_relative)
            if candidate.exists():
                local_source = candidate
                break
        if local_source is None:
            return {
                **result,
                "status": "missing_source",
                "detail": "asset is not present in the local release directory",
            }
        result["source"] = {
            "kind": "local-release",
            "path": str(local_source),
        }
        if dry_run:
            return {**result, "status": "planned"}
        installed = _download_from_local_release(
            asset=asset,
            source=local_source,
            destination=destination,
            force=force,
        )
        return {**result, "status": "ok", **installed}

    if source_kind == "huggingface-model":
        repository = str(source.get("repository") or "").strip()
        revision = _validate_revision(source.get("revision"), label=f"asset {asset_id}")
        if not repository:
            raise ModelAssetError(f"asset {asset_id} has no Hugging Face repository")
        artifacts = [str(item) for item in (source.get("artifacts") or [])]
        allow_patterns = artifacts or None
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
            destination_relative=destination_relative,
            allow_patterns=allow_patterns,
            stage="upstream",
            snapshot_download_fn=snapshot_download_fn,
            force=force,
        )
        return {**result, "status": "ok", **installed}

    bundle_supports_kind = bool(
        bundle_context is not None
        and source_kind in bundle_context.get("source_kinds", set())
    )
    if source_kind in PROJECT_SOURCE_KINDS or (
        source_kind in UNVERIFIED_UPSTREAM_KINDS and bundle_supports_kind
    ):
        if bundle_supports_kind:
            archive_relative = str(bundle_context["archive_path"])
            repository = str(bundle_context.get("repository") or "")
            revision = str(bundle_context.get("revision") or "")
            result["source"] = {
                "kind": "project-release-bundle",
                "repository": repository or None,
                "revision": revision or None,
                "archive": archive_relative,
                "archive_source": str(bundle_context.get("archive_source") or "huggingface"),
            }
            if bundle_context.get("error"):
                raise ModelAssetError(str(bundle_context["error"]))
            if dry_run:
                return {**result, "status": "planned"}
            bundle_files = bundle_context.get("files")
            if not isinstance(bundle_files, dict):
                raise ModelAssetError("project model bundle was not prepared")
            staged = bundle_files.get(destination_relative)
            if not isinstance(staged, Path) or not staged.is_file():
                raise ModelAssetError(
                    f"project model bundle has no regular file for {destination_relative!r}"
                )
            verification = _verify_path(staged, asset, verify_hash=True)
            if verification["status"] != "ok":
                raise ModelAssetError(
                    f"bundled asset failed integrity check: {verification}"
                )
            _install_staged_path(staged, destination, force=force)
            return {
                **result,
                "status": "ok",
                "bytes": _tree_size(destination),
                "sha256_verified": bool(asset.get("sha256")),
            }

        if source_kind in UNVERIFIED_UPSTREAM_KINDS:
            return {
                **result,
                "status": "unavailable",
                "detail": (
                    f"source kind {source_kind!r} is only installed from an explicitly "
                    "approved private model bundle"
                ),
            }

        release_package = manifest.get("release_package") or {}
        repository = str(
            release_repo
            or release_package.get("repository")
            or ""
        ).strip()
        revision = _validate_revision(
            release_revision or release_package.get("revision"),
            label=f"project release package for asset {asset_id}",
        )
        if not repository:
            raise ModelAssetError("project release repository is not configured")
        result["source"] = {
            "kind": "project-release",
            "repository": repository,
            "revision": revision,
            "artifact": destination_relative,
        }
        if dry_run:
            return {**result, "status": "planned"}
        installed = _download_from_hf(
            asset=asset,
            repository=repository,
            revision=revision,
            destination=destination,
            destination_relative=destination_relative,
            allow_patterns=[destination_relative],
            stage="project-release",
            snapshot_download_fn=snapshot_download_fn,
            force=force,
        )
        return {**result, "status": "ok", **installed}

    return {
        **result,
        "status": "unavailable",
        "detail": (
            f"source kind {source_kind!r} has no verified redistribution/download endpoint; "
            "provide it through a local release package after license review"
        ),
    }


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
    local_release_dir: str | Path | None = None,
    local_release_archive: str | Path | None = None,
    release_repo: str | None = None,
    release_revision: str | None = None,
    snapshot_download_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    if local_release_dir is not None and local_release_archive is not None:
        raise ValueError(
            "--local-release-dir and --local-release-archive cannot be used together"
        )
    assets = select_assets(manifest, profile)
    bundle_settings = _bundle_settings(manifest)
    if local_release_archive is not None and bundle_settings is None:
        raise ValueError(
            "manifest does not define release_package.bundle for --local-release-archive"
        )

    release_package = manifest.get("release_package") or {}
    bundle_context: dict[str, Any] | None = None
    bundle_temp: tempfile.TemporaryDirectory | None = None
    bundle_result: dict[str, Any] | None = None
    try:
        if bundle_settings is not None and local_release_dir is None:
            configured_kinds = set(bundle_settings["source_kinds"])
            bundled_assets = [
                asset
                for asset in assets
                if isinstance(asset.get("source"), dict)
                and str(asset["source"].get("kind") or "") in configured_kinds
            ]
            pending_bundle_assets: list[dict[str, Any]] = []
            for asset in bundled_assets:
                try:
                    destination = resolve_asset_destination(
                        root,
                        _first_destination(asset),
                        external_models_dir=external_models_dir,
                    )
                except (UnsafeAssetPath, ValueError):
                    # A bundle cannot repair an unsafe or ambiguous destination;
                    # let download_asset report the path error directly.
                    continue
                existing = _verify_path(
                    destination,
                    asset,
                    verify_hash=verify_hash,
                )
                if force or existing["status"] == "missing":
                    pending_bundle_assets.append(asset)

            # An explicit local archive is always unpacked so its structure and
            # member digests can be audited. Remote bundles are skipped when
            # every selected project asset already satisfies the manifest.
            needs_bundle = bool(bundled_assets) and (
                local_release_archive is not None or bool(pending_bundle_assets)
            )
            if needs_bundle:
                repository = str(
                    release_repo or release_package.get("repository") or ""
                ).strip()
                raw_revision = release_revision or release_package.get("revision")
                archive_relative = str(bundle_settings["archive_path"])
                archive_source = (
                    "local" if local_release_archive is not None else "huggingface"
                )
                bundle_context = {
                    "source_kinds": configured_kinds,
                    "archive_path": archive_relative,
                    "archive_source": archive_source,
                    "repository": repository if archive_source == "huggingface" else "",
                    "revision": "",
                    "files": None,
                    "error": None,
                }

                def bundle_temp_parent() -> Path | None:
                    if external_models_dir is not None and Path(external_models_dir).is_dir():
                        return Path(external_models_dir).resolve()
                    if Path(root).is_dir():
                        return Path(root).resolve()
                    return None

                try:
                    if local_release_archive is not None:
                        local_archive = Path(local_release_archive).resolve()
                        if not local_archive.is_file():
                            raise ModelAssetError(
                                f"local release archive does not exist: {local_archive}"
                            )
                        bundle_result = {
                            "archive": archive_relative,
                            "source": str(local_archive),
                            "archive_source": "local",
                            "bytes": int(local_archive.stat().st_size),
                            "sha256": None,
                            "sha256_verified": False,
                        }
                        if not dry_run:
                            bundle_result["sha256"] = _sha256_file(local_archive)
                            bundle_temp = tempfile.TemporaryDirectory(
                                prefix=".mat-ai-bundle-",
                                dir=bundle_temp_parent(),
                            )
                            bundle_context["files"] = _prepare_bundle_from_archive(
                                local_archive,
                                manifest=manifest,
                                settings=bundle_settings,
                                temp_root=Path(bundle_temp.name),
                            )
                    else:
                        if not repository:
                            raise ModelAssetError(
                                "project release repository is not configured"
                            )
                        revision = _validate_revision(
                            raw_revision,
                            label="project model bundle",
                        )
                        bundle_context["revision"] = revision
                        bundle_result = {
                            "archive": archive_relative,
                            "archive_source": "huggingface",
                            "repository": repository,
                            "revision": revision,
                            "sha256_verified": False,
                        }
                        if not dry_run:
                            bundle_temp = tempfile.TemporaryDirectory(
                                prefix=".mat-ai-bundle-",
                                dir=bundle_temp_parent(),
                            )
                            files, info = _download_and_prepare_remote_bundle(
                                manifest=manifest,
                                settings=bundle_settings,
                                repository=repository,
                                revision=revision,
                                snapshot_download_fn=snapshot_download_fn,
                                temp_root=Path(bundle_temp.name),
                            )
                            bundle_context["files"] = files
                            bundle_result = {
                                **info,
                                "archive_source": "huggingface",
                                "repository": repository,
                                "revision": revision,
                            }
                except Exception as exc:
                    bundle_context["error"] = f"{type(exc).__name__}: {exc}"

        results: list[dict[str, Any]] = []
        for asset in assets:
            try:
                results.append(
                    download_asset(
                        asset,
                        manifest,
                        root=root,
                        external_models_dir=external_models_dir,
                        force=force,
                        verify_hash=verify_hash,
                        dry_run=dry_run,
                        local_release_dir=local_release_dir,
                        release_repo=release_repo,
                        release_revision=release_revision,
                        snapshot_download_fn=snapshot_download_fn,
                        bundle_context=bundle_context,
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
    finally:
        if bundle_temp is not None:
            bundle_temp.cleanup()

    summary: dict[str, int] = {}
    for item in results:
        status = str(item.get("status") or "unknown")
        summary[status] = summary.get(status, 0) + 1
    all_successful = bool(results) and all(
        item.get("status") in SUCCESS_STATUSES for item in results
    )
    hard_failures = [
        item for item in results if item.get("status") not in SUCCESS_STATUSES | TOLERATED_STATUSES
    ]
    accepted = all_successful or (allow_missing and not hard_failures)
    payload = {
        "schema_version": "materials-agent/model-assets-download/v1",
        "profile": profile,
        "dry_run": bool(dry_run),
        "asset_count": len(results),
        "ok": all_successful,
        "accepted": accepted,
        "summary": summary,
        "assets": results,
    }
    if bundle_result is not None:
        payload["bundle"] = bundle_result
    return payload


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
        help="asset profile to download: chat, full_demo, rag, or all (default: chat)",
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
    local_release_group = parser.add_mutually_exclusive_group()
    local_release_group.add_argument(
        "--local-release-dir",
        type=Path,
        help="copy assets from a local released model package instead of Hugging Face",
    )
    local_release_group.add_argument(
        "--local-release-archive",
        type=Path,
        help="install verified project assets from a local tar.gz model bundle",
    )
    parser.add_argument(
        "--release-repo",
        help="override the Hugging Face repository for project-trained assets",
    )
    parser.add_argument(
        "--release-revision",
        help="override the revision of the project-trained asset repository",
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
            local_release_dir=args.local_release_dir,
            local_release_archive=args.local_release_archive,
            release_repo=args.release_repo,
            release_revision=args.release_revision,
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
            detail = item.get("source", {}).get("repository") if isinstance(item.get("source"), dict) else None
            suffix = f"  {detail}" if detail else ""
            print(f"{item['status']:>16}  {item['id']:<34}  {item.get('path', '-')}{suffix}")
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
