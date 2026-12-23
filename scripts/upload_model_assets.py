#!/usr/bin/env python3
"""Prepare and upload the manifest-approved private Mat-AI model release package."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "deploy" / "model_assets.manifest.json"
HASH_BLOCK_BYTES = 4 * 1024 * 1024
DEFAULT_BUNDLE_ARCHIVE_PATH = "bundle/Mat-AI-model-assets-v2.tar.gz"
PROJECT_SOURCE_KINDS = {
    "project-trained-checkpoint",
    "project-trained-json-model",
    "project-trained-model-artifact",
}
PUBLIC_UPSTREAM_KINDS = {"huggingface-model"}
UNVERIFIED_UPSTREAM_KINDS = {"project-adapted-upstream-checkpoint"}


class ModelUploadError(RuntimeError):
    """Raised when a release asset cannot be prepared safely."""


class UnsafeAssetPath(ValueError):
    """Raised when a manifest path could escape its configured root."""


def load_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest root must be a JSON object")
    if not isinstance(payload.get("assets"), list) or not payload["assets"]:
        raise ValueError("manifest must contain a non-empty assets list")
    return payload


def _safe_project_relative(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    return relative.as_posix()


def _validated_bundle_source_kinds(manifest: dict[str, Any]) -> set[str]:
    """Return bundle source kinds and enforce explicit upstream-inclusion flags."""

    release_package = manifest.get("release_package") or {}
    bundle = release_package.get("bundle")
    bundle = bundle if isinstance(bundle, dict) else {}
    raw_kinds = bundle.get("members_from_source_kinds")
    if raw_kinds is None:
        raw_kinds = release_package.get("included_source_kinds")
    if raw_kinds is None:
        raw_kinds = sorted(PROJECT_SOURCE_KINDS)
    if not isinstance(raw_kinds, list) or not raw_kinds:
        raise ValueError("model bundle must declare at least one source kind")
    source_kinds = {str(value).strip() for value in raw_kinds if str(value).strip()}
    if not source_kinds:
        raise ValueError("model bundle must declare at least one source kind")

    include_public = bool(bundle.get("include_public_upstream_models", False))
    include_unverified = bool(bundle.get("include_unverified_upstream_weights", False))
    if not include_public and source_kinds & PUBLIC_UPSTREAM_KINDS:
        raise ValueError(
            "model bundle includes public upstream models while "
            "include_public_upstream_models is false"
        )
    if not include_unverified and source_kinds & UNVERIFIED_UPSTREAM_KINDS:
        raise ValueError(
            "model bundle includes unverified upstream weights while "
            "include_unverified_upstream_weights is false"
        )
    return source_kinds


def resolve_within_root(root: str | Path, relative: str) -> Path:
    safe_relative = _safe_project_relative(relative)
    if safe_relative is None:
        raise UnsafeAssetPath(f"unsafe project-relative path: {relative!r}")
    root_resolved = Path(root).resolve()
    candidate = (root_resolved / safe_relative).resolve()
    if candidate == root_resolved or root_resolved not in candidate.parents:
        raise UnsafeAssetPath(f"path escapes configured root: {relative!r}")
    return candidate


def resolve_asset_path(
    root: str | Path,
    relative: str,
    *,
    external_models_dir: str | Path | None = None,
) -> Path:
    safe_relative = _safe_project_relative(relative)
    if safe_relative is None:
        raise UnsafeAssetPath(f"unsafe project-relative path: {relative!r}")
    parts = Path(safe_relative).parts
    if external_models_dir is not None and parts and parts[0] == "models":
        if len(parts) == 1:
            raise UnsafeAssetPath("external models mapping requires a path below models/")
        mapped_relative = Path(*parts[1:]).as_posix()
        return resolve_within_root(Path(external_models_dir).resolve(), mapped_relative)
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
    return bool(relative.parts) and relative.parts[0] == ".cache"


def _first_destination(asset: dict[str, Any]) -> str:
    for value in asset.get("paths") or []:
        relative = _safe_project_relative(value)
        if relative is not None:
            return relative
    raise UnsafeAssetPath(
        f"asset {asset.get('id')!r} has no safe project-relative destination"
    )


def _find_source(
    asset: dict[str, Any],
    *,
    root: str | Path,
    external_models_dir: str | Path | None,
) -> tuple[Path, str]:
    invalid: list[str] = []
    for raw_value in asset.get("paths") or []:
        safe_relative = _safe_project_relative(raw_value)
        if safe_relative is None:
            invalid.append(str(raw_value))
            continue
        try:
            candidate = resolve_asset_path(
                root,
                safe_relative,
                external_models_dir=external_models_dir,
            )
        except UnsafeAssetPath:
            invalid.append(safe_relative)
            continue
        if candidate.exists():
            return candidate, safe_relative
    detail = "no configured project-relative path exists"
    if invalid:
        detail += f"; skipped unsafe paths: {', '.join(invalid)}"
    raise ModelUploadError(detail)


def _asset_files(
    asset: dict[str, Any],
    *,
    root: str | Path,
    external_models_dir: str | Path | None,
) -> list[dict[str, Any]]:
    source, source_relative = _find_source(
        asset,
        root=root,
        external_models_dir=external_models_dir,
    )
    destination_relative = _first_destination(asset)
    files: list[dict[str, Any]] = []

    if source.is_file():
        files.append(
            {
                "source_path": source,
                "source": source_relative,
                "repo_path": destination_relative,
                "bytes": int(source.stat().st_size),
                "sha256": _sha256_file(source),
            }
        )
    elif source.is_dir():
        for child in sorted(source.rglob("*")):
            relative = child.relative_to(source)
            if _is_hf_cache(relative) or child.is_dir():
                continue
            if child.is_symlink():
                raise ModelUploadError(
                    f"source directory contains unsupported symlink: {relative.as_posix()}"
                )
            if not child.is_file():
                continue
            files.append(
                {
                    "source_path": child,
                    "source": f"{source_relative}/{relative.as_posix()}",
                    "repo_path": f"{destination_relative}/{relative.as_posix()}",
                    "bytes": int(child.stat().st_size),
                    "sha256": _sha256_file(child),
                }
            )
    else:
        raise ModelUploadError(f"unsupported source path type: {source_relative}")

    if not files:
        raise ModelUploadError(f"asset contains no files: {asset.get('id')}")

    actual_bytes = sum(item["bytes"] for item in files)
    expected_bytes = asset.get("bytes")
    if isinstance(expected_bytes, int) and expected_bytes >= 0 and actual_bytes != expected_bytes:
        raise ModelUploadError(
            f"asset size mismatch for {asset.get('id')}: "
            f"expected={expected_bytes}, actual={actual_bytes}"
        )

    expected_sha256 = str(asset.get("sha256") or "").lower()
    if expected_sha256:
        if len(files) != 1:
            raise ModelUploadError(
                f"single-file SHA-256 is recorded for directory asset {asset.get('id')}"
            )
        if files[0]["sha256"] != expected_sha256:
            raise ModelUploadError(f"asset SHA-256 mismatch for {asset.get('id')}")

    return files


def select_project_assets(
    manifest: dict[str, Any],
    *,
    asset_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    allowed_kinds = _validated_bundle_source_kinds(manifest)
    project_assets = [
        asset
        for asset in manifest.get("assets") or []
        if isinstance(asset, dict)
        and str((asset.get("source") or {}).get("kind") or "") in allowed_kinds
    ]
    if not asset_ids:
        return project_assets
    requested = list(dict.fromkeys(asset_ids))
    by_id = {str(asset.get("id") or ""): asset for asset in project_assets}
    missing = [asset_id for asset_id in requested if asset_id not in by_id]
    if missing:
        raise ModelUploadError(
            "asset ids are not project release assets: " + ", ".join(missing)
        )
    return [by_id[asset_id] for asset_id in requested]


def build_upload_plan(
    manifest: dict[str, Any],
    *,
    root: str | Path = ROOT,
    external_models_dir: str | Path | None = None,
    repo_id: str | None = None,
    asset_ids: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate selected project assets and return a JSON-safe plan plus files."""

    release_package = manifest.get("release_package") or {}
    repository = str(repo_id or release_package.get("repository") or "").strip()
    if not repository:
        raise ModelUploadError("no Hugging Face repository is configured")

    selected = select_project_assets(manifest, asset_ids=asset_ids)
    results: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_repo_paths: set[str] = set()

    for asset in selected:
        asset_id = str(asset.get("id") or "")
        source = asset.get("source") if isinstance(asset.get("source"), dict) else {}
        license_info = asset.get("license") if isinstance(asset.get("license"), dict) else {}
        try:
            asset_files = _asset_files(
                asset,
                root=root,
                external_models_dir=external_models_dir,
            )
        except Exception as exc:
            results.append(
                {
                    "id": asset_id,
                    "role": str(asset.get("role") or ""),
                    "status": "error",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        duplicate_paths = [
            item["repo_path"]
            for item in asset_files
            if item["repo_path"] in seen_repo_paths
        ]
        if duplicate_paths:
            results.append(
                {
                    "id": asset_id,
                    "role": str(asset.get("role") or ""),
                    "status": "error",
                    "detail": "duplicate release path: " + ", ".join(duplicate_paths),
                }
            )
            continue
        seen_repo_paths.update(item["repo_path"] for item in asset_files)

        license_spdx = str(license_info.get("spdx") or "UNVERIFIED")
        if license_spdx.upper() == "UNVERIFIED":
            warnings.append(
                f"license and provenance require review before public release: {asset_id}"
            )

        files.extend(asset_files)
        results.append(
            {
                "id": asset_id,
                "role": str(asset.get("role") or ""),
                "status": "ready",
                "source_kind": str(source.get("kind") or ""),
                "source": asset_files[0]["source"]
                if len(asset_files) == 1
                else str(source.get("training_run") or "directory"),
                "repo_path": asset_files[0]["repo_path"]
                if len(asset_files) == 1
                else asset_files[0]["repo_path"].rsplit("/", 1)[0],
                "file_count": len(asset_files),
                "bytes": sum(item["bytes"] for item in asset_files),
                "sha256": asset_files[0]["sha256"] if len(asset_files) == 1 else None,
                "license_spdx": license_spdx,
            }
        )

    ok = bool(results) and all(item["status"] == "ready" for item in results)
    summary: dict[str, int] = {}
    for item in results:
        status = str(item.get("status") or "unknown")
        summary[status] = summary.get(status, 0) + 1

    public_files = [
        {
            "source": item["source"],
            "repo_path": item["repo_path"],
            "bytes": item["bytes"],
            "sha256": item["sha256"],
        }
        for item in files
    ]
    bundle_config = release_package.get("bundle")
    if not isinstance(bundle_config, dict):
        bundle_config = {}
    bundle_format = str(bundle_config.get("format") or "tar.gz").lower()
    if bundle_format != "tar.gz":
        raise ModelUploadError(f"unsupported model bundle format: {bundle_format}")
    archive_path = _safe_project_relative(
        bundle_config.get("archive_path") or DEFAULT_BUNDLE_ARCHIVE_PATH
    )
    if archive_path is None:
        raise ModelUploadError("model bundle archive path must stay inside the repository")
    plan = {
        "schema_version": "materials-agent/model-assets-upload/v1",
        "repository": repository,
        "repo_type": "model",
        "private": True,
        "visibility_policy": "private-until-verified",
        "ok": ok,
        "asset_count": len(results),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "summary": summary,
        "warnings": warnings,
        "assets": results,
        "files": public_files,
        "bundle": {
            "format": bundle_format,
            "archive_path": archive_path,
            "compression": "deterministic-gzip",
            "member_count": len(public_files),
            "members": [
                {
                    "path": item["repo_path"],
                    "bytes": item["bytes"],
                    "sha256": item["sha256"],
                }
                for item in public_files
            ],
        },
    }
    return plan, files if ok else []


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


def build_bundle_archive(
    plan: dict[str, Any],
    files: list[dict[str, Any]],
    destination: str | Path,
) -> dict[str, Any]:
    """Create a deterministic tar.gz containing the validated release files."""

    if not plan.get("ok") or not files:
        raise ModelUploadError("cannot create a bundle from an invalid upload plan")
    bundle = plan.get("bundle") if isinstance(plan.get("bundle"), dict) else {}
    if str(bundle.get("format") or "tar.gz").lower() != "tar.gz":
        raise ModelUploadError("only tar.gz model bundles are supported")

    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(
        f".{output.name}.tmp-{uuid.uuid4().hex}"
    )
    try:
        with temporary.open("wb") as raw_handle:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_handle,
                compresslevel=6,
                mtime=0,
            ) as gzip_handle:
                with tarfile.open(fileobj=gzip_handle, mode="w") as archive:
                    for item in sorted(files, key=lambda value: value["repo_path"]):
                        member_name = _safe_archive_member_name(item["repo_path"])
                        if member_name is None:
                            raise ModelUploadError(
                                f"unsafe model bundle member path: {item['repo_path']!r}"
                            )
                        source = Path(item["source_path"])
                        if source.is_symlink() or not source.is_file():
                            raise ModelUploadError(
                                f"model bundle source is not a regular file: {source}"
                            )
                        info = archive.gettarinfo(str(source), arcname=member_name)
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.mtime = 0
                        info.mode = 0o644
                        with source.open("rb") as handle:
                            archive.addfile(info, handle)
        os.replace(temporary, output)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    return {
        "source_path": output,
        "repo_path": str(bundle.get("archive_path") or DEFAULT_BUNDLE_ARCHIVE_PATH),
        "local_path": str(output.resolve()),
        "format": "tar.gz",
        "bytes": int(output.stat().st_size),
        "sha256": _sha256_file(output),
        "member_count": len(files),
    }


def _render_model_card(plan: dict[str, Any]) -> str:
    bundle = plan.get("bundle") if isinstance(plan.get("bundle"), dict) else {}
    archive = bundle.get("archive") if isinstance(bundle.get("archive"), dict) else {}
    lines = [
        "# Mat-AI Model Assets",
        "",
        "本仓库保存 `Mat-AI` 生产运行链路中由 manifest 批准的私有发布资产，默认保持私有。",
        "其中既包含本项目训练的模型，也可能包含许可证仍待核验的上游适配权重；",
        "在完成许可证、训练数据来源和完整性核验前不得公开。",
        "",
        "## Delivery bundle",
        "",
        f"- Archive: `{bundle.get('archive_path', DEFAULT_BUNDLE_ARCHIVE_PATH)}`",
        f"- Format: `{bundle.get('format', 'tar.gz')}`",
        f"- Members: `{bundle.get('member_count', len(plan.get('files') or []))}`",
        *(
            [f"- Archive bytes: `{archive['bytes']}`", f"- Archive SHA-256: `{archive['sha256']}`"]
            if isinstance(archive.get("bytes"), int) and archive.get("sha256")
            else []
        ),
        "",
        "## Included assets",
        "",
        "| Asset | Path | Bytes | SHA-256 |",
        "| --- | --- | ---: | --- |",
    ]
    for item in plan["files"]:
        lines.append(
            f"| `{Path(item['repo_path']).name}` | `{item['repo_path']}` | "
            f"{item['bytes']} | `{item['sha256']}` |"
        )
    lines.extend(
        [
            "",
            "## Boundaries",
            "",
            "- 不包含公开上游 Qwen、BGE 等预训练模型；请按上游仓库固定 revision 单独下载。",
            "- Axis/Legend 仅在 `include_unverified_upstream_weights=true` 时进入私有包；其许可证仍为 `UNVERIFIED`，不得据此宣称可公开再分发。",
            "- 不包含官方 MatCurvs code-only 仓库未提供的 checkpoint；当前链路不得宣称官方精度复现。",
            "- 模型许可证和训练谱系仍以 `RELEASE_MANIFEST.json` 与项目资产清单为准。",
            "- 不得仅凭 Mat-AI 源码许可证重新分发第三方权重或训练数据。",
            "",
            "## Verification",
            "",
            "```bash",
            "sha256sum -c SHA256SUMS",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _render_readme(plan: dict[str, Any]) -> str:
    bundle = plan.get("bundle") if isinstance(plan.get("bundle"), dict) else {}
    archive_path = str(bundle.get("archive_path") or DEFAULT_BUNDLE_ARCHIVE_PATH)
    return "\n".join(
        [
            "# Mat-AI Model Assets",
            "",
            "Mat-AI 生产链路中由 manifest 批准的私有发布包，包含项目训练模型和明确授权进入私有包的受限权重。",
            "该包不包含公开 Qwen/BGE 模型，也不包含训练数据或官方 MatCurvs code-only 仓库未提供的 checkpoint。",
            "Axis/Legend 仍为 `UNVERIFIED`，只能在私有仓库中流转，完成许可证与训练谱系核验前不得公开。",
            "",
            "## Pull",
            "",
            "```bash",
            f"hf download {plan['repository']} --local-dir /path/to/model-assets",
            "cd /path/to/model-assets && sha256sum -c SHA256SUMS",
            "cd /path/to/project",
            f"python scripts/download_model_assets.py --profile full_demo --local-release-archive /path/to/model-assets/{archive_path} --verify-hash --json",
            "python scripts/verify_model_assets.py --profile full_demo --verify-hash --json",
            "```",
            "",
            "完整资产表、许可证状态和边界见 `MODEL_CARD.md`、",
            "`LICENSE_AND_PROVENANCE.md` 和 `RELEASE_MANIFEST.json`。",
            "",
        ]
    )


def _render_license_and_provenance() -> str:
    return "\n".join(
        [
            "# License and Provenance",
            "",
            "Mat-AI 项目源码使用 Apache-2.0；该许可不自动覆盖训练数据、预训练骨干、",
            "第三方 checkpoint 或本仓库中的模型权重。",
            "",
            "本私有发布包可能包含本项目训练的 checkpoint、线性模型、band-gap 模型，",
            "以及许可证尚未确认的 Axis/Legend 上游适配权重。技术与发布边界以",
            "`RELEASE_MANIFEST.json` 中逐项登记的来源和许可证状态为准。",
            "",
            "在公开任何资产前，维护者必须逐项确认许可证、训练数据来源、再分发权限和",
            "依赖版本。未完成确认的资产只能保存在私有仓库中。",
            "",
        ]
    )


def _write_release_metadata(
    directory: Path,
    plan: dict[str, Any],
    *,
    upload_files: list[dict[str, Any]] | None = None,
    model_card: str | None = None,
    license_text: str | None = None,
) -> list[dict[str, Any]]:
    metadata_paths = {
        "README.md": _render_readme(plan),
        "MODEL_CARD.md": model_card if model_card is not None else _render_model_card(plan),
        "LICENSE_AND_PROVENANCE.md": license_text
        if license_text is not None
        else _render_license_and_provenance(),
        "RELEASE_MANIFEST.json": json.dumps(
            {
                "schema_version": "materials-agent/model-release/v1",
                "repository": plan["repository"],
                "visibility_policy": plan["visibility_policy"],
                "bundle": plan.get("bundle") or {},
                "assets": plan["assets"],
                "files": plan["files"],
                "warnings": plan["warnings"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    }
    metadata_files: list[dict[str, Any]] = []
    for name, content in metadata_paths.items():
        target = directory / name
        target.write_text(content, encoding="utf-8")
        metadata_files.append(
            {
                "source_path": target,
                "source": name,
                "repo_path": name,
                "bytes": target.stat().st_size,
                "sha256": _sha256_file(target),
            }
        )

    checksum_lines = [
        f"{item['sha256']}  {item['repo_path']}"
        for item in sorted(
            [*(upload_files if upload_files is not None else plan["files"]), *metadata_files],
            key=lambda value: value["repo_path"],
        )
    ]
    checksum_path = directory / "SHA256SUMS"
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    metadata_files.append(
        {
            "source_path": checksum_path,
            "source": "SHA256SUMS",
            "repo_path": "SHA256SUMS",
            "bytes": checksum_path.stat().st_size,
            "sha256": _sha256_file(checksum_path),
        }
    )
    return metadata_files


def _endpoint_is_official() -> bool:
    endpoint = (
        os.environ.get("HF_ENDPOINT")
        or os.environ.get("HUGGINGFACE_HUB_ENDPOINT")
        or "https://huggingface.co"
    )
    parsed = urlparse(endpoint)
    return (
        parsed.scheme == "https"
        and parsed.hostname == "huggingface.co"
        and parsed.port in (None, 443)
    )


def _archive_release_record(archive: dict[str, Any]) -> dict[str, Any]:
    """Keep release metadata reproducible without exposing local filesystem paths."""

    return {
        key: archive[key]
        for key in ("repo_path", "format", "bytes", "sha256", "member_count")
        if key in archive
    }


def _safe_error_message(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"
    return re.sub(r"hf_[A-Za-z0-9_-]+", "hf_[REDACTED]", message)[:1200]


def execute_upload_plan(
    plan: dict[str, Any],
    files: list[dict[str, Any]],
    *,
    api: Any | None = None,
    operation_factory: Callable[..., Any] | None = None,
    bundle_output: str | Path | None = None,
) -> dict[str, Any]:
    """Bundle, verify and upload a validated plan as one private commit."""

    if not plan.get("ok") or not files:
        return {**plan, "execute": True, "uploaded": False}

    if api is None and not _endpoint_is_official():
        return {
            **plan,
            "execute": True,
            "uploaded": False,
            "ok": False,
            "error": (
                "upload requires the official https://huggingface.co endpoint; "
                "HF_ENDPOINT mirror endpoints are for downloads only"
            ),
        }

    if api is None:
        try:
            from huggingface_hub import CommitOperationAdd, HfApi, get_token
        except ImportError as exc:
            return {
                **plan,
                "execute": True,
                "uploaded": False,
                "ok": False,
                "error": "huggingface_hub is not installed",
            }
        if not get_token():
            return {
                **plan,
                "execute": True,
                "uploaded": False,
                "ok": False,
                "error": (
                    "Hugging Face credentials were not found; run `hf auth login` "
                    "without passing a masked token"
                ),
            }
        api = HfApi()
        operation_factory = operation_factory or CommitOperationAdd

    assert operation_factory is not None
    try:
        api.create_repo(
            repo_id=plan["repository"],
            repo_type="model",
            private=True,
            exist_ok=True,
        )
        if hasattr(api, "repo_info"):
            info = api.repo_info(repo_id=plan["repository"], repo_type="model")
            if getattr(info, "private", None) is False:
                return {
                    **plan,
                    "execute": True,
                    "uploaded": False,
                    "ok": False,
                    "error": (
                        "target Hugging Face repository is public; upload is blocked "
                        "until it is changed back to private"
                    ),
                }

        with tempfile.TemporaryDirectory(prefix="mat-ai-release-") as temp:
            archive_destination = (
                Path(bundle_output)
                if bundle_output is not None
                else Path(temp)
                / "payload"
                / Path(plan["bundle"]["archive_path"]).name
            )
            archive = build_bundle_archive(plan, files, archive_destination)
            archive_public = _archive_release_record(archive)
            release_plan = {
                **plan,
                "bundle": {
                    **plan["bundle"],
                    "archive": archive_public,
                },
            }
            metadata_files = _write_release_metadata(
                Path(temp),
                release_plan,
                upload_files=[archive],
            )
            operations = [
                operation_factory(
                    path_in_repo=item["repo_path"],
                    path_or_fileobj=str(item["source_path"]),
                )
                for item in [archive, *metadata_files]
            ]
            commit = api.create_commit(
                repo_id=plan["repository"],
                repo_type="model",
                operations=operations,
                commit_message="Release Mat-AI production model assets",
            )
    except Exception as exc:
        return {
            **plan,
            "execute": True,
            "uploaded": False,
            "ok": False,
            "error": _safe_error_message(exc),
        }

    commit_url = getattr(commit, "commit_url", None)
    if isinstance(commit, dict):
        commit_url = commit.get("commit_url") or commit.get("url")
    return {
        **plan,
        "execute": True,
        "uploaded": True,
        "archive": archive_public,
        "metadata_files": [item["repo_path"] for item in metadata_files],
        "commit_url": commit_url,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--external-models-dir",
        type=Path,
        help="directory storing manifest paths below models/",
    )
    parser.add_argument("--repo-id", help="override the private model repository id")
    parser.add_argument(
        "--bundle-output",
        type=Path,
        help="also write the deterministic model archive to this local path",
    )
    parser.add_argument(
        "--asset-id",
        action="append",
        help="limit the plan to one project release asset id; repeat as needed",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute",
        action="store_true",
        help="upload the validated package as one commit; otherwise only print the plan",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and print the plan without uploading (default)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    try:
        manifest = load_manifest(manifest_path)
        plan, files = build_upload_plan(
            manifest,
            root=args.root,
            external_models_dir=args.external_models_dir,
            repo_id=args.repo_id,
            asset_ids=args.asset_id,
        )
        if args.execute and plan["ok"]:
            result = execute_upload_plan(
                plan,
                files,
                bundle_output=args.bundle_output,
            )
        elif args.bundle_output is not None and plan["ok"]:
            archive = build_bundle_archive(plan, files, args.bundle_output)
            archive_public = _archive_release_record(archive)
            result = {
                **plan,
                "bundle": {**plan["bundle"], "archive": archive_public},
                "execute": False,
                "uploaded": False,
            }
        else:
            result = {**plan, "execute": False, "uploaded": False}
    except (OSError, ValueError, ModelUploadError) as exc:
        result = {
            "schema_version": "materials-agent/model-assets-upload/v1",
            "ok": False,
            "execute": bool(args.execute),
            "uploaded": False,
            "error": str(exc),
        }

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        mode_label = "uploaded" if result.get("uploaded") else "ready" if result.get("ok") else "error"
        print(f"{mode_label}: {result.get('repository', '-')}")
        for item in result.get("assets") or []:
            print(f"  {item.get('status', '-'):>8}  {item.get('id', '-')}  {item.get('repo_path', '-')}")
        for warning in result.get("warnings") or []:
            print(f"warning: {warning}", file=sys.stderr)
        if result.get("error"):
            print(f"error: {result['error']}", file=sys.stderr)
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
