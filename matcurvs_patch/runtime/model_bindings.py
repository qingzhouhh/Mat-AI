"""Bind configured runtime model paths to stable model-asset manifest IDs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.runtime.model_registry import ModelRegistry


@dataclass(frozen=True)
class RuntimeModelBinding:
    schema_version: str
    asset_id: str
    config_key: str
    configured_path: str
    resolved_path: str
    manifest_paths: tuple[str, ...]
    manifest_repository: str | None
    manifest_revision: str | None
    license_spdx: str | None
    resolution_source: str
    status: str
    issue: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "asset_id": self.asset_id,
            "config_key": self.config_key,
            "configured_path": self.configured_path,
            "resolved_path": self.resolved_path,
            "manifest_paths": list(self.manifest_paths),
            "manifest_repository": self.manifest_repository,
            "manifest_revision": self.manifest_revision,
            "license_spdx": self.license_spdx,
            "resolution_source": self.resolution_source,
            "status": self.status,
            "issue": self.issue,
            "ok": self.ok,
        }


class RuntimeModelBindingError(RuntimeError):
    """Raised when a configured model cannot be bound to the asset manifest."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = dict(details or {})


def load_model_manifest(
    project_root: str | Path,
    manifest_path: str | Path = "deploy/model_assets.manifest.json",
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    path = Path(manifest_path)
    if not path.is_absolute():
        path = root / path
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("assets"), list):
        raise RuntimeModelBindingError("model manifest must contain an assets list")
    return payload


def _manifest_asset(manifest: Mapping[str, Any], asset_id: str) -> dict[str, Any]:
    for item in manifest.get("assets") or []:
        if isinstance(item, Mapping) and item.get("id") == asset_id:
            return dict(item)
    raise RuntimeModelBindingError(
        f"model asset is not registered in the manifest: {asset_id}",
        details={"asset_id": asset_id, "issue": "manifest_asset_missing"},
    )


def bind_runtime_model(
    project_root: str | Path,
    configured_path: str | Path,
    *,
    asset_id: str,
    config_key: str,
    manifest_path: str | Path = "deploy/model_assets.manifest.json",
) -> RuntimeModelBinding:
    """Resolve one configured model through its stable Manifest asset ID.

    The absolute runtime configuration is treated as a storage-root override.
    The manifest remains authoritative for asset identity, relative placement,
    upstream revision and license. This permits the same manifest to run from
    project-local or external storage without duplicating multi-GB weights.
    """
    root = Path(project_root).expanduser().resolve()
    configured = Path(configured_path).expanduser()
    if not configured.is_absolute():
        configured = root / configured
    configured = configured.resolve()
    manifest = load_model_manifest(root, manifest_path)
    asset = _manifest_asset(manifest, asset_id)
    manifest_paths = tuple(str(item) for item in (asset.get("paths") or []))
    source = asset.get("source") if isinstance(asset.get("source"), Mapping) else {}
    license_payload = asset.get("license") if isinstance(asset.get("license"), Mapping) else {}
    base = {
        "schema_version": "materials-agent/runtime-model-binding/v1",
        "asset_id": asset_id,
        "config_key": config_key,
        "configured_path": str(configured),
        "manifest_paths": manifest_paths,
        "manifest_repository": (
            str(source.get("repository")) if source.get("repository") else None
        ),
        "manifest_revision": (
            str(source.get("revision")) if source.get("revision") else None
        ),
        "license_spdx": (
            str(license_payload.get("spdx")) if license_payload.get("spdx") else None
        ),
    }
    if not manifest_paths:
        return RuntimeModelBinding(
            **base,
            resolved_path="",
            resolution_source="manifest",
            status="invalid_manifest",
            issue="manifest_paths_missing",
        )
    expected_relative = Path(manifest_paths[0])
    if not expected_relative.parts or expected_relative.parts[0] != "models":
        return RuntimeModelBinding(
            **base,
            resolved_path="",
            resolution_source="manifest",
            status="invalid_manifest",
            issue="manifest_path_outside_models_root",
        )

    # The configured path's parent becomes the external models root. The
    # Registry then resolves the manifest's relative path beneath it, rather
    # than treating the configured path as an unregistered arbitrary file.
    registry = ModelRegistry.from_manifest(
        root / manifest_path,
        root=root,
        external_models_dir=configured.parent,
    )
    resolution = registry.resolve(asset_id, verify_hash=False, verify_size=True)
    resolved_path = Path(resolution.path).expanduser().resolve() if resolution.path else None
    if (
        resolution.ok
        and resolved_path is not None
        and resolved_path == configured
        and configured.is_dir()
    ):
        return RuntimeModelBinding(
            **base,
            resolved_path=str(resolved_path),
            resolution_source="manifest_plus_runtime_config_storage_root",
            status="ok",
        )

    issue = resolution.status if resolution.status != "ok" else "configured_path_mismatch"
    if configured.is_dir():
        issue = issue if issue != "missing" else "manifest_storage_root_mismatch"
    return RuntimeModelBinding(
        **base,
        resolved_path=str(resolved_path) if resolved_path is not None else "",
        resolution_source="manifest_plus_runtime_config_storage_root",
        status="missing" if not configured.is_dir() else "mismatch",
        issue=issue,
    )


def bind_rag_runtime_models(
    project_root: str | Path,
    config: Mapping[str, Any],
    *,
    manifest_path: str | Path = "deploy/model_assets.manifest.json",
) -> dict[str, RuntimeModelBinding]:
    retrieval = config.get("retrieval") if isinstance(config.get("retrieval"), Mapping) else {}
    return {
        "embedding": bind_runtime_model(
            project_root,
            retrieval.get("embedding_model", ""),
            asset_id="rag-qwen3-embedding-0-6b",
            config_key="retrieval.embedding_model",
            manifest_path=manifest_path,
        ),
        "reranker": bind_runtime_model(
            project_root,
            retrieval.get("reranker_model", ""),
            asset_id="rag-bge-reranker-v2-m3",
            config_key="retrieval.reranker_model",
            manifest_path=manifest_path,
        ),
    }
