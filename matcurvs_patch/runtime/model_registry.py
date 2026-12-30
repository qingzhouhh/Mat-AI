"""Project-aware model registry with path, size and SHA-256 verification."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.runtime.model_contracts import (
    ModelIntegrityError,
    ModelNotFoundError,
    ModelResolution,
    ModelSpec,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "deploy" / "model_assets.manifest.json"


def sha256_file(path: str | Path) -> str:
    """Stream one file through SHA-256 without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_size(path: str | Path) -> int:
    target = Path(path)
    if target.is_file():
        return int(target.stat().st_size)
    return sum(int(item.stat().st_size) for item in target.rglob("*") if item.is_file())


def _safe_relative(value: str | Path) -> tuple[Path, str] | None:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        return None
    normalized = Path(*[part for part in path.parts if part not in {"", "."}])
    if not normalized.parts:
        return None
    return normalized, normalized.as_posix()


def _candidate_paths(
    relative: Path,
    *,
    root: Path,
    external_models_dir: Path | None,
) -> list[Path]:
    candidates = [root / relative]
    if (
        external_models_dir is not None
        and relative.parts
        and relative.parts[0] == "models"
    ):
        candidates.append(external_models_dir / Path(*relative.parts[1:]))
    return candidates


def _spec_from_asset(asset: Mapping[str, Any]) -> ModelSpec:
    source = asset.get("source")
    if not isinstance(source, Mapping):
        source = asset.get("download")
    if not isinstance(source, Mapping):
        source = {}
    revision = source.get("revision")
    kind = str(source.get("kind") or "unspecified")
    raw_paths = asset.get("paths")
    paths = tuple(str(item) for item in raw_paths) if isinstance(raw_paths, list) else ()
    raw_bytes = asset.get("bytes")
    expected_bytes = int(raw_bytes) if isinstance(raw_bytes, int) else None
    model_type = str(asset.get("model_type") or kind)
    adapter = str(asset.get("adapter") or "unspecified")
    return ModelSpec(
        model_id=str(asset.get("id") or ""),
        task=str(asset.get("task") or asset.get("role") or ""),
        model_type=model_type,
        paths=paths,
        sha256=str(asset["sha256"]) if asset.get("sha256") else None,
        expected_bytes=expected_bytes,
        version=str(asset.get("version") or revision or "") or None,
        device=str(asset.get("device") or "cpu"),
        status=str(asset.get("status") or "published"),
        adapter=adapter,
        source_group=(
            str(asset["source_group"]) if asset.get("source_group") else None
        ),
        fallback=str(asset.get("fallback") or "") or None,
        config=asset.get("config") if isinstance(asset.get("config"), Mapping) else {},
        metadata={"profiles": list(asset.get("profiles") or [])},
    )


class ModelRegistry:
    """Resolve online model specifications without depending on Agent state."""

    def __init__(
        self,
        specs: Iterable[ModelSpec] | None = None,
        *,
        root: str | Path = ROOT,
        external_models_dir: str | Path | None = None,
        manifest_profiles: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.external_models_dir = (
            Path(external_models_dir) if external_models_dir is not None else None
        )
        self._specs: dict[str, ModelSpec] = {}
        self._profiles = dict(manifest_profiles or {})
        for spec in specs or ():
            self.register(spec)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        *,
        root: str | Path = ROOT,
        external_models_dir: str | Path | None = None,
    ) -> "ModelRegistry":
        path = Path(manifest_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_assets = payload.get("assets") if isinstance(payload, Mapping) else None
        if not isinstance(raw_assets, list):
            raise ValueError("model asset manifest must contain an assets list")
        specs = [_spec_from_asset(asset) for asset in raw_assets if isinstance(asset, Mapping)]
        return cls(
            specs,
            root=root,
            external_models_dir=external_models_dir,
            manifest_profiles=payload.get("profiles") or {},
        )

    @property
    def profiles(self) -> dict[str, Any]:
        return dict(self._profiles)

    def register(self, spec: ModelSpec) -> ModelSpec:
        if spec.model_id in self._specs:
            existing = self._specs[spec.model_id]
            if existing != spec:
                raise ValueError(f"model already registered with different spec: {spec.model_id}")
            return existing
        self._specs[spec.model_id] = spec
        return spec

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._specs[str(model_id)]
        except KeyError as exc:
            raise ModelNotFoundError(
                f"model is not registered: {model_id}",
                code="model_not_registered",
            ) from exc

    def specs(self, *, profile: str | None = None) -> list[ModelSpec]:
        values = list(self._specs.values())
        if profile:
            values = [
                spec for spec in values
                if profile in (spec.metadata.get("profiles") or [])
            ]
        return values

    def resolve(
        self,
        model_id: str,
        *,
        verify_hash: bool = True,
        verify_size: bool = True,
    ) -> ModelResolution:
        spec = self.get(model_id)
        checked: list[str] = []
        invalid: list[str] = []
        resolved: Path | None = None
        resolved_relative: str | None = None
        for raw_path in spec.paths:
            parsed = _safe_relative(raw_path)
            if parsed is None:
                invalid.append(raw_path)
                continue
            relative, relative_text = parsed
            checked.append(relative_text)
            for candidate in _candidate_paths(
                relative,
                root=self.root,
                external_models_dir=self.external_models_dir,
            ):
                if candidate.exists():
                    resolved = candidate
                    resolved_relative = relative_text
                    break
            if resolved is not None:
                break

        detail = ""
        if invalid:
            detail = f"invalid unsafe paths: {', '.join(invalid)}"
        if resolved is None:
            return ModelResolution(
                model_id=spec.model_id,
                status="missing",
                checked_paths=tuple(checked),
                expected_sha256=spec.sha256,
                expected_bytes=spec.expected_bytes,
                detail=detail or "no configured project-relative path exists",
            )
        if not resolved.is_file() and not resolved.is_dir():
            return ModelResolution(
                model_id=spec.model_id,
                status="unsupported_file_type",
                path=str(resolved),
                relative_path=resolved_relative,
                checked_paths=tuple(checked),
                expected_sha256=spec.sha256,
                expected_bytes=spec.expected_bytes,
                detail="resolved path is neither a regular file nor a directory",
            )

        actual_bytes: int | None = None
        if verify_size and spec.expected_bytes is not None:
            actual_bytes = tree_size(resolved)
            if actual_bytes != spec.expected_bytes:
                return ModelResolution(
                    model_id=spec.model_id,
                    status="size_mismatch",
                    path=str(resolved),
                    relative_path=resolved_relative,
                    checked_paths=tuple(checked),
                    expected_sha256=spec.sha256,
                    expected_bytes=spec.expected_bytes,
                    actual_bytes=actual_bytes,
                    detail="model size does not match the registry",
                )

        actual_sha256: str | None = None
        verified = False
        if spec.sha256 is not None:
            if not resolved.is_file():
                return ModelResolution(
                    model_id=spec.model_id,
                    status="hash_requires_single_file",
                    path=str(resolved),
                    relative_path=resolved_relative,
                    checked_paths=tuple(checked),
                    expected_sha256=spec.sha256,
                    expected_bytes=spec.expected_bytes,
                    actual_bytes=actual_bytes,
                    detail="a directory asset cannot use a single-file SHA-256",
                )
            if verify_hash:
                actual_sha256 = sha256_file(resolved)
                if actual_sha256 != spec.sha256:
                    return ModelResolution(
                        model_id=spec.model_id,
                        status="hash_mismatch",
                        path=str(resolved),
                        relative_path=resolved_relative,
                        checked_paths=tuple(checked),
                        expected_sha256=spec.sha256,
                        actual_sha256=actual_sha256,
                        expected_bytes=spec.expected_bytes,
                        actual_bytes=actual_bytes,
                        detail="model SHA-256 does not match the registry",
                    )
                verified = True

        return ModelResolution(
            model_id=spec.model_id,
            status="ok",
            path=str(resolved),
            relative_path=resolved_relative,
            checked_paths=tuple(checked),
            expected_sha256=spec.sha256,
            actual_sha256=actual_sha256,
            expected_bytes=spec.expected_bytes,
            actual_bytes=actual_bytes,
            verified=verified,
        )

    def require_resolved(
        self,
        model_id: str,
        *,
        verify_hash: bool = True,
        verify_size: bool = True,
    ) -> ModelResolution:
        resolution = self.resolve(
            model_id,
            verify_hash=verify_hash,
            verify_size=verify_size,
        )
        if resolution.ok:
            return resolution
        raise ModelIntegrityError(
            resolution.detail or f"model integrity check failed: {resolution.status}",
            code=f"model_{resolution.status}",
            details=resolution.as_dict(),
        )

    def verify_all(
        self,
        *,
        profile: str | None = None,
        verify_hash: bool = True,
    ) -> dict[str, Any]:
        if profile and self._profiles and profile not in self._profiles:
            raise ValueError(f"unknown model profile: {profile}")
        specs = self.specs(profile=profile)
        results = [
            self.resolve(spec.model_id, verify_hash=verify_hash)
            for spec in specs
        ]
        summary: dict[str, int] = {}
        for result in results:
            summary[result.status] = summary.get(result.status, 0) + 1
        return {
            "schema_version": "materials-agent/model-registry-health/v1",
            "profile": profile or "all",
            "model_count": len(results),
            "ok": bool(results) and all(result.ok for result in results),
            "summary": summary,
            "models": [result.as_dict() for result in results],
        }
