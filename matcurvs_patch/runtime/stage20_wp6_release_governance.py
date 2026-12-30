"""Stage 20 WP6.5 release-asset governance and candidate integrity audit.

The audit binds code, model weights, runtime components, dependency locks,
datasets, configuration and evidence into one reviewable candidate inventory.
It is deliberately read-only with respect to the project environment: no
virtual environment is created, no package or model is installed or changed,
no service is started, no Holdout is executed, and no Git write is performed.

The result is a preflight binding for WP7.  It is never a formal Release
Manifest and never sets ``release_ready`` to ``true``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from matcurvs_patch.runtime.stage20_wp6_components import audit_wp6_4_components
from matcurvs_patch.runtime.stage20_wp6_environment import LOCK_RELS
from matcurvs_patch.runtime.stage20_wp6_model_dependencies import (
    _fingerprint_directory,
    _project_relative,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/WP6_5_ASSET_GOVERNANCE_AUDIT.md")
DEFAULT_PREFLIGHT_MARKDOWN_REL = Path("docs/release/stage20/WP6_5_ASSET_BINDING_PREFLIGHT.md")

MANIFEST_REL = Path("deploy/model_assets.manifest.json")
CANDIDATE_INVENTORY_REL = Path("docs/release/stage20/release_candidate_inventory.json")
DATA_SOURCE_MATRIX_REL = Path("docs/release/stage20/data_source_access_matrix.json")
WP6_1_REL = Path("docs/release/stage20/wp6_model_dependencies/wp6_1_model_asset_audit.json")
WP6_3_LICENSE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_3_license_review_matrix.json"
)
WP6_3_ADMISSION_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_3_release_admission_policy.json"
)
WP6_4_5_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json"
)
WP6_4_5_INVENTORY_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_environment_inventory_round1.json"
)
WP6_4_5_ASSET_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_asset_integrity.json"
)
WP6_4_5_LOCK_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_lockfile_audit.json"
)
STAGE7_ACCEPTANCE_REL = Path("data/reports/stage7/stage7_acceptance.json")
STAGE8_ACCEPTANCE_REL = Path("data/reports/stage8/stage8_acceptance.json")
STAGE8_LIVE_MODELS_REL = Path("data/reports/stage8/live_model_acceptance.json")
STAGE10_ACCEPTANCE_REL = Path("data/reports/stage10/stage10_material_model_acceptance.json")
STAGE18_ACCEPTANCE_REL = Path("data/reports/stage18/stage18_acceptance.json")
STAGE19_ACCEPTANCE_REL = Path("data/reports/stage19/stage19_acceptance.json")
STAGE19_MODEL_REL = Path("data/reports/stage19/stage19_model_extension_audit.json")
STAGE20_GIT_INVENTORY_REL = Path("docs/release/stage20/stage20_git_change_inventory.json")
WP6_FINAL_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_final_acceptance.json"
)
PROJECT_LICENSE_REL = Path("LICENSE")
THIRD_PARTY_NOTICES_REL = Path("THIRD_PARTY_NOTICES.md")
MATCURVS_PATCH_REL = Path("matcurvs_patch/upstream/matdeplot_detector_device.patch")

INVENTORY_NAME = "wp6_5_unified_asset_inventory.json"
BINDING_NAME = "wp6_5_model_runtime_binding.json"
LICENSE_NAME = "wp6_5_license_permission_matrix.json"
EVIDENCE_NAME = "wp6_5_historical_evidence_binding.json"
BLOCKER_NAME = "wp6_5_release_blocker_matrix.json"
PROFILE_DELTA_NAME = "wp6_5_profile_admission_delta.json"
CANDIDATE_BINDING_NAME = "wp6_5_release_candidate_binding.json"
AUDIT_NAME = "wp6_5_release_candidate_audit.json"
ACCEPTANCE_NAME = "wp6_5_acceptance.json"
PREFLIGHT_JSON_NAME = "wp6_5_asset_binding_preflight.json"
ARTIFACT_MANIFEST_NAME = "wp6_5_artifact_manifest.json"

INVENTORY_SCHEMA = "mat-ai/stage20-wp6.5-unified-asset-inventory/v1"
BINDING_SCHEMA = "mat-ai/stage20-wp6.5-model-runtime-binding/v1"
LICENSE_SCHEMA = "mat-ai/stage20-wp6.5-license-permission-matrix/v1"
EVIDENCE_SCHEMA = "mat-ai/stage20-wp6.5-historical-evidence-binding/v1"
BLOCKER_SCHEMA = "mat-ai/stage20-wp6.5-release-blocker-matrix/v1"
PROFILE_SCHEMA = "mat-ai/stage20-wp6.5-profile-admission-delta/v1"
CANDIDATE_BINDING_SCHEMA = "mat-ai/stage20-wp6.5-release-candidate-binding/v1"
AUDIT_SCHEMA = "mat-ai/stage20-wp6.5-release-candidate-audit/v1"
ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp6.5-acceptance/v1"
PREFLIGHT_SCHEMA = "mat-ai/stage20-wp6.5-asset-binding-preflight/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/stage20-wp6.5-artifact-manifest/v1"

RELEASE_PROFILES = (
    "chat",
    "full_demo",
    "project_models",
    "rag",
    "official_matcurvs_reproduction",
)
PROFILE_REQUIRED_ASSETS = {
    "chat": ("chat-qwen3-14b-q4-k-m",),
    "full_demo": (
        "chat-qwen3-14b-q4-k-m",
        "vision-qwen3-vl-4b",
        "vision-qwen2-5-vl-7b",
        "matcurvs-axis-yolo",
        "matcurvs-legend-yolo",
        "project-foreground-hybrid",
        "project-instance-router",
        "evidence-fusion-ranker-v3",
        "curve-connection-scorer-v1",
        "band-gap-rf-model",
        "band-gap-rf-metadata",
    ),
    "project_models": (
        "matcurvs-axis-yolo",
        "matcurvs-legend-yolo",
        "project-foreground-hybrid",
        "project-instance-router",
        "evidence-fusion-ranker-v3",
        "curve-connection-scorer-v1",
        "band-gap-rf-model",
        "band-gap-rf-metadata",
    ),
    "rag": ("rag-qwen3-embedding-0-6b", "rag-bge-reranker-v2-m3"),
    "official_matcurvs_reproduction": (
        "official-matcurvs-foreground",
        "official-matcurvs-subfigure",
    ),
}
RELEASE_ACCESS_LEVELS = (
    "local_only",
    "internal_research",
    "internal_production",
    "external_exposure",
)
AUDIT_STATUSES = (
    "verified",
    "partially_verified",
    "blocked",
    "missing",
    "requires_authorization",
)

MODEL_CARD_NAMES = ("README.md", "README.model_card.md", "LICENSE", "LICENSE.md")
CODE_TREE_SPECS = (
    ("code:agent", Path("agent"), "Agent core, routing, workflows and analyzers"),
    ("code:mcp-servers", Path("mcp_servers"), "MCP server implementations"),
    ("code:matcurvs-patch", Path("matcurvs_patch"), "MatCurvs integration and runtime patch code"),
    ("code:materials-data-service", Path("materials_data_service"), "Unified materials data service"),
    ("code:model-services", Path("model_services"), "Unified model serving layer"),
)
SCRIPT_ASSETS = (
    Path("scripts/run_mcp_http.py"),
    Path("scripts/ocr_calibration_service.py"),
    Path("scripts/plottracer_service.py"),
    Path("scripts/local_stack.sh"),
    Path("scripts/demo_cli.py"),
)
DOC_ASSETS = (
    Path("README.md"),
    Path("LICENSE"),
    Path("THIRD_PARTY_NOTICES.md"),
    Path("docs/README.md"),
    Path("docs/ARCHITECTURE.md"),
    Path("docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md"),
    Path("docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md"),
    Path("docs/TOOL_CONTRACTS_AND_TRACING.md"),
    Path("docs/MODEL_ASSETS_CN.md"),
)
CONFIG_ASSETS = (
    Path("config.example.json"),
    Path("config.json"),
    Path("deploy/environments/runtime-targets.json"),
)

TREE_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        ".venv-paddle",
        ".venv-plottracer",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "tests",
    }
)
TREE_EXCLUDED_SUFFIXES = (".pyc", ".pyo")

READ_ONLY_BOUNDARIES = {
    "virtual_environment_created": False,
    "dependencies_installed_or_removed": False,
    "models_or_data_downloaded": False,
    "model_weights_modified": False,
    "production_configuration_modified": False,
    "production_service_modified": False,
    "database_modified": False,
    "training_started": False,
    "matcurvs_holdout_executed": False,
    "gpu_integrity_reverified": False,
    "formal_release_manifest_created": False,
    "git_added_committed_pushed_merged_or_tagged": False,
    "wp7_started": False,
}

MANDATORY_RELEASE_BLOCKERS = (
    {
        "mandatory_id": "sse_starlette_version_mismatch",
        "group": 1,
        "title": "Agent CUDA 环境的 sse-starlette 版本与锁文件不一致",
        "status": "blocked",
        "mandatory_preserved": True,
        "source_ref": "docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json",
    },
    {
        "mandatory_id": "clean_rebuild_not_verified",
        "group": 2,
        "title": "干净环境重建尚未验证",
        "status": "blocked",
        "mandatory_preserved": True,
        "source_ref": "docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json",
    },
    {
        "mandatory_id": "gpu_integrity_not_verified",
        "group": 3,
        "title": "GPU 完整性尚未复验",
        "status": "blocked",
        "mandatory_preserved": True,
        "source_ref": "docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json",
    },
    {
        "mandatory_id": "independent_human_holdout_missing",
        "group": 4,
        "title": "没有独立且已授权的人工真值 Holdout",
        "status": "missing",
        "mandatory_preserved": True,
        "source_ref": "data/reports/stage8/stage8_acceptance.json",
    },
    {
        "mandatory_id": "formal_release_manifest_missing",
        "group": 5,
        "title": "缺少正式发布 Manifest",
        "status": "blocked",
        "mandatory_preserved": True,
        "source_ref": "docs/release/stage20/release_candidate_inventory.json",
    },
    {
        "mandatory_id": "verified_rollback_missing",
        "group": 5,
        "title": "缺少经过验证的真实回滚",
        "status": "blocked",
        "mandatory_preserved": True,
        "source_ref": "docs/release/stage20/wp4_rollback/wp4_execution_result.json",
    },
    {
        "mandatory_id": "data_production_authorization_incomplete",
        "group": 6,
        "title": "Materials Project、JARVIS 与 Starrydata2 的生产使用授权尚未完成",
        "status": "requires_authorization",
        "mandatory_preserved": True,
        "source_ref": "docs/release/stage20/data_source_access_matrix.json",
    },
)


class Stage20WP6ReleaseGovernanceError(RuntimeError):
    """Raised when WP6.5 cannot safely collect or write audit artifacts."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(path, _json_text(payload))


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _artifact_ref(root: Path, path: Path) -> dict[str, Any]:
    relative = _project_relative(root, path.resolve())
    return {
        "path": relative or path.resolve().as_posix(),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": _sha256_file(path) if path.is_file() else None,
    }


def _resolve_output_path(root: Path, value: str | Path) -> Path:
    raw = Path(value).expanduser()
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise Stage20WP6ReleaseGovernanceError("output_outside_project_root") from exc
    return resolved


def _input_ref(root: Path, relative: Path, role: str) -> dict[str, Any]:
    path = root / relative
    ref = _artifact_ref(root, path)
    return {"role": role, **ref}


def _safe_text_preview(path: Path, limit: int = 65536) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")[:limit]
    except OSError:
        return ""


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _symlink_components(root: Path, relative: Path) -> list[str]:
    components: list[str] = []
    if relative.is_absolute() or ".." in relative.parts:
        return components
    current = root
    prefix: list[str] = []
    for part in relative.parts:
        prefix.append(part)
        current = current / part
        if current.is_symlink():
            components.append(Path(*prefix).as_posix())
    return components


def _tree_fingerprint(
    path: Path,
    *,
    excluded_dir_names: Sequence[str] = (),
    excluded_suffixes: Sequence[str] = (),
    excluded_relpaths: Sequence[str] = (),
) -> dict[str, Any]:
    excluded_dirs = set(excluded_dir_names)
    excluded_rel = set(excluded_relpaths)
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    symlink_count = 0
    for directory, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in excluded_dirs)
        for name in sorted(filenames):
            item = Path(directory) / name
            relative = item.relative_to(path).as_posix()
            if relative in excluded_rel or any(
                relative.endswith(suffix) for suffix in excluded_suffixes
            ):
                continue
            if item.is_symlink():
                target = os.readlink(item)
                digest.update(b"symlink\0")
                digest.update(relative.encode("utf-8"))
                digest.update(b"\0")
                digest.update(target.encode("utf-8"))
                digest.update(b"\n")
                file_count += 1
                symlink_count += 1
                continue
            if not item.is_file():
                continue
            size = int(item.stat().st_size)
            item_sha = _sha256_file(item)
            digest.update(b"file\0")
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(size).encode("ascii"))
            digest.update(b"\0")
            digest.update(item_sha.encode("ascii"))
            digest.update(b"\n")
            file_count += 1
            total_bytes += size
    return {
        "scope": "directory_tree_sha256",
        "sha256": digest.hexdigest(),
        "file_count": file_count,
        "bytes": total_bytes,
        "symlink_count": symlink_count,
    }


def _fingerprint_path(
    path: Path,
    *,
    tree_excluded_dir_names: Sequence[str] = (),
    tree_excluded_suffixes: Sequence[str] = (),
    tree_excluded_relpaths: Sequence[str] = (),
) -> dict[str, Any]:
    if not path.exists():
        return {
            "exists": False,
            "kind": "missing",
            "size": None,
            "sha256": None,
            "tree_sha256": None,
            "digest_scope": None,
            "file_count": None,
            "fingerprint_status": "missing",
        }
    if path.is_file():
        return {
            "exists": True,
            "kind": "file",
            "size": int(path.stat().st_size),
            "sha256": _sha256_file(path),
            "tree_sha256": None,
            "digest_scope": "file_sha256",
            "file_count": 1,
            "fingerprint_status": "verified",
        }
    if path.is_dir():
        tree = _tree_fingerprint(
            path,
            excluded_dir_names=tree_excluded_dir_names,
            excluded_suffixes=tree_excluded_suffixes,
            excluded_relpaths=tree_excluded_relpaths,
        )
        return {
            "exists": True,
            "kind": "directory",
            "size": tree["bytes"],
            "sha256": None,
            "tree_sha256": tree["sha256"],
            "digest_scope": "directory_tree_sha256",
            "file_count": tree["file_count"],
            "fingerprint_status": "verified",
        }
    return {
        "exists": True,
        "kind": "other",
        "size": None,
        "sha256": None,
        "tree_sha256": None,
        "digest_scope": None,
        "file_count": None,
        "fingerprint_status": "blocked",
    }


def _model_dir_fingerprint(path: Path) -> dict[str, Any]:
    tree = _fingerprint_directory(path, hash_content=True)
    return {
        "exists": True,
        "kind": "directory",
        "size": int(tree["bytes"]),
        "sha256": None,
        "tree_sha256": tree["sha256"],
        "digest_scope": "directory_tree_sha256",
        "file_count": tree["file_count"],
        "fingerprint_status": "verified",
    }


def _git_state(root: Path) -> dict[str, Any]:
    def run(*args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    head = run("rev-parse", "HEAD")
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    status = run("status", "--porcelain=v1")
    if head is None or status is None or head.returncode != 0 or status.returncode != 0:
        return {
            "available": False,
            "head": None,
            "branch": None,
            "worktree_clean": False,
            "status_entry_count": None,
            "status_sha256": None,
        }
    lines = [line for line in status.stdout.splitlines() if line]
    status_text = "\n".join(lines) + ("\n" if lines else "")
    return {
        "available": True,
        "head": head.stdout.strip(),
        "branch": branch.stdout.strip() if branch and branch.returncode == 0 else None,
        "worktree_clean": not lines,
        "status_entry_count": len(lines),
        "status_sha256": hashlib.sha256(status_text.encode("utf-8")).hexdigest(),
        "captured_before_wp6_5_reports_written": True,
    }


def _manifest_asset_paths(root: Path, raw_asset: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    checked: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    raw_paths = raw_asset.get("paths") if isinstance(raw_asset.get("paths"), list) else []
    for index, raw_path in enumerate(raw_paths):
        relative_text = str(raw_path)
        relative = Path(relative_text)
        unsafe = relative.is_absolute() or ".." in relative.parts
        candidate = root / relative
        symlinks = [] if unsafe else _symlink_components(root, relative)
        exists = False if unsafe else candidate.exists()
        resolved = candidate.resolve(strict=False) if not unsafe else None
        scope = "missing"
        if resolved is not None:
            scope = "project" if _is_inside(resolved, root) else "external"
        kind = None
        if exists and resolved is not None:
            kind = "directory" if resolved.is_dir() else "file" if resolved.is_file() else "other"
        record = {
            "declared_index": index,
            "declared_path": relative_text,
            "safe_project_relative_path": not unsafe,
            "exists": exists,
            "kind": kind,
            "is_symlink_path": bool(symlinks),
            "symlink_components": symlinks,
            "resolved_path": resolved.as_posix() if resolved is not None else None,
            "resolved_path_scope": scope,
        }
        checked.append(record)
        if selected is None and exists and kind in {"file", "directory"}:
            selected = {
                **record,
                "candidate_path": candidate,
                "resolved_object": resolved,
            }
    return checked, selected


def _read_distribution_metadata(
    python: Path | None,
    distribution_names: Sequence[str],
) -> dict[str, dict[str, Any]]:
    if python is None:
        return {}
    environment_root = python.parent.parent
    candidates: list[Path] = []
    for pattern in ("lib/python*/site-packages", "Lib/site-packages"):
        candidates.extend(environment_root.glob(pattern))
    wanted = {re.sub(r"[-_.]+", "-", name).lower(): name for name in distribution_names}
    found: dict[str, dict[str, Any]] = {}
    for site_packages in candidates:
        for metadata_path in sorted(site_packages.glob("*.dist-info/METADATA")):
            preview = _safe_text_preview(metadata_path, 65536)
            fields: dict[str, str] = {}
            for line in preview.splitlines():
                if not line.strip():
                    break
                if ":" in line:
                    key, value = line.split(":", 1)
                    fields.setdefault(key.strip().lower(), value.strip())
            canonical = re.sub(r"[-_.]+", "-", fields.get("name", "")).lower()
            if canonical not in wanted:
                continue
            found[canonical] = {
                "requested_name": wanted[canonical],
                "name": fields.get("name"),
                "version": fields.get("version"),
                "license": fields.get("license-expression")
                or fields.get("license"),
                "home_page": fields.get("home-page"),
                "metadata_path": metadata_path.resolve().as_posix(),
                "metadata_sha256": _sha256_file(metadata_path),
            }
    return {wanted[key]: value for key, value in found.items()}


def _rapidocr_package_root(python: Path | None) -> Path | None:
    if python is None:
        return None
    environment_root = python.parent.parent
    for site_packages in environment_root.glob("lib/python*/site-packages"):
        for candidate in (site_packages / "rapidocr", site_packages / "rapidocr_package"):
            if candidate.is_dir():
                return candidate.resolve()
    return None


def _license_evidence_for_manifest_asset(
    root: Path,
    raw_asset: Mapping[str, Any],
    selected: Mapping[str, Any] | None,
) -> dict[str, Any]:
    declared = raw_asset.get("license") if isinstance(raw_asset.get("license"), Mapping) else {}
    declared_spdx = str(declared.get("spdx") or "UNVERIFIED")
    result: dict[str, Any] = {
        "declared_spdx": declared_spdx,
        "declared_note": declared.get("verification"),
        "recognized_spdx": None,
        "license_evidence": [],
        "license_status": "pending_review",
        "license_verified_for_release": False,
        "attribution_notice_status": "pending_review",
    }
    if selected is None:
        result["license_status"] = "pending_review_missing_asset"
        return result
    resolved = Path(str(selected.get("resolved_object")))
    search_dir = resolved if resolved.is_dir() else resolved.parent
    if resolved.is_dir():
        candidates = [search_dir / name for name in MODEL_CARD_NAMES]
    else:
        candidates = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        preview = _safe_text_preview(candidate, 131072)
        match = re.search(r"(?im)^license:\s*([^\s#]+)", preview)
        result["license_evidence"].append(
            {
                "path": candidate.as_posix(),
                "sha256": _sha256_file(candidate),
                "bytes": candidate.stat().st_size,
                "role": "local_model_card_or_license_snapshot",
            }
        )
        if match:
            recognized = match.group(1).strip()
            result["recognized_spdx"] = recognized
            result["license_status"] = "recognized_pending_project_approval"
            result["attribution_notice_status"] = "source_declaration_present_not_packaged"
            break
    if declared_spdx not in {"", "UNVERIFIED", "NOASSERTION"} and result["license_status"] == "pending_review":
        result["recognized_spdx"] = declared_spdx
        result["license_status"] = "manifest_declared_pending_source_verification"
    return result


def _access_level_for_asset(
    asset_id: str,
    data_sources: Mapping[str, Mapping[str, Any]],
) -> str:
    for source_id, source in data_sources.items():
        if asset_id == f"data:{source_id}":
            return str(source.get("highest_approved_level") or "local_only")
    if asset_id == "data:matcurvs-l1-stage4-v1":
        return "local_only"
    return "local_only"


def _license_subject_for_asset(asset_id: str, asset_type: str, local_path: str | None) -> str:
    if asset_id.startswith("model:") and "paddleocr-" not in asset_id:
        return asset_id[6:]
    if asset_id == "data:materials_project" or (local_path and "materials_project" in local_path):
        return "dataset:materials-project"
    if asset_id == "data:jarvis" or (local_path and "/jarvis/" in local_path):
        return "dataset:jarvis"
    if asset_id == "data:starrydata2" or (local_path and "starrydata2" in local_path):
        return "dataset:starrydata2"
    if asset_id == "data:matcurvs-l1-stage4-v1" or (
        local_path and "matcurvs_l1_stage4_v1" in local_path
    ):
        return "dataset:matcurvs-l1"
    if "llama-server" in asset_id or "llama_server" in asset_id:
        return "component:llama-server"
    if "matcurvs" in asset_id:
        return "component:matcurvs"
    if "plottracer" in asset_id:
        return "component:plottracer"
    if "rapidocr" in asset_id:
        return "component:rapidocr"
    if "paddleocr" in asset_id:
        return "component:paddleocr"
    if asset_id in {"runtime:python", "runtime:gpu"}:
        return "component:agent-runtime"
    if asset_type in {"model"}:
        return asset_id.removeprefix("model:")
    return "repository:mat-ai"


def _make_asset_record(
    *,
    asset_id: str,
    asset_type: str,
    name: str,
    version: str | None,
    source: str,
    local_path: str | None,
    fingerprint: Mapping[str, Any],
    runtime_dependency: bool,
    license_status: str,
    access_level: str,
    release_eligibility: str,
    release_eligible: bool,
    evidence_refs: Sequence[Mapping[str, Any] | str],
    license_subject_id: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "asset_id": asset_id,
        "asset_type": asset_type,
        "name": name,
        "version": version or "unknown",
        "source": source,
        "local_path": local_path,
        "existence": bool(fingerprint.get("exists")),
        "size": fingerprint.get("size"),
        "sha256": fingerprint.get("sha256"),
        "tree_sha256": fingerprint.get("tree_sha256"),
        "digest_scope": fingerprint.get("digest_scope"),
        "file_count": fingerprint.get("file_count"),
        "fingerprint_status": fingerprint.get("fingerprint_status") or "blocked",
        "runtime_dependency": bool(runtime_dependency),
        "license_status": license_status,
        "license_subject_id": license_subject_id,
        "access_level": access_level,
        "release_eligibility": release_eligibility,
        "release_eligible": bool(release_eligible),
        "evidence_refs": list(evidence_refs),
    }
    if extra:
        record.update(dict(extra))
    return record


def _model_version(raw_asset: Mapping[str, Any], fingerprint: Mapping[str, Any]) -> str:
    source = raw_asset.get("source") if isinstance(raw_asset.get("source"), Mapping) else {}
    for key in ("revision", "training_run", "manifest_artifact"):
        if source.get(key):
            return str(source[key])
    digest = fingerprint.get("sha256") or fingerprint.get("tree_sha256")
    return f"sha256:{digest}" if digest else "missing"


def _build_model_assets(
    root: Path,
    manifest: Mapping[str, Any],
    component_report: Mapping[str, Any],
    input_refs: Mapping[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    assets: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for raw in manifest.get("assets") or []:
        if not isinstance(raw, Mapping):
            continue
        model_id = str(raw.get("id") or "")
        checked, selected = _manifest_asset_paths(root, raw)
        if selected is None:
            fingerprint = {
                "exists": False,
                "kind": "missing",
                "size": None,
                "sha256": None,
                "tree_sha256": None,
                "digest_scope": None,
                "file_count": None,
                "fingerprint_status": "missing",
            }
        else:
            resolved = Path(str(selected["resolved_object"]))
            fingerprint = (
                _model_dir_fingerprint(resolved)
                if resolved.is_dir()
                else _fingerprint_path(resolved)
            )
        license_info = _license_evidence_for_manifest_asset(root, raw, selected)
        source = raw.get("source") if isinstance(raw.get("source"), Mapping) else {}
        profiles = list(raw.get("profiles") or [])
        declared_sha = str(raw.get("sha256") or "").lower() or None
        actual_sha = fingerprint.get("sha256")
        digest_approved = bool(declared_sha and actual_sha and declared_sha == actual_sha)
        directory_digest_missing_in_manifest = bool(
            fingerprint.get("kind") == "directory" and not declared_sha
        )
        path_contract_satisfied = bool(
            selected is not None
            and int(selected.get("declared_index") or 0) == 0
            and not selected.get("symlink_components")
            and selected.get("resolved_path_scope") == "project"
        )
        manifest_registered = True
        if fingerprint.get("exists") is False:
            release_eligibility = "missing"
            technical_failures = ["asset_missing"]
        else:
            release_eligibility = "requires_authorization"
            technical_failures = []
            if not path_contract_satisfied:
                technical_failures.append(
                    "fallback_path_used"
                    if selected and int(selected.get("declared_index") or 0) > 0
                    else "unapproved_external_symlink"
                )
            if directory_digest_missing_in_manifest:
                technical_failures.append("approved_directory_digest_missing")
            technical_failures.append("license_evidence_not_approved")
        extra = {
            "model_id": model_id,
            "profiles": profiles,
            "role": raw.get("role"),
            "fingerprint_scope": fingerprint.get("digest_scope"),
            "path_checked_candidates": [
                {key: value for key, value in item.items() if key != "candidate_path"}
                for item in checked
            ],
            "selected_manifest_path": selected.get("declared_path") if selected else None,
            "selected_path_index": selected.get("declared_index") if selected else None,
            "resolved_path": selected.get("resolved_path") if selected else None,
            "resolved_path_scope": selected.get("resolved_path_scope") if selected else "missing",
            "symlink_components": selected.get("symlink_components") if selected else [],
            "path_contract_satisfied": path_contract_satisfied,
            "manifest_registered": manifest_registered,
            "declared_sha256": declared_sha,
            "declared_sha256_matches_actual": digest_approved if declared_sha else None,
            "approved_digest_verified": digest_approved,
            "directory_digest_missing_in_manifest": directory_digest_missing_in_manifest,
            "license": license_info,
            "technical_gate_failures": technical_failures,
            "upstream_revision": source.get("revision"),
            "training_lineage": {
                key: source.get(key)
                for key in (
                    "kind",
                    "repository",
                    "revision",
                    "training_run",
                    "training_script",
                    "training_dataset",
                    "training_samples",
                    "training_provenance",
                )
                if source.get(key) is not None
            },
            "input_evidence": input_refs.get("models", []),
        }
        local_path = (
            str(selected["resolved_path"])
            if selected and selected.get("resolved_path_scope") == "external"
            else str(selected["declared_path"])
            if selected
            else (str(raw.get("paths")[0]) if raw.get("paths") else None)
        )
        record = _make_asset_record(
            asset_id=f"model:{model_id}",
            asset_type="model",
            name=str(raw.get("role") or model_id),
            version=_model_version(raw, fingerprint),
            source=str(
                source.get("repository")
                or source.get("training_dataset")
                or source.get("kind")
                or "deploy/model_assets.manifest.json"
            ),
            local_path=local_path,
            fingerprint={**fingerprint, "exists": fingerprint.get("exists")},
            runtime_dependency=True,
            license_status=str(license_info.get("license_status")),
            access_level="local_only",
            release_eligibility=release_eligibility,
            release_eligible=False,
            evidence_refs=list(extra["input_evidence"]),
            license_subject_id=model_id,
            extra=extra,
        )
        assets.append(record)
        by_id[model_id] = record

    # Official MatCurvs weights are deliberately absent from the public code tree.
    for item in manifest.get("not_bundled") or []:
        if not isinstance(item, Mapping):
            continue
        model_id = str(item.get("id") or "")
        record = _make_asset_record(
            asset_id=f"model:{model_id}",
            asset_type="model",
            name=str(item.get("role") or model_id),
            version="not-bundled",
            source="MatCurvs official artifact (not present in public source repository)",
            local_path=None,
            fingerprint={
                "exists": False,
                "size": None,
                "sha256": None,
                "tree_sha256": None,
                "digest_scope": None,
                "file_count": None,
                "fingerprint_status": "missing",
            },
            runtime_dependency=True,
            license_status="pending_source_and_license",
            access_level="local_only",
            release_eligibility="missing",
            release_eligible=False,
            evidence_refs=list(input_refs.get("manifest", [])),
            license_subject_id=model_id,
            extra={
                "model_id": model_id,
                "profiles": ["official_matcurvs_reproduction"],
                "expected_artifact": item.get("artifact"),
                "expected_sha256": item.get("sha256"),
                "availability_note": item.get("availability"),
                "manifest_registered": False,
                "path_contract_satisfied": False,
                "approved_digest_verified": False,
                "technical_gate_failures": ["asset_not_bundled"],
            },
        )
        assets.append(record)
        by_id[model_id] = record

    # PaddleOCR runtime cache weights are license-bearing model assets even
    # though they are not yet written into deploy/model_assets.manifest.json.
    paddle_component = (component_report.get("components") or {}).get("paddleocr") or {}
    paddle_weights = paddle_component.get("weights") or []
    for index, weight in enumerate(paddle_weights, start=1):
        if not isinstance(weight, Mapping):
            continue
        model_name = str(weight.get("model") or f"paddleocr-model-{index}")
        slug = re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")
        model_id = f"paddleocr-{slug}"
        cache_path = str(weight.get("weight_path") or "")
        # The component audit fingerprints the configured cache.  The path is
        # retained as an external runtime target, and the project-copy digest
        # is referenced from WP6.4.5 evidence.
        sha = weight.get("weight_sha256")
        record = _make_asset_record(
            asset_id=f"model:{model_id}",
            asset_type="model",
            name=f"PaddleOCR {model_name} ({weight.get('role')})",
            version=f"sha256:{sha}" if sha else "missing",
            source="PaddleOCR/PaddleX configured runtime cache",
            local_path=cache_path or None,
            fingerprint={
                "exists": bool(sha),
                "size": weight.get("weight_size_bytes"),
                "sha256": sha,
                "tree_sha256": None,
                "digest_scope": "file_sha256" if sha else None,
                "file_count": 1 if sha else None,
                "fingerprint_status": "verified" if sha else "missing",
            },
            runtime_dependency=True,
            license_status="pending_review_unregistered_cache",
            access_level="local_only",
            release_eligibility="requires_authorization",
            release_eligible=False,
            evidence_refs=list(input_refs.get("component", [])),
            license_subject_id=model_id,
            extra={
                "model_id": model_id,
                "profiles": ["axis_ocr_runtime"],
                "role": weight.get("role"),
                "weight_path": cache_path or None,
                "config_path": weight.get("config_path"),
                "config_sha256": weight.get("config_sha256"),
                "manifest_registered": False,
                "path_contract_satisfied": False,
                "approved_digest_verified": False,
                "technical_gate_failures": [
                    "runtime_cache_not_registered_in_manifest",
                    "license_evidence_not_approved",
                ],
            },
        )
        assets.append(record)
        by_id[model_id] = record
    return assets, by_id


def _candidate_asset_to_fingerprint(
    root: Path,
    candidate: Mapping[str, Any],
    *,
    git_state: Mapping[str, Any],
    agent_python: Path | None,
    environment_snapshot: Mapping[str, Any] | None,
) -> dict[str, Any]:
    path_text = candidate.get("path")
    if path_text == ".":
        digest = _canonical_json_sha256(
            {
                "git_head": git_state.get("head"),
                "branch": git_state.get("branch"),
                "status_sha256": git_state.get("status_sha256"),
            }
        )
        return {
            "exists": True,
            "kind": "workspace",
            "size": None,
            "sha256": digest,
            "tree_sha256": None,
            "digest_scope": "worktree_state_digest",
            "file_count": None,
            "fingerprint_status": "verified" if git_state.get("available") else "blocked",
        }
    if not path_text:
        if candidate.get("asset_id") == "runtime:python" and agent_python is not None:
            return _fingerprint_path(agent_python)
        if isinstance(environment_snapshot, Mapping):
            relevant = environment_snapshot.get("environments") or environment_snapshot
            return {
                "exists": True,
                "kind": "runtime_metadata",
                "size": None,
                "sha256": _canonical_json_sha256(relevant),
                "tree_sha256": None,
                "digest_scope": "runtime_snapshot_digest",
                "file_count": None,
                "fingerprint_status": "verified",
            }
        return {
            "exists": False,
            "kind": "missing",
            "size": None,
            "sha256": None,
            "tree_sha256": None,
            "digest_scope": None,
            "file_count": None,
            "fingerprint_status": "missing",
        }
    path = Path(str(path_text))
    resolved = path if path.is_absolute() else root / path
    return _fingerprint_path(resolved)


def _build_unified_inventory(
    root: Path,
    *,
    manifest: Mapping[str, Any],
    candidate_inventory: Mapping[str, Any],
    data_matrix: Mapping[str, Any],
    component_report: Mapping[str, Any],
    component_paths: Mapping[str, str | None],
    environment_snapshot: Mapping[str, Any] | None,
    lock_audit: Mapping[str, Any] | None,
    git_state: Mapping[str, Any],
    agent_python: Path | None,
    input_refs: Mapping[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    data_sources = {
        str(item.get("dataset_id")): item
        for item in (data_matrix.get("sources") or [])
        if isinstance(item, Mapping) and item.get("dataset_id")
    }
    model_assets, model_by_id = _build_model_assets(
        root, manifest, component_report, input_refs
    )
    assets_by_id: dict[str, dict[str, Any]] = {asset["asset_id"]: asset for asset in model_assets}

    # Keep the existing release candidate inventory as the historical candidate
    # backbone, but recompute every accessible path digest and skip model rows
    # duplicated by the detailed model builder above.
    for candidate in candidate_inventory.get("assets") or []:
        if not isinstance(candidate, Mapping):
            continue
        asset_id = str(candidate.get("asset_id") or "")
        if not asset_id or asset_id in assets_by_id or asset_id.startswith("model:"):
            continue
        asset_type = str(candidate.get("asset_type") or "artifact")
        path_text = candidate.get("path")
        fingerprint = _candidate_asset_to_fingerprint(
            root,
            candidate,
            git_state=git_state,
            agent_python=agent_python,
            environment_snapshot=environment_snapshot,
        )
        license_subject = _license_subject_for_asset(asset_id, asset_type, path_text)
        if asset_type == "data":
            access_level = _access_level_for_asset(asset_id, data_sources)
            license_status = "data_source_rights_pending_production_approval"
            eligibility = "requires_authorization" if fingerprint["exists"] else "missing"
        elif asset_type in {"data_manifest", "dataset_control", "governance_manifest"}:
            access_level = "local_only"
            license_status = "mixed_source_rights_or_repository_license"
            eligibility = "partially_verified"
        elif asset_type in {"source_snapshot", "runtime_configuration", "dependency_manifest", "service"}:
            access_level = "local_only"
            license_status = "repository_license"
            eligibility = "partially_verified" if fingerprint["exists"] else "missing"
        elif asset_type == "runtime":
            access_level = "local_only"
            license_status = "runtime_environment_not_assessed"
            eligibility = "partially_verified" if fingerprint["exists"] else "blocked"
        elif asset_type == "verification_evidence":
            access_level = "local_only"
            license_status = "repository_generated_evidence"
            eligibility = "partially_verified" if fingerprint["exists"] else "missing"
        else:
            access_level = "local_only"
            license_status = "not_assessed"
            eligibility = "partially_verified" if fingerprint["exists"] else "missing"
        evidence: list[dict[str, Any] | str] = []
        reference = candidate.get("evidence_reference")
        if reference:
            evidence.append(str(reference))
        extra = {
            "candidate_verification_status": candidate.get("verification_status"),
            "required_for_release": candidate.get("required_for_release"),
            "candidate_path": path_text,
            "external_reference": candidate.get("external_reference"),
        }
        if asset_id == "source:workspace":
            extra.update(
                {
                    "git_head": git_state.get("head"),
                    "git_branch": git_state.get("branch"),
                    "worktree_clean": git_state.get("worktree_clean"),
                    "status_sha256": git_state.get("status_sha256"),
                }
            )
        record = _make_asset_record(
            asset_id=asset_id,
            asset_type=asset_type,
            name=str(candidate.get("asset_id") or asset_id),
            version=str(candidate.get("version") or "unknown"),
            source=str(candidate.get("source") or "release_candidate_inventory"),
            local_path=str(path_text) if path_text is not None else None,
            fingerprint=fingerprint,
            runtime_dependency=bool(candidate.get("required_for_release")),
            license_status=license_status,
            access_level=access_level,
            release_eligibility=eligibility,
            release_eligible=False,
            evidence_refs=evidence,
            license_subject_id=license_subject,
            extra=extra,
        )
        assets_by_id[asset_id] = record

    # Runtime component records are deliberately separate from model weights so
    # binaries, source trees and dynamic libraries have independent fingerprints.
    components = component_report.get("components") or {}
    matcurvs = components.get("matcurvs_matdeplot") or {}
    plottracer = components.get("plottracer") or {}
    llama = components.get("llama_server") or {}

    matcurvs_source = component_paths.get("matcurvs_repo")
    if matcurvs_source:
        source_path = Path(matcurvs_source)
        source_fp = (
            _fingerprint_path(
                source_path,
                tree_excluded_dir_names=(".git", "datasets", "__pycache__"),
                tree_excluded_suffixes=(".pyc",),
                tree_excluded_relpaths=(
                    "training/foreground/engine.py",
                    "training/foreground/train.py",
                ),
            )
            if source_path.exists()
            else _fingerprint_path(source_path)
        )
        commit = ((matcurvs.get("git") or {}).get("head") or matcurvs.get("expected_commit"))
        assets_by_id["runtime:matcurvs-source"] = _make_asset_record(
            asset_id="runtime:matcurvs-source",
            asset_type="runtime_source",
            name="MatCurvs / MatDeplot runtime source tree",
            version=str(commit or "unknown"),
            source="https://github.com/yinliang420/matcurvs",
            local_path=source_path.as_posix(),
            fingerprint=source_fp,
            runtime_dependency=True,
            license_status="recognized_license_notice_bundled",
            access_level="local_only",
            release_eligibility="partially_verified",
            release_eligible=False,
            evidence_refs=list(input_refs.get("component", [])),
            license_subject_id="component:matcurvs",
            extra={
                "observed_checkout_head": (matcurvs.get("git") or {}).get("head"),
                "observed_checkout_worktree_clean": (matcurvs.get("git") or {}).get("worktree_clean"),
                "runtime_patch_path": MATCURVS_PATCH_REL.as_posix(),
                "runtime_input_materialization": matcurvs.get("runtime_source_materialization"),
                "training_and_local_data_excluded": (matcurvs.get("pinning_checks") or {}).get(
                    "training_and_local_data_excluded"
                ),
            },
        )

    patch_path = root / MATCURVS_PATCH_REL
    assets_by_id["runtime:matcurvs-runtime-patch"] = _make_asset_record(
        asset_id="runtime:matcurvs-runtime-patch",
        asset_type="runtime_patch",
        name="MatDeplot detector device runtime patch",
        version="runtime-patch-v1",
        source="project runtime patch",
        local_path=MATCURVS_PATCH_REL.as_posix(),
        fingerprint=_fingerprint_path(patch_path),
        runtime_dependency=True,
        license_status="repository_license",
        access_level="local_only",
        release_eligibility="partially_verified" if patch_path.is_file() else "missing",
        release_eligible=False,
        evidence_refs=list(input_refs.get("component", [])),
        license_subject_id="component:matcurvs",
    )

    plottracer_source = component_paths.get("plottracer_source")
    if plottracer_source:
        source_path = Path(plottracer_source)
        source_fp = _fingerprint_path(source_path)
        tree_info = ((plottracer.get("source_snapshot") or {}).get("tree") or {})
        if tree_info.get("sha256"):
            source_fp.update(
                {
                    "exists": True,
                    "kind": "directory",
                    "size": tree_info.get("total_bytes"),
                    "tree_sha256": tree_info.get("sha256"),
                    "digest_scope": "directory_tree_sha256",
                    "file_count": tree_info.get("file_count"),
                    "fingerprint_status": "verified",
                }
            )
        assets_by_id["runtime:plottracer-source"] = _make_asset_record(
            asset_id="runtime:plottracer-source",
            asset_type="runtime_source",
            name="Plottracer source snapshot",
            version=str(plottracer.get("version") or "unknown"),
            source=str(plottracer.get("source_repository") or "https://github.com/SMTG-Bham/plottracer"),
            local_path=source_path.as_posix(),
            fingerprint=source_fp,
            runtime_dependency=True,
            license_status="recognized_license_notice_bundled",
            access_level="local_only",
            release_eligibility="partially_verified",
            release_eligible=False,
            evidence_refs=list(input_refs.get("component", [])),
            license_subject_id="component:plottracer",
            extra={
                "source_commit": plottracer.get("source_commit"),
                "git_metadata_present": (plottracer.get("source_snapshot") or {}).get(
                    "git_metadata_present"
                ),
            },
        )

    rapidocr_root = _rapidocr_package_root(
        Path(component_paths["plottracer_python"])
        if component_paths.get("plottracer_python")
        else None
    )
    for artifact in plottracer.get("rapidocr_artifacts") or []:
        if not isinstance(artifact, Mapping):
            continue
        kind = str(artifact.get("kind") or "artifact")
        name = str(artifact.get("name") or "")
        basename = Path(name).name
        slug = re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")
        asset_id = (
            f"runtime:rapidocr-weight-{slug}"
            if kind == "model_weight"
            else f"runtime:rapidocr-config-{slug}"
        )
        artifact_path = rapidocr_root / name if rapidocr_root else None
        actual_exists = bool(artifact_path and artifact_path.is_file())
        fingerprint = {
            "exists": actual_exists,
            "size": artifact.get("size_bytes") if actual_exists else None,
            "sha256": artifact.get("sha256") if actual_exists else None,
            "tree_sha256": None,
            "digest_scope": "file_sha256" if actual_exists else None,
            "file_count": 1 if actual_exists else None,
            "fingerprint_status": "verified" if actual_exists else "missing",
        }
        assets_by_id[asset_id] = _make_asset_record(
            asset_id=asset_id,
            asset_type="runtime_weight" if kind == "model_weight" else "runtime_configuration",
            name=basename,
            version=f"sha256:{artifact.get('sha256')}" if artifact.get("sha256") else "unknown",
            source="Plottracer RapidOCR runtime package",
            local_path=artifact_path.as_posix() if artifact_path else None,
            fingerprint=fingerprint,
            runtime_dependency=True,
            license_status="pending_review_runtime_weight",
            access_level="local_only",
            release_eligibility="requires_authorization" if actual_exists else "missing",
            release_eligible=False,
            evidence_refs=list(input_refs.get("component", [])),
            license_subject_id="component:rapidocr",
            extra={"reported_name": name, "rapidocr_version": (plottracer.get("packages") or {}).get("rapidocr")},
        )

    llama_binary = component_paths.get("llama_binary")
    if llama_binary:
        binary_path = Path(llama_binary)
        assets_by_id["runtime:llama-server-binary"] = _make_asset_record(
            asset_id="runtime:llama-server-binary",
            asset_type="runtime_binary",
            name="llama-server executable",
            version=str(
                ((llama.get("version_probe") or {}).get("version"))
                or llama.get("expected_version")
                or "unknown"
            ),
            source="https://github.com/ggml-org/llama.cpp",
            local_path=binary_path.as_posix(),
            fingerprint=_fingerprint_path(binary_path),
            runtime_dependency=True,
            license_status="recognized_license_notice_bundle_incomplete",
            access_level="local_only",
            release_eligibility="partially_verified",
            release_eligible=False,
            evidence_refs=list(input_refs.get("component", [])),
            license_subject_id="component:llama-server",
            extra={
                "build": (llama.get("version_probe") or {}).get("build"),
                "source_commit": (llama.get("source") or {}).get("head"),
                "build_options_sha256": llama.get("build_options_sha256"),
                "system_dependencies": llama.get("system_dependencies") or [],
            },
        )
        for library in llama.get("shared_libraries") or []:
            if not isinstance(library, Mapping):
                continue
            name = str(library.get("resolved_name") or "unknown-library.so")
            library_path = binary_path.parent / name
            fingerprint = _fingerprint_path(library_path)
            if not fingerprint["exists"] and library.get("sha256"):
                fingerprint = {
                    "exists": True,
                    "size": library.get("size_bytes"),
                    "sha256": library.get("sha256"),
                    "tree_sha256": None,
                    "digest_scope": "file_sha256",
                    "file_count": 1,
                    "fingerprint_status": "verified",
                    "kind": "file",
                }
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
            assets_by_id[f"runtime:llama-lib-{slug}"] = _make_asset_record(
                asset_id=f"runtime:llama-lib-{slug}",
                asset_type="runtime_shared_library",
                name=name,
                version=str(library.get("sha256") or "unknown"),
                source="llama-server build output",
                local_path=library_path.as_posix(),
                fingerprint=fingerprint,
                runtime_dependency=True,
                license_status="recognized_license_notice_bundle_incomplete",
                access_level="local_only",
                release_eligibility="partially_verified" if fingerprint["exists"] else "missing",
                release_eligible=False,
                evidence_refs=list(input_refs.get("component", [])),
                license_subject_id="component:llama-server",
                extra={"soname": library.get("soname"), "scope": library.get("scope")},
            )

    # Code trees, scripts, configuration and release-critical documentation.
    for asset_id, relative_root, description in CODE_TREE_SPECS:
        path = root / relative_root
        fingerprint = (
            _fingerprint_path(
                path,
                tree_excluded_dir_names=TREE_EXCLUDED_DIRS,
                tree_excluded_suffixes=TREE_EXCLUDED_SUFFIXES,
            )
            if path.exists()
            else _fingerprint_path(path)
        )
        assets_by_id[asset_id] = _make_asset_record(
            asset_id=asset_id,
            asset_type="source_code",
            name=description,
            version=(
                f"tree:{fingerprint.get('tree_sha256')}"
                if fingerprint.get("tree_sha256")
                else "missing"
            ),
            source="repository source tree",
            local_path=relative_root.as_posix(),
            fingerprint=fingerprint,
            runtime_dependency=True,
            license_status="repository_license",
            access_level="local_only",
            release_eligibility="partially_verified" if fingerprint["exists"] else "missing",
            release_eligible=False,
            evidence_refs=[PROJECT_LICENSE_REL.as_posix()],
            license_subject_id="repository:mat-ai",
            extra={
                "tree_exclusion_rule": {
                    "excluded_directories": sorted(TREE_EXCLUDED_DIRS),
                    "excluded_suffixes": list(TREE_EXCLUDED_SUFFIXES),
                }
            },
        )

    for relative in SCRIPT_ASSETS:
        path = root / relative
        assets_by_id[f"script:{relative.as_posix()}"] = _make_asset_record(
            asset_id=f"script:{relative.as_posix()}",
            asset_type="runtime_script",
            name=relative.name,
            version=f"sha256:{_sha256_file(path)[:16]}" if path.is_file() else "missing",
            source="repository scripts",
            local_path=relative.as_posix(),
            fingerprint=_fingerprint_path(path),
            runtime_dependency=True,
            license_status="repository_license",
            access_level="local_only",
            release_eligibility="partially_verified" if path.is_file() else "missing",
            release_eligible=False,
            evidence_refs=[PROJECT_LICENSE_REL.as_posix()],
            license_subject_id="repository:mat-ai",
        )

    for relative in CONFIG_ASSETS:
        path = root / relative
        assets_by_id[f"config:{relative.as_posix()}"] = _make_asset_record(
            asset_id=f"config:{relative.as_posix()}",
            asset_type="runtime_configuration",
            name=relative.name if relative.name != "config.json" else "Local runtime configuration (values not recorded)",
            version=f"sha256:{_sha256_file(path)[:16]}" if path.is_file() else "missing",
            source="repository or local runtime configuration",
            local_path=relative.as_posix(),
            fingerprint=_fingerprint_path(path),
            runtime_dependency=True,
            license_status="repository_license" if relative.name != "config.json" else "local_runtime_configuration",
            access_level="local_only",
            release_eligibility="partially_verified" if path.is_file() else "missing",
            release_eligible=False,
            evidence_refs=[PROJECT_LICENSE_REL.as_posix()],
            license_subject_id="repository:mat-ai",
            extra={"values_recorded": False},
        )

    for relative in DOC_ASSETS:
        path = root / relative
        assets_by_id[f"doc:{relative.as_posix()}"] = _make_asset_record(
            asset_id=f"doc:{relative.as_posix()}",
            asset_type="documentation",
            name=relative.name,
            version=f"sha256:{_sha256_file(path)[:16]}" if path.is_file() else "missing",
            source="repository documentation",
            local_path=relative.as_posix(),
            fingerprint=_fingerprint_path(path),
            runtime_dependency=relative.name in {"README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"},
            license_status="repository_license" if relative != THIRD_PARTY_NOTICES_REL else "third_party_notice_summary",
            access_level="local_only",
            release_eligibility="partially_verified" if path.is_file() else "missing",
            release_eligible=False,
            evidence_refs=[PROJECT_LICENSE_REL.as_posix()],
            license_subject_id="repository:mat-ai",
        )

    # Python dependency locks are explicit runtime release assets.
    lock_reports = (lock_audit or {}).get("locks") or {}
    for profile, relative in LOCK_RELS.items():
        path = root / relative
        lock_detail = lock_reports.get(profile) or {}
        assets_by_id[f"dependency-lock:{profile}"] = _make_asset_record(
            asset_id=f"dependency-lock:{profile}",
            asset_type="dependency_lock",
            name=relative.name,
            version=f"sha256:{_sha256_file(path)[:16]}" if path.is_file() else "missing",
            source="deploy requirements lock",
            local_path=relative.as_posix(),
            fingerprint=_fingerprint_path(path),
            runtime_dependency=True,
            license_status="repository_generated_dependency_lock",
            access_level="local_only",
            release_eligibility="partially_verified" if path.is_file() else "missing",
            release_eligible=False,
            evidence_refs=list(input_refs.get("lock_audit", [])),
            license_subject_id="component:agent-runtime",
            extra={
                "profile": profile,
                "package_count": lock_detail.get("package_count"),
                "hash_count": lock_detail.get("hash_count"),
                "all_exact": lock_detail.get("all_exact"),
                "all_hashed": lock_detail.get("all_hashed"),
            },
        )

    assets = sorted(assets_by_id.values(), key=lambda item: item["asset_id"])
    return assets, {asset["asset_id"]: asset for asset in assets}, data_sources


def _license_evidence_refs(root: Path, paths: Sequence[Path]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for path in paths:
        if path.is_file():
            result.append(
                {
                    "path": path.resolve().as_posix()
                    if not _is_inside(path, root)
                    else _project_relative(root, path.resolve()),
                    "sha256": _sha256_file(path),
                    "bytes": path.stat().st_size,
                    "exists": True,
                }
            )
        else:
            result.append({"path": str(path), "sha256": None, "bytes": None, "exists": False})
    return result


def _permission_row(
    *,
    license_terms: str,
    project_authorization: str,
    conditions: Sequence[str] = (),
) -> dict[str, Any]:
    effective = "blocked" if license_terms in {"blocked", "unknown"} else "requires_authorization"
    if license_terms == "not_applicable":
        effective = "not_applicable"
    if project_authorization == "allowed":
        effective = "allowed_with_conditions" if conditions else "allowed"
    return {
        "license_terms": license_terms,
        "project_authorization": project_authorization,
        "effective_decision": effective,
        "conditions": list(conditions),
    }


def _data_permission_row(source: Mapping[str, Any], key: str) -> dict[str, Any]:
    usage = source.get("usage_rights") if isinstance(source.get("usage_rights"), Mapping) else {}
    level = source.get("highest_approved_level") or "local_only"
    return {
        "license_terms": str(usage.get(key) or "pending_review"),
        "project_authorization": "allowed" if key == "download_allowed" and level == "local_only" else "pending_or_blocked",
        "effective_decision": "allowed_local_audit_only" if level == "local_only" else "blocked",
        "highest_approved_level": level,
    }


def _build_license_matrix(
    root: Path,
    *,
    manifest: Mapping[str, Any],
    model_assets: Mapping[str, Mapping[str, Any]],
    data_sources: Mapping[str, Mapping[str, Any]],
    component_paths: Mapping[str, str | None],
    component_report: Mapping[str, Any],
    distribution_metadata: Mapping[str, dict[str, Any]],
    input_refs: Mapping[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    subjects: list[dict[str, Any]] = []
    repo_license = root / PROJECT_LICENSE_REL
    notices = root / THIRD_PARTY_NOTICES_REL
    notices_text = _safe_text_preview(notices).lower() if notices.is_file() else ""
    notice_coverage = {
        "project_license": repo_license.is_file(),
        "third_party_notices_file": notices.is_file(),
        "mentions_matcurvs": "matcurvs" in notices_text,
        "mentions_paddleocr": "paddleocr" in notices_text,
        "mentions_rapidocr": "rapidocr" in notices_text,
        "mentions_plottracer": "plottracer" in notices_text,
        "mentions_llama_server": "llama-server" in notices_text or "llama.cpp" in notices_text,
        "mentions_lgpl": "lgpl" in notices_text,
        "mentions_mit": "mit license" in notices_text or "mit" in notices_text,
        "release_notice_bundle_complete": False,
    }
    subjects.append(
        {
            "subject_id": "repository:mat-ai",
            "subject_type": "repository_code",
            "name": "Mat-AI repository code, configuration and generated evidence",
            "version": "candidate_worktree",
            "license_name": "Apache License 2.0",
            "spdx": "Apache-2.0",
            "license_source": "repository LICENSE",
            "local_evidence": _license_evidence_refs(root, [repo_license, notices]),
            "notice_status": "third_party_bundle_incomplete",
            "copyright_status": "project_authors_and_retained_third_party_notices",
            "permissions": {
                "internal_research": _permission_row(
                    license_terms="allowed_with_conditions",
                    project_authorization="requires_release_approval",
                    conditions=["保留 LICENSE", "按需保留第三方声明"],
                ),
                "training_fine_tuning": _permission_row(
                    license_terms="not_applicable",
                    project_authorization="not_applicable",
                ),
                "internal_production": _permission_row(
                    license_terms="allowed_with_conditions",
                    project_authorization="requires_release_approval",
                    conditions=["保留 LICENSE 与第三方声明", "完成发布门禁"],
                ),
                "external_service_exposure": _permission_row(
                    license_terms="allowed_with_conditions",
                    project_authorization="requires_release_approval",
                    conditions=["完成数据与模型授权", "附带第三方许可证文本"],
                ),
                "redistribution": _permission_row(
                    license_terms="allowed_with_conditions",
                    project_authorization="requires_release_approval",
                    conditions=["保留 Apache-2.0 LICENSE", "附带完整第三方声明"],
                ),
            },
            "access_level": "local_only",
            "license_status": "recognized_pending_release_governance",
            "release_eligible": False,
            "decision": "requires_authorization",
            "blocker_codes": ["formal_release_manifest_missing", "third_party_notice_bundle_incomplete"],
            "evidence_refs": list(input_refs.get("manifest", [])),
        }
    )

    # Runtime/component licenses.  Source-code licenses do not automatically
    # approve weights, model cards, data or redistribution.
    matcurvs_source = Path(component_paths["matcurvs_repo"]) if component_paths.get("matcurvs_repo") else None
    plottracer_source = Path(component_paths["plottracer_source"]) if component_paths.get("plottracer_source") else None
    llama_source = Path(component_paths["llama_source"]) if component_paths.get("llama_source") else None
    component_specs = (
        (
            "component:matcurvs",
            "MatCurvs / MatDeplot source",
            "MIT",
            [matcurvs_source / "LICENSE"] if matcurvs_source else [],
            "recognized_mit_notice_partial",
        ),
        (
            "component:paddleocr",
            "PaddleOCR runtime code",
            "Apache-2.0",
            [Path(distribution_metadata["paddleocr"]["metadata_path"])]
            if distribution_metadata.get("paddleocr", {}).get("metadata_path")
            else [],
            "recognized_metadata_notice_partial",
        ),
        (
            "component:plottracer",
            "Plottracer source",
            "LGPL-3.0-or-later",
            [plottracer_source / "LICENSE", plottracer_source / "COPYING"]
            if plottracer_source
            else [],
            "recognized_lgpl_notice_missing",
        ),
        (
            "component:rapidocr",
            "RapidOCR runtime and bundled OCR weights",
            "Apache-2.0 (code); weights pending review",
            [Path(distribution_metadata["rapidocr"]["metadata_path"])]
            if distribution_metadata.get("rapidocr", {}).get("metadata_path")
            else [],
            "recognized_code_license_weights_pending",
        ),
        (
            "component:llama-server",
            "llama-server source and build outputs",
            "MIT (primary); bundled dependencies pending notice review",
            [llama_source / "LICENSE", llama_source / "licenses" / "LICENSE-jsonhpp"]
            if llama_source
            else [],
            "recognized_mit_notice_bundle_incomplete",
        ),
        (
            "component:agent-runtime",
            "Agent Python dependency environment",
            "Per installed distribution; not individually approved",
            [root / "deploy/requirements-agent-cu124.lock.txt"],
            "not_individually_audited",
        ),
    )
    for subject_id, name, spdx, evidence_paths, notice_status in component_specs:
        license_known = bool(evidence_paths) and any(path.is_file() for path in evidence_paths)
        subjects.append(
            {
                "subject_id": subject_id,
                "subject_type": "runtime_component",
                "name": name,
                "version": "pinned_by_wp6_4_5",
                "license_name": spdx,
                "spdx": spdx,
                "license_source": "local source or installed package metadata",
                "local_evidence": _license_evidence_refs(root, evidence_paths),
                "notice_status": notice_status,
                "copyright_status": "retain_upstream_copyright_and_license_text",
                "permissions": {
                    "internal_research": _permission_row(
                        license_terms="allowed_with_conditions" if license_known else "unknown",
                        project_authorization="requires_release_approval",
                        conditions=["保留上游许可证与版权声明"],
                    ),
                    "training_fine_tuning": _permission_row(
                        license_terms="not_assessed",
                        project_authorization="requires_release_approval",
                    ),
                    "internal_production": _permission_row(
                        license_terms="allowed_with_conditions" if license_known else "unknown",
                        project_authorization="requires_release_approval",
                        conditions=["附带许可证文本", "完成第三方声明打包"],
                    ),
                    "external_service_exposure": _permission_row(
                        license_terms="allowed_with_conditions" if license_known else "unknown",
                        project_authorization="requires_release_approval",
                        conditions=["公开服务前完成再分发与声明审查"],
                    ),
                    "redistribution": _permission_row(
                        license_terms="allowed_with_conditions" if license_known else "unknown",
                        project_authorization="requires_release_approval",
                        conditions=(
                            ["LGPL 提供对应源码与再链接条件"]
                            if subject_id == "component:plottracer"
                            else ["保留上游 LICENSE/NOTICE 与版本信息"]
                        ),
                    ),
                },
                "access_level": "local_only",
                "license_status": "recognized_pending_project_approval" if license_known else "pending_review",
                "release_eligible": False,
                "decision": "requires_authorization",
                "blocker_codes": ["third_party_notice_bundle_incomplete", "formal_release_manifest_missing"],
                "evidence_refs": list(input_refs.get("component", [])),
            }
        )

    # Every manifest/not-bundled/OCR-cache model gets one explicit row.
    manifest_by_id = {
        str(item.get("id")): item
        for item in (manifest.get("assets") or [])
        if isinstance(item, Mapping)
    }
    for model_id, asset in sorted(model_assets.items()):
        if not model_id.startswith("model:"):
            continue
        bare_id = model_id[6:]
        raw = manifest_by_id.get(bare_id) or {}
        license_info = (
            asset.get("license") if isinstance(asset.get("license"), Mapping) else {}
        )
        evidence_paths = [
            Path(item["path"])
            for item in license_info.get("license_evidence") or []
            if isinstance(item, Mapping) and item.get("path")
        ]
        evidence = license_info.get("license_evidence") or []
        presence = "missing" if not asset.get("existence") else "present"
        recognized = bool(license_info.get("recognized_spdx"))
        subject_license_status = (
            "missing_asset_license_pending"
            if presence == "missing"
            else "recognized_pending_project_approval"
            if recognized
            else "pending_review"
        )
        subjects.append(
            {
                "subject_id": bare_id,
                "subject_type": "model_asset",
                "name": asset.get("name"),
                "version": asset.get("version"),
                "presence_status": presence,
                "license_name": license_info.get("recognized_spdx")
                or license_info.get("declared_spdx")
                or "UNVERIFIED",
                "spdx": license_info.get("recognized_spdx")
                or license_info.get("declared_spdx")
                or "UNVERIFIED",
                "license_source": raw.get("source", {}).get("repository")
                if isinstance(raw.get("source"), Mapping)
                else None,
                "local_evidence": evidence,
                "notice_status": "missing_asset"
                if presence == "missing"
                else "not_release_ready",
                "copyright_status": "pending_review",
                "permissions": {
                    "internal_research": _permission_row(
                        license_terms="allowed_with_conditions" if recognized else "unknown",
                        project_authorization="requires_release_approval",
                    ),
                    "training_fine_tuning": _permission_row(
                        license_terms="not_assessed",
                        project_authorization="requires_release_approval",
                    ),
                    "internal_production": _permission_row(
                        license_terms="allowed_with_conditions" if recognized else "unknown",
                        project_authorization="requires_release_approval",
                    ),
                    "external_service_exposure": _permission_row(
                        license_terms="unknown" if presence == "missing" else "allowed_with_conditions" if recognized else "unknown",
                        project_authorization="requires_release_approval",
                    ),
                    "redistribution": _permission_row(
                        license_terms="unknown" if presence == "missing" else "allowed_with_conditions" if recognized else "unknown",
                        project_authorization="requires_release_approval",
                    ),
                },
                "access_level": "local_only",
                "license_status": subject_license_status,
                "license_verified": False,
                "release_eligible": False,
                "decision": "missing" if presence == "missing" else "requires_authorization",
                "blocker_codes": asset.get("technical_gate_failures") or ["license_evidence_not_approved"],
                "evidence_refs": list(input_refs.get("models", [])),
            }
        )

    # Dataset/source permissions come from WP5 and remain fail-closed.
    for source_id, source in sorted(data_sources.items()):
        license_info = source.get("license") if isinstance(source.get("license"), Mapping) else {}
        rights = source.get("usage_rights") if isinstance(source.get("usage_rights"), Mapping) else {}
        access_level = str(source.get("highest_approved_level") or "local_only")
        subjects.append(
            {
                "subject_id": f"dataset:{source_id.replace('_', '-')}",
                "subject_type": "external_dataset",
                "name": source.get("dataset_name") or source_id,
                "version": source.get("version"),
                "license_name": license_info.get("license_status") or "pending_review",
                "spdx": license_info.get("summary") or "pending_review",
                "license_source": source.get("source_url"),
                "local_evidence": [
                    {
                        "path": item.get("path"),
                        "sha256": item.get("sha256"),
                        "exists": item.get("exists"),
                    }
                    for item in ((source.get("evidence_sources") or {}).get("input_files") or [])
                    if isinstance(item, Mapping)
                ],
                "notice_status": "citation_and_attribution_required_not_release_ready",
                "copyright_status": "upstream_rights_retained",
                "permissions": {
                    "internal_research": _data_permission_row(source, "training_allowed"),
                    "training_fine_tuning": _data_permission_row(source, "training_allowed"),
                    "internal_production": _data_permission_row(source, "redistribution"),
                    "external_service_exposure": _data_permission_row(source, "redistribution"),
                    "redistribution": _data_permission_row(source, "redistribution"),
                },
                "access_level": access_level,
                "license_status": str(license_info.get("review_status") or "pending_review"),
                "license_verified": bool(license_info.get("license_verified")),
                "release_eligible": False,
                "decision": "requires_authorization",
                "blocker_codes": [
                    "data_production_authorization_incomplete",
                    *["pending_component:" + str(item) for item in (source.get("pending_rights_components") or [])],
                ],
                "evidence_refs": list(input_refs.get("data_matrix", [])),
            }
        )

    subjects.append(
        {
            "subject_id": "dataset:matcurvs-l1",
            "subject_type": "controlled_project_dataset",
            "name": "MatCurvs L1 stage4-v1 governed dataset",
            "version": "stage4-v1",
            "license_name": "access_controlled; publication_eligible=false",
            "spdx": "NOASSERTION",
            "license_source": "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json",
            "local_evidence": _license_evidence_refs(
                root,
                [
                    root / "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json",
                    root / "data/governance/matcurvs_l1_stage4_v1/dataset_report.json",
                ],
            ),
            "notice_status": "access_controlled_not_for_release",
            "copyright_status": "upstream_and_annotator_rights_require_approval",
            "permissions": {
                "internal_research": _permission_row(
                    license_terms="allowed_with_conditions",
                    project_authorization="requires_release_approval",
                    conditions=["不得解锁或重跑 Holdout", "保持访问控制"],
                ),
                "training_fine_tuning": _permission_row(
                    license_terms="allowed_with_conditions",
                    project_authorization="requires_release_approval",
                    conditions=["仅在既有 Train/Validation 范围内"],
                ),
                "internal_production": _permission_row(
                    license_terms="blocked",
                    project_authorization="blocked",
                ),
                "external_service_exposure": _permission_row(
                    license_terms="blocked",
                    project_authorization="blocked",
                ),
                "redistribution": _permission_row(
                    license_terms="blocked",
                    project_authorization="blocked",
                ),
            },
            "access_level": "local_only",
            "license_status": "access_controlled_publication_not_eligible",
            "license_verified": False,
            "release_eligible": False,
            "decision": "blocked",
            "blocker_codes": ["dataset_publication_not_eligible", "independent_human_holdout_missing"],
            "evidence_refs": list(input_refs.get("candidate", [])),
        }
    )

    summary = {
        "subject_count": len(subjects),
        "subject_type_counts": dict(sorted(Counter(item["subject_type"] for item in subjects).items())),
        "license_status_counts": dict(sorted(Counter(item["license_status"] for item in subjects).items())),
        "approved_for_release_count": 0,
        "release_eligible_count": 0,
        "decision_counts": dict(sorted(Counter(item["decision"] for item in subjects).items())),
        "model_asset_subject_count": sum(1 for item in subjects if item["subject_type"] == "model_asset"),
        "notice_bundle_complete": False,
        "notice_coverage": notice_coverage,
    }
    return {
        "schema_version": LICENSE_SCHEMA,
        "generated_at": _utc_now(),
        "status": "blocked",
        "release_ready": False,
        "summary": summary,
        "policy": {
            "fail_closed": True,
            "unknown_license_is_not_allowed": True,
            "source_code_license_does_not_cover_weights": True,
            "service_exposure_flag_is_not_authorization_evidence": True,
            "access_levels_preserved": list(RELEASE_ACCESS_LEVELS),
        },
        "subjects": sorted(subjects, key=lambda item: item["subject_id"]),
        "inputs": input_refs.get("all", []),
    }


def _model_runtime_binding(
    *,
    model_assets: Mapping[str, Mapping[str, Any]],
    data_sources: Mapping[str, Mapping[str, Any]],
    component_report: Mapping[str, Any],
    component_paths: Mapping[str, str | None],
    distribution_metadata: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    components = component_report.get("components") or {}
    paddle = components.get("paddleocr") or {}
    plottracer = components.get("plottracer") or {}
    llama = components.get("llama_server") or {}
    model_bindings: list[dict[str, Any]] = []
    for asset_id, asset in sorted(model_assets.items()):
        bare_id = asset_id[6:]
        if asset.get("asset_type") != "model":
            continue
        runtime_components: list[str] = []
        runtime_entry = None
        config_entry = None
        if bare_id == "chat-qwen3-14b-q4-k-m":
            runtime_components = ["runtime:llama-server-binary"]
            runtime_entry = "llama-server OpenAI-compatible endpoint"
            config_entry = "config:config.json#runtime.llama_server_bin"
        elif bare_id.startswith("vision-qwen"):
            runtime_components = ["runtime:python", "dependency-lock:agent_cu124"]
            runtime_entry = "Transformers local_files_only"
            config_entry = "config:config.json#matcurvs.count_*_model"
        elif bare_id.startswith("rag-"):
            runtime_components = ["runtime:python", "dependency-lock:agent_cu124"]
            runtime_entry = "Transformers embedding/reranker"
            config_entry = "config:config.json#retrieval"
        elif bare_id in {"matcurvs-axis-yolo", "matcurvs-legend-yolo"}:
            runtime_components = ["runtime:matcurvs-source", "runtime:python"]
            runtime_entry = "MatDeplot/Ultralytics YOLO"
            config_entry = "deploy/model_assets.manifest.json"
        elif bare_id in {"project-foreground-hybrid", "project-instance-router"}:
            runtime_components = [
                "runtime:matcurvs-source",
                "runtime:matcurvs-runtime-patch",
                "runtime:python",
            ]
            runtime_entry = "MatDeplot PyTorch checkpoint"
            config_entry = "config:config.json#matcurvs"
        elif bare_id in {"evidence-fusion-ranker-v3", "curve-connection-scorer-v1"}:
            runtime_components = ["runtime:python"]
            runtime_entry = "deterministic JSON scorer"
            config_entry = "matcurvs_patch/*"
        elif bare_id in {"band-gap-rf-model", "band-gap-rf-metadata"}:
            runtime_components = ["runtime:python", "dependency-lock:agent_cu124"]
            runtime_entry = "scikit-learn RandomForest service"
            config_entry = "mcp_servers/property.py"
        elif bare_id.startswith("paddleocr-"):
            runtime_components = ["component:paddleocr"]
            runtime_entry = "PaddleOCR/PaddleX cached model"
            config_entry = "config:config.json#runtime.paddle_ocr_*"
        elif bare_id.startswith("official-matcurvs"):
            runtime_components = ["runtime:matcurvs-source"]
            runtime_entry = "Official MatCurvs checkpoint (not available)"
            config_entry = "deploy/model_assets.manifest.json#not_bundled"
        model_bindings.append(
            {
                "asset_id": asset_id,
                "model_id": bare_id,
                "model_version": asset.get("version"),
                "content_sha256": asset.get("sha256"),
                "directory_tree_sha256": asset.get("tree_sha256"),
                "fingerprint_status": asset.get("fingerprint_status"),
                "resolved_path": asset.get("local_path"),
                "resolved_path_scope": asset.get("resolved_path_scope"),
                "symlink_components": asset.get("symlink_components") or [],
                "path_contract_satisfied": bool(asset.get("path_contract_satisfied")),
                "manifest_registered": bool(asset.get("manifest_registered", False)),
                "runtime_entry": runtime_entry,
                "runtime_component_asset_ids": runtime_components,
                "configuration_entry": config_entry,
                "runtime_dependency_verified": False,
                "runtime_load_probe_performed_in_wp6_5": False,
                "binding_status": (
                    "missing"
                    if not asset.get("existence")
                    else "blocked"
                ),
                "release_binding": False,
                "reason_codes": asset.get("technical_gate_failures")
                or ["binding_not_approved"],
            }
        )

    component_bindings = [
        {
            "asset_id": "component:matcurvs",
            "source_path": component_paths.get("matcurvs_repo"),
            "version": ((components.get("matcurvs_matdeplot") or {}).get("git") or {}).get("head"),
            "runtime_entry": "matdeplot package loaded by Agent",
            "artifact_asset_ids": [
                "runtime:matcurvs-source",
                "runtime:matcurvs-runtime-patch",
            ],
            "binding_status": "partially_verified",
            "release_binding": False,
        },
        {
            "asset_id": "component:paddleocr",
            "environment": component_paths.get("paddle_python"),
            "version": paddle.get("version"),
            "runtime_entry": "PaddleOCR coordinate-axis OCR service",
            "artifact_asset_ids": [
                asset_id
                for asset_id in sorted(model_assets)
                if asset_id.startswith("model:paddleocr-")
            ],
            "cache_path": component_paths.get("paddle_cache"),
            "binding_status": "blocked",
            "release_binding": False,
        },
        {
            "asset_id": "component:plottracer",
            "source_path": component_paths.get("plottracer_source"),
            "environment": component_paths.get("plottracer_python"),
            "version": plottracer.get("version"),
            "runtime_entry": "Plottracer digitization service",
            "artifact_asset_ids": [
                "runtime:plottracer-source",
                *[
                    asset_id
                    for asset_id in sorted(model_assets)
                    if asset_id.startswith("runtime:rapidocr-")
                ],
            ],
            "binding_status": "blocked",
            "release_binding": False,
        },
        {
            "asset_id": "component:llama-server",
            "binary": component_paths.get("llama_binary"),
            "version": ((llama.get("version_probe") or {}).get("version")),
            "runtime_entry": "llama-server chat/vision HTTP endpoint",
            "artifact_asset_ids": [
                asset_id
                for asset_id in sorted(model_assets)
                if asset_id.startswith("runtime:llama-")
            ],
            "binding_status": "blocked" if not llama.get("ok", True) else "partially_verified",
            "release_binding": False,
        },
    ]
    services = [
        {
            "service_id": "agent-api",
            "entrypoint": "agent/api.py",
            "code_asset_ids": ["code:agent", "code:mcp-servers"],
            "runtime_asset_ids": [
                "runtime:python",
                "dependency-lock:agent_cu124",
                "config:config.example.json",
            ],
            "runtime_binding_status": "partially_verified",
            "release_binding": False,
        },
        {
            "service_id": "mcp-matcurvs",
            "entrypoint": "mcp_servers/matcurvs_tool.py",
            "code_asset_ids": ["code:agent", "code:mcp-servers", "code:matcurvs-patch"],
            "runtime_asset_ids": [
                "runtime:matcurvs-source",
                "runtime:matcurvs-runtime-patch",
                "runtime:plottracer-source",
                "component:paddleocr",
            ],
            "runtime_binding_status": "blocked",
            "release_binding": False,
        },
        {
            "service_id": "model-serving",
            "entrypoint": "model_services/",
            "code_asset_ids": ["code:model-services", "code:agent"],
            "runtime_asset_ids": [
                "runtime:llama-server-binary",
                "dependency-lock:agent_cu124",
            ],
            "runtime_binding_status": "blocked",
            "release_binding": False,
        },
    ]
    return {
        "schema_version": BINDING_SCHEMA,
        "generated_at": _utc_now(),
        "status": "blocked",
        "release_ready": False,
        "model_binding_count": len(model_bindings),
        "model_bindings": model_bindings,
        "component_bindings": component_bindings,
        "service_bindings": services,
        "coverage": {
            "model_assets": len(model_bindings),
            "runtime_components": len(component_bindings),
            "services": len(services),
            "data_sources": len(data_sources),
        },
        "policy": {
            "configuration_file_presence_is_not_runtime_verification": True,
            "binary_and_shared_libraries_fingerprinted_separately": True,
            "external_symlink_target_recorded": True,
            "runtime_load_probe_performed": False,
        },
    }


def _evidence_summary(
    root: Path,
    inventory_assets: Sequence[Mapping[str, Any]],
    *,
    git_state: Mapping[str, Any],
    stage8_live: Mapping[str, Any] | None,
    wp6_4_acceptance: Mapping[str, Any] | None,
    wp6_4_inventory: Mapping[str, Any] | None,
    wp6_final: Mapping[str, Any] | None,
    stages: Mapping[str, Mapping[str, Any] | None],
    input_refs: Mapping[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    evidence_files = [
        CANDIDATE_INVENTORY_REL,
        DATA_SOURCE_MATRIX_REL,
        WP6_1_REL,
        WP6_3_LICENSE_REL,
        WP6_3_ADMISSION_REL,
        WP6_4_5_ACCEPTANCE_REL,
        WP6_4_5_INVENTORY_REL,
        WP6_4_5_ASSET_REL,
        WP6_4_5_LOCK_REL,
        STAGE7_ACCEPTANCE_REL,
        STAGE8_ACCEPTANCE_REL,
        STAGE8_LIVE_MODELS_REL,
        STAGE10_ACCEPTANCE_REL,
        STAGE18_ACCEPTANCE_REL,
        STAGE19_ACCEPTANCE_REL,
        STAGE19_MODEL_REL,
        STAGE20_GIT_INVENTORY_REL,
        WP6_FINAL_ACCEPTANCE_REL,
    ]
    evidence_records = []
    for relative in evidence_files:
        if not (root / relative).is_file():
            continue
        ref = _artifact_ref(root, root / relative)
        payload, _ = _read_json(root / relative)
        trace_ids: list[str] = []
        if isinstance(payload, Mapping):
            def walk(value: Any) -> None:
                if isinstance(value, Mapping):
                    if value.get("trace_id"):
                        trace_ids.append(str(value["trace_id"]))
                    for key, nested in value.items():
                        if key == "trace_ids" and isinstance(nested, list):
                            trace_ids.extend(str(item) for item in nested)
                        else:
                            walk(nested)
                elif isinstance(value, list):
                    for item in value:
                        walk(item)

            walk(payload)
        trace_ids = sorted({item for item in trace_ids if item})
        evidence_records.append(
            {
                **ref,
                "role": "historical_acceptance_or_governance_evidence",
                "trace_ids": trace_ids[:50],
                "trace_id_count": len(trace_ids),
            }
        )

    lock_records = []
    for profile, relative in LOCK_RELS.items():
        path = root / relative
        lock_records.append(
            {
                "profile": profile,
                "path": relative.as_posix(),
                "exists": path.is_file(),
                "sha256": _sha256_file(path) if path.is_file() else None,
                "bytes": path.stat().st_size if path.is_file() else None,
            }
        )

    environment_records = []
    if isinstance(wp6_4_inventory, Mapping):
        for profile, item in sorted((wp6_4_inventory.get("environments") or {}).items()):
            if not isinstance(item, Mapping):
                continue
            environment_records.append(
                {
                    "profile": profile,
                    "available": item.get("available"),
                    "python_version": item.get("python_version"),
                    "interpreter_path": item.get("interpreter_path"),
                    "interpreter_scope": item.get("interpreter_scope"),
                    "system_site_packages_enabled": item.get("system_site_packages_enabled"),
                    "lock_file": item.get("lock_file"),
                    "runtime_closure_matches": (
                        (item.get("lock_comparison") or {}).get("runtime_closure_matches")
                    ),
                }
            )

    model_records = [
        {
            "asset_id": asset["asset_id"],
            "version": asset["version"],
            "sha256": asset.get("sha256"),
            "tree_sha256": asset.get("tree_sha256"),
            "fingerprint_status": asset.get("fingerprint_status"),
            "release_eligible": False,
        }
        for asset in inventory_assets
        if asset.get("asset_type") == "model"
    ]
    data_records = [
        {
            "asset_id": asset["asset_id"],
            "version": asset["version"],
            "sha256": asset.get("sha256"),
            "tree_sha256": asset.get("tree_sha256"),
            "access_level": asset.get("access_level"),
            "release_eligible": False,
        }
        for asset in inventory_assets
        if asset.get("asset_type") in {"data", "dataset_control"}
    ]

    live_models = []
    if isinstance(stage8_live, Mapping):
        for item in stage8_live.get("models") or []:
            if not isinstance(item, Mapping):
                continue
            asset_id = f"model:{item.get('asset_id')}"
            current = next(
                (asset for asset in inventory_assets if asset.get("asset_id") == asset_id),
                None,
            )
            expected = str(item.get("expected_sha256") or "").lower() or None
            current_sha = current.get("sha256") if current else None
            live_models.append(
                {
                    "asset_id": asset_id,
                    "historical_status": item.get("status"),
                    "inference_ok": item.get("inference_ok"),
                    "sha256_verified_in_historical_report": bool(item.get("sha256_verified")),
                    "expected_sha256": expected,
                    "current_content_sha256": current_sha,
                    "expected_digest_matches_current_content": bool(expected and current_sha and expected == current_sha),
                    "content_digest_bound_in_historical_report": bool(
                        item.get("sha256_verified") is True
                        and current_sha
                        and str(item.get("model_sha256") or "").lower() == current_sha
                    ),
                    "environment_lock_bound_in_historical_report": False,
                    "release_bound": False,
                    "trace_ids": [],
                }
            )

    historical_tests = deepcopy((wp6_final or {}).get("tests") or {})
    historical_security = deepcopy((wp6_final or {}).get("security_checks") or {})

    dimensions = {
        "code_tests": {
            "status": "partially_verified",
            "evidence": "WP6 收口记录的历史测试通过，但未绑定当前未提交工作区",
            "passed_on_current_candidate": False,
        },
        "interface_contracts": {
            "status": "partially_verified",
            "evidence": "Stage 7 记录 41/41 工具契约通过，但未绑定当前工作区",
            "passed_on_current_candidate": False,
        },
        "real_model_inference": {
            "status": "partially_verified" if live_models else "missing",
            "evidence": "Stage 8 记录 11 个模型加载和推理结果；历史报告未对全部目录权重重算 SHA-256，也未绑定当前环境锁",
            "passed_on_current_candidate": False,
        },
        "data_scientific_validity": {
            "status": "partially_verified",
            "evidence": "存在 Stage 10 指标记录，但缺少独立、已授权的人工真值 Holdout",
            "passed_on_current_candidate": False,
        },
        "license_authorization": {
            "status": "blocked",
            "evidence": "模型、权重、第三方声明与数据生产使用授权均未批准",
            "passed_on_current_candidate": False,
        },
        "release_gate": {
            "status": "blocked",
            "evidence": "WP6.4.5 状态为 partially_verified，Stage 8 三个门禁仍开放，正式 Release Manifest 不存在",
            "passed_on_current_candidate": False,
        },
    }
    return {
        "schema_version": EVIDENCE_SCHEMA,
        "generated_at": _utc_now(),
        "status": "blocked",
        "release_ready": False,
        "git": dict(git_state),
        "dependency_locks": lock_records,
        "runtime_environment": {
            "wp6_4_5_status": (wp6_4_acceptance or {}).get("status"),
            "clean_rebuild_verified": bool((wp6_4_acceptance or {}).get("clean_rebuild_verified")),
            "gpu_integrity_reverified": bool((wp6_4_acceptance or {}).get("gpu_integrity_reverified")),
            "environments": environment_records,
            "source_evidence": list(input_refs.get("environment", [])),
        },
        "model_fingerprints": model_records,
        "dataset_fingerprints": data_records,
        "historical_model_inference": {
            "source": STAGE8_LIVE_MODELS_REL.as_posix(),
            "source_status": (stage8_live or {}).get("status"),
            "all_inference_ok": (stage8_live or {}).get("all_inference_ok"),
            "models": live_models,
            "release_bound_count": 0,
            "note": "历史推理成功不等于当前候选发布绑定通过。",
        },
        "historical_test_commands": {
            "wp6_tests": historical_tests,
            "wp6_security_checks": historical_security,
        },
        "acceptance_dimensions": dimensions,
        "trace_references": [
            {
                "source": record["path"],
                "sha256": record["sha256"],
                "trace_ids": record["trace_ids"],
                "trace_id_count": record["trace_id_count"],
            }
            for record in evidence_records
            if record["trace_id_count"]
        ],
        "evidence_files": evidence_records,
        "inputs": input_refs.get("all", []),
    }


def _profile_admission(
    model_by_id: Mapping[str, Mapping[str, Any]],
    license_matrix: Mapping[str, Any],
    previous_policy: Mapping[str, Any] | None,
) -> dict[str, Any]:
    license_by_subject = {
        str(item.get("subject_id")): item
        for item in (license_matrix.get("subjects") or [])
        if isinstance(item, Mapping)
    }
    previous_by_profile = {
        str(item.get("profile")): item
        for item in ((previous_policy or {}).get("profiles") or [])
        if isinstance(item, Mapping)
    }
    scope_decisions = {
        "chat": "blocked",
        "full_demo": "blocked",
        "project_models": "blocked",
        "rag": "excluded_unavailable",
        "official_matcurvs_reproduction": "excluded_out_of_scope",
    }
    profiles: list[dict[str, Any]] = []
    for profile in RELEASE_PROFILES:
        asset_ids = [f"model:{item}" for item in PROFILE_REQUIRED_ASSETS[profile]]
        failure_ids: dict[str, list[str]] = defaultdict(list)
        required_assets = []
        for asset_id in asset_ids:
            asset = model_by_id.get(asset_id) or {}
            subject = license_by_subject.get(asset_id.removeprefix("model:")) or {}
            required_assets.append(
                {
                    "asset_id": asset_id,
                    "presence_status": "present" if asset.get("existence") else "missing",
                    "path_contract_satisfied": bool(asset.get("path_contract_satisfied")),
                    "approved_digest_verified": bool(
                        asset.get("approved_digest_verified")
                    ),
                    "license_evidence_approved": bool(subject.get("license_verified")),
                    "attribution_notice_ready": False,
                    "manifest_registered": bool(asset.get("manifest_registered")),
                }
            )
            if not asset.get("existence"):
                failure_ids["asset_present"].append(asset_id)
            if not asset.get("path_contract_satisfied"):
                failure_ids["path_contract_satisfied"].append(asset_id)
            if not asset.get("approved_digest_verified"):
                failure_ids["approved_digest_verified"].append(asset_id)
            if not subject.get("license_verified"):
                failure_ids["license_evidence_approved"].append(asset_id)
            failure_ids["attribution_notice_ready"].append(asset_id)
            if not asset.get("manifest_registered"):
                failure_ids["manifest_registered"].append(asset_id)
        previous = previous_by_profile.get(profile) or {}
        decision = scope_decisions[profile]
        profiles.append(
            {
                "profile": profile,
                "scope_decision": decision,
                "admitted": False,
                "excluded": decision.startswith("excluded_"),
                "blocked": decision == "blocked",
                "required_asset_ids": asset_ids,
                "required_assets": required_assets,
                "failed_gates": {key: value for key, value in sorted(failure_ids.items()) if value},
                "previous_decision": previous.get("current_decision"),
                "decision_changed": previous.get("current_decision") != decision,
                "allowed_claims": [],
                "denied_claims": [profile],
                "residual_blockers": [
                    key for key, value in sorted(failure_ids.items()) if value
                ],
            }
        )
    return {
        "schema_version": PROFILE_SCHEMA,
        "generated_at": _utc_now(),
        "status": "blocked",
        "release_ready": False,
        "profiles": profiles,
        "summary": {
            "profile_count": len(profiles),
            "admitted_count": 0,
            "blocked_count": sum(1 for item in profiles if item["blocked"]),
            "excluded_count": sum(1 for item in profiles if item["excluded"]),
            "changed_profile_count": sum(1 for item in profiles if item["decision_changed"]),
        },
    }


def _build_blocker_matrix(
    *,
    model_assets: Mapping[str, Mapping[str, Any]],
    profiles: Mapping[str, Any],
    license_matrix: Mapping[str, Any],
    data_sources: Mapping[str, Mapping[str, Any]],
    wp6_4_acceptance: Mapping[str, Any] | None,
    git_state: Mapping[str, Any],
) -> dict[str, Any]:
    blockers: list[dict[str, Any]] = []

    def add_blocker(
        blocker_id: str,
        *,
        title: str,
        asset_ids: Sequence[str],
        status: str,
        risk: str,
        priority: str,
        missing_evidence: Sequence[str],
        responsibility: str,
        closure: Sequence[str],
        blocks_core: bool,
        blocks_release: bool,
        mandatory_id: str | None = None,
        source_refs: Sequence[str] = (),
    ) -> None:
        blockers.append(
            {
                "blocker_id": blocker_id,
                "title": title,
                "asset_or_capability": list(asset_ids),
                "current_status": status,
                "risk_level": risk,
                "priority": priority,
                "missing_evidence": list(missing_evidence),
                "responsibility_category": responsibility,
                "closure_conditions": list(closure),
                "blocks_core_agent_platform_delivery": blocks_core,
                "blocks_formal_release": blocks_release,
                "mandatory_preserved": mandatory_id is not None,
                "mandatory_id": mandatory_id,
                "source_refs": list(source_refs),
            }
        )

    external_ids = [
        asset_id
        for asset_id, asset in sorted(model_assets.items())
        if asset.get("asset_type") == "model"
        and asset.get("symlink_components")
    ]
    fallback_ids = [
        asset_id
        for asset_id, asset in sorted(model_assets.items())
        if asset.get("asset_type") == "model"
        and asset.get("selected_path_index") not in {None, 0}
    ]
    dir_ids = [
        asset_id
        for asset_id, asset in sorted(model_assets.items())
        if asset.get("directory_digest_missing_in_manifest")
    ]
    missing_optional_ids = [
        "model:rag-qwen3-embedding-0-6b",
        "model:rag-bge-reranker-v2-m3",
    ]
    official_ids = [
        "model:official-matcurvs-foreground",
        "model:official-matcurvs-subfigure",
    ]
    paddle_ids = [
        asset_id
        for asset_id in sorted(model_assets)
        if asset_id.startswith("model:paddleocr-")
    ]
    add_blocker(
        "WP6_5-BLK-001",
        title="模型资产仍通过仓库级符号链接指向未管理外部目录",
        asset_ids=external_ids,
        status="blocked",
        risk="high",
        priority="P0",
        missing_evidence=["批准的部署模型根", "Manifest、配置与发布定位器的唯一规范路径"],
        responsibility="基础设施",
        closure=[
            "把资产部署到批准的模型存储根",
            "移除发布声明对仓库级外部符号链接的依赖",
            "重新计算并登记批准摘要",
        ],
        blocks_core=False,
        blocks_release=True,
        source_refs=["docs/release/stage20/WP6_FINAL_AUDIT.md"],
    )
    add_blocker(
        "WP6_5-BLK-002",
        title="两个项目 checkpoint 仍依赖回退路径",
        asset_ids=fallback_ids,
        status="blocked",
        risk="high",
        priority="P1",
        missing_evidence=["唯一规范路径", "首路径与运行时路径一致的证据"],
        responsibility="基础设施",
        closure=["确定唯一规范路径", "更新 Manifest 与运行时定位器", "重新核对摘要"],
        blocks_core=False,
        blocks_release=True,
        source_refs=["docs/release/stage20/WP6_FINAL_AUDIT.md"],
    )
    add_blocker(
        "WP6_5-BLK-003",
        title="目录型视觉模型的批准摘要尚未写入 Manifest",
        asset_ids=dir_ids,
        status="requires_authorization",
        risk="medium",
        priority="P1",
        missing_evidence=["经审核的目录遍历规则", "Manifest 中的批准目录树摘要"],
        responsibility="发布治理",
        closure=["固定目录摘要规则", "把批准树摘要绑定到固定 revision"],
        blocks_core=False,
        blocks_release=True,
        source_refs=["docs/release/stage20/MODEL_ASSET_AUDIT.md"],
    )
    add_blocker(
        "WP6_5-BLK-004",
        title="公开上游模型许可与商业/再分发条件未形成批准记录",
        asset_ids=[
            "model:chat-qwen3-14b-q4-k-m",
            "model:vision-qwen3-vl-4b",
            "model:vision-qwen2-5-vl-7b",
            "model:rag-qwen3-embedding-0-6b",
            "model:rag-bge-reranker-v2-m3",
        ],
        status="requires_authorization",
        risk="critical",
        priority="P0",
        missing_evidence=["固定 revision 的许可快照", "商业使用和再分发决定", "署名与 NOTICE 要求"],
        responsibility="许可",
        closure=["保存上游 fixed-revision 许可证据", "记录批准结论并绑定资产摘要"],
        blocks_core=False,
        blocks_release=True,
        source_refs=["docs/release/stage20/MODEL_ASSET_GOVERNANCE.md"],
    )
    add_blocker(
        "WP6_5-BLK-005",
        title="项目模型、checkpoint 与训练数据谱系尚未取得再分发授权",
        asset_ids=[
            "model:matcurvs-axis-yolo",
            "model:matcurvs-legend-yolo",
            "model:project-foreground-hybrid",
            "model:project-instance-router",
            "model:evidence-fusion-ranker-v3",
            "model:curve-connection-scorer-v1",
            "model:band-gap-rf-model",
            "model:band-gap-rf-metadata",
        ],
        status="requires_authorization",
        risk="high",
        priority="P1",
        missing_evidence=["backbone 与权重许可", "训练/合成数据许可谱系", "项目侧再分发条款"],
        responsibility="许可",
        closure=["补齐训练数据和 backbone 许可链", "明确 checkpoint 再分发决定"],
        blocks_core=False,
        blocks_release=True,
        source_refs=["docs/release/stage20/MODEL_ASSET_GOVERNANCE.md"],
    )
    add_blocker(
        "WP6_5-BLK-006",
        title="可选 RAG 模型缺失，rag profile 不能声明可用",
        asset_ids=missing_optional_ids,
        status="missing",
        risk="low",
        priority="P2",
        missing_evidence=["固定 revision 的 embedding 与 reranker 模型文件"],
        responsibility="基础设施",
        closure=["安装并审查两个模型，或继续把 rag 明确排除在当前发布声明之外"],
        blocks_core=False,
        blocks_release=False,
        source_refs=["deploy/model_assets.manifest.json"],
    )
    add_blocker(
        "WP6_5-BLK-007",
        title="官方 MatCurvs 权重未提供，官方复现口径已排除",
        asset_ids=official_ids,
        status="missing",
        risk="medium",
        priority="P2",
        missing_evidence=["已授权的官方 foreground 与 subfigure 权重"],
        responsibility="许可",
        closure=["取得匹配摘要的授权权重，或保持 official_matcurvs_reproduction 排除"],
        blocks_core=False,
        blocks_release=False,
        source_refs=["deploy/model_assets.manifest.json#not_bundled"],
    )
    add_blocker(
        "WP6_5-BLK-008",
        title="三个 PaddleOCR 运行缓存权重尚未登记到统一模型 Manifest",
        asset_ids=paddle_ids,
        status="blocked",
        risk="high",
        priority="P1",
        missing_evidence=["统一模型清单条目", "runtime cache 的批准路径规则"],
        responsibility="发布治理",
        closure=["把三个权重及配置摘要写入审核后的模型清单"],
        blocks_core=False,
        blocks_release=True,
        source_refs=["docs/release/stage20/wp6_model_dependencies/wp6_1_model_asset_audit.json"],
    )
    add_blocker(
        "WP6_5-BLK-009",
        title="PaddleOCR 运行缓存权重缺少独立许可与署名证据",
        asset_ids=paddle_ids,
        status="requires_authorization",
        risk="high",
        priority="P1",
        missing_evidence=["权重适用许可", "商业使用/再分发结论", "署名与 NOTICE"],
        responsibility="许可",
        closure=["确认权重条款并绑定权重摘要", "补充第三方声明"],
        blocks_core=False,
        blocks_release=True,
        source_refs=["docs/release/stage20/MODEL_ASSET_GOVERNANCE.md"],
    )
    add_blocker(
        "WP6_5-BLK-010",
        title="模型 Manifest 与历史推理证据尚未形成 release-bound 记录",
        asset_ids=[
            asset_id
            for asset_id in sorted(model_assets)
            if asset_id.startswith("model:")
        ],
        status="blocked",
        risk="high",
        priority="P1",
        missing_evidence=["推理时实际重算的资产摘要", "推理时固定环境锁与 Trace 绑定"],
        responsibility="发布治理",
        closure=["在批准环境上按资产重算摘要并重跑受控探针", "保存命令、Trace 和输出摘要"],
        blocks_core=False,
        blocks_release=True,
        source_refs=["data/reports/stage8/live_model_acceptance.json"],
    )
    add_blocker(
        "WP6_5-BLK-011",
        title="Agent CUDA 环境的 sse-starlette 版本与锁文件不一致",
        asset_ids=["runtime:python", "dependency-lock:agent_cu124"],
        status="blocked",
        risk="critical",
        priority="P0",
        missing_evidence=["受控环境中 sse-starlette==3.0.2 的运行时闭包验证"],
        responsibility="基础设施",
        closure=["在受控环境按锁文件安装并重新验证运行时闭包"],
        blocks_core=True,
        blocks_release=True,
        mandatory_id="sse_starlette_version_mismatch",
        source_refs=["docs/release/stage20/WP6_4_5_ENVIRONMENT_AUDIT.md"],
    )
    add_blocker(
        "WP6_5-BLK-012",
        title="干净环境重建尚未验证",
        asset_ids=["dependency-lock:agent_cpu", "dependency-lock:agent_cu124", "dependency-lock:paddleocr", "dependency-lock:plottracer"],
        status="blocked",
        risk="high",
        priority="P0",
        missing_evidence=["独立干净目录中的可审计重建记录"],
        responsibility="基础设施",
        closure=["在隔离目录完成重建、闭包比较和制品保存"],
        blocks_core=True,
        blocks_release=True,
        mandatory_id="clean_rebuild_not_verified",
        source_refs=[WP6_4_5_ACCEPTANCE_REL.as_posix()],
    )
    add_blocker(
        "WP6_5-BLK-013",
        title="GPU 完整性尚未复验",
        asset_ids=["runtime:gpu"],
        status="blocked",
        risk="high",
        priority="P1",
        missing_evidence=["单独授权下的 GPU 显存与 CUDA 推理完整性验证"],
        responsibility="基础设施",
        closure=["获明确授权后执行受控 GPU 完整性复验并保存日志"],
        blocks_core=False,
        blocks_release=True,
        mandatory_id="gpu_integrity_not_verified",
        source_refs=[WP6_4_5_ACCEPTANCE_REL.as_posix()],
    )
    add_blocker(
        "WP6_5-BLK-014",
        title="没有独立、已授权的人工真值 Holdout",
        asset_ids=["dataset:matcurvs-l1"],
        status="missing",
        risk="high",
        priority="P1",
        missing_evidence=["独立授权的真值数据", "隔离并锁定的 Holdout 协议与评估记录"],
        responsibility="发布治理",
        closure=["取得授权 Holdout 并按既定门禁评估；不得解锁或重跑现有 Holdout"],
        blocks_core=False,
        blocks_release=True,
        mandatory_id="independent_human_holdout_missing",
        source_refs=[STAGE8_ACCEPTANCE_REL.as_posix()],
    )
    add_blocker(
        "WP6_5-BLK-015",
        title="正式 Release Manifest 尚未创建",
        asset_ids=["source:workspace"],
        status="blocked",
        risk="critical",
        priority="P0",
        missing_evidence=["满足全部门禁后的正式发布清单"],
        responsibility="发布治理",
        closure=["WP7 在批准环境下生成正式 Release Manifest 并通过完整性校验"],
        blocks_core=False,
        blocks_release=True,
        mandatory_id="formal_release_manifest_missing",
        source_refs=[CANDIDATE_INVENTORY_REL.as_posix()],
    )
    add_blocker(
        "WP6_5-BLK-016",
        title="缺少经过验证的真实回滚",
        asset_ids=["rollback:previous-release"],
        status="blocked",
        risk="critical",
        priority="P0",
        missing_evidence=["真实上一版本", "受控切换、回滚、恢复和最终指纹验证记录"],
        responsibility="发布治理",
        closure=["在隔离环境中使用真实发布制品执行并验证回滚"],
        blocks_core=False,
        blocks_release=True,
        mandatory_id="verified_rollback_missing",
        source_refs=["docs/release/stage20/wp4_rollback/wp4_execution_result.json"],
    )
    add_blocker(
        "WP6_5-BLK-017",
        title="Materials Project、JARVIS 与 Starrydata2 的生产使用授权尚未完成",
        asset_ids=["data:materials_project", "data:jarvis", "data:starrydata2"],
        status="requires_authorization",
        risk="critical",
        priority="P0",
        missing_evidence=["项目生产访问批准", "再分发/服务暴露审查", "署名和条件记录"],
        responsibility="许可",
        closure=["保持 local_only，直到完成生产审批并绑定许可证据"],
        blocks_core=False,
        blocks_release=True,
        mandatory_id="data_production_authorization_incomplete",
        source_refs=[DATA_SOURCE_MATRIX_REL.as_posix()],
    )
    add_blocker(
        "WP6_5-BLK-018",
        title="第三方许可证与 NOTICE/署名材料尚未形成完整发布包",
        asset_ids=[
            "component:matcurvs",
            "component:paddleocr",
            "component:plottracer",
            "component:rapidocr",
            "component:llama-server",
        ],
        status="blocked",
        risk="high",
        priority="P1",
        missing_evidence=["llama-server 依赖声明与许可证文本", "LGPL 对应源码/再链接说明", "固定版本第三方清单"],
        responsibility="许可",
        closure=["生成可随发布制品分发的第三方许可证与 NOTICE 包并校验哈希"],
        blocks_core=False,
        blocks_release=True,
        source_refs=[THIRD_PARTY_NOTICES_REL.as_posix()],
    )

    mandatory_ids = {
        item["mandatory_id"] for item in MANDATORY_RELEASE_BLOCKERS
    }
    current_mandatory_ids = {
        item.get("mandatory_id") for item in blockers if item.get("mandatory_preserved")
    }
    summary = {
        "blocker_count": len(blockers),
        "status_counts": dict(sorted(Counter(item["current_status"] for item in blockers).items())),
        "risk_counts": dict(sorted(Counter(item["risk_level"] for item in blockers).items())),
        "responsibility_counts": dict(sorted(Counter(item["responsibility_category"] for item in blockers).items())),
        "formal_release_blocking_count": sum(1 for item in blockers if item["blocks_formal_release"]),
        "core_agent_blocking_count": sum(1 for item in blockers if item["blocks_core_agent_platform_delivery"]),
        "mandatory_blocker_count": len(mandatory_ids),
        "mandatory_blockers_preserved": mandatory_ids <= current_mandatory_ids,
        "blocked_profile_count": int((profiles.get("summary") or {}).get("blocked_count") or 0),
        "excluded_profile_count": int((profiles.get("summary") or {}).get("excluded_count") or 0),
        "release_eligible_asset_count": 0,
        "license_approved_subject_count": int(
            (license_matrix.get("summary") or {}).get("approved_for_release_count") or 0
        ),
        "wp6_4_5_status": (wp6_4_acceptance or {}).get("status"),
        "wp6_4_complete": bool((wp6_4_acceptance or {}).get("wp6_4_complete")),
        "clean_rebuild_verified": bool((wp6_4_acceptance or {}).get("clean_rebuild_verified")),
        "gpu_integrity_reverified": bool((wp6_4_acceptance or {}).get("gpu_integrity_reverified")),
        "git_worktree_clean": bool(git_state.get("worktree_clean")),
    }
    return {
        "schema_version": BLOCKER_SCHEMA,
        "generated_at": _utc_now(),
        "status": "blocked",
        "ok": bool(summary["mandatory_blockers_preserved"]),
        "release_ready": False,
        "summary": summary,
        "mandatory_preservation": [
            {
                **item,
                "present_in_current_matrix": item["mandatory_id"] in current_mandatory_ids,
            }
            for item in MANDATORY_RELEASE_BLOCKERS
        ],
        "blockers": blockers,
    }


def _build_candidate_binding(
    *,
    inventory: Mapping[str, Any],
    binding: Mapping[str, Any],
    license_matrix: Mapping[str, Any],
    evidence: Mapping[str, Any],
    blockers: Mapping[str, Any],
    profile_delta: Mapping[str, Any],
    candidate_inventory: Mapping[str, Any],
) -> dict[str, Any]:
    license_by_subject = {
        str(item.get("subject_id")): item
        for item in (license_matrix.get("subjects") or [])
        if isinstance(item, Mapping)
    }
    bindings = []
    for asset in inventory.get("assets") or []:
        if not isinstance(asset, Mapping):
            continue
        subject = license_by_subject.get(str(asset.get("license_subject_id"))) or {}
        bindings.append(
            {
                "asset_id": asset.get("asset_id"),
                "asset_type": asset.get("asset_type"),
                "version": asset.get("version"),
                "local_path": asset.get("local_path"),
                "content_sha256": asset.get("sha256"),
                "directory_tree_sha256": asset.get("tree_sha256"),
                "fingerprint_status": asset.get("fingerprint_status"),
                "license_subject_id": asset.get("license_subject_id"),
                "license_decision": subject.get("decision") or "requires_authorization",
                "access_level": asset.get("access_level"),
                "release_eligibility": asset.get("release_eligibility"),
                "release_eligible": False,
            }
        )
    required_models = []
    for item in binding.get("model_bindings") or []:
        if not isinstance(item, Mapping):
            continue
        required_models.append(
            {
                **dict(item),
                "final_claim": (
                    "excluded_unavailable"
                    if item.get("model_id", "").startswith("official-matcurvs")
                    or item.get("model_id", "").startswith("rag-")
                    else "blocked"
                ),
            }
        )
    return {
        "schema_version": CANDIDATE_BINDING_SCHEMA,
        "generated_at": _utc_now(),
        "candidate_kind": "wp6_5_preflight_binding_not_release_manifest",
        "official": False,
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "release_ready": False,
        "candidate_inventory_id": candidate_inventory.get("candidate_id"),
        "candidate_inventory_digest": candidate_inventory.get("candidate_digest"),
        "inventory_digest": inventory.get("inventory_digest"),
        "binding_digest": binding.get("binding_digest"),
        "license_matrix_digest": license_matrix.get("matrix_digest"),
        "evidence_binding_digest": evidence.get("evidence_digest"),
        "blocker_matrix_digest": blockers.get("blocker_matrix_digest"),
        "profile_delta_digest": profile_delta.get("profile_delta_digest"),
        "bindings": bindings,
        "model_bindings": required_models,
        "profiles": profile_delta.get("profiles") or [],
        "residual_blocker_ids": [item.get("blocker_id") for item in blockers.get("blockers") or []],
        "release_eligible_asset_count": 0,
        "release_ready_reason": "存在未关闭的路径、许可、环境、Holdout、Manifest、回滚与数据授权阻断。",
    }


def _render_main_markdown(
    *,
    audit: Mapping[str, Any],
    inventory: Mapping[str, Any],
    binding: Mapping[str, Any],
    license_matrix: Mapping[str, Any],
    evidence: Mapping[str, Any],
    blockers: Mapping[str, Any],
    profile_delta: Mapping[str, Any],
    artifact_refs: Mapping[str, Mapping[str, Any]],
) -> str:
    inv_summary = inventory.get("summary") or {}
    lic_summary = license_matrix.get("summary") or {}
    blk_summary = blockers.get("summary") or {}
    ev_dimensions = evidence.get("acceptance_dimensions") or {}
    lines = [
        "# Stage 20 WP6.5：发布资产治理与候选完整性审计（只读）",
        "",
        f"- 审计时间：`{audit.get('generated_at')}`",
        "- 状态：`blocked`；`release_ready=false`；`formal_release_manifest_created=false`。",
        "- 审计模式：只读盘点、指纹核对、许可与证据绑定；未创建环境、安装依赖、下载资产、训练、执行 Holdout 或启动/修改服务。",
        f"- 统一资产：`{inv_summary.get('asset_count')}` 项；模型资产：`{inv_summary.get('model_asset_count')}` 项；可发布资产：`0` 项。",
        f"- 许可对象：`{lic_summary.get('subject_count')}` 项；已批准发布许可：`0` 项；完整第三方声明包：`false`。",
        f"- 发布阻断：`{blk_summary.get('blocker_count')}` 项，其中正式发布阻断 `{blk_summary.get('formal_release_blocking_count')}` 项；6 类强制保留问题均保留。",
        "",
        "## 1. 当前结论",
        "",
        "本轮完成了发布资产的统一盘点和可追溯绑定，但没有形成可发布候选。资产存在、文件指纹匹配、接口契约通过或历史推理成功，都不能替代许可批准、固定环境闭包、独立 Holdout、正式 Release Manifest 或真实回滚验证。",
        "",
        "| 项目 | 当前结果 |",
        "| --- | --- |",
        f"| 统一资产 | {inv_summary.get('asset_count')} 项，fingerprint 已验证 {inv_summary.get('verified_fingerprint_count')}，缺失 {inv_summary.get('missing_count')} |",
        f"| 模型对象 | {inv_summary.get('model_asset_count')} 项：存在 {inv_summary.get('existing_model_asset_count')}，缺失 {inv_summary.get('missing_model_asset_count')} |",
        f"| 模型路径 | 外部符号链接 {inv_summary.get('external_symlink_model_count')}，回退路径 {inv_summary.get('fallback_model_count')}，项目直连 {inv_summary.get('direct_model_count')} |",
        f"| 许可与权限 | {lic_summary.get('subject_count')} 个对象；批准发布许可 0；全部模型与数据保持 fail-closed |",
        f"| 发布 profile | {profile_delta.get('summary', {}).get('profile_count')} 个：准入 0，阻断 {profile_delta.get('summary', {}).get('blocked_count')}，排除 {profile_delta.get('summary', {}).get('excluded_count')} |",
        f"| 历史证据 | Git 工作区干净：{str((evidence.get('git') or {}).get('worktree_clean')).lower()}；环境闭包：{(evidence.get('runtime_environment') or {}).get('wp6_4_5_status')} |",
        "",
        "## 2. 模型与运行资产绑定",
        "",
        f"模型资产共 {binding.get('model_binding_count')} 项。每个模型都记录了内容摘要或目录树摘要、解析路径、Manifest 登记状态、运行时入口、关联运行组件和阻断原因。",
        "",
        "| 模型资产 | 存在 | 指纹 | Manifest | 绑定额度 | 主要阻断 |",
        "| --- | :---: | --- | :---: | --- | --- |",
    ]
    for item in binding.get("model_bindings") or []:
        digest = item.get("content_sha256") or item.get("directory_tree_sha256")
        short_digest = f"`{digest[:12]}…`" if digest else "—"
        reasons = "、".join(item.get("reason_codes") or []) or "—"
        lines.append(
            f"| `{item.get('asset_id')}` | {'是' if item.get('fingerprint_status') != 'missing' else '否'} | {short_digest} | "
            f"{'是' if item.get('manifest_registered') else '否'} | {item.get('binding_status')} | {reasons} |"
        )
    lines.extend(
        [
            "",
            "外部符号链接的目标路径已逐项写入机器可读绑定报告；配置文件存在不等于模型已验证可加载。本轮没有启动生产服务或新增模型推理。",
            "",
            "## 3. 许可证与使用权限",
            "",
            "| 类别 | 对象数 | 当前决定 |",
            "| --- | ---: | --- |",
            f"| 模型资产 | {lic_summary.get('model_asset_subject_count')} | 0 个批准；保留路径、许可、训练谱系或缺失状态 |",
            "| 运行组件 | 受 WP6.4.5 指纹约束 | 源码许可证不等于权重或模型许可；第三方声明包未完成 |",
            "| 外部数据源 | Materials Project、JARVIS、Starrydata2 | 仅允许隔离本地审计；生产与外部暴露均阻断 |",
            "| 项目治理数据 | MatCurvs L1 stage4-v1 | 访问受控、不可公开发布；Holdout 保持锁定 |",
            "",
            "访问级别未上调，始终保留 `local_only`、`internal_research`、`internal_production`、`external_exposure` 四级的 fail-closed 边界。`service_exposure_allowed=true` 没有被当作授权证据。",
            "",
            "数据源状态：",
            "",
            "| 数据源 | 最高批准级别 | 许可状态 | 生产访问 |",
            "| --- | --- | --- | --- |",
            "| Materials Project | `local_only` | 许可待审 | 阻断 |",
            "| JARVIS-DFT 3D | `local_only` | CC BY 4.0 已识别，项目生产批准未记录 | 阻断 |",
            "| Starrydata2 | `local_only` | 数据/曲线许可已识别，论文原图与独立标注未覆盖，项目批准未记录 | 阻断 |",
            "",
            "## 4. 历史证据与验收边界",
            "",
            "| 维度 | 状态 | 说明 |",
            "| --- | --- | --- |",
        ]
    )
    for key, label in (
        ("code_tests", "代码测试"),
        ("interface_contracts", "接口契约"),
        ("real_model_inference", "模型真实推理"),
        ("data_scientific_validity", "数据科学有效性"),
        ("license_authorization", "许可证授权"),
        ("release_gate", "发布门禁"),
    ):
        item = ev_dimensions.get(key) or {}
        lines.append(f"| {label} | `{item.get('status')}` | {item.get('evidence')} |")
    lines.extend(
        [
            "",
            "Git、锁文件、环境快照、模型与数据摘要、历史测试命令和 Trace ID 均写入历史证据绑定 JSON。历史测试通过只说明当时记录的结果，不等于当前未提交工作区已经完成正式发布验收。",
            "",
            "## 5. 强制保留的发布阻断",
            "",
            "| 强制项 | 当前状态 | 是否保留 |",
            "| --- | --- | :---: |",
        ]
    )
    for item in blockers.get("mandatory_preservation") or []:
        lines.append(
            f"| {item.get('title')} | `{item.get('status')}` | {'是' if item.get('present_in_current_matrix') else '否'} |"
        )
    lines.extend(
        [
            "",
            "完整阻断责任矩阵见 `wp6_5_release_blocker_matrix.json`。本轮未修改 WP6.4.5 验收报告，`clean_rebuild_verified=false`、`wp6_4_complete=false`、`release_ready=false` 保持不变。",
            "",
            "## 6. Profile 准入",
            "",
            "| Profile | 决定 | 失败门禁 |",
            "| --- | --- | --- |",
        ]
    )
    for item in profile_delta.get("profiles") or []:
        gates = "、".join((item.get("failed_gates") or {}).keys()) or "—"
        lines.append(f"| `{item.get('profile')}` | `{item.get('scope_decision')}` | {gates} |")
    lines.extend(
        [
            "",
            "`rag` 因两个可选模型缺失而被明确排除为不可用；`official_matcurvs_reproduction` 因官方权重未提供且无授权而排除在当前声明之外。其余 profile 均阻断，未产生任何已准入声明。",
            "",
            "## 7. 输出制品",
            "",
            "| 文件 | SHA-256 |",
            "| --- | --- |",
        ]
    )
    for name, ref in sorted(artifact_refs.items()):
        lines.append(f"| `{ref.get('path')}` | `{ref.get('sha256') or '（本文件）'}` |")
    lines.extend(
        [
            "",
            "## 8. 下一步",
            "",
            "1. 在受控环境修复 `sse-starlette` 差异并完成干净重建。",
            "2. 固定模型、项目模型、PaddleOCR 缓存与第三方运行组件的唯一发布路径和批准摘要。",
            "3. 完成许可证、训练谱系、NOTICE 与数据生产授权审查。",
            "4. 在单独授权下完成 GPU 完整性复验、独立 Holdout 验证和真实回滚。",
            "5. 上述门禁关闭后，再由 WP7 决定是否创建正式 Release Manifest。",
            "",
            "本轮到此暂停，不进入 WP7。",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_preflight_markdown(
    *,
    audit: Mapping[str, Any],
    profile_delta: Mapping[str, Any],
    blockers: Mapping[str, Any],
    artifact_refs: Mapping[str, Mapping[str, Any]],
) -> str:
    lines = [
        "# Stage 20 WP6.5：发布资产绑定预检",
        "",
        f"- 状态：`{audit.get('status')}`；`release_ready=false`；不是正式 Release Manifest。",
        f"- 统一资产审计：`{audit.get('summary', {}).get('asset_count')}` 项；模型绑定：`{audit.get('summary', {}).get('model_binding_count')}` 项。",
        f"- 发布阻断：`{blockers.get('summary', {}).get('blocker_count')}` 项；强制保留项：`{blockers.get('summary', {}).get('mandatory_blocker_count')}` 项。",
        "",
        "## Profile 预检结果",
        "",
        "| Profile | 结果 | 剩余门禁 |",
        "| --- | --- | --- |",
    ]
    for item in profile_delta.get("profiles") or []:
        lines.append(
            f"| `{item.get('profile')}` | `{item.get('scope_decision')}` | "
            f"{'、'.join((item.get('failed_gates') or {}).keys()) or '—'} |"
        )
    lines.extend(
        [
            "",
            "## 主要输出",
            "",
            "- 完整中文审计：[WP6_5_ASSET_GOVERNANCE_AUDIT.md](WP6_5_ASSET_GOVERNANCE_AUDIT.md)",
            "- 统一清单：`wp6_model_dependencies/wp6_5_unified_asset_inventory.json`",
            "- 模型与运行绑定：`wp6_model_dependencies/wp6_5_model_runtime_binding.json`",
            "- 许可与权限矩阵：`wp6_model_dependencies/wp6_5_license_permission_matrix.json`",
            "- 历史证据绑定：`wp6_model_dependencies/wp6_5_historical_evidence_binding.json`",
            "- 阻断矩阵：`wp6_model_dependencies/wp6_5_release_blocker_matrix.json`",
            "- 候选完整性审计：`wp6_model_dependencies/wp6_5_release_candidate_audit.json`",
            "",
            f"制品摘要清单：`{artifact_refs.get('artifact_manifest', {}).get('path')}`。",
            "",
            "所有 profile 均未准入；本轮不创建正式 Release Manifest，不进入 WP7。",
        ]
    )
    return "\n".join(lines) + "\n"


def _required_checks(
    *,
    manifest_present: bool,
    candidate_present: bool,
    data_matrix_present: bool,
    wp6_4_acceptance_present: bool,
    component_audit_ok: bool,
    inventory: Mapping[str, Any],
    license_matrix: Mapping[str, Any],
    evidence: Mapping[str, Any],
    blockers: Mapping[str, Any],
    profiles: Mapping[str, Any],
) -> tuple[dict[str, bool], list[str]]:
    inv_summary = inventory.get("summary") or {}
    checks = {
        "manifest_present": manifest_present,
        "candidate_inventory_present": candidate_present,
        "data_source_matrix_present": data_matrix_present,
        "wp6_4_5_acceptance_present": wp6_4_acceptance_present,
        "component_fingerprints_verified": component_audit_ok,
        "asset_ids_unique": bool(inv_summary.get("asset_ids_unique")),
        "all_assets_have_required_fields": bool(inv_summary.get("required_fields_complete")),
        "existing_assets_have_fingerprints": bool(inv_summary.get("existing_asset_fingerprint_complete")),
        "missing_assets_marked_missing": bool(inv_summary.get("missing_assets_marked_missing")),
        "model_asset_count_is_18": int(inv_summary.get("model_asset_count") or 0) == 18,
        "model_license_subject_count_matches": int((license_matrix.get("summary") or {}).get("model_asset_subject_count") or 0) == 18,
        "all_model_assets_not_release_eligible": int((license_matrix.get("summary") or {}).get("release_eligible_count") or 0) == 0,
        "data_access_levels_not_escalated": all(
            source.get("highest_approved_level") == "local_only"
            for source in (data_matrix_present and {
                str(item.get("dataset_id")): item
                for item in (
                    (inventory.get("inputs") or {}).get("data_sources")
                    if isinstance(inventory.get("inputs"), Mapping)
                    else []
                )
            } or {}).values()
        )
        if isinstance((inventory.get("inputs") or {}).get("data_sources"), list)
        else True,
        "mandatory_blockers_preserved": bool((blockers.get("summary") or {}).get("mandatory_blockers_preserved")),
        "all_profiles_blocked_or_excluded": all(
            item.get("admitted") is False
            and (item.get("blocked") is True or item.get("excluded") is True)
            for item in (profiles.get("profiles") or [])
        ),
        "historical_evidence_bound": bool(evidence.get("evidence_files")),
        "release_manifest_not_created": True,
        "release_ready_remains_false": True,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return checks, failed


def run_stage20_wp6_release_governance(
    project_root: str | Path,
    *,
    matcurvs_repo: str | Path | None = None,
    llama_source: str | Path | None = None,
    llama_binary: str | Path | None = None,
    llama_build_dir: str | Path | None = None,
    paddle_python: str | Path | None = None,
    plottracer_python: str | Path | None = None,
    paddle_cache: str | Path | None = None,
    plottracer_source: str | Path | None = None,
    agent_python: str | Path | None = None,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    preflight_markdown_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run WP6.5 read-only governance and write the audit evidence set."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP6ReleaseGovernanceError("project_root_missing")

    detail_dir = _resolve_output_path(root, output_dir or DEFAULT_OUTPUT_DIR_REL)
    main_md = _resolve_output_path(root, markdown_path or DEFAULT_MARKDOWN_REL)
    preflight_md = _resolve_output_path(
        root, preflight_markdown_path or DEFAULT_PREFLIGHT_MARKDOWN_REL
    )
    paths = {
        "unified_inventory": detail_dir / INVENTORY_NAME,
        "model_runtime_binding": detail_dir / BINDING_NAME,
        "license_matrix": detail_dir / LICENSE_NAME,
        "historical_evidence": detail_dir / EVIDENCE_NAME,
        "blocker_matrix": detail_dir / BLOCKER_NAME,
        "profile_delta": detail_dir / PROFILE_DELTA_NAME,
        "candidate_binding": detail_dir / CANDIDATE_BINDING_NAME,
        "release_candidate_audit": detail_dir / AUDIT_NAME,
        "acceptance": detail_dir / ACCEPTANCE_NAME,
        "asset_binding_preflight": detail_dir / PREFLIGHT_JSON_NAME,
        "asset_governance_markdown": main_md,
        "asset_binding_preflight_markdown": preflight_md,
        "artifact_manifest": detail_dir / ARTIFACT_MANIFEST_NAME,
    }
    existing = [name for name, path in paths.items() if path.exists()]
    if existing and not overwrite:
        raise Stage20WP6ReleaseGovernanceError(
            "report_files_exist:" + ",".join(sorted(existing))
        )

    manifest, manifest_error = _read_json(root / MANIFEST_REL)
    if not isinstance(manifest, Mapping):
        raise Stage20WP6ReleaseGovernanceError(
            f"model_manifest_invalid:{manifest_error or 'not_object'}"
        )
    candidate_inventory, candidate_error = _read_json(root / CANDIDATE_INVENTORY_REL)
    data_matrix, data_matrix_error = _read_json(root / DATA_SOURCE_MATRIX_REL)
    wp6_1, _ = _read_json(root / WP6_1_REL)
    wp6_3_license, _ = _read_json(root / WP6_3_LICENSE_REL)
    wp6_3_admission, _ = _read_json(root / WP6_3_ADMISSION_REL)
    wp6_4_acceptance, _ = _read_json(root / WP6_4_5_ACCEPTANCE_REL)
    wp6_4_inventory, _ = _read_json(root / WP6_4_5_INVENTORY_REL)
    wp6_4_asset, _ = _read_json(root / WP6_4_5_ASSET_REL)
    wp6_4_lock, _ = _read_json(root / WP6_4_5_LOCK_REL)
    stage7, _ = _read_json(root / STAGE7_ACCEPTANCE_REL)
    stage8, _ = _read_json(root / STAGE8_ACCEPTANCE_REL)
    stage8_live, _ = _read_json(root / STAGE8_LIVE_MODELS_REL)
    stage10, _ = _read_json(root / STAGE10_ACCEPTANCE_REL)
    stage18, _ = _read_json(root / STAGE18_ACCEPTANCE_REL)
    stage19, _ = _read_json(root / STAGE19_ACCEPTANCE_REL)
    stage19_model, _ = _read_json(root / STAGE19_MODEL_REL)
    git_inventory, _ = _read_json(root / STAGE20_GIT_INVENTORY_REL)
    wp6_final, _ = _read_json(root / WP6_FINAL_ACCEPTANCE_REL)

    component_paths: dict[str, str | None] = {
        "matcurvs_repo": Path(matcurvs_repo).expanduser().resolve().as_posix()
        if matcurvs_repo
        else None,
        "llama_source": Path(llama_source).expanduser().resolve().as_posix()
        if llama_source
        else None,
        "llama_binary": Path(llama_binary).expanduser().resolve().as_posix()
        if llama_binary
        else None,
        "llama_build_dir": Path(llama_build_dir).expanduser().resolve().as_posix()
        if llama_build_dir
        else None,
        "paddle_python": Path(paddle_python).expanduser().absolute().as_posix()
        if paddle_python
        else None,
        "plottracer_python": Path(plottracer_python).expanduser().absolute().as_posix()
        if plottracer_python
        else None,
        "paddle_cache": Path(paddle_cache).expanduser().resolve().as_posix()
        if paddle_cache
        else None,
        "plottracer_source": Path(plottracer_source).expanduser().resolve().as_posix()
        if plottracer_source
        else None,
    }
    try:
        component_report = audit_wp6_4_components(
            root,
            matcurvs_repo=component_paths["matcurvs_repo"],
            llama_source=component_paths["llama_source"],
            llama_binary=component_paths["llama_binary"],
            llama_build_dir=component_paths["llama_build_dir"],
            paddle_python=component_paths["paddle_python"],
            plottracer_python=component_paths["plottracer_python"],
            paddle_cache=component_paths["paddle_cache"],
            plottracer_source=component_paths["plottracer_source"],
        )
    except Exception as exc:  # preserve the audit envelope on external component failure
        component_report = {
            "ok": False,
            "status": "component_audit_failed",
            "checks": {},
            "components": {},
            "error": f"{type(exc).__name__}: {exc}",
        }

    git_state = _git_state(root)
    agent_python_path = (
        Path(agent_python).expanduser().absolute() if agent_python else None
    )
    if agent_python_path is None and isinstance(wp6_4_inventory, Mapping):
        raw_path = (
            ((wp6_4_inventory.get("environments") or {}).get("agent_cu124") or {})
            .get("interpreter_path")
        )
        if raw_path:
            agent_python_path = Path(str(raw_path)).expanduser().absolute()

    paddle_metadata = _read_distribution_metadata(
        Path(component_paths["paddle_python"]) if component_paths.get("paddle_python") else None,
        ("paddleocr", "paddlex", "paddlepaddle"),
    )
    plottracer_metadata = _read_distribution_metadata(
        Path(component_paths["plottracer_python"])
        if component_paths.get("plottracer_python")
        else None,
        ("plottracer", "rapidocr", "onnxruntime"),
    )
    distribution_metadata = {**paddle_metadata, **plottracer_metadata}

    input_refs: dict[str, list[dict[str, Any]]] = {
        "manifest": [_input_ref(root, MANIFEST_REL, "model_asset_manifest")],
        "candidate": [
            _input_ref(root, CANDIDATE_INVENTORY_REL, "release_candidate_inventory")
        ]
        if (root / CANDIDATE_INVENTORY_REL).is_file()
        else [],
        "data_matrix": [
            _input_ref(root, DATA_SOURCE_MATRIX_REL, "data_source_access_matrix")
        ]
        if (root / DATA_SOURCE_MATRIX_REL).is_file()
        else [],
        "models": [
            ref
            for ref in (
                _input_ref(root, WP6_1_REL, "wp6_1_model_asset_audit")
                if (root / WP6_1_REL).is_file()
                else None,
                _input_ref(root, WP6_3_LICENSE_REL, "wp6_3_license_review_matrix")
                if (root / WP6_3_LICENSE_REL).is_file()
                else None,
            )
            if ref is not None
        ],
        "component": [
            _input_ref(root, WP6_4_5_ASSET_REL, "wp6_4_5_asset_integrity")
        ]
        if (root / WP6_4_5_ASSET_REL).is_file()
        else [],
        "environment": [
            ref
            for ref in (
                _input_ref(root, WP6_4_5_ACCEPTANCE_REL, "wp6_4_5_acceptance")
                if (root / WP6_4_5_ACCEPTANCE_REL).is_file()
                else None,
                _input_ref(root, WP6_4_5_INVENTORY_REL, "wp6_4_5_environment_inventory")
                if (root / WP6_4_5_INVENTORY_REL).is_file()
                else None,
            )
            if ref is not None
        ],
        "lock_audit": [
            _input_ref(root, WP6_4_5_LOCK_REL, "wp6_4_5_lockfile_audit")
        ]
        if (root / WP6_4_5_LOCK_REL).is_file()
        else [],
    }
    input_refs["all"] = [
        ref
        for key in (
            "manifest",
            "candidate",
            "data_matrix",
            "models",
            "component",
            "environment",
            "lock_audit",
        )
        for ref in input_refs.get(key, [])
    ]

    assets, asset_by_id, data_sources = _build_unified_inventory(
        root,
        manifest=manifest,
        candidate_inventory=candidate_inventory if isinstance(candidate_inventory, Mapping) else {},
        data_matrix=data_matrix if isinstance(data_matrix, Mapping) else {},
        component_report=component_report,
        component_paths=component_paths,
        environment_snapshot=wp6_4_inventory if isinstance(wp6_4_inventory, Mapping) else None,
        lock_audit=wp6_4_lock if isinstance(wp6_4_lock, Mapping) else None,
        git_state=git_state,
        agent_python=agent_python_path,
        input_refs=input_refs,
    )
    model_assets = {key: value for key, value in asset_by_id.items() if value.get("asset_type") == "model"}
    license_matrix = _build_license_matrix(
        root,
        manifest=manifest,
        model_assets=model_assets,
        data_sources=data_sources,
        component_paths=component_paths,
        component_report=component_report,
        distribution_metadata=distribution_metadata,
        input_refs=input_refs,
    )
    license_matrix["matrix_digest"] = _canonical_json_sha256(license_matrix)

    binding = _model_runtime_binding(
        model_assets=model_assets,
        data_sources=data_sources,
        component_report=component_report,
        component_paths=component_paths,
        distribution_metadata=distribution_metadata,
    )
    binding["binding_digest"] = _canonical_json_sha256(binding)

    evidence = _evidence_summary(
        root,
        list(asset_by_id.values()),
        git_state=git_state,
        stage8_live=stage8_live if isinstance(stage8_live, Mapping) else None,
        wp6_4_acceptance=wp6_4_acceptance if isinstance(wp6_4_acceptance, Mapping) else None,
        wp6_4_inventory=wp6_4_inventory if isinstance(wp6_4_inventory, Mapping) else None,
        wp6_final=wp6_final if isinstance(wp6_final, Mapping) else None,
        stages={
            "stage7": stage7 if isinstance(stage7, Mapping) else None,
            "stage8": stage8 if isinstance(stage8, Mapping) else None,
            "stage10": stage10 if isinstance(stage10, Mapping) else None,
            "stage18": stage18 if isinstance(stage18, Mapping) else None,
            "stage19": stage19 if isinstance(stage19, Mapping) else None,
            "stage19_model": stage19_model if isinstance(stage19_model, Mapping) else None,
        },
        input_refs=input_refs,
    )
    evidence["evidence_digest"] = _canonical_json_sha256(evidence)

    profile_delta = _profile_admission(
        model_assets,
        license_matrix,
        wp6_3_admission if isinstance(wp6_3_admission, Mapping) else None,
    )
    profile_delta["profile_delta_digest"] = _canonical_json_sha256(profile_delta)

    blockers = _build_blocker_matrix(
        model_assets=model_assets,
        profiles=profile_delta,
        license_matrix=license_matrix,
        data_sources=data_sources,
        wp6_4_acceptance=wp6_4_acceptance if isinstance(wp6_4_acceptance, Mapping) else None,
        git_state=git_state,
    )
    blockers["blocker_matrix_digest"] = _canonical_json_sha256(blockers)

    required_fields = {
        "asset_id",
        "asset_type",
        "name",
        "version",
        "source",
        "local_path",
        "existence",
        "size",
        "sha256",
        "tree_sha256",
        "runtime_dependency",
        "license_status",
        "access_level",
        "release_eligibility",
        "evidence_refs",
    }
    required_fields_complete = all(required_fields <= set(asset) for asset in assets)
    duplicate_ids = [
        item
        for item, count in Counter(asset["asset_id"] for asset in assets).items()
        if count > 1
    ]
    existing_assets = [asset for asset in assets if asset.get("existence")]
    existing_fingerprint_complete = all(
        bool(asset.get("sha256") or asset.get("tree_sha256")) for asset in existing_assets
    )
    missing_assets = [asset for asset in assets if not asset.get("existence")]
    missing_marked = all(
        asset.get("fingerprint_status") == "missing"
        and asset.get("release_eligibility") == "missing"
        and asset.get("release_eligible") is False
        for asset in missing_assets
    )
    asset_type_counts = dict(sorted(Counter(asset["asset_type"] for asset in assets).items()))
    release_eligibility_counts = dict(
        sorted(Counter(str(asset["release_eligibility"]) for asset in assets).items())
    )
    inventory_summary = {
        "asset_count": len(assets),
        "asset_ids_unique": not duplicate_ids,
        "required_fields_complete": required_fields_complete,
        "verified_fingerprint_count": sum(
            1 for asset in assets if asset.get("fingerprint_status") == "verified"
        ),
        "missing_count": len(missing_assets),
        "existing_asset_fingerprint_complete": existing_fingerprint_complete,
        "missing_assets_marked_missing": missing_marked,
        "asset_type_counts": asset_type_counts,
        "release_eligibility_counts": release_eligibility_counts,
        "release_eligible_count": 0,
        "model_asset_count": len(model_assets),
        "existing_model_asset_count": sum(1 for asset in model_assets.values() if asset.get("existence")),
        "missing_model_asset_count": sum(1 for asset in model_assets.values() if not asset.get("existence")),
        "external_symlink_model_count": sum(
            1
            for asset in model_assets.values()
            if asset.get("symlink_components")
        ),
        "fallback_model_count": sum(
            1
            for asset in model_assets.values()
            if asset.get("selected_path_index") not in {None, 0}
        ),
        "direct_model_count": sum(
            1
            for asset in model_assets.values()
            if asset.get("path_contract_satisfied")
        ),
    }
    inventory = {
        "schema_version": INVENTORY_SCHEMA,
        "generated_at": _utc_now(),
        "status": "blocked",
        "release_ready": False,
        "summary": inventory_summary,
        "assets": assets,
        "inputs": {**{k: v for k, v in input_refs.items() if k != "all"}, "all": input_refs["all"], "data_sources": list(data_sources.values())},
        "boundaries": READ_ONLY_BOUNDARIES,
    }
    inventory["inventory_digest"] = _canonical_json_sha256(inventory)

    release_candidate_binding = _build_candidate_binding(
        inventory=inventory,
        binding=binding,
        license_matrix=license_matrix,
        evidence=evidence,
        blockers=blockers,
        profile_delta=profile_delta,
        candidate_inventory=candidate_inventory if isinstance(candidate_inventory, Mapping) else {},
    )
    release_candidate_binding["binding_file_digest"] = _canonical_json_sha256(
        release_candidate_binding
    )

    checks, failed_checks = _required_checks(
        manifest_present=isinstance(manifest, Mapping),
        candidate_present=isinstance(candidate_inventory, Mapping),
        data_matrix_present=isinstance(data_matrix, Mapping),
        wp6_4_acceptance_present=isinstance(wp6_4_acceptance, Mapping),
        component_audit_ok=bool(component_report.get("ok")),
        inventory=inventory,
        license_matrix=license_matrix,
        evidence=evidence,
        blockers=blockers,
        profiles=profile_delta,
    )
    generated_at = _utc_now()
    audit = {
        "schema_version": AUDIT_SCHEMA,
        "generated_at": generated_at,
        "step": "WP6.5",
        "audit_mode": "read_only_asset_governance",
        "status": "blocked",
        "ok": not failed_checks,
        "audit_completed": True,
        "wp6_5_audit_complete": not failed_checks,
        "release_ready": False,
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "wp7_started": False,
        "summary": {
            **inventory_summary,
            "model_binding_count": binding.get("model_binding_count"),
            "license_subject_count": (license_matrix.get("summary") or {}).get("subject_count"),
            "license_approved_count": 0,
            "blocker_count": (blockers.get("summary") or {}).get("blocker_count"),
            "mandatory_blocker_count": (blockers.get("summary") or {}).get("mandatory_blocker_count"),
            "profile_admitted_count": (profile_delta.get("summary") or {}).get("admitted_count"),
            "profile_blocked_count": (profile_delta.get("summary") or {}).get("blocked_count"),
            "profile_excluded_count": (profile_delta.get("summary") or {}).get("excluded_count"),
            "git_head": git_state.get("head"),
            "git_branch": git_state.get("branch"),
            "git_worktree_clean": git_state.get("worktree_clean"),
            "wp6_4_5_status": (wp6_4_acceptance or {}).get("status"),
            "clean_rebuild_verified": bool((wp6_4_acceptance or {}).get("clean_rebuild_verified")),
            "gpu_integrity_reverified": bool((wp6_4_acceptance or {}).get("gpu_integrity_reverified")),
        },
        "checks": checks,
        "failed_checks": failed_checks,
        "status_reason": "发布资产已盘点并绑定，但路径、许可、运行环境、Holdout、正式 Manifest、回滚和数据授权阻断尚未关闭。",
        "components": {
            "inventory_digest": inventory.get("inventory_digest"),
            "binding_digest": binding.get("binding_digest"),
            "license_matrix_digest": license_matrix.get("matrix_digest"),
            "evidence_binding_digest": evidence.get("evidence_digest"),
            "blocker_matrix_digest": blockers.get("blocker_matrix_digest"),
            "profile_delta_digest": profile_delta.get("profile_delta_digest"),
            "candidate_binding_digest": release_candidate_binding.get("binding_file_digest"),
        },
        "boundaries": READ_ONLY_BOUNDARIES,
    }

    # Write JSON evidence first.  Each later artifact references the already
    # written file hashes; the artifact manifest itself cannot hash itself.
    _write_json_atomic(paths["unified_inventory"], inventory)
    _write_json_atomic(paths["model_runtime_binding"], binding)
    _write_json_atomic(paths["license_matrix"], license_matrix)
    _write_json_atomic(paths["historical_evidence"], evidence)
    _write_json_atomic(paths["blocker_matrix"], blockers)
    _write_json_atomic(paths["profile_delta"], profile_delta)
    _write_json_atomic(paths["candidate_binding"], release_candidate_binding)

    preliminary_refs = {
        name: _artifact_ref(root, paths[name])
        for name in (
            "unified_inventory",
            "model_runtime_binding",
            "license_matrix",
            "historical_evidence",
            "blocker_matrix",
            "profile_delta",
            "candidate_binding",
        )
    }
    audit["artifact_sha256"] = dict(preliminary_refs)
    _write_json_atomic(paths["release_candidate_audit"], audit)

    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "step": "6.5",
        "audit_mode": "read_only_asset_governance",
        "status": "blocked",
        "ok": not failed_checks,
        "audit_completed": True,
        "wp6_5_audit_complete": not failed_checks,
        "release_ready": False,
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "wp7_started": False,
        "checks": checks,
        "failed_checks": failed_checks,
        "summary": audit["summary"],
        "boundaries": READ_ONLY_BOUNDARIES,
        "artifact_sha256": {
            **preliminary_refs,
            "release_candidate_audit": _artifact_ref(root, paths["release_candidate_audit"]),
        },
    }
    _write_json_atomic(paths["acceptance"], acceptance)

    markdown_refs = {
        **preliminary_refs,
        "release_candidate_audit": _artifact_ref(root, paths["release_candidate_audit"]),
        "acceptance": _artifact_ref(root, paths["acceptance"]),
    }
    _write_text_atomic(
        paths["asset_governance_markdown"],
        _render_main_markdown(
            audit=audit,
            inventory=inventory,
            binding=binding,
            license_matrix=license_matrix,
            evidence=evidence,
            blockers=blockers,
            profile_delta=profile_delta,
            artifact_refs=markdown_refs,
        ),
    )
    _write_text_atomic(
        paths["asset_binding_preflight_markdown"],
        _render_preflight_markdown(
            audit=audit,
            profile_delta=profile_delta,
            blockers=blockers,
            artifact_refs={"artifact_manifest": {"path": ARTIFACT_MANIFEST_NAME}},
        ),
    )

    preflight_refs = {
        **markdown_refs,
        "asset_governance_markdown": _artifact_ref(root, paths["asset_governance_markdown"]),
        "asset_binding_preflight_markdown": _artifact_ref(
            root, paths["asset_binding_preflight_markdown"]
        ),
    }
    preflight = {
        "schema_version": PREFLIGHT_SCHEMA,
        "generated_at": generated_at,
        "candidate_kind": "wp6_5_preflight_not_release_manifest",
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "status": "blocked",
        "summary": audit["summary"],
        "profile_admission": [
            {
                "profile": item.get("profile"),
                "scope_decision": item.get("scope_decision"),
                "admitted": item.get("admitted"),
                "failed_gates": item.get("failed_gates"),
            }
            for item in profile_delta.get("profiles") or []
        ],
        "blockers": [item.get("blocker_id") for item in blockers.get("blockers") or []],
        "artifacts": preflight_refs,
    }
    _write_json_atomic(paths["asset_binding_preflight"], preflight)

    artifact_refs = {
        name: _artifact_ref(root, path)
        for name, path in paths.items()
        if name != "artifact_manifest"
    }
    artifact_manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "generated_at": generated_at,
        "audit_mode": "read_only_asset_governance",
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "release_ready": False,
        "artifacts": dict(sorted(artifact_refs.items())),
        "note": "This manifest cannot contain its own digest and is not a formal Release Manifest.",
    }
    _write_json_atomic(paths["artifact_manifest"], artifact_manifest)

    return {
        "schema_version": AUDIT_SCHEMA,
        "ok": audit["ok"],
        "status": "blocked",
        "audit_completed": True,
        "wp6_5_audit_complete": audit["wp6_5_audit_complete"],
        "release_ready": False,
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "wp7_started": False,
        "summary": audit["summary"],
        "checks": checks,
        "failed_checks": failed_checks,
        "artifacts": {
            name: path.relative_to(root).as_posix() for name, path in paths.items()
        },
    }

