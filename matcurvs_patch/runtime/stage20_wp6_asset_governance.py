"""Stage 20 WP6.3 model-asset path, license and release-admission governance.

WP6.3 is a planning and audit layer over the completed WP6.1/WP6.2 inventory.
It turns the observed model assets and blockers into three reviewable plans:

* a path-governance plan for external symlinks, fallback paths and missing paths;
* a license-review matrix that never upgrades an unverified declaration;
* a profile-based release-admission policy.

The module does not move, copy, download or modify weights, manifests, runtime
configuration, services or datasets. It never emits ``release_ready=true``.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


MANIFEST_REL = Path("deploy/model_assets.manifest.json")
MODEL_INVENTORY_REL = Path("docs/release/stage20/model_asset_inventory.json")
RUNTIME_INVENTORY_REL = Path("docs/release/stage20/runtime_dependency_inventory.json")
WP6_1_REL = Path("docs/release/stage20/wp6_model_dependencies/wp6_1_model_asset_audit.json")
WP6_2_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_2_runtime_dependency_audit.json"
)
WP6_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_acceptance.json"
)

DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_FINAL_OUTPUT_DIR_REL = Path("docs/release/stage20")

PATH_GOVERNANCE_NAME = "wp6_3_path_governance.json"
LICENSE_MATRIX_NAME = "wp6_3_license_review_matrix.json"
ADMISSION_POLICY_NAME = "wp6_3_release_admission_policy.json"
ACCEPTANCE_NAME = "wp6_3_acceptance.json"
GOVERNANCE_MATRIX_NAME = "model_asset_governance_matrix.json"
GOVERNANCE_MARKDOWN_NAME = "MODEL_ASSET_GOVERNANCE.md"

PATH_GOVERNANCE_SCHEMA = "mat-ai/stage20-wp6.3-path-governance/v1"
LICENSE_MATRIX_SCHEMA = "mat-ai/stage20-wp6.3-license-review-matrix/v1"
ADMISSION_POLICY_SCHEMA = "mat-ai/stage20-wp6.3-release-admission-policy/v1"
ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp6.3-acceptance/v1"
GOVERNANCE_MATRIX_SCHEMA = "mat-ai/model-asset-governance-matrix/v1"

PROFILE_ORDER = (
    "chat",
    "full_demo",
    "project_models",
    "rag",
    "official_matcurvs_reproduction",
)

EXPECTED_SYMLINK_ASSETS = 7
EXPECTED_FALLBACK_ASSETS = 2
EXPECTED_MISSING_ASSETS = 2
EXPECTED_NOT_BUNDLED_ASSETS = 2
EXPECTED_RUNTIME_CACHE_ASSETS = 3


PATH_TARGET_POLICY: dict[str, dict[str, Any]] = {
    "public_upstream_model": {
        "target_path_class": "approved_deployment_model_store",
        "locator_pattern": "approved-model-store/<repository>/<revision>/<artifact>",
        "repository_symlink_allowed": False,
        "write_policy": "固定 revision，只安装到受管理的部署模型存储中",
        "admission_rule": "发布声明必须解析到批准的部署模型根，校验批准的摘要，且不依赖仓库级符号链接。",
    },
    "project_adapted_upstream_checkpoint": {
        "target_path_class": "approved_deployment_model_store",
        "locator_pattern": "approved-model-store/<asset_id>/<approved_version>/<artifact>",
        "repository_symlink_allowed": False,
        "write_policy": "作为不可变发布资产保存，并记录上游来源与适配交接信息",
        "admission_rule": "选中的 checkpoint 必须只有一个规范路径、一个批准的摘要，以及已审核的上游与衍生再分发依据。",
    },
    "project_trained_checkpoint": {
        "target_path_class": "approved_deployment_model_store",
        "locator_pattern": "approved-model-store/<asset_id>/<approved_version>/<artifact>",
        "repository_symlink_allowed": False,
        "write_policy": "作为不可变发布资产保存，并保留训练运行与数据来源",
        "admission_rule": "Manifest 必须写明运行时实际解析的同一规范路径，发布前校验 checkpoint 摘要和训练数据谱系。",
    },
    "project_trained_json_model": {
        "target_path_class": "project_relative_asset",
        "locator_pattern": "data/models/<artifact>",
        "repository_symlink_allowed": False,
        "write_policy": "小型声明式模型文件可以保留为项目相对路径",
        "admission_rule": "文件直接存在、固定摘要且训练数据来源获批时，可以保留为项目相对路径。",
    },
    "project_trained_artifact": {
        "target_path_class": "approved_deployment_model_store",
        "locator_pattern": "approved-model-store/<asset_id>/<approved_version>/<artifact>",
        "repository_symlink_allowed": False,
        "write_policy": "作为不可变发布资产保存，并保留数据集与模型谱系",
        "admission_rule": "资产必须通过批准的部署模型根解析、匹配批准的摘要，并同时通过数据集和模型再分发审查。",
    },
    "model_metadata_artifact": {
        "target_path_class": "approved_deployment_model_store",
        "locator_pattern": "approved-model-store/<asset_id>/<approved_version>/<artifact>",
        "repository_symlink_allowed": False,
        "write_policy": "与对应模型资产共同保存为不可变元数据",
        "admission_rule": "元数据沿用其描述模型的路径与许可决定，并且不得脱离匹配的模型摘要。",
    },
}


LICENSE_EVIDENCE_BY_CLASS: dict[str, list[str]] = {
    "public_upstream_model": [
        "固定 revision 下的上游模型卡与许可证快照",
        "明确的商业使用、再分发和衍生模型条款",
        "所需的署名与 NOTICE 文本",
        "许可证据快照的 SHA-256 及审查记录",
    ],
    "project_adapted_upstream_checkpoint": [
        "上游源码许可证和独立的上游权重许可条款",
        "允许适配并再分发源 checkpoint 的证明",
        "项目侧对适配 checkpoint 的发布条款",
        "所需的署名与 NOTICE 文本",
    ],
    "project_trained_checkpoint": [
        "预训练 backbone 与训练代码的许可证据",
        "训练数据谱系、数据集许可和合成数据来源",
        "训练后 checkpoint 的再分发许可",
        "所需的署名与 NOTICE 文本",
    ],
    "project_trained_json_model": [
        "训练或校准数据来源及再分发条款",
        "特征生成代码和项目发布条款",
        "JSON 参数可随源码树发布的依据",
    ],
    "project_trained_artifact": [
        "上游数据集条款和引用义务",
        "训练代码与模型制品的再分发条款",
        "将制品绑定到批准快照的数据集/模型谱系",
    ],
    "model_metadata_artifact": [
        "与对应模型相同的数据来源和再分发证据",
        "确认元数据不包含受限内容",
    ],
    "not_bundled_asset": [
        "权利人许可，或明确声明该资产不在发布范围内",
        "声明官方复现时必须提供授权制品并匹配摘要",
        "署名与 NOTICE 要求",
    ],
    "external_component_cached_model": [
        "固定组件版本下的组件与模型权重许可证据",
        "在已审核的模型/缓存清单中登记",
        "所需的署名与 NOTICE 文本",
    ],
}


PRIORITY_BY_PROFILE = {
    "chat": "P0",
    "full_demo": "P1",
    "project_models": "P1",
    "rag": "P2",
}


class Stage20WP6GovernanceError(RuntimeError):
    """Raised when WP6.3 cannot safely load inputs or write governance reports."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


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


def _resolve_output_path(root: Path, value: str | Path) -> Path:
    raw = Path(value).expanduser()
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise Stage20WP6GovernanceError("output_outside_project_root") from exc
    return resolved


def _resolve_output_layout(
    root: Path,
    *,
    output_dir: str | Path | None = None,
    final_output_dir: str | Path | None = None,
) -> dict[str, Path]:
    detail_dir = _resolve_output_path(root, output_dir or DEFAULT_OUTPUT_DIR_REL)
    final_dir = _resolve_output_path(root, final_output_dir or DEFAULT_FINAL_OUTPUT_DIR_REL)
    return {
        "path_governance": detail_dir / PATH_GOVERNANCE_NAME,
        "license_matrix": detail_dir / LICENSE_MATRIX_NAME,
        "admission_policy": detail_dir / ADMISSION_POLICY_NAME,
        "acceptance": detail_dir / ACCEPTANCE_NAME,
        "governance_matrix": final_dir / GOVERNANCE_MATRIX_NAME,
        "governance_markdown": final_dir / GOVERNANCE_MARKDOWN_NAME,
    }


def _artifact_record(root: Path, path: Path) -> dict[str, str]:
    return {
        "path": path.resolve().relative_to(root).as_posix(),
        "sha256": _sha256_file(path),
    }


def _dedupe(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _priority(profiles: Sequence[str], *, not_bundled: bool = False) -> str:
    if not_bundled:
        return "scope_conditional"
    priorities = [
        PRIORITY_BY_PROFILE[profile]
        for profile in profiles
        if profile in PRIORITY_BY_PROFILE
    ]
    if "P0" in priorities:
        return "P0"
    if "P1" in priorities:
        return "P1"
    if "P2" in priorities:
        return "P2"
    return "P2"


def _owner_roles(asset_class: str) -> list[str]:
    if asset_class == "public_upstream_model":
        return ["model-owner", "license-reviewer"]
    if asset_class in {
        "project_adapted_upstream_checkpoint",
        "project_trained_checkpoint",
        "project_trained_json_model",
        "project_trained_artifact",
    }:
        return ["model-owner", "data-governance-owner", "license-reviewer"]
    if asset_class == "model_metadata_artifact":
        return ["model-owner", "license-reviewer"]
    if asset_class == "not_bundled_asset":
        return ["release-owner", "license-reviewer"]
    if asset_class == "external_component_cached_model":
        return ["runtime-owner", "license-reviewer"]
    return ["model-owner", "license-reviewer"]


def _input_paths() -> dict[str, Path]:
    return {
        "manifest": MANIFEST_REL,
        "wp6_1": WP6_1_REL,
        "wp6_2": WP6_2_REL,
        "wp6_acceptance": WP6_ACCEPTANCE_REL,
        "model_inventory": MODEL_INVENTORY_REL,
        "runtime_inventory": RUNTIME_INVENTORY_REL,
    }


def _input_snapshot(root: Path) -> dict[str, str | None]:
    return {
        key: _sha256_file(root / relative) if (root / relative).is_file() else None
        for key, relative in _input_paths().items()
    }


def _file_stat_signature(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
    except OSError:
        return {"exists": False, "kind": None, "bytes": None, "mtime_ns": None}
    return {
        "exists": True,
        "kind": "directory" if path.is_dir() else "file",
        "bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _model_state_snapshot(root: Path, inventory: Mapping[str, Any]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for asset in inventory.get("assets") or []:
        if not isinstance(asset, Mapping):
            continue
        asset_id = str(asset.get("model_id") or "")
        snapshot[asset_id] = [
            {
                "declared_path": str(path),
                "state": _file_stat_signature(root / str(path)),
            }
            for path in asset.get("weight_paths") or []
        ]
    for asset in inventory.get("runtime_cached_assets") or []:
        if not isinstance(asset, Mapping):
            continue
        model_id = str(asset.get("model_id") or "")
        declared_path = asset.get("weight_path")
        if declared_path:
            snapshot[model_id] = [
                {
                    "declared_path": str(declared_path),
                    "state": _file_stat_signature(root / str(declared_path)),
                }
            ]
    return snapshot


def _load_required_json(
    root: Path,
    relative: Path,
    *,
    label: str,
) -> tuple[dict[str, Any], str]:
    path = root / relative
    payload, error = _read_json(path)
    if error or not isinstance(payload, Mapping):
        raise Stage20WP6GovernanceError(
            f"{label}_unreadable:{error or 'invalid_payload'}"
        )
    return dict(payload), _sha256_file(path)


def _load_inputs(root: Path) -> dict[str, Any]:
    manifest, manifest_sha = _load_required_json(root, MANIFEST_REL, label="manifest")
    inventory, inventory_sha = _load_required_json(
        root, MODEL_INVENTORY_REL, label="model_inventory"
    )
    runtime_inventory, runtime_inventory_sha = _load_required_json(
        root, RUNTIME_INVENTORY_REL, label="runtime_inventory"
    )
    wp6_1, wp6_1_sha = _load_required_json(root, WP6_1_REL, label="wp6_1")
    wp6_2, wp6_2_sha = _load_required_json(root, WP6_2_REL, label="wp6_2")
    wp6_acceptance, wp6_acceptance_sha = _load_required_json(
        root, WP6_ACCEPTANCE_REL, label="wp6_acceptance"
    )

    if inventory.get("schema_version") != "mat-ai/model-asset-inventory/v1":
        raise Stage20WP6GovernanceError("model_inventory_schema_unsupported")
    if runtime_inventory.get("schema_version") != "mat-ai/runtime-dependency-inventory/v1":
        raise Stage20WP6GovernanceError("runtime_inventory_schema_unsupported")
    if wp6_1.get("schema_version") != "mat-ai/stage20-wp6.1-model-asset-audit/v1":
        raise Stage20WP6GovernanceError("wp6_1_schema_unsupported")
    if wp6_2.get("schema_version") != "mat-ai/stage20-wp6.2-runtime-dependency-audit/v1":
        raise Stage20WP6GovernanceError("wp6_2_schema_unsupported")
    if wp6_acceptance.get("schema_version") != "mat-ai/stage20-wp6-acceptance/v1":
        raise Stage20WP6GovernanceError("wp6_acceptance_schema_unsupported")
    if not wp6_acceptance.get("wp6_audit_complete"):
        raise Stage20WP6GovernanceError("wp6_acceptance_not_complete")
    if wp6_acceptance.get("release_ready") is not False:
        raise Stage20WP6GovernanceError("wp6_acceptance_release_ready_must_be_false")

    inventory_manifest = inventory.get("manifest")
    if not isinstance(inventory_manifest, Mapping):
        raise Stage20WP6GovernanceError("model_inventory_manifest_record_missing")
    if inventory_manifest.get("path") != MANIFEST_REL.as_posix():
        raise Stage20WP6GovernanceError("model_inventory_manifest_path_mismatch")
    if inventory_manifest.get("sha256") != manifest_sha:
        raise Stage20WP6GovernanceError("model_inventory_manifest_sha256_mismatch")

    artifacts = wp6_acceptance.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise Stage20WP6GovernanceError("wp6_acceptance_artifacts_missing")
    expected_artifacts = {
        "model_inventory": MODEL_INVENTORY_REL,
        "wp6_1": WP6_1_REL,
        "wp6_2": WP6_2_REL,
    }
    for key, relative in expected_artifacts.items():
        artifact = artifacts.get(key)
        if not isinstance(artifact, Mapping):
            raise Stage20WP6GovernanceError(f"wp6_acceptance_artifact_missing:{key}")
        if artifact.get("path") != relative.as_posix():
            raise Stage20WP6GovernanceError(f"wp6_acceptance_artifact_path_mismatch:{key}")
        if artifact.get("sha256") != _sha256_file(root / relative):
            raise Stage20WP6GovernanceError(f"wp6_artifact_digest_mismatch:{key}")

    return {
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "model_inventory": inventory,
        "model_inventory_sha256": inventory_sha,
        "runtime_inventory": runtime_inventory,
        "runtime_inventory_sha256": runtime_inventory_sha,
        "wp6_1": wp6_1,
        "wp6_1_sha256": wp6_1_sha,
        "wp6_2": wp6_2,
        "wp6_2_sha256": wp6_2_sha,
        "wp6_acceptance": wp6_acceptance,
        "wp6_acceptance_sha256": wp6_acceptance_sha,
    }


def _selected_checked_path(asset: Mapping[str, Any]) -> dict[str, Any] | None:
    resolved = asset.get("resolved_path")
    checked = asset.get("checked_paths") if isinstance(asset.get("checked_paths"), list) else []
    for item in checked:
        if isinstance(item, dict) and item.get("declared_path") == resolved and item.get("exists"):
            return item
    return None


def _path_actions(
    classification: str,
    target_policy: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    if classification == "external_symlink":
        return (
            [
                "用明确的批准模型存储定位器替换仓库级外部符号链接",
                "把不可变资产安装或挂载到批准的部署模型根内",
                "重新校验内容指纹，并把批准摘要绑定到发布候选",
            ],
            [
                "解析后的定位器位于批准的部署模型根内",
                "项目路径组件不再指向未管理位置",
                "批准摘要与当前内容指纹一致",
            ],
        )
    if classification == "fallback_path":
        return (
            [
                "为资产选择一个唯一规范路径",
                "补齐首个声明路径，或把现有回退路径改为首个声明路径",
                "在下一次发布审计前删除过期别名路径",
            ],
            [
                "首个声明路径存在并指向选中的资产",
                "Manifest 路径与运行时路径一致",
                "批准摘要与当前内容指纹一致",
            ],
        )
    if classification == "project_relative":
        return (
            [
                "保留现有项目相对路径",
                "在发布候选中保留已校验摘要",
                "完成待审核的许可与署名审查",
            ],
            [
                "路径保持项目相对且文件直接存在",
                "摘要与批准的发布值一致",
                "许可与署名证据已批准",
            ],
        )
    return (
        [
            "不得创建占位权重（placeholder）或虚构摘要",
            "明确依赖该资产的 profile 是否属于本次发布声明",
            "如确需使用，将固定 revision 下载到暂存区并在准入前计算摘要",
            "移除或把依赖该资产的 profile 明确标记为不可用",
        ],
        [
            "profile 范围决定已明确记录",
            "要么登记已审核且摘要校验通过的资产，要么声明该 profile 不可用",
            "资产使用前许可证据已批准",
        ],
    )


def build_wp6_path_governance(
    root: Path,
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    inventory = inputs["model_inventory"]
    manifest_assets = inputs["manifest"].get("assets") or []
    manifest_by_id = {
        str(item.get("id")): dict(item)
        for item in manifest_assets
        if isinstance(item, Mapping) and item.get("id")
    }
    items: list[dict[str, Any]] = []
    for asset in inventory.get("assets") or []:
        if not isinstance(asset, Mapping):
            continue
        asset_id = str(asset.get("model_id") or "")
        asset_class = str(asset.get("asset_class") or "unknown")
        profiles = list(
            ((asset.get("model_registry") or {}).get("profiles") or [])
            if isinstance(asset.get("model_registry"), Mapping)
            else []
        )
        target = PATH_TARGET_POLICY.get(asset_class, PATH_TARGET_POLICY["model_metadata_artifact"])
        checked = _selected_checked_path(asset)
        symlink_components = list(checked.get("symlink_components") or []) if checked else []
        exists = bool(asset.get("exists"))
        scope = str(asset.get("resolved_path_scope") or "missing")
        first_declared_exists = bool(asset.get("first_declared_path_exists"))
        if not exists:
            classification = "missing"
        elif scope == "external":
            classification = "external_symlink"
        elif not first_declared_exists:
            classification = "fallback_path"
        else:
            classification = "project_relative"

        risk_codes: list[str] = []
        if classification == "external_symlink":
            risk_codes.extend(
                [
                    "external_symlink_resolution",
                    "resolved_outside_project_root",
                    "unmanaged_model_root",
                ]
            )
        elif classification == "fallback_path":
            risk_codes.extend(
                ["first_declared_path_missing", "fallback_path_selected"]
            )
        elif classification == "missing":
            risk_codes.append("asset_path_missing")
        elif symlink_components:
            risk_codes.append("project_path_uses_symlink")
        if asset.get("is_directory") and not asset.get("declared_sha256"):
            risk_codes.append("manifest_directory_digest_missing")

        path_contract_satisfied = bool(
            exists
            and classification == "project_relative"
            and first_declared_exists
            and not symlink_components
        )
        actions, exit_conditions = _path_actions(classification, target)
        items.append(
            {
                "asset_id": asset_id,
                "role": asset.get("role"),
                "asset_class": asset_class,
                "profiles": profiles,
                "presence_status": "present" if exists else "missing",
                "classification": classification,
                "declared_paths": list(asset.get("weight_paths") or []),
                "resolved_path": asset.get("resolved_path"),
                "resolved_path_scope": scope,
                "first_declared_path_exists": first_declared_exists,
                "symlink_components": symlink_components,
                "content_fingerprint_scope": asset.get("fingerprint_scope"),
                "content_sha256": asset.get("computed_sha256"),
                "declared_sha256": asset.get("declared_sha256"),
                "hash_matches_declared": asset.get("hash_matches_declared"),
                "path_contract_satisfied": path_contract_satisfied,
                "risk_codes": _dedupe(risk_codes),
                "target_path_policy": dict(target),
                "required_actions": actions,
                "exit_conditions": exit_conditions,
                "manifest": {
                    "registered": True,
                    "source_kind": (
                        (manifest_by_id.get(asset_id, {}).get("source") or {}).get("kind")
                        if isinstance(manifest_by_id.get(asset_id, {}).get("source"), Mapping)
                        else None
                    ),
                },
            }
        )

    external = [item for item in items if item["classification"] == "external_symlink"]
    fallback = [item for item in items if item["classification"] == "fallback_path"]
    local = [item for item in items if item["classification"] == "project_relative"]
    missing = [item for item in items if item["classification"] == "missing"]
    summary = {
        "manifest_asset_count": len(items),
        "external_symlink_asset_count": len(external),
        "fallback_path_asset_count": len(fallback),
        "project_relative_asset_count": len(local),
        "missing_path_asset_count": len(missing),
        "path_contract_satisfied_count": sum(
            1 for item in items if item["path_contract_satisfied"]
        ),
        "external_symlink_asset_ids": [item["asset_id"] for item in external],
        "fallback_path_asset_ids": [item["asset_id"] for item in fallback],
        "project_relative_asset_ids": [item["asset_id"] for item in local],
        "missing_path_asset_ids": [item["asset_id"] for item in missing],
    }
    return {
        "schema_version": PATH_GOVERNANCE_SCHEMA,
        "generated_at": _utc_now(),
        "inputs": {
            "manifest": {
                "path": MANIFEST_REL.as_posix(),
                "sha256": inputs["manifest_sha256"],
            },
            "model_inventory": {
                "path": MODEL_INVENTORY_REL.as_posix(),
                "sha256": inputs["model_inventory_sha256"],
            },
        },
        "policy": {
            "policy_id": "mat-ai/model-asset-path-governance/v1",
            "release_rule": (
                "每个被声明 profile 所需的资产必须使用唯一规范路径，并位于批准的部署模型根内，"
                "或直接存在于项目相对路径；未管理的外部符号链接和回退别名不得绑定到发布。"
            ),
            "allowed_path_classes": [
                "approved_deployment_model_store",
                "project_relative_asset",
            ],
            "disallowed_for_release": [
                "external_symlink_to_unmanaged_root",
                "fallback_path_without_canonical_manifest_entry",
                "missing_without_profile_exclusion",
            ],
        },
        "summary": summary,
        "assets": items,
        "boundaries": {
            "read_only_plan": True,
            "model_files_modified": False,
            "manifest_modified": False,
            "downloads_performed": False,
            "release_ready": False,
        },
    }


def build_wp6_license_review_matrix(
    root: Path,
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    del root
    inventory = inputs["model_inventory"]
    manifest_by_id = {
        str(item.get("id")): dict(item)
        for item in (inputs["manifest"].get("assets") or [])
        if isinstance(item, Mapping) and item.get("id")
    }
    subjects: list[dict[str, Any]] = []

    for asset in inventory.get("assets") or []:
        if not isinstance(asset, Mapping):
            continue
        asset_id = str(asset.get("model_id") or "")
        asset_class = str(asset.get("asset_class") or "unknown")
        raw = manifest_by_id.get(asset_id, {})
        source = raw.get("source") if isinstance(raw.get("source"), Mapping) else {}
        download = raw.get("download") if isinstance(raw.get("download"), Mapping) else {}
        license_info = asset.get("license") if isinstance(asset.get("license"), Mapping) else {}
        presence = "present" if asset.get("exists") else "missing"
        review_status = "pending_review" if asset.get("exists") else "pending_review_missing_asset"
        reason_codes = ["license_evidence_not_approved"]
        if not asset.get("exists"):
            reason_codes.append("asset_missing")
        if license_info.get("declared_spdx") in {None, "UNVERIFIED"}:
            reason_codes.append("upstream_license_or_terms_not_established")
        else:
            reason_codes.append("declared_spdx_requires_revision_recheck")
        subjects.append(
            {
                "subject_id": asset_id,
                "asset_id": asset_id,
                "subject_type": "manifest_asset",
                "asset_class": asset_class,
                "role": asset.get("role"),
                "profiles": list(
                    ((asset.get("model_registry") or {}).get("profiles") or [])
                    if isinstance(asset.get("model_registry"), Mapping)
                    else []
                ),
                "presence_status": presence,
                "manifest_registered": True,
                "content_fingerprint": asset.get("computed_sha256"),
                "source_kind": source.get("kind"),
                "source_repository": source.get("repository"),
                "source_revision": source.get("revision")
                or download.get("revision")
                or source.get("training_run"),
                "download_repository": download.get("repository"),
                "declared_license_spdx": license_info.get("declared_spdx"),
                "declared_license_note": license_info.get("verification_note"),
                "license_status": review_status,
                "license_verified": False,
                "commercial_use_decision": "pending_review",
                "redistribution_decision": "pending_review",
                "attribution_requirement": "pending_review",
                "required_evidence": LICENSE_EVIDENCE_BY_CLASS[asset_class],
                "release_decision": "blocked",
                "priority": _priority(
                    list(
                        ((asset.get("model_registry") or {}).get("profiles") or [])
                        if isinstance(asset.get("model_registry"), Mapping)
                        else []
                    )
                ),
                "owner_roles": _owner_roles(asset_class),
                "reason_codes": _dedupe(reason_codes),
                "closure_conditions": [
                    "保存已批准的许可证据快照并绑定摘要",
                    "明确记录商业使用和再分发决定",
                    "按要求附带署名和 NOTICE 材料",
                    "profile 发布声明必须引用已批准的审查记录",
                ],
            }
        )

    for item in inventory.get("not_bundled_assets") or []:
        if not isinstance(item, Mapping):
            continue
        asset_id = str(item.get("model_id") or "")
        asset_class = "not_bundled_asset"
        subjects.append(
            {
                "subject_id": asset_id,
                "asset_id": asset_id,
                "subject_type": "not_bundled_component",
                "asset_class": asset_class,
                "role": item.get("role"),
                "profiles": ["official_matcurvs_reproduction"],
                "presence_status": "not_bundled",
                "manifest_registered": False,
                "content_fingerprint": None,
                "source_kind": "official_matcurvs_reference_asset",
                "source_repository": "external licensed source required",
                "source_revision": None,
                "declared_license_spdx": None,
                "declared_license_note": item.get("availability"),
                "license_status": "pending_source_and_license",
                "license_verified": False,
                "commercial_use_decision": "pending_review",
                "redistribution_decision": "pending_review",
                "attribution_requirement": "pending_review",
                "required_evidence": LICENSE_EVIDENCE_BY_CLASS[asset_class],
                "release_decision": "not_admitted",
                "priority": "scope_conditional",
                "owner_roles": _owner_roles(asset_class),
                "reason_codes": [
                    "asset_not_bundled",
                    "official_reproduction_scope_not_authorized",
                    "license_evidence_not_approved",
                ],
                "closure_conditions": [
                    "将官方复现声明移出当前范围，或取得授权制品",
                    "如使用，必须让授权制品匹配声明摘要并记录来源权利",
                    "明确区分当前项目训练 checkpoint 与启发式链路，不能混用官方复现口径",
                ],
            }
        )

    for item in inventory.get("runtime_cached_assets") or []:
        if not isinstance(item, Mapping):
            continue
        model_id = str(item.get("model_id") or "")
        asset_class = "external_component_cached_model"
        subjects.append(
            {
                "subject_id": model_id,
                "asset_id": model_id,
                "subject_type": "runtime_cache_asset",
                "asset_class": asset_class,
                "role": item.get("role"),
                "profiles": ["axis_ocr_runtime"],
                "presence_status": "runtime_cache",
                "manifest_registered": bool(
                    (item.get("model_registry") or {}).get("registered")
                    if isinstance(item.get("model_registry"), Mapping)
                    else False
                ),
                "content_fingerprint": item.get("weight_sha256"),
                "source_kind": "external_component_cache",
                "source_repository": "PaddleOCR/PaddleX component cache",
                "source_revision": item.get("model_version"),
                "declared_license_spdx": (
                    (item.get("license") or {}).get("declared_spdx")
                    if isinstance(item.get("license"), Mapping)
                    else None
                ),
                "declared_license_note": (
                    (item.get("license") or {}).get("review_status")
                    if isinstance(item.get("license"), Mapping)
                    else None
                ),
                "license_status": "pending_review_unregistered_cache",
                "license_verified": False,
                "commercial_use_decision": "pending_review",
                "redistribution_decision": "pending_review",
                "attribution_requirement": "pending_review",
                "required_evidence": LICENSE_EVIDENCE_BY_CLASS[asset_class],
                "release_decision": "blocked",
                "priority": "P1",
                "owner_roles": _owner_roles(asset_class),
                "reason_codes": [
                    "runtime_cache_not_registered_in_model_manifest",
                    "license_evidence_not_approved",
                ],
                "closure_conditions": [
                    "在已审核清单中登记缓存资产及摘要",
                    "记录固定组件版本的许可与署名要求",
                    "在启动或就绪检查中验证缓存完整性",
                ],
            }
        )

    status_counts = Counter(item["license_status"] for item in subjects)
    class_counts = Counter(item["asset_class"] for item in subjects)
    priority_counts = Counter(item["priority"] for item in subjects)
    summary = {
        "subject_count": len(subjects),
        "manifest_asset_count": sum(
            1 for item in subjects if item["subject_type"] == "manifest_asset"
        ),
        "not_bundled_component_count": sum(
            1 for item in subjects if item["subject_type"] == "not_bundled_component"
        ),
        "runtime_cache_asset_count": sum(
            1 for item in subjects if item["subject_type"] == "runtime_cache_asset"
        ),
        "license_verified_count": sum(1 for item in subjects if item["license_verified"]),
        "pending_review_count": sum(
            1 for item in subjects if not item["license_verified"]
        ),
        "blocked_release_count": sum(
            1 for item in subjects if item["release_decision"] != "admitted"
        ),
        "status_counts": dict(sorted(status_counts.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "priority_counts": dict(sorted(priority_counts.items())),
    }
    return {
        "schema_version": LICENSE_MATRIX_SCHEMA,
        "generated_at": _utc_now(),
        "inputs": {
            "manifest": {
                "path": MANIFEST_REL.as_posix(),
                "sha256": inputs["manifest_sha256"],
            },
            "model_inventory": {
                "path": MODEL_INVENTORY_REL.as_posix(),
                "sha256": inputs["model_inventory_sha256"],
            },
        },
        "policy": {
            "policy_id": "mat-ai/model-asset-license-review/v1",
            "declared_license_is_not_approval": True,
            "source_code_license_is_not_weight_license": True,
            "asset_presence_is_not_redistribution_permission": True,
            "rule": (
                "SPDX 声明在固定上游 revision 或训练数据谱系完成审核并保存证据前，状态保持待审核。"
            ),
        },
        "summary": summary,
        "subjects": subjects,
        "boundaries": {
            "read_only_plan": True,
            "weights_modified": False,
            "manifest_modified": False,
            "release_ready": False,
        },
    }


def _path_status_code(item: Mapping[str, Any] | None) -> str:
    if item is None:
        return "missing"
    classification = str(item.get("classification") or "missing")
    return classification


def build_wp6_release_admission_policy(
    inputs: Mapping[str, Any],
    path_governance: Mapping[str, Any],
    license_matrix: Mapping[str, Any],
) -> dict[str, Any]:
    inventory = inputs["model_inventory"]
    path_by_id = {
        str(item.get("asset_id")): dict(item)
        for item in (path_governance.get("assets") or [])
        if isinstance(item, Mapping)
    }
    license_by_id = {
        str(item.get("subject_id")): dict(item)
        for item in (license_matrix.get("subjects") or [])
        if isinstance(item, Mapping)
    }

    subjects: list[dict[str, Any]] = []
    for asset in inventory.get("assets") or []:
        if not isinstance(asset, Mapping):
            continue
        asset_id = str(asset.get("model_id") or "")
        path_item = path_by_id.get(asset_id)
        license_item = license_by_id.get(asset_id)
        profiles = list(
            ((asset.get("model_registry") or {}).get("profiles") or [])
            if isinstance(asset.get("model_registry"), Mapping)
            else []
        )
        exists = bool(asset.get("exists"))
        path_ok = bool(path_item and path_item.get("path_contract_satisfied"))
        digest_ok = bool(
            asset.get("hash_matches_declared") is True
            and asset.get("computed_sha256")
        )
        license_ok = bool(license_item and license_item.get("license_verified"))
        attribution_ok = False
        manifest_registered = True
        if not exists:
            release_status = "blocked_missing_asset_and_license"
            reasons = ["asset_missing", "license_evidence_not_approved"]
        elif not path_ok:
            release_status = "blocked_path_and_license"
            reasons = [
                "path_contract_not_satisfied",
                "license_evidence_not_approved",
            ]
        elif not digest_ok:
            release_status = "blocked_digest_and_license"
            reasons = [
                "approved_reference_digest_missing_or_mismatch",
                "license_evidence_not_approved",
            ]
        else:
            release_status = "blocked_license"
            reasons = ["license_evidence_not_approved"]
        subjects.append(
            {
                "subject_id": asset_id,
                "subject_type": "manifest_asset",
                "asset_class": asset.get("asset_class"),
                "profiles": profiles,
                "presence_status": "present" if exists else "missing",
                "path_status": _path_status_code(path_item),
                "digest_status": (
                    "verified_against_manifest"
                    if digest_ok
                    else "fingerprinted_without_approved_reference_digest"
                    if asset.get("computed_sha256")
                    else "missing"
                ),
                "license_status": (
                    license_item.get("license_status") if license_item else "pending_review"
                ),
                "gates": {
                    "asset_present": exists,
                    "path_contract_satisfied": path_ok,
                    "approved_digest_verified": digest_ok,
                    "license_evidence_approved": license_ok,
                    "attribution_notice_ready": attribution_ok,
                    "manifest_registered": manifest_registered,
                },
                "release_status": release_status,
                "release_eligible": False,
                "priority": _priority(profiles),
                "owner_roles": _owner_roles(str(asset.get("asset_class") or "")),
                "reason_codes": _dedupe(reasons),
                "closure_conditions": (path_item.get("exit_conditions") if path_item else [])
                + list(license_item.get("closure_conditions") if license_item else []),
            }
        )

    for item in inventory.get("not_bundled_assets") or []:
        if not isinstance(item, Mapping):
            continue
        asset_id = str(item.get("model_id") or "")
        license_item = license_by_id.get(asset_id) or {}
        subjects.append(
            {
                "subject_id": asset_id,
                "subject_type": "not_bundled_component",
                "asset_class": "not_bundled_asset",
                "profiles": ["official_matcurvs_reproduction"],
                "presence_status": "not_bundled",
                "path_status": "not_available",
                "digest_status": "declared_only_asset_absent",
                "license_status": license_item.get(
                    "license_status", "pending_source_and_license"
                ),
                "gates": {
                    "asset_present": False,
                    "path_contract_satisfied": False,
                    "approved_digest_verified": False,
                    "license_evidence_approved": False,
                    "attribution_notice_ready": False,
                    "manifest_registered": False,
                },
                "release_status": "component_excluded_from_current_claim",
                "release_eligible": False,
                "priority": "scope_conditional",
                "owner_roles": _owner_roles("not_bundled_asset"),
                "reason_codes": [
                    "asset_not_bundled",
                    "official_reproduction_scope_not_authorized",
                ],
                "closure_conditions": list(license_item.get("closure_conditions") or []),
            }
        )

    for item in inventory.get("runtime_cached_assets") or []:
        if not isinstance(item, Mapping):
            continue
        model_id = str(item.get("model_id") or "")
        license_item = license_by_id.get(model_id) or {}
        subjects.append(
            {
                "subject_id": model_id,
                "subject_type": "runtime_cache_asset",
                "asset_class": "external_component_cached_model",
                "profiles": ["axis_ocr_runtime"],
                "presence_status": "runtime_cache",
                "path_status": "unregistered_runtime_cache",
                "digest_status": "weight_and_tree_fingerprinted_unregistered",
                "license_status": license_item.get(
                    "license_status", "pending_review_unregistered_cache"
                ),
                "gates": {
                    "asset_present": True,
                    "path_contract_satisfied": False,
                    "approved_digest_verified": False,
                    "license_evidence_approved": False,
                    "attribution_notice_ready": False,
                    "manifest_registered": False,
                },
                "release_status": "blocked_unregistered_cache_and_license",
                "release_eligible": False,
                "priority": "P1",
                "owner_roles": _owner_roles("external_component_cached_model"),
                "reason_codes": [
                    "runtime_cache_not_registered_in_model_manifest",
                    "license_evidence_not_approved",
                ],
                "closure_conditions": list(license_item.get("closure_conditions") or []),
            }
        )

    profiles: list[dict[str, Any]] = []
    for profile in PROFILE_ORDER:
        if profile == "official_matcurvs_reproduction":
            required = [
                item
                for item in subjects
                if item["subject_type"] == "not_bundled_component"
            ]
        else:
            required = [
                item
                for item in subjects
                if item["subject_type"] == "manifest_asset"
                and profile in (item.get("profiles") or [])
            ]
        missing_ids = [
            item["subject_id"]
            for item in required
            if not item["gates"]["asset_present"]
        ]
        path_failures = [
            item["subject_id"]
            for item in required
            if not item["gates"]["path_contract_satisfied"]
        ]
        digest_failures = [
            item["subject_id"]
            for item in required
            if not item["gates"]["approved_digest_verified"]
        ]
        license_failures = [
            item["subject_id"]
            for item in required
            if not item["gates"]["license_evidence_approved"]
        ]
        admitted = bool(required) and all(
            all(
                item["gates"][gate]
                for gate in (
                    "asset_present",
                    "path_contract_satisfied",
                    "approved_digest_verified",
                    "license_evidence_approved",
                    "attribution_notice_ready",
                    "manifest_registered",
                )
            )
            for item in required
        )
        if profile == "official_matcurvs_reproduction":
            decision = "blocked_not_bundled_and_license"
        elif missing_ids:
            decision = "blocked_missing_asset_and_license"
        elif path_failures:
            decision = "blocked_path_and_license"
        else:
            decision = "blocked_license"
        profiles.append(
            {
                "profile": profile,
                "required_asset_count": len(required),
                "required_asset_ids": [item["subject_id"] for item in required],
                "present_asset_count": sum(
                    1 for item in required if item["gates"]["asset_present"]
                ),
                "missing_asset_ids": missing_ids,
                "path_failure_ids": path_failures,
                "digest_failure_ids": digest_failures,
                "license_failure_ids": license_failures,
                "admitted": admitted,
                "current_decision": decision,
                "allowed_claims": [] if not admitted else [profile],
                "denied_claims": [profile] if not admitted else [],
            }
        )

    gate_definitions = [
        {
            "gate": "asset_present",
            "requirement": "所需资产在选中的定位器上存在。",
        },
        {
            "gate": "path_contract_satisfied",
            "requirement": "定位器解析到批准的部署模型根内，或属于直接存在的项目相对资产；不得使用未管理符号链接或回退别名。",
        },
        {
            "gate": "approved_digest_verified",
            "requirement": "当前内容指纹与批准的参考摘要一致；只观测到目录哈希但没有批准值时，不通过本门禁。",
        },
        {
            "gate": "license_evidence_approved",
            "requirement": "已针对固定上游 revision 或训练数据谱系审核许可、商业使用和再分发证据。",
        },
        {
            "gate": "attribution_notice_ready",
            "requirement": "所需署名与 NOTICE 材料已经准备并随发布附带。",
        },
        {
            "gate": "manifest_registered",
            "requirement": "资产及批准摘要已经登记到审核后的 Manifest。",
        },
    ]
    rules = [
        "文件存在或历史上推理成功，不等于通过发布准入。",
        "指向未管理外部根的仓库符号链接只允许用于本地诊断，不得用于发布声明。",
        "回退路径不是 Manifest 的规范路径；发布前必须确定唯一权威路径。",
        "缺失的可选 profile 不得伪造；未安装并审核资产时，必须明确声明该 profile 不可用。",
        "官方 MatCurvs 复现声明必须使用已授权且匹配声明摘要的官方制品；当前项目训练 checkpoint 和启发式链路不能替代该声明。",
        "源码许可证不自动覆盖模型权重、训练数据或运行时缓存权重。",
        "每个被声明的 profile 必须让全部所需资产通过全部准入门禁，否则 `release_ready` 保持 `false`。",
    ]
    all_gate_failures = Counter()
    for item in subjects:
        for gate, passed in (item.get("gates") or {}).items():
            if not passed:
                all_gate_failures[gate] += 1
    summary = {
        "subject_count": len(subjects),
        "profile_count": len(profiles),
        "admitted_profile_count": sum(1 for item in profiles if item["admitted"]),
        "blocked_profile_count": sum(1 for item in profiles if not item["admitted"]),
        "release_eligible_subject_count": sum(
            1 for item in subjects if item["release_eligible"]
        ),
        "gate_failure_counts": dict(sorted(all_gate_failures.items())),
    }
    return {
        "schema_version": ADMISSION_POLICY_SCHEMA,
        "generated_at": _utc_now(),
        "inputs": {
            "model_inventory": {
                "path": MODEL_INVENTORY_REL.as_posix(),
                "sha256": inputs["model_inventory_sha256"],
            },
            "path_governance": {
                "sha256": _sha256_of_json(path_governance),
            },
            "license_matrix": {
                "sha256": _sha256_of_json(license_matrix),
            },
        },
        "policy": {
            "policy_id": "mat-ai/model-asset-release-admission/v1",
            "current_global_decision": "blocked",
            "release_ready": False,
            "rules": rules,
            "gate_definitions": gate_definitions,
        },
        "summary": summary,
        "profiles": profiles,
        "subjects": subjects,
        "boundaries": {
            "read_only_plan": True,
            "release_ready": False,
            "production_state_modified": False,
            "model_files_modified": False,
            "manifest_modified": False,
        },
    }


def _sha256_of_json(payload: Any) -> str:
    return hashlib.sha256(_json_text(payload).encode("utf-8")).hexdigest()


def build_wp6_governance_matrix(
    *,
    path_governance: Mapping[str, Any],
    license_matrix: Mapping[str, Any],
    admission_policy: Mapping[str, Any],
) -> dict[str, Any]:
    path_by_id = {
        str(item["asset_id"]): dict(item)
        for item in (path_governance.get("assets") or [])
        if isinstance(item, Mapping)
    }
    license_by_id = {
        str(item["subject_id"]): dict(item)
        for item in (license_matrix.get("subjects") or [])
        if isinstance(item, Mapping)
    }
    subjects: list[dict[str, Any]] = []
    for admission in admission_policy.get("subjects") or []:
        if not isinstance(admission, Mapping):
            continue
        subject_id = str(admission.get("subject_id") or "")
        path_item = path_by_id.get(subject_id) or {}
        license_item = license_by_id.get(subject_id) or {}
        subjects.append(
            {
                "asset_id": subject_id,
                "subject_type": admission.get("subject_type"),
                "asset_class": admission.get("asset_class"),
                "profiles": list(admission.get("profiles") or []),
                "presence_status": admission.get("presence_status"),
                "path_status": admission.get("path_status"),
                "digest_status": admission.get("digest_status"),
                "license_status": admission.get("license_status"),
                "declared_license_spdx": license_item.get("declared_license_spdx"),
                "release_status": admission.get("release_status"),
                "release_eligible": False,
                "priority": admission.get("priority"),
                "owner_roles": list(admission.get("owner_roles") or []),
                "reason_codes": list(admission.get("reason_codes") or []),
                "required_license_evidence": list(
                    license_item.get("required_evidence") or []
                ),
                "closure_conditions": list(admission.get("closure_conditions") or []),
                "path_policy": path_item.get("target_path_policy"),
            }
        )
    summary = {
        "subject_count": len(subjects),
        "manifest_asset_count": path_governance["summary"]["manifest_asset_count"],
        "external_symlink_asset_count": path_governance["summary"][
            "external_symlink_asset_count"
        ],
        "fallback_path_asset_count": path_governance["summary"][
            "fallback_path_asset_count"
        ],
        "missing_asset_count": path_governance["summary"]["missing_path_asset_count"],
        "not_bundled_asset_count": license_matrix["summary"][
            "not_bundled_component_count"
        ],
        "runtime_cache_asset_count": license_matrix["summary"][
            "runtime_cache_asset_count"
        ],
        "license_verified_count": license_matrix["summary"]["license_verified_count"],
        "blocked_profile_count": admission_policy["summary"]["blocked_profile_count"],
        "release_eligible_subject_count": 0,
        "release_ready": False,
    }
    return {
        "schema_version": GOVERNANCE_MATRIX_SCHEMA,
        "generated_at": _utc_now(),
        "summary": summary,
        "profiles": list(admission_policy.get("profiles") or []),
        "subjects": subjects,
        "policy": admission_policy.get("policy"),
        "boundaries": {
            "read_only_plan": True,
            "release_ready": False,
            "weights_modified": False,
            "manifest_modified": False,
            "production_state_modified": False,
        },
    }


def _short(value: Any, length: int = 12) -> str:
    if not value:
        return "—"
    text = str(value)
    return text if len(text) <= length else text[:length] + "…"


def _format_profiles(profiles: Sequence[str]) -> str:
    return ", ".join(f"`{profile}`" for profile in profiles) if profiles else "—"


def render_wp6_governance_markdown(
    *,
    path_governance: Mapping[str, Any],
    license_matrix: Mapping[str, Any],
    admission_policy: Mapping[str, Any],
    governance_matrix: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> str:
    path_summary = path_governance["summary"]
    license_summary = license_matrix["summary"]
    policy_summary = admission_policy["summary"]
    matrix_summary = governance_matrix["summary"]
    lines = [
        "# Stage 20 WP6.3：模型资产路径、许可与发布准入方案",
        "",
        f"- 方案状态：`{acceptance.get('status')}`。",
        f"- 方案完整性：`{str(acceptance.get('wp6_3_plan_complete')).lower()}`。",
        "- 发布就绪：`false`。",
        "- 本轮只生成治理方案和准入审计，不移动、复制、下载、训练或修改任何资产。",
        "",
        "## 结论",
        "",
        (
            f"当前已解析 {matrix_summary['manifest_asset_count']} 个 Manifest 资产，但模型存在、"
            "内容指纹匹配和具备发布许可不是同一件事。"
            f"其中 {path_summary['external_symlink_asset_count']} 个资产经外部符号链接解析，"
            f"{path_summary['fallback_path_asset_count']} 个资产使用回退路径，"
            f"{path_summary['missing_path_asset_count']} 个 RAG 资产缺失；"
            f"另有 {matrix_summary['not_bundled_asset_count']} 个官方 MatCurvs 权重未随仓库提供，"
            f"{matrix_summary['runtime_cache_asset_count']} 个 PaddleOCR 缓存权重未登记。"
        ),
        "",
        (
            f"许可矩阵共覆盖 {license_summary['subject_count']} 个对象，已批准许可数为 "
            f"{license_summary['license_verified_count']}。当前 {policy_summary['profile_count']} "
            f"个发布声明 profile 全部阻断，发布准入对象数为 "
            f"{policy_summary['release_eligible_subject_count']}。"
        ),
        "",
        "## 路径治理",
        "",
        "### 外部符号链接资产",
        "",
        "| 资产 | Profile | 当前解析 | 目标定位方式 | 关闭条件 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in path_governance["assets"]:
        if item["classification"] != "external_symlink":
            continue
        target = item["target_path_policy"]
        lines.append(
            "| `{asset}` | {profiles} | `{resolved}` → 项目外；symlink `{symlink}` | `{target}` | {exit_conditions} |".format(
                asset=item["asset_id"],
                profiles=_format_profiles(item["profiles"]),
                resolved=item["resolved_path"],
                symlink=", ".join(item["symlink_components"]),
                target=target["target_path_class"],
                exit_conditions="；".join(item["exit_conditions"]),
            )
        )

    lines.extend(
        [
            "",
            "### 回退路径资产",
            "",
            "| 资产 | 首个声明路径存在 | 当前解析路径 | 风险 | 关闭条件 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for item in path_governance["assets"]:
        if item["classification"] != "fallback_path":
            continue
        lines.append(
            f"| `{item['asset_id']}` | 否 | `{item['resolved_path']}` | "
            f"{', '.join(item['risk_codes'])} | {'；'.join(item['exit_conditions'])} |"
        )

    lines.extend(
        [
            "",
            "### 项目相对路径与缺失路径",
            "",
        ]
    )
    for item in path_governance["assets"]:
        if item["classification"] == "project_relative":
            lines.append(
                f"- `{item['asset_id']}`：路径契约已满足，当前路径 `{item['resolved_path']}`；"
                "仍因许可证据未批准而阻断。"
            )
    for item in path_governance["assets"]:
        if item["classification"] == "missing":
            lines.append(
                f"- `{item['asset_id']}`：缺失；不得创建占位权重或虚构摘要。若要声明 "
                f"{_format_profiles(item['profiles'])}，必须安装固定 revision 并完成指纹与许可审查，"
                "否则明确标记该 profile 不可用。"
            )

    lines.extend(
        [
            "",
            "## 许可审查矩阵",
            "",
            "| 对象 | 类别 | 存在状态 | 声明许可 | 审查状态 | 发布决定 | 优先级 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in license_matrix["subjects"]:
        declared = item.get("declared_license_spdx") or "未记录"
        lines.append(
            f"| `{item['subject_id']}` | `{item['asset_class']}` | "
            f"`{item['presence_status']}` | `{declared}` | `{item['license_status']}` | "
            f"`{item['release_decision']}` | `{item['priority']}` |"
        )

    lines.extend(
        [
            "",
            "主要审查规则：",
            "",
            "- Manifest 中的 SPDX 声明只是线索，不能自动视为许可批准。",
            "- 源码许可证不自动覆盖模型权重、训练数据或 PaddleOCR 缓存权重。",
            "- 公开上游模型按固定 revision 保存模型卡、许可证、商业使用和再分发条款以及署名要求。",
            "- 项目训练模型同时审查预训练 backbone、训练数据、合成数据和 checkpoint 再分发条款。",
            "- 官方 MatCurvs 权重未随仓库提供时，不得声明已复现官方权重；当前项目训练权重和启发式链路必须与官方复现口径分开。",
            "",
            "## 发布准入",
            "",
            "| Profile | 要求资产 | 存在 | 缺失 | 路径未闭合 | 摘要门禁失败 | 许可未批准 | 当前决定 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for profile in admission_policy["profiles"]:
        lines.append(
            f"| `{profile['profile']}` | {profile['required_asset_count']} | "
            f"{profile['present_asset_count']} | {len(profile['missing_asset_ids'])} | "
            f"{len(profile['path_failure_ids'])} | {len(profile['digest_failure_ids'])} | "
            f"{len(profile['license_failure_ids'])} | `{profile['current_decision']}` |"
        )

    lines.extend(
        [
            "",
            "准入门禁：",
            "",
        ]
    )
    for gate in admission_policy["policy"]["gate_definitions"]:
        lines.append(f"- `{gate['gate']}`：{gate['requirement']}")
    lines.extend(
        [
            "",
            "规则：",
            "",
        ]
    )
    for rule in admission_policy["policy"]["rules"]:
        lines.append(f"- {rule}")

    lines.extend(
        [
            "",
            "## 关闭顺序",
            "",
            "1. 固定发布声明范围：确认需要 `chat`、`full_demo`、`project_models`、`rag` 还是 `official_matcurvs_reproduction`，不允许用未声明 profile 代替。",
            "2. 统一路径：为 7 个外部符号链接资产建立批准的部署模型根；为 2 个回退路径资产选择唯一规范路径；为两个目录模型补充批准的目录树摘要。",
            "3. 完成许可审查：按资产类别补齐 upstream revision、训练数据 lineage、商业使用、再分发、署名和 NOTICE 证据；未批准前状态保持 `pending_review`。",
            "4. 处理可选和范围资产：RAG 两个模型若不在范围内则显式标记 `rag=unavailable`；官方 MatCurvs 两个权重保持范围外，除非取得授权并匹配摘要。",
            "5. 登记运行时缓存：把 3 个 PaddleOCR 缓存权重及其摘要、来源和许可纳入统一清单。",
            "6. 重跑 WP6.1、WP6.2 和 WP6.3；只有所有声明 profile 的所有门禁通过，才允许 WP7 将发布状态改为可审核。",
            "",
            "## 当前阻断项",
            "",
        ]
    )
    gate_failures = policy_summary.get("gate_failure_counts") or {}
    for gate, count in gate_failures.items():
        lines.append(f"- `{gate}`：{count} 个对象未通过。")

    lines.extend(
        [
            "",
            "## 机器可读文件",
            "",
            "- `docs/release/stage20/model_asset_governance_matrix.json`",
            "- `docs/release/stage20/wp6_model_dependencies/wp6_3_path_governance.json`",
            "- `docs/release/stage20/wp6_model_dependencies/wp6_3_license_review_matrix.json`",
            "- `docs/release/stage20/wp6_model_dependencies/wp6_3_release_admission_policy.json`",
            "- `docs/release/stage20/wp6_model_dependencies/wp6_3_acceptance.json`",
            "",
            "## 复现与验证",
            "",
            "```bash",
            '"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_asset_governance.py --overwrite --json',
            '"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage20_wp6_asset_governance.py',
            "```",
            "",
            "## 边界",
            "",
            "本报告是资产治理和准入方案，不替代权利人许可审查，也不代表模型权重已经完成发布授权。模型权重、Manifest、配置、数据、服务均未修改；`release_ready` 保持 `false`。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_wp6_3_acceptance(
    *,
    root: Path,
    inputs: Mapping[str, Any],
    path_governance: Mapping[str, Any],
    license_matrix: Mapping[str, Any],
    admission_policy: Mapping[str, Any],
    governance_matrix: Mapping[str, Any],
    artifact_paths: Mapping[str, Path],
    inputs_unchanged: bool,
    model_state_unchanged: bool,
) -> dict[str, Any]:
    path_summary = path_governance.get("summary") or {}
    license_summary = license_matrix.get("summary") or {}
    policy_summary = admission_policy.get("summary") or {}
    artifacts: dict[str, Any] = {}
    for key, path in artifact_paths.items():
        if key == "acceptance":
            artifacts[key] = {"path": path.relative_to(root).as_posix()}
        elif path.is_file():
            artifacts[key] = _artifact_record(root, path)
    checks = {
        "wp6_inputs_complete": bool(inputs.get("wp6_acceptance", {}).get("wp6_audit_complete")),
        "manifest_digest_matches_wp6_inventory": (
            inputs.get("manifest_sha256")
            == (inputs.get("model_inventory", {}).get("manifest") or {}).get("sha256")
        ),
        "external_symlink_assets_accounted": path_summary.get(
            "external_symlink_asset_count"
        )
        == EXPECTED_SYMLINK_ASSETS,
        "fallback_path_assets_accounted": path_summary.get("fallback_path_asset_count")
        == EXPECTED_FALLBACK_ASSETS,
        "missing_assets_accounted": path_summary.get("missing_path_asset_count")
        == EXPECTED_MISSING_ASSETS,
        "not_bundled_assets_accounted": license_summary.get(
            "not_bundled_component_count"
        )
        == EXPECTED_NOT_BUNDLED_ASSETS,
        "runtime_cache_assets_accounted": license_summary.get(
            "runtime_cache_asset_count"
        )
        == EXPECTED_RUNTIME_CACHE_ASSETS,
        "license_status_not_overstated": license_summary.get("license_verified_count")
        == 0,
        "all_profiles_blocked": policy_summary.get("admitted_profile_count") == 0
        and policy_summary.get("blocked_profile_count", 0) > 0,
        "release_ready_remains_false": (
            path_governance.get("boundaries", {}).get("release_ready") is False
            and admission_policy.get("policy", {}).get("release_ready") is False
            and governance_matrix.get("summary", {}).get("release_ready") is False
        ),
        "inputs_unchanged": inputs_unchanged,
        "model_file_state_unchanged": model_state_unchanged,
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": _utc_now(),
        "status": (
            "wp6_3_governance_plan_complete_release_blocked"
            if not failed_checks
            else "wp6_3_governance_plan_failed"
        ),
        "ok": not failed_checks,
        "wp6_3_plan_complete": not failed_checks,
        "release_ready": False,
        "model_files_modified": False,
        "manifest_modified": False,
        "production_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "checks": checks,
        "failed_checks": failed_checks,
        "summary": {
            "manifest_asset_count": path_summary.get("manifest_asset_count"),
            "external_symlink_asset_count": path_summary.get(
                "external_symlink_asset_count"
            ),
            "fallback_path_asset_count": path_summary.get("fallback_path_asset_count"),
            "missing_asset_count": path_summary.get("missing_path_asset_count"),
            "not_bundled_asset_count": license_summary.get(
                "not_bundled_component_count"
            ),
            "runtime_cache_asset_count": license_summary.get(
                "runtime_cache_asset_count"
            ),
            "license_review_subject_count": license_summary.get("subject_count"),
            "license_verified_count": license_summary.get("license_verified_count"),
            "profile_count": policy_summary.get("profile_count"),
            "blocked_profile_count": policy_summary.get("blocked_profile_count"),
            "release_eligible_subject_count": 0,
        },
        "artifacts": artifacts,
        "user_review_required": True,
    }


def run_stage20_wp6_asset_governance(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    final_output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build WP6.3 path, license and release-admission governance artifacts."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP6GovernanceError("project_root_missing")
    layout = _resolve_output_layout(
        root,
        output_dir=output_dir,
        final_output_dir=final_output_dir,
    )
    if not overwrite:
        existing = [
            path.relative_to(root).as_posix()
            for path in layout.values()
            if path.exists()
        ]
        if existing:
            raise Stage20WP6GovernanceError(
                "output_already_exists:" + ",".join(sorted(existing))
            )

    inputs_before = _input_snapshot(root)
    inputs = _load_inputs(root)
    model_before = _model_state_snapshot(root, inputs["model_inventory"])
    path_governance = build_wp6_path_governance(root, inputs)
    license_matrix = build_wp6_license_review_matrix(root, inputs)
    admission_policy = build_wp6_release_admission_policy(
        inputs,
        path_governance,
        license_matrix,
    )
    governance_matrix = build_wp6_governance_matrix(
        path_governance=path_governance,
        license_matrix=license_matrix,
        admission_policy=admission_policy,
    )

    _write_json_atomic(layout["path_governance"], path_governance)
    _write_json_atomic(layout["license_matrix"], license_matrix)
    _write_json_atomic(layout["admission_policy"], admission_policy)
    _write_json_atomic(layout["governance_matrix"], governance_matrix)

    provisional_acceptance = {
        "status": "wp6_3_governance_plan_complete_release_blocked",
        "wp6_3_plan_complete": True,
    }
    markdown = render_wp6_governance_markdown(
        path_governance=path_governance,
        license_matrix=license_matrix,
        admission_policy=admission_policy,
        governance_matrix=governance_matrix,
        acceptance=provisional_acceptance,
    )
    _write_text_atomic(layout["governance_markdown"], markdown)

    inputs_after = _input_snapshot(root)
    model_after = _model_state_snapshot(root, inputs["model_inventory"])
    acceptance = build_wp6_3_acceptance(
        root=root,
        inputs=inputs,
        path_governance=path_governance,
        license_matrix=license_matrix,
        admission_policy=admission_policy,
        governance_matrix=governance_matrix,
        artifact_paths=layout,
        inputs_unchanged=inputs_before == inputs_after,
        model_state_unchanged=model_before == model_after,
    )
    _write_json_atomic(layout["acceptance"], acceptance)

    return {
        **acceptance,
        "artifacts": {
            **acceptance["artifacts"],
            "wp6_3_acceptance": _artifact_record(root, layout["acceptance"]),
        },
    }


__all__ = [
    "ACCEPTANCE_NAME",
    "ACCEPTANCE_SCHEMA",
    "ADMISSION_POLICY_NAME",
    "ADMISSION_POLICY_SCHEMA",
    "DEFAULT_FINAL_OUTPUT_DIR_REL",
    "DEFAULT_OUTPUT_DIR_REL",
    "GOVERNANCE_MARKDOWN_NAME",
    "GOVERNANCE_MATRIX_NAME",
    "GOVERNANCE_MATRIX_SCHEMA",
    "LICENSE_MATRIX_NAME",
    "LICENSE_MATRIX_SCHEMA",
    "PATH_GOVERNANCE_NAME",
    "PATH_GOVERNANCE_SCHEMA",
    "Stage20WP6GovernanceError",
    "build_wp6_governance_matrix",
    "build_wp6_license_review_matrix",
    "build_wp6_path_governance",
    "build_wp6_release_admission_policy",
    "render_wp6_governance_markdown",
    "run_stage20_wp6_asset_governance",
]
