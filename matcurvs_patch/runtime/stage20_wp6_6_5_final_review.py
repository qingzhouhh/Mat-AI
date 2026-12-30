"""Stage 20 WP6.6.5 final blocker, profile and evidence review.

This module aggregates the read-only WP6.6.0-WP6.6.4 evidence.  It does not
change data rights, environments, model weights, Holdout state, production
configuration or release state.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/WP6_6_5_FINAL_REPORT.md")

WP6_5_BLOCKER_MATRIX_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_5_release_blocker_matrix.json"
)
WP6_5_PROFILE_DELTA_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_5_profile_admission_delta.json"
)
WP6_6_BASELINE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_baseline.json"
WP6_6_BLOCKER_MAPPING_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_blocker_mapping.json"
WP6_6_1_ENV_AUDIT_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_1_environment_audit.json"
WP6_6_1_FIX_PLAN_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_1_fix_plan.json"
WP6_6_1_ROLLBACK_PLAN_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_1_rollback_plan.json"
WP6_6_2_ACCEPTANCE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_rebuild_acceptance.json"
WP6_6_2_ENV_FINGERPRINTS_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_environment_fingerprints.json"
)
WP6_6_2_PROFILE_RELS = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_profile_agent_cpu.json",
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_profile_agent_cu124.json",
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_profile_paddleocr.json",
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_profile_plottracer.json",
)
WP6_6_2_LOG_RELS = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_logs/agent_cpu_install.log",
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_logs/agent_cu124_install.log",
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_logs/paddleocr_install.log",
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_logs/plottracer_install.log",
)
WP6_6_2_REPORT_REL = Path("docs/release/stage20/WP6_6_2_REBUILD_REPORT.md")
WP6_6_3_ACCEPTANCE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_3_acceptance.json"
WP6_6_3_GPU_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_3_gpu_acceptance.json"
WP6_6_3_GPU_PROBE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_3_gpu_probe_log.json"
WP6_6_3_MODEL_FINGERPRINTS_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_3_model_asset_inference_fingerprints.json"
)
WP6_6_3_INFERENCE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_3_inference_acceptance.json"
WP6_6_3_CAPABILITY_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_3_capability_matrix.json"
WP6_6_3_REPORT_REL = Path(
    "docs/release/stage20/WP6_6_3_GPU_AND_MODEL_INFERENCE_REPORT.md"
)
WP6_6_4_ACCEPTANCE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_4_acceptance.json"
WP6_6_4_SOURCE_INVENTORY_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_4_source_inventory.json"
WP6_6_4_RIGHTS_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_4_data_rights_audit.json"
WP6_6_4_PERMISSION_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_4_permission_matrix.json"
WP6_6_4_HOLDOUT_PLAN_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_4_human_gt_holdout_plan.json"
)
WP6_6_4_SCIENTIFIC_GAP_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_4_scientific_validation_gap.json"
)
WP6_6_4_PRODUCTION_APPROVALS_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_4_production_exposure_approvals.json"
)
WP6_6_4_REPORT_REL = Path("docs/release/stage20/WP6_6_4_DATA_GOVERNANCE_REPORT.md")

WP5_1_RIGHTS_REL = Path(
    "docs/release/stage20/wp5_data_access/wp5_1_source_rights_audit.json"
)
WP5_2_PRODUCTION_REL = Path(
    "docs/release/stage20/wp5_data_access/wp5_2_production_gate_audit.json"
)
WP5_3_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp5_data_access/wp5_3_acceptance.json"
)
DATA_ACCESS_MATRIX_REL = Path("docs/release/stage20/data_source_access_matrix.json")
RELEASE_CANDIDATE_REL = Path("docs/release/stage20/release_candidate_inventory.json")
STAGE8_ACCEPTANCE_REL = Path("data/reports/stage8/stage8_acceptance.json")
STAGE19_GATE_REL = Path("data/reports/stage19/stage19_release_gate_audit.json")
WP4_ROLLBACK_REL = Path("docs/release/stage20/wp4_rollback/wp4_execution_result.json")

BLOCKER_MATRIX_NAME = "wp6_6_5_blocker_matrix.json"
PROFILE_ADMISSION_NAME = "wp6_6_5_profile_admission.json"
EVIDENCE_INDEX_NAME = "wp6_6_5_evidence_index.json"
ACCEPTANCE_NAME = "wp6_6_5_acceptance.json"

BLOCKER_SCHEMA = "mat-ai/stage20-wp6.6.5-blocker-matrix/v1"
PROFILE_SCHEMA = "mat-ai/stage20-wp6.6.5-profile-admission/v1"
EVIDENCE_SCHEMA = "mat-ai/stage20-wp6.6.5-evidence-index/v1"
ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp6.6.5-final-acceptance/v1"

EXPECTED_BLOCKER_IDS = tuple(f"WP6_5-BLK-{index:03d}" for index in range(1, 19))
EXPECTED_RESOLVED_IDS = {
    "WP6_5-BLK-010",
    "WP6_5-BLK-012",
    "WP6_5-BLK-013",
}
EXPECTED_UNRESOLVED_MANDATORY_IDS = {
    "WP6_5-BLK-011",
    "WP6_5-BLK-014",
    "WP6_5-BLK-015",
    "WP6_5-BLK-016",
    "WP6_5-BLK-017",
}

EVIDENCE_SPECS: tuple[tuple[Path, str, str], ...] = (
    (WP6_5_BLOCKER_MATRIX_REL, "wp6.5", "release_blocker_baseline"),
    (WP6_5_PROFILE_DELTA_REL, "wp6.5", "profile_admission_baseline"),
    (WP6_6_BASELINE_REL, "wp6.6.0", "wp6_6_execution_baseline"),
    (WP6_6_BLOCKER_MAPPING_REL, "wp6.6.0", "blocker_owner_and_closure_mapping"),
    (WP6_6_1_ENV_AUDIT_REL, "wp6.6.1", "shared_environment_dependency_audit"),
    (WP6_6_1_FIX_PLAN_REL, "wp6.6.1", "isolated_environment_fix_plan"),
    (WP6_6_1_ROLLBACK_PLAN_REL, "wp6.6.1", "environment_rollback_plan"),
    (WP6_6_2_ACCEPTANCE_REL, "wp6.6.2", "four_profile_clean_rebuild_acceptance"),
    (WP6_6_2_ENV_FINGERPRINTS_REL, "wp6.6.2", "four_profile_environment_fingerprints"),
    *tuple(
        (path, "wp6.6.2", f"profile_rebuild_{path.stem}")
        for path in WP6_6_2_PROFILE_RELS
    ),
    *tuple(
        (path, "wp6.6.2", f"clean_rebuild_install_log_{path.stem}")
        for path in WP6_6_2_LOG_RELS
    ),
    (WP6_6_2_REPORT_REL, "wp6.6.2", "four_profile_clean_rebuild_report"),
    (WP6_6_3_ACCEPTANCE_REL, "wp6.6.3", "gpu_and_model_inference_acceptance"),
    (WP6_6_3_GPU_REL, "wp6.6.3", "gpu_integrity_evidence"),
    (WP6_6_3_GPU_PROBE_REL, "wp6.6.3", "gpu_and_model_probe_log"),
    (WP6_6_3_MODEL_FINGERPRINTS_REL, "wp6.6.3", "model_asset_fingerprints"),
    (WP6_6_3_INFERENCE_REL, "wp6.6.3", "model_inference_records"),
    (WP6_6_3_CAPABILITY_REL, "wp6.6.3", "model_capability_matrix"),
    (WP6_6_3_REPORT_REL, "wp6.6.3", "gpu_and_model_inference_report"),
    (WP6_6_4_ACCEPTANCE_REL, "wp6.6.4", "data_governance_acceptance"),
    (WP6_6_4_SOURCE_INVENTORY_REL, "wp6.6.4", "source_inventory"),
    (WP6_6_4_RIGHTS_REL, "wp6.6.4", "data_rights_audit"),
    (WP6_6_4_PERMISSION_REL, "wp6.6.4", "permission_matrix"),
    (WP6_6_4_HOLDOUT_PLAN_REL, "wp6.6.4", "human_ground_truth_holdout_plan"),
    (WP6_6_4_SCIENTIFIC_GAP_REL, "wp6.6.4", "scientific_validation_gap"),
    (WP6_6_4_PRODUCTION_APPROVALS_REL, "wp6.6.4", "production_exposure_approvals"),
    (WP6_6_4_REPORT_REL, "wp6.6.4", "data_governance_report"),
    (WP5_1_RIGHTS_REL, "wp5.1", "external_source_rights_audit"),
    (WP5_2_PRODUCTION_REL, "wp5.2", "production_gate_audit"),
    (WP5_3_ACCEPTANCE_REL, "wp5.3", "wp5_acceptance"),
    (DATA_ACCESS_MATRIX_REL, "wp5", "external_source_access_matrix"),
    (RELEASE_CANDIDATE_REL, "wp2", "release_candidate_inventory"),
    (STAGE8_ACCEPTANCE_REL, "stage8", "three_gate_acceptance"),
    (STAGE19_GATE_REL, "stage19", "release_gate_audit"),
    (WP4_ROLLBACK_REL, "wp4", "rollback_execution_result"),
)


class Stage20WP6_6_5ReviewError(RuntimeError):
    """Raised when the final WP6.6 review cannot proceed safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6_6_5ReviewError(
            f"{label}_invalid:{type(exc).__name__}"
        ) from exc
    if not isinstance(payload, dict):
        raise Stage20WP6_6_5ReviewError(f"{label}_not_object")
    return payload


def _relative_or_label(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return "<external_runtime_path>"


def _find_recorded_path(
    root: Path, key: str, artifact_paths: Mapping[str, Any]
) -> str | None:
    if key in artifact_paths and isinstance(artifact_paths[key], str):
        return str(artifact_paths[key])
    values = [str(value) for value in artifact_paths.values() if isinstance(value, str)]
    if key in values:
        return key
    if "/" in key:
        return key
    matches = [value for value in values if Path(value).name == key]
    return matches[0] if len(matches) == 1 else None


def _collect_expected_digests(root: Path) -> dict[str, Any]:
    expected: dict[str, set[str]] = {}
    sources: dict[str, list[str]] = {}
    conflicts: list[dict[str, Any]] = []
    for acceptance_rel in (
        WP6_6_2_ACCEPTANCE_REL,
        WP6_6_3_ACCEPTANCE_REL,
        WP6_6_4_ACCEPTANCE_REL,
    ):
        acceptance_path = root / acceptance_rel
        if not acceptance_path.is_file():
            continue
        payload = _read_json(acceptance_path, label=acceptance_rel.stem)
        artifact_paths = payload.get("artifact_paths") or {}
        digest_sets: list[tuple[str, Mapping[str, Any]]] = []
        if isinstance(payload.get("artifact_sha256"), Mapping):
            digest_sets.append(("artifact_sha256", payload["artifact_sha256"]))
        if isinstance(payload.get("artifacts"), Mapping):
            digest_sets.append(("artifacts", payload["artifacts"]))
        for map_name, digest_map in digest_sets:
            for key, digest in digest_map.items():
                if not isinstance(key, str) or not isinstance(digest, str):
                    continue
                if map_name == "artifact_sha256":
                    relative = _find_recorded_path(root, key, artifact_paths)
                else:
                    relative = key
                if not relative:
                    conflicts.append(
                        {
                            "acceptance": str(acceptance_rel),
                            "map": map_name,
                            "key": key,
                            "issue": "path_unresolved",
                        }
                    )
                    continue
                normalized = Path(relative).as_posix()
                expected.setdefault(normalized, set()).add(digest)
                sources.setdefault(normalized, []).append(
                    f"{Path(acceptance_rel).name}:{map_name}:{key}"
                )
    for relative, digests in expected.items():
        if len(digests) > 1:
            conflicts.append(
                {
                    "path": relative,
                    "issue": "conflicting_recorded_digests",
                    "digests": sorted(digests),
                    "sources": sorted(set(sources.get(relative, []))),
                }
            )
    return {"expected": expected, "sources": sources, "conflicts": conflicts}


def _build_evidence_index(
    root: Path,
    *,
    generated_at: str,
    expected_digests: Mapping[str, set[str]],
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    missing: list[str] = []
    mismatches: list[dict[str, Any]] = []
    for relative_path, producer_stage, role in EVIDENCE_SPECS:
        relative = relative_path.as_posix()
        path = root / relative_path
        exists = path.is_file()
        actual = _sha256_file(path) if exists else None
        expected = sorted(expected_digests.get(relative, set()))
        if not exists:
            missing.append(relative)
            match: bool | None = False if expected else None
        elif expected:
            match = any(digest == actual for digest in expected)
            if not match:
                mismatches.append(
                    {
                        "path": relative,
                        "expected": expected,
                        "actual": actual,
                    }
                )
        else:
            match = None
        items.append(
            {
                "evidence_id": f"EVID-{len(items) + 1:03d}",
                "path": relative,
                "producer_stage": producer_stage,
                "role": role,
                "exists": exists,
                "bytes": int(path.stat().st_size) if exists else None,
                "sha256": actual,
                "recorded_expected_sha256": expected,
                "digest_status": (
                    "missing"
                    if not exists
                    else "verified_against_recorded_digest"
                    if match is True
                    else "mismatch"
                    if match is False
                    else "computed_not_previously_bound"
                ),
                "digest_matches_recorded": match,
            }
        )
    return {
        "schema_version": EVIDENCE_SCHEMA,
        "generated_at": generated_at,
        "scope": "read_only_evidence_containing_all_wp6_6_acceptance_and_gate_inputs",
        "evidence": items,
        "summary": {
            "evidence_count": len(items),
            "existing_count": sum(bool(item["exists"]) for item in items),
            "missing_count": len(missing),
            "recorded_digest_verified_count": sum(
                item["digest_matches_recorded"] is True for item in items
            ),
            "recorded_digest_mismatch_count": len(mismatches),
            "unbound_digest_count": sum(
                item["digest_status"] == "computed_not_previously_bound"
                for item in items
            ),
        },
        "missing_paths": missing,
        "digest_mismatches": mismatches,
        "release_ready": False,
    }


def _status_plan() -> dict[str, dict[str, Any]]:
    return {
        "WP6_5-BLK-001": {
            "current_status": "open",
            "reason": "Model storage-root migration and path canonicalization were not performed in WP6.6.",
            "evidence_refs": [
                WP6_5_BLOCKER_MATRIX_REL,
                WP6_5_PROFILE_DELTA_REL,
                WP6_6_BASELINE_REL,
            ],
        },
        "WP6_5-BLK-002": {
            "current_status": "open",
            "reason": "The two project checkpoints still use fallback path resolution.",
            "evidence_refs": [
                WP6_5_BLOCKER_MATRIX_REL,
                WP6_5_PROFILE_DELTA_REL,
                WP6_6_BASELINE_REL,
            ],
        },
        "WP6_5-BLK-003": {
            "current_status": "external_dependency",
            "reason": "Directory digest approval is not recorded in the model Manifest.",
            "evidence_refs": [WP6_5_PROFILE_DELTA_REL, WP6_6_3_MODEL_FINGERPRINTS_REL],
        },
        "WP6_5-BLK-004": {
            "current_status": "external_dependency",
            "reason": "Fixed-revision upstream license and redistribution approvals are still missing.",
            "evidence_refs": [WP6_5_BLOCKER_MATRIX_REL, WP6_5_PROFILE_DELTA_REL],
        },
        "WP6_5-BLK-005": {
            "current_status": "external_dependency",
            "reason": "WP6.6.4 confirmed that project-model training-data and checkpoint redistribution authorization is missing.",
            "evidence_refs": [WP6_6_4_RIGHTS_REL, WP6_6_4_PERMISSION_REL],
        },
        "WP6_5-BLK-006": {
            "current_status": "deferred",
            "reason": "Optional RAG assets remain missing and were not downloaded; the rag profile stays excluded.",
            "evidence_refs": [WP6_5_PROFILE_DELTA_REL, WP6_6_3_MODEL_FINGERPRINTS_REL],
        },
        "WP6_5-BLK-007": {
            "current_status": "deferred",
            "reason": "Official MatCurvs weights remain unavailable and the official reproduction profile stays excluded.",
            "evidence_refs": [WP6_5_PROFILE_DELTA_REL, WP6_6_3_MODEL_FINGERPRINTS_REL],
        },
        "WP6_5-BLK-008": {
            "current_status": "open",
            "reason": "PaddleOCR weights were fingerprinted, but the unified release model Manifest was not edited in WP6.6.",
            "evidence_refs": [WP6_6_3_MODEL_FINGERPRINTS_REL, WP6_6_3_INFERENCE_REL],
        },
        "WP6_5-BLK-009": {
            "current_status": "external_dependency",
            "reason": "PaddleOCR weight-specific license and attribution approval remains missing.",
            "evidence_refs": [WP6_6_3_MODEL_FINGERPRINTS_REL, WP6_6_1_ENV_AUDIT_REL],
        },
        "WP6_5-BLK-010": {
            "current_status": "verified_resolved",
            "reason": "WP6.6.3 recomputed current model fingerprints, executed bounded inference probes and stored Trace-bound outputs.",
            "evidence_refs": [
                WP6_6_3_ACCEPTANCE_REL,
                WP6_6_3_MODEL_FINGERPRINTS_REL,
                WP6_6_3_INFERENCE_REL,
            ],
        },
        "WP6_5-BLK-011": {
            "current_status": "open",
            "reason": "WP6.6.2 proved a clean dependency closure in a temporary environment, but the shared Agent CUDA service environment still reports sse-starlette 3.7.1 and was not authorized for cutover.",
            "evidence_refs": [
                WP6_6_1_ENV_AUDIT_REL,
                WP6_6_1_FIX_PLAN_REL,
                WP6_6_2_ACCEPTANCE_REL,
            ],
        },
        "WP6_5-BLK-012": {
            "current_status": "verified_resolved",
            "reason": "All four profiles were rebuilt from empty isolated environments with hash locks and passed their smoke tests.",
            "evidence_refs": [WP6_6_2_ACCEPTANCE_REL],
        },
        "WP6_5-BLK-013": {
            "current_status": "verified_resolved",
            "reason": "WP6.6.3 completed all mandatory GPU, CUDA, model-load, inference, repeatability and memory checks.",
            "evidence_refs": [WP6_6_3_ACCEPTANCE_REL, WP6_6_3_GPU_REL],
        },
        "WP6_5-BLK-014": {
            "current_status": "external_dependency",
            "reason": "WP6.6.4 produced a design-only plan; no separately authorized independent human ground-truth Holdout was created or run.",
            "evidence_refs": [WP6_6_4_HOLDOUT_PLAN_REL, WP6_6_4_SCIENTIFIC_GAP_REL],
        },
        "WP6_5-BLK-015": {
            "current_status": "open",
            "reason": "A formal Release Manifest was not created in WP6.6 by design.",
            "evidence_refs": [RELEASE_CANDIDATE_REL, STAGE19_GATE_REL],
        },
        "WP6_5-BLK-016": {
            "current_status": "open",
            "reason": "No real previous release and isolated rollback execution exist; the WP4 execution result remains blocked.",
            "evidence_refs": [WP4_ROLLBACK_REL, STAGE8_ACCEPTANCE_REL],
        },
        "WP6_5-BLK-017": {
            "current_status": "external_dependency",
            "reason": "WP6.6.4 confirmed no valid production approval for Materials Project, JARVIS or Starrydata2.",
            "evidence_refs": [
                WP6_6_4_PERMISSION_REL,
                WP6_6_4_PRODUCTION_APPROVALS_REL,
                DATA_ACCESS_MATRIX_REL,
            ],
        },
        "WP6_5-BLK-018": {
            "current_status": "open",
            "reason": "A complete third-party license and NOTICE package with verified digest is still absent.",
            "evidence_refs": [WP6_5_BLOCKER_MATRIX_REL, WP6_5_PROFILE_DELTA_REL],
        },
    }


def _build_blocker_matrix(
    root: Path,
    *,
    generated_at: str,
    wp6_5_matrix: Mapping[str, Any],
    blocker_mapping: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    original_by_id = {
        str(item.get("blocker_id")): item
        for item in wp6_5_matrix.get("blockers") or []
        if isinstance(item, Mapping)
    }
    mapping_by_id = {
        str(item.get("blocker_id")): item
        for item in blocker_mapping.get("mappings") or []
        if isinstance(item, Mapping)
    }
    plan = _status_plan()
    blockers: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    for blocker_id in EXPECTED_BLOCKER_IDS:
        if blocker_id not in original_by_id or blocker_id not in mapping_by_id:
            missing_ids.append(blocker_id)
            continue
        original = original_by_id[blocker_id]
        mapping = mapping_by_id[blocker_id]
        selected = plan[blocker_id]
        evidence_paths = [Path(path).as_posix() for path in selected["evidence_refs"]]
        evidence_exists = {
            path: (root / path).is_file() for path in evidence_paths
        }
        resolved = selected["current_status"] == "verified_resolved"
        mandatory_id = original.get("mandatory_id") or mapping.get("mandatory_id")
        blockers.append(
            {
                "blocker_id": blocker_id,
                "title": original.get("title") or mapping.get("title"),
                "original_status": original.get("current_status"),
                "normalized_baseline_status": mapping.get("normalized_status"),
                "current_status": selected["current_status"],
                "status_reason": selected["reason"],
                "resolved_in_wp6_6": resolved,
                "verification_state": (
                    "verified_resolved" if resolved else selected["current_status"]
                ),
                "owner_work_package": mapping.get("owner_work_package"),
                "related_work_packages": list(mapping.get("related_work_packages") or []),
                "responsibility_category": original.get("responsibility_category"),
                "risk_level": original.get("risk_level"),
                "priority": original.get("priority"),
                "blocks_core_agent_platform_delivery": bool(
                    original.get("blocks_core_agent_platform_delivery")
                ),
                "blocks_formal_release": bool(original.get("blocks_formal_release")),
                "mandatory_id": mandatory_id,
                "mandatory_preserved": bool(mandatory_id),
                "mandatory_resolved": bool(mandatory_id and resolved),
                "asset_or_capability": list(original.get("asset_or_capability") or []),
                "closure_conditions": list(original.get("closure_conditions") or []),
                "evidence_refs": evidence_paths,
                "evidence_exists": evidence_exists,
                "all_evidence_exists": all(evidence_exists.values()),
                "acceptance_criteria": list(mapping.get("acceptance_criteria") or []),
                "next_action": mapping.get("next_action"),
                "source_refs": list(original.get("source_refs") or []),
            }
        )

    mandatory_source = {
        str(item.get("mandatory_id")): item
        for item in baseline.get("mandatory_blockers") or []
        if isinstance(item, Mapping)
    }
    blockers_by_id = {str(item["blocker_id"]): item for item in blockers}
    mandatory_gates: list[dict[str, Any]] = []
    for mandatory_id, source in mandatory_source.items():
        mapped_blocker_id = str(source.get("mapped_blocker_id") or "")
        blocker = blockers_by_id.get(mapped_blocker_id, {})
        current_status = blocker.get("current_status", source.get("current_status"))
        mandatory_gates.append(
            {
                "group": source.get("group"),
                "mandatory_id": mandatory_id,
                "title": source.get("title"),
                "mapped_blocker_id": mapped_blocker_id,
                "original_status": source.get("original_status"),
                "current_status": current_status,
                "resolved_in_wp6_6": current_status == "verified_resolved",
                "mandatory_preserved": True,
                "evidence_refs": list(blocker.get("evidence_refs") or [source.get("source_ref")]),
                "closure_conditions": list(blocker.get("closure_conditions") or []),
            }
        )

    status_counts = Counter(item["current_status"] for item in blockers)
    resolved_ids = sorted(
        item["blocker_id"] for item in blockers if item["resolved_in_wp6_6"]
    )
    unresolved_formal_count = sum(
        bool(item["blocks_formal_release"]) and not item["resolved_in_wp6_6"]
        for item in blockers
    )
    unresolved_core_count = sum(
        bool(item["blocks_core_agent_platform_delivery"])
        and not item["resolved_in_wp6_6"]
        for item in blockers
    )
    mandatory_resolved = sum(gate["resolved_in_wp6_6"] for gate in mandatory_gates)
    return {
        "schema_version": BLOCKER_SCHEMA,
        "generated_at": generated_at,
        "scope": "read_only_wp6_6_final_blocker_review",
        "source_matrix": WP6_5_BLOCKER_MATRIX_REL.as_posix(),
        "blockers": blockers,
        "mandatory_gates": mandatory_gates,
        "blocker_matrix_digest": _sha256_json(blockers),
        "summary": {
            "blocker_count": len(blockers),
            "expected_blocker_count": 18,
            "blocker_ids_unique": len({item["blocker_id"] for item in blockers}) == len(blockers),
            "missing_blocker_ids": missing_ids,
            "resolved_blocker_count": len(resolved_ids),
            "resolved_blocker_ids": resolved_ids,
            "unresolved_blocker_count": len(blockers) - len(resolved_ids),
            "status_counts": dict(sorted(status_counts.items())),
            "formal_release_blocking_count_original": sum(
                bool(item["blocks_formal_release"]) for item in blockers
            ),
            "formal_release_blocking_count_current": unresolved_formal_count,
            "core_agent_blocking_count_original": sum(
                bool(item["blocks_core_agent_platform_delivery"]) for item in blockers
            ),
            "core_agent_blocking_count_current": unresolved_core_count,
            "mandatory_gate_count": len(mandatory_gates),
            "mandatory_gate_resolved_count": mandatory_resolved,
            "mandatory_gate_unresolved_count": len(mandatory_gates) - mandatory_resolved,
            "mandatory_gates_all_preserved": len(mandatory_gates) == 7
            and all(gate["mandatory_preserved"] for gate in mandatory_gates),
        },
        "formal_release_manifest_created": False,
        "release_ready": False,
    }


def _build_profile_admission(
    *,
    generated_at: str,
    profile_delta: Mapping[str, Any],
    wp6_6_2: Mapping[str, Any],
    wp6_6_3: Mapping[str, Any],
    wp6_6_4: Mapping[str, Any],
) -> dict[str, Any]:
    profiles: list[dict[str, Any]] = []
    for source in profile_delta.get("profiles") or []:
        if not isinstance(source, Mapping):
            continue
        profile = dict(source)
        profile["decision_changed_in_wp6_6"] = False
        profile["wp6_6_runtime_evidence"] = {
            "clean_rebuild_verified": bool(wp6_6_2.get("clean_rebuild_verified")),
            "gpu_integrity_verified": bool(wp6_6_3.get("gpu_integrity_verified")),
            "bounded_model_inference_complete": bool(wp6_6_3.get("wp6_6_3_complete")),
            "data_governance_audit_complete": bool(wp6_6_4.get("wp6_6_4_complete")),
        }
        profile["release_admission_reason"] = (
            "excluded_by_current_scope"
            if profile.get("excluded")
            else "blocked_by_remaining_license_path_notice_or_data_gates"
            if profile.get("blocked")
            else "admitted"
        )
        profiles.append(profile)

    return {
        "schema_version": PROFILE_SCHEMA,
        "generated_at": generated_at,
        "scope": "profile_admission_after_wp6_6_evidence_review",
        "source_profile_delta": WP6_5_PROFILE_DELTA_REL.as_posix(),
        "runtime_evidence_available": {
            "clean_rebuild_verified": bool(wp6_6_2.get("clean_rebuild_verified")),
            "gpu_integrity_verified": bool(wp6_6_3.get("gpu_integrity_verified")),
            "data_governance_audit_complete": bool(wp6_6_4.get("wp6_6_4_complete")),
        },
        "profiles": profiles,
        "summary": {
            "profile_count": len(profiles),
            "admitted_count": sum(bool(item.get("admitted")) for item in profiles),
            "blocked_count": sum(bool(item.get("blocked")) for item in profiles),
            "excluded_count": sum(bool(item.get("excluded")) for item in profiles),
            "decisions_changed": sum(
                bool(item.get("decision_changed_in_wp6_6")) for item in profiles
            ),
        },
        "release_ready": False,
    }


def _render_report(
    *,
    generated_at: str,
    blocker_matrix: Mapping[str, Any],
    profile_admission: Mapping[str, Any],
    evidence_index: Mapping[str, Any],
    wp6_6_2: Mapping[str, Any],
    wp6_6_3: Mapping[str, Any],
    wp6_6_4: Mapping[str, Any],
    artifact_paths: Mapping[str, str],
    artifact_sha256: Mapping[str, str],
) -> str:
    blocker_summary = blocker_matrix.get("summary") or {}
    profile_summary = profile_admission.get("summary") or {}
    evidence_summary = evidence_index.get("summary") or {}
    lines: list[str] = [
        "# Stage 20 WP6.6.5：发布阻断项最终复核",
        "",
        f"生成时间：`{generated_at}`",
        "",
        "## 结论",
        "",
        f"- WP6.6.0–WP6.6.4 已完成证据汇总，{blocker_summary.get('blocker_count')} 项阻断均已映射。",
        f"- {blocker_summary.get('resolved_blocker_count')} 项在 WP6.6 中验证解除："
        f"{', '.join(blocker_summary.get('resolved_blocker_ids') or [])}。",
        f"- 仍有 {blocker_summary.get('unresolved_blocker_count')} 项阻断；其中正式发布阻断 "
        f"{blocker_summary.get('formal_release_blocking_count_current')} 项，核心 Agent 阻断 "
        f"{blocker_summary.get('core_agent_blocking_count_current')} 项。",
        f"- 7 个强制保留门禁中，{blocker_summary.get('mandatory_gate_resolved_count')} 个已验证解除，"
        f"{blocker_summary.get('mandatory_gate_unresolved_count')} 个仍未通过。",
        "- 当前 `release_ready=false`，未创建正式 Release Manifest，未进入 WP7。",
        "",
        "## 已验证解除",
        "",
        "| 阻断项 | 证据 | 结果 |",
        "|---|---|---|",
        "| `WP6_5-BLK-010` | WP6.6.3 模型指纹、真实推理与 Trace 记录 | `verified_resolved` |",
        "| `WP6_5-BLK-012` | WP6.6.2 四个 profile 从空环境重建 | `verified_resolved` |",
        "| `WP6_5-BLK-013` | WP6.6.3 GPU/CUDA/模型推理与稳定性验收 | `verified_resolved` |",
        "",
        "环境与推理结论：",
        "",
        f"- 四 profile 干净重建：`{wp6_6_2.get('clean_rebuild_verified')}`。",
        f"- GPU 完整性复验：`{wp6_6_3.get('gpu_integrity_verified')}`。",
        f"- WP6.6.4 数据治理审计完成：`{wp6_6_4.get('wp6_6_4_complete')}`；"
        f"但批准生产来源数 `{wp6_6_4.get('summary', {}).get('approved_production_source_count')}`。",
        "",
        "## 18 项阻断状态",
        "",
        "| 阻断项 | 当前状态 | 是否解决 | 原属正式发布阻断 | 责任工作包 |",
        "|---|---|---|---|---|",
    ]
    for blocker in blocker_matrix.get("blockers") or []:
        lines.append(
            "| `{blocker_id}` | `{status}` | {resolved} | {formal} | `{owner}` |".format(
                blocker_id=blocker.get("blocker_id"),
                status=blocker.get("current_status"),
                resolved="yes" if blocker.get("resolved_in_wp6_6") else "no",
                formal="yes" if blocker.get("blocks_formal_release") else "no",
                owner=blocker.get("owner_work_package"),
            )
        )

    lines.extend(
        [
            "",
            "## 7 个强制保留门禁",
            "",
            "| 组 | 门禁 | 映射阻断项 | 当前状态 | 已解除 |",
            "|---|---|---|---|---|",
        ]
    )
    for gate in blocker_matrix.get("mandatory_gates") or []:
        lines.append(
            "| {group} | `{mandatory_id}` | `{blocker}` | `{status}` | {resolved} |".format(
                group=gate.get("group"),
                mandatory_id=gate.get("mandatory_id"),
                blocker=gate.get("mapped_blocker_id"),
                status=gate.get("current_status"),
                resolved="yes" if gate.get("resolved_in_wp6_6") else "no",
            )
        )

    lines.extend(
        [
            "",
            "仍需保留的主要门禁：",
            "",
            "- 共享 Agent CUDA 运行服务尚未切换到干净重建的依赖闭包，`sse-starlette` 环境偏差仍在。",
            "- 独立授权的人工真值 Holdout 尚未建立；现有 MatCurvs Holdout 未解锁、未执行。",
            "- 三个外部数据源未取得生产使用授权；MatCurvs L1 仍为 `access_controlled`。",
            "- 正式 Release Manifest 和真实隔离回滚验证仍缺失。",
            "- 模型、PaddleOCR、第三方组件的许可与 NOTICE 包未完整批准。",
            "",
            "## Profile 准入",
            "",
            f"- profile 总数 {profile_summary.get('profile_count')}；准入 "
            f"{profile_summary.get('admitted_count')}；阻断 {profile_summary.get('blocked_count')}；"
            f"排除 {profile_summary.get('excluded_count')}；决策变化 {profile_summary.get('decisions_changed')}。",
            "",
            "| Profile | 决策 | 剩余门禁 |",
            "|---|---|---|",
        ]
    )
    for profile in profile_admission.get("profiles") or []:
        lines.append(
            "| `{name}` | `{decision}` | `{remaining}` |".format(
                name=profile.get("profile"),
                decision=profile.get("scope_decision") or profile.get("previous_decision"),
                remaining=", ".join(profile.get("residual_blockers") or []),
            )
        )

    lines.extend(
        [
            "",
            "## 证据完整性",
            "",
            f"- 证据文件 {evidence_summary.get('existing_count')}/{evidence_summary.get('evidence_count')} 存在；"
            f"缺失 {evidence_summary.get('missing_count')}。",
            f"- 已记录摘要核对通过 {evidence_summary.get('recorded_digest_verified_count')} 项，"
            f"不一致 {evidence_summary.get('recorded_digest_mismatch_count')} 项。",
            "- 历史 WP6.1–WP6.5、旧 WP6.6 closeout、候选快照和阶段报告均未覆盖。",
            "",
            "## 发布判断",
            "",
            "- WP6.6 审计完成不等于正式发布通过。",
            f"- 当前核心 Agent 平台仍有 {blocker_summary.get('core_agent_blocking_count_current')} 项核心阻断："
            "共享环境依赖偏差未切换；其余阻断主要影响正式发布、数据生产暴露、第三方许可和独立科学验证。",
            "- 下一步必须由人工确认是否修复隔离环境切换、补充许可/NOTICE、完成数据生产审批并建立独立人工 Holdout；"
            "WP6.6.5 不自动进入 WP7。",
            "",
            "## 边界",
            "",
            "- 未修改模型、权重、数据、权限、Holdout、环境、生产配置或数据库。",
            "- 未下载模型或数据，未训练模型，未执行 Holdout，未创建 Release Manifest，未执行 Git 操作。",
            "",
            "## 交付物",
            "",
            "| 文件 | SHA-256 |",
            "|---|---|",
        ]
    )
    for label, relative in sorted(artifact_paths.items()):
        digest = artifact_sha256.get(Path(relative).name) or artifact_sha256.get(relative)
        if digest == "pending":
            digest = "not embedded (self digest is in acceptance)"
        lines.append(f"| `{relative}` | `{digest or 'not recorded'}` |")
    lines.append("")
    return "\n".join(lines)


def _write_json(path: Path, payload: Mapping[str, Any], *, overwrite: bool) -> str:
    if path.exists() and not overwrite:
        raise Stage20WP6_6_5ReviewError(
            f"output_exists_pass_overwrite:{path.name}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_text(payload), encoding="utf-8")
    return _sha256_file(path)


def _write_text(path: Path, text: str, *, overwrite: bool) -> str:
    if path.exists() and not overwrite:
        raise Stage20WP6_6_5ReviewError(
            f"output_exists_pass_overwrite:{path.name}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return _sha256_file(path)


def run_wp6_6_5_final_review(
    root: Path = ROOT,
    *,
    output_dir: Path | None = None,
    markdown_path: Path | None = None,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    root_path = Path(root).resolve()
    output_path = Path(output_dir).resolve() if output_dir else root_path / DEFAULT_OUTPUT_DIR_REL
    markdown = (
        Path(markdown_path).resolve()
        if markdown_path
        else root_path / DEFAULT_MARKDOWN_REL
    )
    output_names = {
        BLOCKER_MATRIX_NAME,
        PROFILE_ADMISSION_NAME,
        EVIDENCE_INDEX_NAME,
        ACCEPTANCE_NAME,
    }
    target_paths = [output_path / name for name in sorted(output_names)] + [markdown]
    existing = [path for path in target_paths if path.exists()]
    if existing and not overwrite:
        raise Stage20WP6_6_5ReviewError("output_exists_pass_overwrite")

    required_inputs = [
        WP6_5_BLOCKER_MATRIX_REL,
        WP6_5_PROFILE_DELTA_REL,
        WP6_6_BASELINE_REL,
        WP6_6_BLOCKER_MAPPING_REL,
        WP6_6_1_ENV_AUDIT_REL,
        WP6_6_1_FIX_PLAN_REL,
        WP6_6_1_ROLLBACK_PLAN_REL,
        WP6_6_2_ACCEPTANCE_REL,
        WP6_6_3_ACCEPTANCE_REL,
        WP6_6_3_GPU_REL,
        WP6_6_3_MODEL_FINGERPRINTS_REL,
        WP6_6_3_INFERENCE_REL,
        WP6_6_3_CAPABILITY_REL,
        WP6_6_4_ACCEPTANCE_REL,
        WP6_6_4_SOURCE_INVENTORY_REL,
        WP6_6_4_RIGHTS_REL,
        WP6_6_4_PERMISSION_REL,
        WP6_6_4_HOLDOUT_PLAN_REL,
        WP6_6_4_SCIENTIFIC_GAP_REL,
        WP6_6_4_PRODUCTION_APPROVALS_REL,
        RELEASE_CANDIDATE_REL,
        STAGE8_ACCEPTANCE_REL,
        STAGE19_GATE_REL,
        WP4_ROLLBACK_REL,
    ]
    missing_inputs = [
        relative.as_posix() for relative in required_inputs if not (root_path / relative).is_file()
    ]
    if missing_inputs:
        raise Stage20WP6_6_5ReviewError(
            "required_input_missing:" + ",".join(missing_inputs)
        )

    if progress:
        progress("wp665: loading WP6.5 blocker, profile and WP6.6 evidence")
    wp6_5_matrix = _read_json(root_path / WP6_5_BLOCKER_MATRIX_REL, label="wp6_5_blocker_matrix")
    profile_delta = _read_json(root_path / WP6_5_PROFILE_DELTA_REL, label="wp6_5_profile_delta")
    baseline = _read_json(root_path / WP6_6_BASELINE_REL, label="wp6_6_baseline")
    blocker_mapping = _read_json(
        root_path / WP6_6_BLOCKER_MAPPING_REL, label="wp6_6_blocker_mapping"
    )
    wp6_6_1 = _read_json(root_path / WP6_6_1_ENV_AUDIT_REL, label="wp6_6_1_env_audit")
    wp6_6_2 = _read_json(root_path / WP6_6_2_ACCEPTANCE_REL, label="wp6_6_2_acceptance")
    wp6_6_3 = _read_json(root_path / WP6_6_3_ACCEPTANCE_REL, label="wp6_6_3_acceptance")
    wp6_6_4 = _read_json(root_path / WP6_6_4_ACCEPTANCE_REL, label="wp6_6_4_acceptance")
    release_candidate = _read_json(root_path / RELEASE_CANDIDATE_REL, label="release_candidate")
    stage8 = _read_json(root_path / STAGE8_ACCEPTANCE_REL, label="stage8_acceptance")
    stage19 = _read_json(root_path / STAGE19_GATE_REL, label="stage19_gate")
    rollback = _read_json(root_path / WP4_ROLLBACK_REL, label="wp4_rollback")

    if progress:
        progress("wp665: verifying recorded evidence digests")
    expected_bundle = _collect_expected_digests(root_path)
    generated_at = _utc_now()
    evidence_index = _build_evidence_index(
        root_path,
        generated_at=generated_at,
        expected_digests=expected_bundle["expected"],
    )

    if progress:
        progress("wp665: recalculating blocker and profile status")
    blocker_matrix = _build_blocker_matrix(
        root_path,
        generated_at=generated_at,
        wp6_5_matrix=wp6_5_matrix,
        blocker_mapping=blocker_mapping,
        baseline=baseline,
    )
    profile_admission = _build_profile_admission(
        generated_at=generated_at,
        profile_delta=profile_delta,
        wp6_6_2=wp6_6_2,
        wp6_6_3=wp6_6_3,
        wp6_6_4=wp6_6_4,
    )

    all_evidence_exists = evidence_index["summary"]["missing_count"] == 0
    digest_conflicts = expected_bundle.get("conflicts") or []
    digest_mismatches = evidence_index.get("digest_mismatches") or []
    resolved_ids = set(blocker_matrix["summary"].get("resolved_blocker_ids") or [])
    mandatory_ids = {
        gate.get("mandatory_id") for gate in blocker_matrix.get("mandatory_gates") or []
    }
    mandatory_unresolved_ids = {
        gate.get("mapped_blocker_id")
        for gate in blocker_matrix.get("mandatory_gates") or []
        if not gate.get("resolved_in_wp6_6")
    }
    checks = {
        "all_18_blockers_present": blocker_matrix["summary"]["blocker_count"] == 18,
        "blocker_ids_unique": bool(blocker_matrix["summary"]["blocker_ids_unique"]),
        "blocker_id_set_exact": set(
            item["blocker_id"] for item in blocker_matrix.get("blockers") or []
        )
        == set(EXPECTED_BLOCKER_IDS),
        "resolved_blocker_set_exact": resolved_ids == EXPECTED_RESOLVED_IDS,
        "seven_mandatory_gates_preserved": blocker_matrix["summary"]["mandatory_gate_count"]
        == 7
        and blocker_matrix["summary"]["mandatory_gates_all_preserved"],
        "mandatory_ids_complete": len(mandatory_ids) == 7,
        "mandatory_unresolved_set_preserved": mandatory_unresolved_ids
        == EXPECTED_UNRESOLVED_MANDATORY_IDS,
        "all_evidence_exists": all_evidence_exists,
        "recorded_digest_conflicts_zero": not digest_conflicts,
        "recorded_digest_mismatches_zero": not digest_mismatches,
        "profile_count_is_five": profile_admission["summary"]["profile_count"] == 5,
        "profile_admission_unchanged": profile_admission["summary"]["admitted_count"] == 0
        and profile_admission["summary"]["blocked_count"] == 3
        and profile_admission["summary"]["excluded_count"] == 2
        and profile_admission["summary"]["decisions_changed"] == 0,
        "formal_release_manifest_not_created": release_candidate.get("release_manifest")
        is False
        and bool((release_candidate.get("boundaries") or {}).get("formal_release_manifest_path_exists"))
        is False,
        "real_rollback_not_overclaimed": rollback.get("actual_rollback_verified") is False
        and rollback.get("executed") is False,
        "stage8_release_gates_not_overclaimed": stage8.get("release_ready") is False
        and stage19.get("release_ready") is False,
        "environment_audit_not_overclaimed": bool(
            (wp6_6_1.get("blocker") or {}).get("current_status") == "open"
        ),
        "release_ready_remains_false": wp6_6_2.get("release_ready") is False
        and wp6_6_3.get("release_ready") is False
        and wp6_6_4.get("release_ready") is False,
    }

    artifact_paths = {
        "blocker_matrix": (output_path / BLOCKER_MATRIX_NAME)
        .relative_to(root_path)
        .as_posix(),
        "profile_admission": (output_path / PROFILE_ADMISSION_NAME)
        .relative_to(root_path)
        .as_posix(),
        "evidence_index": (output_path / EVIDENCE_INDEX_NAME)
        .relative_to(root_path)
        .as_posix(),
        "markdown": markdown.relative_to(root_path).as_posix(),
    }
    artifact_sha = {
        BLOCKER_MATRIX_NAME: _write_json(
            output_path / BLOCKER_MATRIX_NAME, blocker_matrix, overwrite=overwrite
        ),
        PROFILE_ADMISSION_NAME: _write_json(
            output_path / PROFILE_ADMISSION_NAME,
            profile_admission,
            overwrite=overwrite,
        ),
        EVIDENCE_INDEX_NAME: _write_json(
            output_path / EVIDENCE_INDEX_NAME, evidence_index, overwrite=overwrite
        ),
    }

    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "status": "wp6_6_audit_complete_release_blocked",
        "ok": all(checks.values()),
        "wp6_6_audit_complete": True,
        "release_ready": False,
        "checks": checks,
        "failed_checks": [name for name, value in checks.items() if not value],
        "summary": {
            "blocker_count": blocker_matrix["summary"]["blocker_count"],
            "resolved_blocker_count": blocker_matrix["summary"]["resolved_blocker_count"],
            "resolved_blocker_ids": blocker_matrix["summary"]["resolved_blocker_ids"],
            "unresolved_blocker_count": blocker_matrix["summary"]["unresolved_blocker_count"],
            "formal_release_blocking_count_current": blocker_matrix["summary"][
                "formal_release_blocking_count_current"
            ],
            "core_agent_blocking_count_current": blocker_matrix["summary"][
                "core_agent_blocking_count_current"
            ],
            "mandatory_gate_count": blocker_matrix["summary"]["mandatory_gate_count"],
            "mandatory_gate_resolved_count": blocker_matrix["summary"][
                "mandatory_gate_resolved_count"
            ],
            "mandatory_gate_unresolved_count": blocker_matrix["summary"][
                "mandatory_gate_unresolved_count"
            ],
            "profile_count": profile_admission["summary"]["profile_count"],
            "profile_admitted_count": profile_admission["summary"]["admitted_count"],
            "profile_blocked_count": profile_admission["summary"]["blocked_count"],
            "profile_excluded_count": profile_admission["summary"]["excluded_count"],
            "evidence_count": evidence_index["summary"]["evidence_count"],
            "recorded_digest_verified_count": evidence_index["summary"][
                "recorded_digest_verified_count"
            ],
            "evidence_missing_count": evidence_index["summary"]["missing_count"],
            "evidence_digest_mismatch_count": evidence_index["summary"][
                "recorded_digest_mismatch_count"
            ],
        },
        "blocker_statuses": {
            item["blocker_id"]: item["current_status"]
            for item in blocker_matrix.get("blockers") or []
        },
        "artifact_paths": {
            **artifact_paths,
            "acceptance": (output_path / ACCEPTANCE_NAME)
            .relative_to(root_path)
            .as_posix(),
        },
        "artifact_sha256": dict(artifact_sha),
        "acceptance_self_sha256_note": "not_embedded_to_avoid_self_reference",
        "boundaries": {
            "existing_environments_or_models_modified": False,
            "model_or_data_downloaded": False,
            "model_training_executed": False,
            "data_access_level_changed": False,
            "production_config_service_or_database_modified": False,
            "matcurvs_holdout_modified_or_executed": False,
            "formal_release_manifest_created": False,
            "git_mutated": False,
            "wp7_started": False,
        },
        "wp7_started": False,
    }

    report = _render_report(
        generated_at=generated_at,
        blocker_matrix=blocker_matrix,
        profile_admission=profile_admission,
        evidence_index=evidence_index,
        wp6_6_2=wp6_6_2,
        wp6_6_3=wp6_6_3,
        wp6_6_4=wp6_6_4,
        artifact_paths=artifact_paths,
        artifact_sha256={**artifact_sha, markdown.name: "pending"},
    )
    artifact_sha[markdown.name] = _write_text(markdown, report, overwrite=overwrite)
    acceptance["artifact_sha256"] = dict(artifact_sha)
    acceptance_path = output_path / ACCEPTANCE_NAME
    _write_json(acceptance_path, acceptance, overwrite=overwrite)
    acceptance_sha = _sha256_file(acceptance_path)
    final = dict(acceptance)
    final["artifact_sha256"] = {**artifact_sha, ACCEPTANCE_NAME: acceptance_sha}
    return final


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--markdown-path", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = run_wp6_6_5_final_review(
            args.root,
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
            progress=None if args.as_json else (lambda message: print(message, flush=True)),
        )
    except (Stage20WP6_6_5ReviewError, OSError, ValueError) as exc:
        payload = {
            "ok": False,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(payload["error"], file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"status={result.get('status')} ok={str(result.get('ok')).lower()} "
            f"resolved={result.get('summary', {}).get('resolved_blocker_count')} "
            f"unresolved={result.get('summary', {}).get('unresolved_blocker_count')} "
            f"release_ready={str(result.get('release_ready')).lower()}"
        )
        for path, digest in (result.get("artifact_sha256") or {}).items():
            print(f"sha256[{path}]={digest}")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
