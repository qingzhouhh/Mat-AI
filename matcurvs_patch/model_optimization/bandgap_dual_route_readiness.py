"""WP10.10 BandGap dual-route training readiness and admission audit.

This module produces isolated, read-only audit artifacts.  It does not train,
modify, or promote a model; it does not download data; and it never converts a
formula-only match into a verified structure pairing.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any

import numpy as np

from agent.featurize import ELEM, featurize, parse_formula
from agent.tool_contracts import normalize_tool_result
from matcurvs_patch.data_governance.contracts import (
    compact_json_document_text,
    json_document_text,
    read_json,
    sha256_file,
    stable_sha256,
    utc_now_iso,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.bandgap_data_governance import (
    ELEMENT_SYMBOLS,
    FEATURE_NAMES,
    NOBLE_GAS_MISSING_EN,
    REQUIRED_ARTIFACT_FILES as WP10_9_REQUIRED_ARTIFACT_FILES,
    SUPPORTED_ELEMENTS,
    UNSUPPORTED_ELEMENTS,
    verify_wp10_9_audit,
)
from matcurvs_patch.model_optimization.bandgap_optimization import (
    verify_source_integrity,
)
from model_services.bandgap_input_guard import (
    ALLOWED_GUARD_STATUSES,
    ALLOWED_PREDICTION_STATUSES,
    FEATURE_SCHEMA_VERSION,
    KNOWN_MODEL_SHA256,
    BandGapInputGuard,
    GuardedBandGapService,
)


BASELINE_SCHEMA = "mat-ai/wp10.10.0-baseline/v1"
GUARD_AUDIT_SCHEMA = "mat-ai/wp10.10.1-input-guard-audit/v1"
ADMISSION_AUDIT_SCHEMA = "mat-ai/wp10.10.2-rf-admission-audit/v1"
AGENT_ADAPT_SCHEMA = "mat-ai/wp10.10.4-agent-mcp-adaptation/v1"
TEST_EVIDENCE_SCHEMA = "mat-ai/wp10.10-test-evidence/v1"
STRUCTURE_SOURCE_SCHEMA = "mat-ai/wp10.10.6-structure-source-audit/v1"
CANDIDATE_SCHEMA = "mat-ai/wp10.10.7-structure-candidate/v1"
METHOD_SCHEMA = "mat-ai/wp10.10.8-method-compatibility/v1"
DATASET_PREP_SCHEMA = "mat-ai/wp10.10.9-dataset-preparation/v1"
INDEPENDENT_EVAL_SCHEMA = "mat-ai/wp10.10.10-independent-evaluation-design/v1"
ACCEPTANCE_SCHEMA = "mat-ai/wp10.10-acceptance/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/wp10.10-artifact-manifest/v1"

WP10_8_DIR = Path("docs/audit/wp10_8_bandgap_optimization_20261229T180701Z")
WP10_9_DIR = Path(
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z"
)

MODEL_REL = Path("models/band_gap_rf.pkl")
MODEL_META_REL = Path("models/band_gap_meta.json")
MODEL_JSON_REL = Path("models/band_gap_model.json")
FEATURE_CODE_REL = Path("agent/featurize.py")
BANDGAP_SERVICE_REL = Path("model_services/bandgap.py")
TRAIN_REL = Path("data/datasets/bandgap_train.parquet")
TEST_REL = Path("data/datasets/bandgap_test.parquet")
MP_INDEX_REL = Path(
    "data/external/derived/stage9_3/materials_project_summary_index.sqlite"
)
MP_SUMMARY_REL = Path(
    "data/external/raw/materials_project/expanded_20261225/summary/summary.jsonl"
)
JARVIS_CACHE_REL = Path(
    "data/external/derived/stage9_3/jarvis_jdft3d_record_cache.sqlite"
)
JARVIS_ARCHIVE_REL = Path(
    "data/external/raw/jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip"
)
LICENSE_AUDIT_REL = Path("data/reports/stage9_1/license_audit.json")
EXTERNAL_REGISTRY_REL = Path(
    "data/external/registry/stage9_2_3_external_dataset_registry.json"
)
SOURCE_CONFIG_REL = Path(
    "configs/model_optimization/bandgap_optimization_v1.json"
)
MCP_REGISTRY_REL = Path("deploy/mcp_registry.json")
APPLICABILITY_DOC_REL = Path("docs/BANDGAP_RF_APPLICABILITY.md")

PROTECTED_FILES = (
    MODEL_REL,
    MODEL_META_REL,
    MODEL_JSON_REL,
    FEATURE_CODE_REL,
    BANDGAP_SERVICE_REL,
    TRAIN_REL,
    TEST_REL,
    MP_INDEX_REL,
    MP_SUMMARY_REL,
    JARVIS_CACHE_REL,
    JARVIS_ARCHIVE_REL,
    LICENSE_AUDIT_REL,
    EXTERNAL_REGISTRY_REL,
    SOURCE_CONFIG_REL,
)
PROTECTED_TREES = (WP10_8_DIR, WP10_9_DIR)

FINAL_ARTIFACT_FILES = (
    "WP10_10_0_BASELINE_REPORT.md",
    "WP10_10_0_BASELINE.json",
    "WP10_10_0_ARTIFACT_MANIFEST.json",
    "WP10_10_1_INPUT_GUARD_AUDIT.json",
    "WP10_10_2_RF_ADMISSION_AUDIT.json",
    "WP10_10_4_AGENT_MCP_ADAPTATION.json",
    "WP10_10_5_TEST_EVIDENCE.json",
    "BANDGAP_RF_APPLICABILITY.md",
    "WP10_10_6_STRUCTURE_SOURCE_AUDIT.json",
    "WP10_10_7_STRUCTURE_CANDIDATE_SCHEMA.json",
    "WP10_10_7_STRUCTURE_CANDIDATE_CATALOG.jsonl",
    "WP10_10_7_STRUCTURE_LINK_MANIFEST.jsonl",
    "WP10_10_7_STRUCTURE_CANDIDATE_REPORT.md",
    "WP10_10_8_METHOD_COMPATIBILITY_MATRIX.json",
    "WP10_10_8_METHOD_COMPATIBILITY_MATRIX.md",
    "WP10_10_9_STRUCTURE_MODEL_SCHEMA.json",
    "WP10_10_9_DATASET_PREPARATION_RULES.json",
    "WP10_10_9_CANDIDATE_DATASET_MANIFEST.json",
    "WP10_10_10_INDEPENDENT_EVALUATION_DESIGN.json",
    "WP10_10_10_INDEPENDENT_EVALUATION_DESIGN.md",
    "WP10_10_FINAL_REPORT.md",
    "WP10_10_ACCEPTANCE.json",
)


class BandGapDualRouteError(RuntimeError):
    """Raised when WP10.10 cannot establish an evidence-backed invariant."""


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _project_path(root: Path, relative: Path | str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise BandGapDualRouteError(f"project-relative path required: {relative}")
    return root / candidate


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rounded(value: Any, digits: int = 10) -> float | None:
    number = _finite(value)
    return round(number, digits) if number is not None else None


def _snapshot_protected(root: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for relative in PROTECTED_FILES:
        path = _project_path(root, relative)
        exists = path.is_file()
        files.append({
            "path": relative.as_posix(),
            "exists": exists,
            "bytes": path.stat().st_size if exists else None,
            "sha256": sha256_file(path) if exists else None,
            "is_symlink": path.is_symlink(),
        })
    trees: list[dict[str, Any]] = []
    for relative in PROTECTED_TREES:
        directory = _project_path(root, relative)
        entries: list[dict[str, Any]] = []
        if directory.is_dir():
            for path in sorted(item for item in directory.rglob("*") if item.is_file()):
                entries.append({
                    "path": path.relative_to(directory).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                })
        trees.append({
            "path": relative.as_posix(),
            "exists": directory.is_dir(),
            "file_count": len(entries),
            "tree_sha256": stable_sha256(entries),
            "files": entries,
        })
    missing = [item["path"] for item in files if not item["exists"]]
    missing.extend(item["path"] for item in trees if not item["exists"])
    if missing:
        raise BandGapDualRouteError(
            "required historical/frozen asset is missing: " + ", ".join(missing)
        )
    return {
        "files": files,
        "trees": trees,
        "digest": stable_sha256({"files": files, "trees": trees}),
    }


def _snapshot_diff(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    if before.get("digest") == after.get("digest"):
        return []
    differences: list[str] = []
    for section in ("files", "trees"):
        left = {str(item["path"]): item for item in before.get(section, [])}
        right = {str(item["path"]): item for item in after.get(section, [])}
        for path in sorted(set(left) | set(right)):
            if left.get(path) != right.get(path):
                differences.append(f"{section}:{path}")
    return differences or ["snapshot_digest"]


def _git_readonly(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        return completed.stdout.strip() if completed.returncode == 0 else ""

    status_lines = run("status", "--short").splitlines()
    return {
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "worktree_status_count": len(status_lines),
        "worktree_status_entries": status_lines,
        "preexisting_worktree_preserved": True,
        "git_write_operations_performed": False,
    }


def _historical_manifest_check(
    directory: Path,
    *,
    manifest_name: str,
) -> dict[str, Any]:
    manifest_path = directory / manifest_name
    if not manifest_path.is_file():
        return {
            "manifest": manifest_path.name,
            "exists": False,
            "checked_count": 0,
            "mismatch_count": 0,
            "ok": False,
            "mismatches": [{"path": manifest_path.name, "reason": "missing"}],
        }
    manifest = read_json(manifest_path)
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for item in manifest.get("artifacts", []):
        relative = str(item.get("path") or "")
        path = directory / relative
        checked += 1
        if not path.is_file():
            mismatches.append({"path": relative, "reason": "missing"})
        elif sha256_file(path) != item.get("sha256"):
            mismatches.append({"path": relative, "reason": "sha256_mismatch"})
    return {
        "manifest": manifest_name,
        "manifest_sha256": sha256_file(manifest_path),
        "exists": True,
        "checked_count": checked,
        "mismatch_count": len(mismatches),
        "ok": bool(checked and not mismatches),
        "mismatches": mismatches,
    }


def build_baseline(root: Path, generated_at: str) -> dict[str, Any]:
    config = read_json(_project_path(root, SOURCE_CONFIG_REL))
    source_integrity = verify_source_integrity(
        root,
        config.get("source_integrity") or {},
    )
    wp10_8_manifest = _historical_manifest_check(
        _project_path(root, WP10_8_DIR),
        manifest_name="ARTIFACT_MANIFEST.json",
    )
    wp10_9_verification = verify_wp10_9_audit(root, _project_path(root, WP10_9_DIR))
    pinned = {
        MODEL_REL.as_posix(): KNOWN_MODEL_SHA256,
        MODEL_META_REL.as_posix(): (
            "fe6f824454d8ab33941cb87e75f6accede96f29f238bf08c5a8bd49284a2c907"
        ),
        FEATURE_CODE_REL.as_posix(): (
            "d1e1b871b237e84736d1531bad3edfe0978468d7a500a92f594a429b6c29a946"
        ),
        BANDGAP_SERVICE_REL.as_posix(): (
            "f204b83c6e81d95ab390aca4e9b49e8809a3d8c3703ddf4b5e8a4b6763b49430"
        ),
        TRAIN_REL.as_posix(): (
            "fce7d7d25cac538b67589a28c29f91796d8a9e2727fc4118692c79ef50c6dc87"
        ),
        TEST_REL.as_posix(): (
            "1e5918ef22f9af45a3f1101ab66fd8ca3d4dcaa53c51a01dda41582eafa1501a"
        ),
    }
    pinned_checks = []
    for relative, expected in pinned.items():
        path = _project_path(root, relative)
        actual = sha256_file(path) if path.is_file() else None
        pinned_checks.append({
            "path": relative,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "matched": actual == expected,
        })
    if not source_integrity["ok"]:
        raise BandGapDualRouteError("WP10.8 source integrity mismatch")
    if not wp10_8_manifest["ok"] or not wp10_9_verification["verified"]:
        raise BandGapDualRouteError("historical audit artifact hash mismatch")
    if not all(item["matched"] for item in pinned_checks):
        raise BandGapDualRouteError("frozen WP10.8/WP10.9 asset fingerprint mismatch")
    historical = [
        {
            "kind": "directory",
            "path": WP10_8_DIR.as_posix(),
            "role": "WP10.8 frozen optimization audit",
            "sha256": wp10_8_manifest["manifest_sha256"],
        },
        {
            "kind": "directory",
            "path": WP10_9_DIR.as_posix(),
            "role": "WP10.9 frozen data-governance audit",
            "sha256": sha256_file(_project_path(root, WP10_9_DIR / "ARTIFACT_MANIFEST.json")),
        },
        {
            "kind": "file",
            "path": SOURCE_CONFIG_REL.as_posix(),
            "role": "WP10.8 pinned source contract",
            "sha256": sha256_file(_project_path(root, SOURCE_CONFIG_REL)),
        },
    ]
    new_assets = [
        "mcp_servers/property.py",
        "agent/tool_contracts.py",
        "deploy/mcp_registry.json",
        "model_services/bandgap_input_guard.py",
        "matcurvs_patch/model_optimization/bandgap_dual_route_readiness.py",
        "scripts/run_wp10_10_bandgap_dual_route.py",
        "agent/tests/test_wp10_10_bandgap_dual_route.py",
        "docs/BANDGAP_RF_APPLICABILITY.md",
    ]
    implementation_assets = [
        {
            "path": relative,
            "sha256": (
                sha256_file(_project_path(root, relative))
                if _project_path(root, relative).is_file()
                else None
            ),
            "exists": _project_path(root, relative).is_file(),
        }
        for relative in new_assets
    ]
    return {
        "schema_version": BASELINE_SCHEMA,
        "stage": "WP10.10.0",
        "generated_at": generated_at,
        "git": _git_readonly(root),
        "source_refs": {
            "wp10_8_directory": WP10_8_DIR.as_posix(),
            "wp10_9_directory": WP10_9_DIR.as_posix(),
            "wp10_9_verification": {
                "verified": wp10_9_verification["verified"],
                "errors": wp10_9_verification.get("errors") or [],
            },
            "wp10_8_artifact_manifest": wp10_8_manifest,
            "wp10_8_source_integrity": source_integrity,
        },
        "pinned_asset_checks": pinned_checks,
        "historical_assets": historical,
        "new_wp10_10_assets": new_assets,
        "wp10_10_implementation_assets": implementation_assets,
        "historical_assets_unmodified": bool(
            source_integrity["ok"]
            and wp10_8_manifest["ok"]
            and wp10_9_verification["verified"]
        ),
        "boundary": {
            "read_only_historical_inputs": True,
            "training_executed": False,
            "model_weights_modified": False,
            "data_downloaded": False,
            "dependency_installed": False,
            "service_started_or_stopped": False,
            "holdout_touched": False,
            "git_write_operations": False,
        },
    }


def _baseline_markdown(baseline: Mapping[str, Any]) -> str:
    git = baseline["git"]
    return "\n".join([
        "# WP10.10.0 基线冻结报告",
        "",
        f"- 分支：`{git['branch']}`",
        f"- HEAD：`{git['head']}`",
        f"- 当前既有工作区变更条目数：`{git['worktree_status_count']}`（完整保留）",
        f"- WP10.8 冻结制品：`{baseline['source_refs']['wp10_8_artifact_manifest']['checked_count']}` 项，哈希一致：`{baseline['source_refs']['wp10_8_artifact_manifest']['ok']}`",
        f"- WP10.9 冻结制品验证：`{baseline['source_refs']['wp10_9_verification']['verified']}`",
        f"- 冻结模型、元数据、旧特征实现和数据文件指纹一致：`{all(item['matched'] for item in baseline['pinned_asset_checks'])}`",
        "",
        "本阶段只读读取现有 Git、模型、数据、代码和历史审计证据。工作区中此前已有的大量修改与未跟踪文件全部保留，未执行清理、覆盖或 Git 写操作。历史 WP10.8/WP10.9 文件未修改。",
        "",
        "## 指纹",
        "",
        *[
            f"- `{item['path']}`：`{item['actual_sha256']}`"
            for item in baseline["pinned_asset_checks"]
        ],
        "",
        "## 新路线声明",
        "",
        "路线 A 只增加 BandGap 调用前输入 Guard 与兼容包装，不训练或替换 RF。路线 B 只准备结构候选关联、方法隔离和未来数据 Schema，不训练结构模型、不自动确认结构配对。",
        "",
    ])


def _trace_fields_present(result: Mapping[str, Any]) -> bool:
    required = (
        "model_id",
        "model_version",
        "model_weight_hash",
        "feature_schema_version",
        "input_fingerprint",
        "applicability_status",
        "trace_id",
        "warning_codes",
        "evidence_refs",
    )
    return all(key in result for key in required)


def _run_guard_case(
    service: GuardedBandGapService,
    *,
    formula: str,
    **kwargs: Any,
) -> dict[str, Any]:
    before = service.inference_call_count
    result = service.predict(formula, **kwargs)
    return {
        "case_formula": formula,
        "status": result["status"],
        "applicability_status": result["applicability_status"],
        "model_invoked": result["model_invoked"],
        "model_call_delta": service.inference_call_count - before,
        "reason_codes": result.get("reason_codes", []),
        "trace_id": result["trace_id"],
        "required_trace_fields_present": _trace_fields_present(result),
        "scientific_validity_verified": result["scientific_validity_verified"],
    }


def build_route_a_evidence(root: Path) -> dict[str, Any]:
    guard = BandGapInputGuard(root)
    guard_cases = {
        "supported_formula": guard.evaluate("SiO2"),
        "unsupported_elements": guard.evaluate("Ac2O3"),
        "missing_he": guard.evaluate("He"),
        "missing_ne": guard.evaluate("Ne"),
        "missing_ar": guard.evaluate("Ar"),
        "invalid_formula": guard.evaluate("BadFormula!"),
        "unclosed_parenthesis": guard.evaluate("Ca(OH2"),
        "feature_dimension_mismatch": guard.evaluate(
            "SiO2", feature_vector=[0.0] * 10
        ),
        "feature_not_finite": guard.evaluate(
            "SiO2", feature_vector=[float("nan")] * 11
        ),
        "composition_mismatch": guard.evaluate(
            "SiO2", composition={"Al": 1.0, "O": 2.0}
        ),
        "conditional_context_out_of_scope": guard.evaluate(
            "SiO2", context={"temperature_k": 300.0}
        ),
    }
    supported = guard_cases["supported_formula"]
    expected_statuses = {
        "supported_formula": "accepted",
        "unsupported_elements": "unsupported_input",
        "missing_he": "missing_feature",
        "missing_ne": "missing_feature",
        "missing_ar": "missing_feature",
        "invalid_formula": "invalid_formula",
        "unclosed_parenthesis": "invalid_formula",
        "feature_dimension_mismatch": "out_of_scope",
        "feature_not_finite": "missing_feature",
        "composition_mismatch": "needs_review",
        "conditional_context_out_of_scope": "out_of_scope",
    }
    status_checks = {
        name: guard_cases[name]["status"] == expected
        for name, expected in expected_statuses.items()
    }
    feature_equal_to_legacy = bool(
        supported.get("feature_vector") is not None
        and np.array_equal(
            np.asarray(supported["feature_vector"], dtype=float),
            featurize("SiO2"),
        )
    )
    guard_audit = {
        "schema_version": GUARD_AUDIT_SCHEMA,
        "stage": "WP10.10.1",
        "generated_at": utc_now_iso(),
        "formula_parser": {
            "strict": True,
            "input_rewritten": False,
            "supported_element_count": len(SUPPORTED_ELEMENTS),
            "unsupported_element_count": len(UNSUPPORTED_ELEMENTS),
            "noble_gas_missing_electronegativity": sorted(NOBLE_GAS_MISSING_EN),
        },
        "feature_contract": {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_count": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "governed_vector_matches_legacy_for_supported_case": feature_equal_to_legacy,
            "legacy_feature_code_modified": False,
            "legacy_feature_code_sha256": sha256_file(_project_path(root, FEATURE_CODE_REL)),
        },
        "cases": {
            name: {
                key: value
                for key, value in result.items()
                if key != "feature_vector"
            }
            for name, result in guard_cases.items()
        },
        "status_checks": status_checks,
        "required_output_fields_present": all(
            key in supported
            for key in (
                "status",
                "reason_codes",
                "input_summary",
                "feature_schema_version",
                "trace_id",
                "model_eligibility",
                "evidence_refs",
            )
        ),
        "all_checks_passed": bool(
            all(status_checks.values())
            and feature_equal_to_legacy
            and supported["status"] in ALLOWED_GUARD_STATUSES
        ),
    }

    service = GuardedBandGapService(project_root=root)
    rejection_cases = {
        "unsupported_elements": _run_guard_case(service, formula="Ac2O3"),
        "missing_ne": _run_guard_case(service, formula="Ne"),
        "invalid_formula": _run_guard_case(service, formula="BadFormula!"),
        "feature_dimension": _run_guard_case(
            service, formula="SiO2", feature_vector=[0.0] * 10
        ),
    }
    normal_case = _run_guard_case(service, formula="SiO2")

    with tempfile.TemporaryDirectory(prefix="wp10-10-bandgap-guard-") as tmp:
        tmp_path = Path(tmp)
        missing = GuardedBandGapService(
            tmp_path / "missing",
            project_root=root,
            expected_model_sha256=KNOWN_MODEL_SHA256,
        )
        missing_result = missing.predict("SiO2")
        mismatch_dir = tmp_path / "mismatch"
        mismatch_dir.mkdir()
        (mismatch_dir / "band_gap_rf.pkl").write_bytes(b"fixture-model")
        (mismatch_dir / "band_gap_meta.json").write_text(
            json.dumps({"target": "band_gap", "unit": "eV"}),
            encoding="utf-8",
        )
        invoked = {"count": 0}

        def _counter(formula: str) -> Mapping[str, Any]:
            invoked["count"] += 1
            return {"status": "ok", "value": 1.0, "unit": "eV"}

        mismatch = GuardedBandGapService(
            mismatch_dir,
            project_root=root,
            expected_model_sha256="0" * 64,
            model_invoker=_counter,
        )
        mismatch_result = mismatch.predict("SiO2")

    asset_cases = {
        "model_missing": {
            "status": missing_result["status"],
            "model_invoked": missing_result["model_invoked"],
            "inference_call_count": missing_result["inference_call_count"],
        },
        "weight_hash_mismatch": {
            "status": mismatch_result["status"],
            "model_invoked": mismatch_result["model_invoked"],
            "inference_call_count": mismatch.inference_call_count,
            "external_invoker_call_count": invoked["count"],
        },
    }
    admission_checks = {
        "normal_prediction_available": normal_case["status"] == "prediction_available",
        "all_rejections_stop_before_model": all(
            item["model_invoked"] is False and item["model_call_delta"] == 0
            for item in rejection_cases.values()
        ),
        "model_missing_stops_before_model": (
            asset_cases["model_missing"]["status"] == "model_unavailable"
            and asset_cases["model_missing"]["inference_call_count"] == 0
        ),
        "weight_mismatch_stops_before_model": (
            asset_cases["weight_hash_mismatch"]["status"] == "model_unavailable"
            and asset_cases["weight_hash_mismatch"]["external_invoker_call_count"] == 0
        ),
        "normal_call_has_valid_status": (
            normal_case["status"] in ALLOWED_PREDICTION_STATUSES
        ),
        "no_fabricated_uncertainty": service.predict("Ne").get("uncertainty") is None,
        "scientific_validation_not_claimed": (
            normal_case["scientific_validity_verified"] is False
        ),
        "trace_fields_complete": all(
            item["required_trace_fields_present"]
            for item in [normal_case, *rejection_cases.values()]
        ),
    }
    admission_audit = {
        "schema_version": ADMISSION_AUDIT_SCHEMA,
        "stage": "WP10.10.2",
        "generated_at": utc_now_iso(),
        "model": {
            "model_id": "band_gap_rf",
            "model_weight_sha256": sha256_file(_project_path(root, MODEL_REL)),
            "expected_model_weight_sha256": KNOWN_MODEL_SHA256,
            "hash_verified": sha256_file(_project_path(root, MODEL_REL)) == KNOWN_MODEL_SHA256,
            "model_execution_success_is_not_scientific_validation": True,
        },
        "rejection_cases": rejection_cases,
        "asset_failure_cases": asset_cases,
        "normal_case": normal_case,
        "checks": admission_checks,
        "all_checks_passed": all(admission_checks.values()),
        "boundary": {
            "guard_runs_before_model": True,
            "silent_fallback_used": False,
            "model_training_executed": False,
            "model_weights_modified": False,
            "fabricated_confidence_interval": False,
        },
    }

    # Compatibility and Agent/MCP status semantics are exercised through the
    # same registry callable, without starting a service.
    from mcp_servers.property import predict_property

    registry = read_json(_project_path(root, MCP_REGISTRY_REL))
    property_server = next(
        server for server in registry.get("servers", [])
        if server.get("name") == "materials-property"
    )
    predict_entry = next(
        tool for tool in property_server.get("tools", [])
        if tool.get("name") == "predict_property"
    )
    legacy_ok = predict_property(
        "SiO2",
        target="band_gap",
        trace_id="wp10-10-agent-compat-ok",
    )
    unsupported = predict_property(
        "Ac2O3",
        target="band_gap",
        trace_id="wp10-10-agent-compat-unsupported",
    )
    needs_review = predict_property(
        "Ne",
        target="band_gap",
        trace_id="wp10-10-agent-compat-review",
    )
    check_only = predict_property(
        "SiO2",
        target="band_gap",
        check_only=True,
        trace_id="wp10-10-agent-check-only",
    )
    ok_envelope = normalize_tool_result("predict_property_tool", legacy_ok)
    unsupported_envelope = normalize_tool_result("predict_property_tool", unsupported)
    review_envelope = normalize_tool_result("predict_property_tool", needs_review)
    agent_checks = {
        "registry_callable_is_guarded_wrapper": detect_guarded_wrapper(),
        "registry_server_count_unchanged": len(registry.get("servers", [])) == 7,
        "registry_tool_count_unchanged": sum(
            len(server.get("tools", [])) for server in registry.get("servers", [])
        ) == 44,
        "predict_entry_preserved": (
            predict_entry.get("callable") == "predict_property"
            and predict_entry.get("mcp_name") == "predict_property_tool"
        ),
        "supported_legacy_status_compatible": legacy_ok.get("status") == "ok",
        "supported_prediction_status_explicit": (
            legacy_ok.get("prediction_status") == "prediction_available"
        ),
        "unsupported_status_explicit": unsupported.get("status") == "unsupported_input",
        "needs_review_status_explicit": needs_review.get("status") == "missing_feature",
        "check_only_never_invokes_model": check_only.get("model_invoked") is not True,
        "tool_envelope_supported_ok": ok_envelope.status == "ok",
        "tool_envelope_unsupported_validation_error": (
            unsupported_envelope.status == "error"
            and unsupported_envelope.error is not None
            and unsupported_envelope.error.code == "unsupported_input"
        ),
        "tool_envelope_missing_feature_needs_review": (
            review_envelope.status == "needs_review"
            and review_envelope.review_required is True
        ),
        "agent_boundary_not_scientific_validation": (
            legacy_ok.get("scientific_validity_verified") is False
        ),
    }
    agent_adaptation = {
        "schema_version": AGENT_ADAPT_SCHEMA,
        "stage": "WP10.10.4",
        "generated_at": utc_now_iso(),
        "registry": {
            "path": MCP_REGISTRY_REL.as_posix(),
            "sha256": sha256_file(_project_path(root, MCP_REGISTRY_REL)),
            "server_count": len(registry.get("servers", [])),
            "tool_count": sum(
                len(server.get("tools", [])) for server in registry.get("servers", [])
            ),
            "predict_tool": predict_entry,
        },
        "response_examples": {
            "supported": {
                key: legacy_ok.get(key)
                for key in (
                    "status",
                    "prediction_status",
                    "value",
                    "applicability_status",
                    "trace_id",
                    "scientific_validity_verified",
                )
            },
            "unsupported": {
                key: unsupported.get(key)
                for key in ("status", "applicability_status", "reason_codes", "trace_id")
            },
            "missing_feature": {
                key: needs_review.get(key)
                for key in ("status", "applicability_status", "reason_codes", "trace_id")
            },
            "tool_envelopes": {
                "supported": ok_envelope.model_dump(),
                "unsupported": unsupported_envelope.model_dump(),
                "missing_feature": review_envelope.model_dump(),
            },
        },
        "checks": agent_checks,
        "all_checks_passed": all(agent_checks.values()),
        "boundary": {
            "service_started": False,
            "production_configuration_modified": False,
            "natural_language_guard_bypass_allowed": False,
        },
    }
    return {
        "guard_audit": guard_audit,
        "admission_audit": admission_audit,
        "agent_adaptation": agent_adaptation,
    }


def detect_guarded_wrapper() -> bool:
    """Verify the registered BandGap callable reaches the guard module."""
    from mcp_servers.property import predict_property

    code = getattr(predict_property, "__code__", None)
    if code is None:
        return False
    return "guarded_predict_bandgap" in code.co_names


def _root_sum(values: Iterable[str]) -> dict[str, Any]:
    counter = Counter(values)
    return dict(sorted(counter.items()))


def _read_pairing_rows(root: Path) -> list[dict[str, Any]]:
    path = _project_path(
        root,
        WP10_9_DIR / "WP10_9_4_PAIRING_CANDIDATES.jsonl",
    )
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise BandGapDualRouteError(
                    f"pairing candidate line {line_number} is not an object"
                )
            rows.append(value)
    return rows


def _structure_fingerprint(structure: Mapping[str, Any]) -> str:
    lattice = structure.get("lattice") or {}
    matrix = lattice.get("matrix") or []
    normalized_sites: list[dict[str, Any]] = []
    for site in structure.get("sites") or []:
        species = sorted(
            str(item.get("element") or "") + ":" + str(item.get("oxidation_state"))
            + f":{float(item.get('occu') or 0.0):.12g}"
            for item in (site.get("species") or [])
            if isinstance(item, Mapping)
        )
        abc = [
            round(float(value), 10)
            for value in (site.get("abc") or [])
            if _finite(value) is not None
        ]
        normalized_sites.append({"species": species, "abc": abc})
    normalized_sites.sort(
        key=lambda item: (
            tuple(item["species"]),
            tuple(item["abc"]),
        )
    )
    payload = {
        "lattice_matrix": [
            [round(float(value), 10) for value in row]
            for row in matrix
        ],
        "pbc": list(lattice.get("pbc") or []),
        "sites": normalized_sites,
    }
    return stable_sha256(payload)


def _read_candidate_structures(
    root: Path,
    *,
    candidate_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    index_path = _project_path(root, MP_INDEX_REL)
    summary_path = _project_path(root, MP_SUMMARY_REL)
    connection = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "select material_id, formula_pretty, byte_offset from materials"
        ).fetchall()
    finally:
        connection.close()
    by_id = {
        str(material_id): {
            "material_id": str(material_id),
            "index_formula": str(formula or ""),
            "byte_offset": int(offset),
        }
        for material_id, formula, offset in rows
        if str(material_id) in candidate_ids
    }
    missing_ids = sorted(candidate_ids - set(by_id))
    errors = [f"missing_index_id:{item}" for item in missing_ids]
    catalog: dict[str, dict[str, Any]] = {}
    ordered = sorted(by_id.values(), key=lambda item: item["byte_offset"])
    with summary_path.open("rb") as handle:
        for item in ordered:
            material_id = item["material_id"]
            try:
                handle.seek(item["byte_offset"])
                raw = handle.readline()
                record = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                errors.append(f"{material_id}:{type(exc).__name__}")
                continue
            structure = record.get("structure")
            structure_mapping = structure if isinstance(structure, Mapping) else {}
            lattice = structure_mapping.get("lattice") or {}
            symmetry = record.get("symmetry") or {}
            builder = record.get("builder_meta") or {}
            sites = structure_mapping.get("sites") or []
            catalog[material_id] = {
                "schema_version": CANDIDATE_SCHEMA,
                "structure_id": material_id,
                "source": "Materials Project Summary snapshot",
                "source_path": MP_SUMMARY_REL.as_posix(),
                "source_database_version": builder.get("database_version"),
                "source_record_byte_offset": item["byte_offset"],
                "structure_file": None,
                "structure_file_sha256": None,
                "embedded_structure_present": bool(structure_mapping),
                "structure_record_sha256": stable_sha256(structure_mapping),
                "structure_hash": _structure_fingerprint(structure_mapping),
                "structure_hash_scope": (
                    "exact embedded lattice/PBC/site-coordinate digest; "
                    "not a symmetry-equivalence canonical fingerprint"
                ),
                "formula_pretty": record.get("formula_pretty") or item["index_formula"],
                "composition": dict(record.get("composition") or {}),
                "elements": sorted(str(value) for value in (record.get("elements") or [])),
                "atom_count": int(len(sites)) if sites else record.get("nsites"),
                "lattice": {
                    "a": _rounded(lattice.get("a")),
                    "b": _rounded(lattice.get("b")),
                    "c": _rounded(lattice.get("c")),
                    "alpha": _rounded(lattice.get("alpha")),
                    "beta": _rounded(lattice.get("beta")),
                    "gamma": _rounded(lattice.get("gamma")),
                    "volume": _rounded(lattice.get("volume")),
                    "pbc": list(lattice.get("pbc") or []),
                },
                "crystal_system": symmetry.get("crystal_system"),
                "space_group_number": symmetry.get("number"),
                "space_group_symbol": symmetry.get("symbol"),
                "calculation_method": "not_recorded_in_local_summary",
                "calculation_method_status": "missing",
                "functional": None,
                "pseudopotential_or_basis": None,
                "soc": None,
                "structure_relaxation": "not_recorded",
                "bandgap_definition": "Materials Project summary band_gap field; workflow not fully recorded",
                "unit": "eV",
                "license_status": "review_required",
                "provider_license_marker": builder.get("license"),
                "provider_license_marker_is_training_approval": False,
                "evidence_refs": [
                    MP_SUMMARY_REL.as_posix(),
                    MP_INDEX_REL.as_posix(),
                    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/WP10_9_4_SOURCE_COMPATIBILITY.json",
                ],
            }
    return catalog, errors


def build_route_b_evidence(root: Path) -> dict[str, Any]:
    pairing_path = _project_path(
        root,
        WP10_9_DIR / "WP10_9_4_PAIRING_CANDIDATES.jsonl",
    )
    pairing_rows = _read_pairing_rows(root)
    if len(pairing_rows) != 17073:
        raise BandGapDualRouteError(
            f"unexpected WP10.9 pairing row count: {len(pairing_rows)}"
        )
    candidate_ids = {
        str(candidate.get("structure_id"))
        for row in pairing_rows
        for candidate in (row.get("candidate_structures") or [])
        if isinstance(candidate, Mapping) and candidate.get("structure_id")
    }
    catalog_by_id, read_errors = _read_candidate_structures(
        root, candidate_ids=candidate_ids
    )
    if read_errors:
        raise BandGapDualRouteError(
            "structure candidate records could not be fully read: "
            + ", ".join(read_errors[:10])
        )
    status_counts: Counter[str] = Counter()
    source_status_counts: Counter[str] = Counter()
    old_pairing_counts: Counter[str] = Counter()
    link_rows: list[dict[str, Any]] = []
    for row in pairing_rows:
        old_status = str(row.get("pairing_status") or "unmatched")
        old_pairing_counts[old_status] += 1
        if row.get("verified_structure_pairing") is True:
            candidate_status = "verified"
        elif old_status == "verified_structure_match":
            candidate_status = "verified"
        elif old_status in {"formula_only_unverified", "exact_id_match"}:
            candidate_status = "candidate"
        elif old_status == "ambiguous_formula_match":
            candidate_status = "ambiguous"
        elif old_status == "incompatible_calculation_method":
            candidate_status = "rejected"
        else:
            candidate_status = "unmatched"
        candidate_ids_for_row = sorted(
            str(item.get("structure_id"))
            for item in (row.get("candidate_structures") or [])
            if isinstance(item, Mapping) and item.get("structure_id")
        )
        missing_catalog_ids = [
            value for value in candidate_ids_for_row if value not in catalog_by_id
        ]
        verified_structure_id = row.get("verified_structure_id")
        if candidate_status == "verified" and not verified_structure_id:
            raise BandGapDualRouteError(
                "verified pairing lacks a verified structure identifier"
            )
        link = {
            "schema_version": CANDIDATE_SCHEMA,
            "sample_id": row.get("sample_id"),
            "source_split": row.get("source_split"),
            "formula": row.get("formula"),
            "legacy_mpid": row.get("legacy_mpid"),
            "original_material_id": row.get("legacy_mpid"),
            "label_band_gap_ev": row.get("label_band_gap_ev"),
            "label_unit": row.get("label_unit"),
            "label_source": row.get("label_source"),
            "label_calculation_method": row.get("label_calculation_method"),
            "structure_match_status": candidate_status,
            "verified": candidate_status == "verified",
            "verified_structure_id": verified_structure_id,
            "candidate_structure_count": len(candidate_ids_for_row),
            "candidate_structure_ids": candidate_ids_for_row,
            "missing_catalog_structure_ids": missing_catalog_ids,
            "formula_matches_any_structure": bool(candidate_ids_for_row),
            "exact_material_id_match": False,
            "exact_structure_id_match": False,
            "structure_fingerprint_match": False,
            "formula_match_is_structure_identity_proof": False,
            "evidence_refs": [
                (WP10_9_DIR / "WP10_9_4_PAIRING_CANDIDATES.jsonl").as_posix(),
                "WP10_10_7_STRUCTURE_CANDIDATE_CATALOG.jsonl",
            ],
            "review_status": "pending_human_review",
            "training_import_allowed": False,
        }
        link_rows.append(link)
        status_counts[candidate_status] += 1
        source_status_counts[f"{row.get('source_split')}:{candidate_status}"] += 1

    if set(catalog_by_id) != candidate_ids:
        raise BandGapDualRouteError("candidate structure catalog is incomplete")
    source_audit = {
        "schema_version": STRUCTURE_SOURCE_SCHEMA,
        "stage": "WP10.10.6",
        "generated_at": utc_now_iso(),
        "sources": {
            "bandgap_labels": {
                "source": "Materials Project via HF-Mirror / vinven7/materials-bandgap-prediction",
                "paths": [TRAIN_REL.as_posix(), TEST_REL.as_posix()],
                "sha256": {
                    TRAIN_REL.as_posix(): sha256_file(_project_path(root, TRAIN_REL)),
                    TEST_REL.as_posix(): sha256_file(_project_path(root, TEST_REL)),
                },
                "record_count": len(pairing_rows),
                "original_id_field": "legacy numeric mpid",
                "structure_field_present": False,
                "calculation_method": "not_recorded",
                "label_field": "completion",
                "unit": "eV",
                "license_status": "review_required",
                "training_authorized": False,
            },
            "materials_project_summary": {
                "path": MP_SUMMARY_REL.as_posix(),
                "sha256": sha256_file(_project_path(root, MP_SUMMARY_REL)),
                "index_path": MP_INDEX_REL.as_posix(),
                "index_sha256": sha256_file(_project_path(root, MP_INDEX_REL)),
                "material_count": 163211,
                "embedded_structure_count": len(catalog_by_id),
                "candidate_structure_id_count": len(candidate_ids),
                "read_error_count": len(read_errors),
                "license_status": "review_required_product_specific_terms",
                "provider_license_marker_is_training_approval": False,
            },
            "jarvis_jdft_3d": {
                "cache_path": JARVIS_CACHE_REL.as_posix(),
                "cache_sha256": sha256_file(_project_path(root, JARVIS_CACHE_REL)),
                "archive_path": JARVIS_ARCHIVE_REL.as_posix(),
                "archive_sha256": sha256_file(_project_path(root, JARVIS_ARCHIVE_REL)),
                "row_count": 75993,
                "calculation_method": "OptB88vdW",
                "isolated_data_domain": True,
                "direct_merge_into_bandgap_training_allowed": False,
            },
        },
        "identity_matching_levels": {
            "exact_material_id_match": 0,
            "exact_structure_id_match": 0,
            "structure_fingerprint_match": 0,
            "formula_match_rows": sum(bool(row["candidate_structure_ids"]) for row in link_rows),
            "formula_ambiguous_rows": status_counts.get("ambiguous", 0),
            "formula_single_candidate_rows": status_counts.get("candidate", 0),
            "unmatched_rows": status_counts.get("unmatched", 0),
            "fuzzy_candidate_match_rows": 0,
        },
        "pairing_status_counts": dict(sorted(status_counts.items())),
        "wp10_9_pairing_status_counts": dict(sorted(old_pairing_counts.items())),
        "read_errors": read_errors[:100],
        "boundary": {
            "formula_match_promoted_to_verified": False,
            "jarvis_merged_into_bandgap_labels": False,
            "model_prediction_used_as_structure_evidence": False,
            "data_downloaded": False,
            "training_executed": False,
        },
    }

    candidate_schema = {
        "schema_version": CANDIDATE_SCHEMA,
        "stage": "WP10.10.7",
        "allowed_structure_match_statuses": [
            "verified", "candidate", "ambiguous", "unmatched", "rejected"
        ],
        "catalog_record_schema": {
            "required_fields": [
                "structure_id",
                "source",
                "source_path",
                "structure_record_sha256",
                "structure_hash",
                "formula_pretty",
                "composition",
                "atom_count",
                "lattice",
                "crystal_system",
                "space_group_number",
                "calculation_method",
                "license_status",
                "evidence_refs",
            ],
            "structure_file_policy": (
                "The local summary embeds structures in JSONL. Separate CIF files are absent; "
                "structure_file and structure_file_sha256 remain null rather than fabricated."
            ),
        },
        "link_record_schema": {
            "required_fields": [
                "sample_id",
                "formula",
                "original_material_id",
                "structure_match_status",
                "candidate_structure_ids",
                "verified",
                "evidence_refs",
                "review_status",
                "training_import_allowed",
            ],
            "verified_requires": [
                "exact reproducible source identity",
                "audited structure record and hash",
                "compatible calculation method and label contract",
                "explicit training/license approval",
                "human evidence review",
            ],
        },
        "status_policy": {
            "verified": "Only when every identity, source, method, license and human-review condition is satisfied.",
            "candidate": "One or more plausible structure records exist, but identity/method/license evidence is incomplete.",
            "ambiguous": "Multiple structure candidates exist for the formula and none is uniquely identified.",
            "unmatched": "No local structure record supports the label.",
            "rejected": "A candidate is excluded by a known incompatibility (for example, a different calculation method).",
        },
        "verified_count": status_counts.get("verified", 0),
        "candidate_count": status_counts.get("candidate", 0),
        "ambiguous_count": status_counts.get("ambiguous", 0),
        "unmatched_count": status_counts.get("unmatched", 0),
        "rejected_count": status_counts.get("rejected", 0),
        "all_ambiguities_preserved": True,
        "first_candidate_auto_selection_allowed": False,
    }

    catalog_rows = sorted(catalog_by_id.values(), key=lambda row: row["structure_id"])
    candidate_report = "\n".join([
        "# WP10.10.7 结构候选证据分级报告",
        "",
        f"- 标签样本：`{len(link_rows)}`",
        f"- 唯一候选结构：`{len(candidate_ids)}`",
        f"- verified：`{status_counts.get('verified', 0)}`",
        f"- candidate：`{status_counts.get('candidate', 0)}`",
        f"- ambiguous：`{status_counts.get('ambiguous', 0)}`",
        f"- unmatched：`{status_counts.get('unmatched', 0)}`",
        f"- rejected：`{status_counts.get('rejected', 0)}`",
        "",
        "所有公式匹配均保留为候选证据，未自动选取第一个结构。当前唯一可追溯结构身份证据来自名为 `summary.jsonl` 的嵌入结构记录，因此保留原始记录摘要与坐标指纹；没有独立 CIF 文件链，`structure_file` 与 `structure_file_sha256` 保持为空。",
        "",
        "verified 数量由实际样本证据重新统计，未预设正数。由于 legacy 数字 mpid 与本地 `mp-*` ID 无精确交集、计算方法未记录、许可未批准且缺少人工证据审核，当前 verified 为 0，正式结构训练导入一律禁止。",
        "",
        f"候选结构目录及摘要见 `WP10_10_7_STRUCTURE_CANDIDATE_CATALOG.jsonl`；样本关联见 `WP10_10_7_STRUCTURE_LINK_MANIFEST.jsonl`。读取错误数为 `{len(read_errors)}`，未把读取失败结构计为候选或 verified。",
        "",
    ])

    label_audit = read_json(
        _project_path(root, WP10_9_DIR / "WP10_9_1_LABEL_AUDIT.json")
    )
    method_matrix = {
        "schema_version": METHOD_SCHEMA,
        "stage": "WP10.10.8",
        "generated_at": utc_now_iso(),
        "domains": [
            {
                "domain_id": "bandgap_legacy_labels",
                "source": "HF-Mirror BandGap completion values",
                "dft_method": "not_recorded",
                "functional": "not_recorded",
                "pseudopotential_or_basis": "not_recorded",
                "soc": "not_recorded",
                "relaxation": "not_recorded",
                "bandgap_definition": "not_recorded",
                "unit": "eV",
                "calculation_or_experiment": "unknown",
                "temperature_pressure": None,
                "license_status": "review_required",
                "compatible_label_domain": "requires_human_review",
            },
            {
                "domain_id": "materials_project_summary",
                "source": "Materials Project Summary snapshot 2026.09.28",
                "dft_method": "not_recorded_in_local_summary",
                "functional": "not_recorded_in_local_summary",
                "pseudopotential_or_basis": "not_recorded_in_local_summary",
                "soc": "not_recorded_in_local_summary",
                "relaxation": "not_recorded_in_local_summary",
                "bandgap_definition": "Materials Project band_gap field",
                "unit": "eV",
                "calculation_or_experiment": "computational",
                "temperature_pressure": None,
                "license_status": "review_required_product_specific_terms",
                "compatible_label_domain": "separate_reference_domain",
            },
            {
                "domain_id": "jarvis_jdft_3d_optb88vdw",
                "source": "JARVIS-DFT 3D jdft_3d-12-12-2022",
                "dft_method": "DFT",
                "functional": "OptB88vdW",
                "pseudopotential_or_basis": "not_recorded_in_audited_record_contract",
                "soc": "not_recorded",
                "relaxation": "not_recorded_in_selected_fields",
                "bandgap_definition": "optb88vdw_bandgap",
                "unit": "eV",
                "calculation_or_experiment": "computational",
                "temperature_pressure": None,
                "license_status": "allowed_with_conditions_not_training_authorization",
                "compatible_label_domain": "isolated_jarvis_domain",
            },
        ],
        "decisions": [
            {
                "left": "bandgap_legacy_labels",
                "right": "materials_project_summary",
                "status": "no_verified_identity_and_missing_method_contract",
                "direct_label_join_allowed": False,
                "action": "manual_source_and_method_review",
            },
            {
                "left": "bandgap_legacy_labels",
                "right": "jarvis_jdft_3d_optb88vdw",
                "status": "incompatible_calculation_method",
                "direct_label_join_allowed": False,
                "action": "never_merge_into_same_training_target",
            },
            {
                "left": "materials_project_summary",
                "right": "jarvis_jdft_3d_optb88vdw",
                "status": "structure_reference_only_not_label_equivalence",
                "direct_label_join_allowed": False,
                "action": "independent_method_domains",
            },
        ],
        "allowed_use": {
            "same_method_source_domain_after_approval": True,
            "cross_method_numeric_merge": False,
            "unit_or_method_conversion_without_review": False,
            "model_prediction_backfill": False,
            "experimental_and_computational_labels_mixed": False,
        },
        "observed_counts": {
            "bandgap_expanded_labels": len(pairing_rows),
            "jarvis_rows": 75993,
            "jarvis_functional_counts": {"OptB88vdW": 75993},
            "labels_above_8ev": label_audit.get("anomalies", {}).get(
                "above_8_ev_count"
            ),
            "label_review_rows": label_audit.get("anomalies", {}).get(
                "total_review_rows"
            ),
        },
        "boundary": {
            "jarvis_direct_merge_allowed": False,
            "unreviewed_unit_conversion_allowed": False,
            "prediction_as_label_allowed": False,
        },
    }
    method_md = "\n".join([
        "# WP10.10.8 计算方法与标签隔离矩阵",
        "",
        "| 数据域 | 方法/泛函 | 方法字段 | 计算/实验属性 | 单位 | 许可 | 处理 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        "| BandGap legacy labels | 未记录 | `not_recorded` | unknown | eV | `review_required` | 人工补证据前不可与结构库直接绑定 |",
        "| Materials Project Summary | 未在本地摘要记录 | `not_recorded_in_local_summary` | computational | eV | `review_required` | 只能作为结构候选参考，不可自动并入标签 |",
        "| JARVIS JDFT-3D | OptB88vdW | `OptB88vdW` | computational | eV | 条件允许，非训练授权 | 独立数据域，禁止直接合并 |",
        "",
        "方法、泛函、赝势/基组、SOC、弛豫条件和带隙定义必须同时匹配才可进入同一个训练标签域。当前这些字段不足以支持跨来源数值合并，因此所有跨域 `direct_label_join_allowed` 均为 false。",
        "",
    ])

    required_training_fields = [
        "sample_id",
        "source_id",
        "structure_id",
        "structure_file",
        "structure_hash",
        "composition",
        "formula",
        "bandgap",
        "bandgap_unit",
        "calculation_method",
        "label_source",
        "structure_match_status",
        "evidence_refs",
        "license_status",
        "split_group",
        "review_status",
    ]
    structure_training_schema = {
        "schema_version": "https://json-schema.org/draft/2020-12/schema",
        "title": "Mat-AI future CGCNN/MEGNet BandGap candidate record",
        "type": "object",
        "required": required_training_fields,
        "properties": {
            "sample_id": {"type": "string", "minLength": 1},
            "source_id": {"type": "string", "minLength": 1},
            "structure_id": {"type": "string", "minLength": 1},
            "structure_file": {"type": ["string", "null"]},
            "structure_hash": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "composition": {"type": "object", "additionalProperties": {"type": "number"}},
            "formula": {"type": "string", "minLength": 1},
            "bandgap": {"type": "number", "minimum": 0.0},
            "bandgap_unit": {"const": "eV"},
            "calculation_method": {"type": "string", "minLength": 1},
            "label_source": {"type": "string", "minLength": 1},
            "structure_match_status": {"enum": ["verified"]},
            "evidence_refs": {"type": "array", "minItems": 1, "items": {"type": "string"}},
            "license_status": {"const": "approved_for_training"},
            "split_group": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "review_status": {"const": "approved"},
        },
        "additionalProperties": True,
        "drafting_note": (
            "This is a future schema only. Current verified count is zero and no record "
            "satisfies all required fields, so no formal dataset is emitted."
        ),
    }
    completion_or_verified = status_counts.get("verified", 0)
    exclusion_reasons = {
        "structure_match_not_verified": len(pairing_rows),
        "license_not_approved": len(pairing_rows),
        "calculation_method_not_approved": len(pairing_rows),
        "formal_training_authorization_absent": len(pairing_rows),
    }
    dataset_rules = {
        "schema_version": DATASET_PREP_SCHEMA,
        "stage": "WP10.10.9",
        "generated_at": utc_now_iso(),
        "required_record_fields": required_training_fields,
        "deduplication_rules": [
            "Deduplicate identical source_id + structure_id + structure_hash + label_source + calculation_method + bandgap_unit.",
            "Conflicting labels for the same identity remain review items and are never silently averaged.",
            "Exact composition/formula matches alone do not establish record identity.",
        ],
        "grouping_rules": {
            "structure_identity_group": "sha256(source_id, structure_id, structure_hash, calculation_method)",
            "chemical_system_group": "sorted element-system key",
            "source_paper_or_dataset_group": "source or parent paper identifier",
            "no_structure_identity_cross_split": True,
            "no_chemical_system_cross_split": True,
            "no_same_source_or_paper_cross_split": True,
            "method_domains_isolated": True,
        },
        "admission_rules": {
            "required_structure_match_status": "verified",
            "required_license_status": "approved_for_training",
            "required_calculation_method": "recorded_and_compatible",
            "required_review_status": "approved",
            "incomplete_record_action": "reject_from_candidate_training_set",
            "unlicensed_record_action": "reject_from_candidate_training_set",
            "jarvis_record_action": "separate_domain_only",
        },
        "emitted_formal_training_dataset": False,
        "training_started": False,
    }
    candidate_dataset_manifest = {
        "schema_version": DATASET_PREP_SCHEMA,
        "stage": "WP10.10.9",
        "generated_at": utc_now_iso(),
        "input_label_record_count": len(pairing_rows),
        "verified_structure_record_count": completion_or_verified,
        "candidate_training_record_count": 0,
        "excluded_record_count": len(pairing_rows),
        "exclusion_reason_counts": exclusion_reasons,
        "pairing_status_counts": dict(sorted(status_counts.items())),
        "jarvis_record_count_retained_separately": 75993,
        "formal_dataset_path": None,
        "formal_dataset_sha256": None,
        "formal_dataset_created": False,
        "structure_model_state": "structure_model_blocked",
        "blocking_reasons": [
            "verified_structure_pairing_count_is_zero",
            "label_calculation_method_not_recorded",
            "training_license_not_approved",
            "no_independent_structure_model_evaluation_set",
            "no_training_authorization",
        ],
    }
    independent_eval = {
        "schema_version": INDEPENDENT_EVAL_SCHEMA,
        "stage": "WP10.10.10",
        "generated_at": utc_now_iso(),
        "status": "blocked",
        "independent_evaluation_ready": False,
        "distinct_from_internal_70_15_15": True,
        "source_and_authorization_required": True,
        "candidate_sources": [
            {
                "source": "Materials Project",
                "status": "requires_license_and_version_review",
                "can_be_gold_by_itself": False,
            },
            {
                "source": "JARVIS-JDFT-3D",
                "status": "separate_optb88vdw_domain_only",
                "can_be_bandgap_gold_for_existing_labels": False,
            },
            {
                "source": "Starrydata2",
                "status": "curve_data_not_bandgap_gold",
                "can_be_bandgap_gold": False,
            },
        ],
        "mandatory_separation": [
            "structure identity group",
            "chemical-system group",
            "source/dataset/paper group",
            "calculation method and functional domain",
        ],
        "gold_construction_requirements": [
            "authorized source and explicit license/training/evaluation scope",
            "verified structure identity and structure hash",
            "recorded calculation method and gap definition",
            "frozen source version and fingerprint",
            "no model predictions used to construct labels",
            "frozen split manifest, access control and change log",
        ],
        "forbidden_construction": [
            "use model predictions as labels",
            "use old internal 70/15/15 group split as independent holdout",
            "use Starrydata2 numeric curves as BandGap labels",
            "use JARVIS non-BandGap properties as BandGap gold",
            "mix OptB88vdW and unknown-method labels without review",
            "unlock or reuse any MatCurvs holdout",
        ],
        "acceptance_targets_before_execution": [
            "at least 500 paper/source-isolated records after provenance review",
            "zero structure identity leakage across splits",
            "zero chemical-system leakage across splits",
            "100% method/unit/license field completeness",
            "independent source digest and frozen split manifest",
        ],
        "blockers": [
            "no authorized independent BandGap source",
            "no verified structure pairing",
            "license status unresolved",
            "method contract unresolved",
        ],
        "boundary": {
            "new_evaluation_set_created": False,
            "model_training_executed": False,
            "holdout_touched": False,
            "data_downloaded": False,
        },
    }
    independent_md = "\n".join([
        "# WP10.10.10 独立评测集设计",
        "",
        "当前状态：`blocked`，`independent_evaluation_ready=false`。",
        "",
        "该评测集必须独立于 WP10.9 的内部 70/15/15 化学体系分组切分，也必须原来是不同于旧测试集和 MatCurvs Holdout 的新冻结集合。JARVIS OptB88vdW、Starrydata2 曲线和模型预测均不能自动充当现有 BandGap 标签的 Gold。",
        "",
        "建设前必须固定：授权来源与许可、来源版本、结构身份与哈希、方法/泛函/弛豫/带隙定义、单位、结构身份分组、化学体系分组、来源/论文分组、锁定和访问控制。当前没有满足这些条件的独立 BandGap 来源，因此不创建任何正式评测文件。",
        "",
        "首批执行前验收目标：至少 500 条完成来源与许可审核的隔离记录；结构和化学体系均零跨集合泄漏；方法、单位、许可字段完整率达到 100%；数据与 split Manifest 同时冻结并生成 SHA-256。",
        "",
    ])
    return {
        "catalog_rows": catalog_rows,
        "link_rows": link_rows,
        "source_audit": source_audit,
        "candidate_schema": candidate_schema,
        "candidate_report": candidate_report,
        "method_matrix": method_matrix,
        "method_markdown": method_md,
        "structure_training_schema": structure_training_schema,
        "dataset_rules": dataset_rules,
        "candidate_dataset_manifest": candidate_dataset_manifest,
        "independent_evaluation": independent_eval,
        "independent_markdown": independent_md,
    }


def build_test_evidence(
    *,
    generated_at: str,
    route_a: Mapping[str, Any],
) -> dict[str, Any]:
    guard_audit = route_a["guard_audit"]
    admission = route_a["admission_audit"]
    agent = route_a["agent_adaptation"]
    checks = [
        {
            "check_id": "input_guard_case_matrix",
            "passed": bool(guard_audit["all_checks_passed"]),
            "evidence_ref": "WP10_10_1_INPUT_GUARD_AUDIT.json",
        },
        {
            "check_id": "rf_admission_and_no_call_after_rejection",
            "passed": bool(admission["all_checks_passed"]),
            "evidence_ref": "WP10_10_2_RF_ADMISSION_AUDIT.json",
        },
        {
            "check_id": "agent_mcp_guest_status_and_legacy_compatibility",
            "passed": bool(agent["all_checks_passed"]),
            "evidence_ref": "WP10_10_4_AGENT_MCP_ADAPTATION.json",
        },
        {
            "check_id": "historical_rf_weight_and_feature_hash_unchanged",
            "passed": (
                admission["model"]["model_weight_sha256"] == KNOWN_MODEL_SHA256
                and guard_audit["feature_contract"]["legacy_feature_code_sha256"]
                == "d1e1b871b237e84736d1531bad3edfe0978468d7a500a92f594a429b6c29a946"
            ),
            "evidence_ref": "WP10_10_0_BASELINE.json",
        },
    ]
    return {
        "schema_version": TEST_EVIDENCE_SCHEMA,
        "stage": "WP10.10.5",
        "generated_at": generated_at,
        "checks": checks,
        "all_checks_passed": all(item["passed"] for item in checks),
        "automated_pytest_execution": {
            "recorded_in_this_artifact": False,
            "note": (
                "This artifact records direct runtime admission evidence. "
                "The task-level pytest, compile, security and diff commands are reported "
                "in WP10_10_ACCEPTANCE.json and the final execution summary."
            ),
        },
        "boundary": {
            "model_training_executed": False,
            "model_weights_modified": False,
            "service_started_or_stopped": False,
            "holdout_touched": False,
            "data_downloaded": False,
            "git_write_operations": False,
        },
    }


def _final_markdown(
    *,
    generated_at: str,
    baseline: Mapping[str, Any],
    route_a: Mapping[str, Any],
    route_b: Mapping[str, Any],
) -> str:
    guard = route_a["guard_audit"]
    admission = route_a["admission_audit"]
    agent = route_a["agent_adaptation"]
    candidate = route_b["candidate_schema"]
    dataset = route_b["candidate_dataset_manifest"]
    independent = route_b["independent_evaluation"]
    return "\n".join([
        "# WP10.10 BandGap 双路线训练准备与数据准入闭环报告",
        "",
        f"生成时间：`{generated_at}`",
        "",
        "## 最终状态",
        "",
        "- 路线 A 输入 Guard：**已实现并完成本地调用验证**。",
        "- 路线 A 历史 RF 调用准入：**已实现并完成本地调用验证**；没有训练、微调或替换 RF。",
        "- 路线 B 结构数据准备：**证据分级和 Schema 已完成，正式候选训练数据仍被阻断**。",
        f"- verified structure pairing：`{candidate['verified_count']}`。",
        f"- 可进入未来结构训练的正式记录数：`{dataset['candidate_training_record_count']}`。",
        "- `training_authorized=false`。",
        "- `training_readiness_state=training_blocked`。",
        "- `structure_model_state=structure_model_blocked`。",
        "- `release_ready=false`。",
        "",
        "本阶段只完成训练前治理与准入准备，不构成训练授权、模型晋级、正式 Release Manifest 或发布许可。",
        "",
        "## 路线 A：历史成分 RF 安全调用",
        "",
        f"- 输入 Guard 状态矩阵：`{guard['all_checks_passed']}`。",
        f"- Guard 对 `SiO2` 计算的 11 维向量与旧 `featurize()` 完全一致：`{guard['feature_contract']['governed_vector_matches_legacy_for_supported_case']}`。",
        "- `Ac/Np/Pa/Pu` 等不支持元素返回 `unsupported_input`；`He/Ne/Ar` 必需电负性缺失返回 `missing_feature`，绝不静默填 2.0。",
        f"- 模型准入、权重 SHA 校验和拒绝后零推理调用证据：`{admission['all_checks_passed']}`。",
        f"- Agent/MCP 兼容性及状态语义：`{agent['all_checks_passed']}`。",
        "- 输出保留模型指纹、输入指纹、Trace ID 和证据引用；不伪造校准置信区间，不将执行成功改写为科学验证成功。",
        "",
        "适用范围和拒绝策略见 `BANDGAP_RF_APPLICABILITY.md`。",
        "",
        "## 路线 B：结构模型数据准备",
        "",
        f"- 17,073 条标签样本全部完成重新分级：`candidate={candidate['candidate_count']}`、`ambiguous={candidate['ambiguous_count']}`、`unmatched={candidate['unmatched_count']}`、`verified={candidate['verified_count']}`、`rejected={candidate['rejected_count']}`。",
        "- 所有结构候选均保留；未自动选取第一候选，未将公式匹配标记为结构验证。",
        "- 本地结构来自 `summary.jsonl` 嵌入结构记录，没有独立 CIF 文件链，因此分别记录嵌入结构摘要与坐标指纹，文件字段保持缺失。",
        "- JARVIS 75,993 条 OptB88vdW 记录保持独立方法域，不并入现有 BandGap 标签。",
        "- 未来 CGCNN/MEGNet Schema、去重与分组规则、结构/化学体系/来源隔离规则已建立，但当前正式候选训练集为空。",
        "",
        f"独立评测设计状态：`{independent['status']}`。内部 70/15/15 切分没有被当作独立 Holdout；当前也没有授权的独立 BandGap 来源。",
        "",
        "## 保留与未解决项",
        "",
        "1. 数据训练许可仍为 `review_required` / `pending_review`。",
        "2. 19 条标签审核项仍需人工处置。",
        "3. verified structure pairing 为 0，计算方法与结构来源链不足。",
        "4. 没有独立 BandGap 评测集。",
        "5. 没有训练授权。",
        "6. MatCurvs Holdout 未触碰，也未复用。",
        "7. GPU 完整性、生产服务和正式 Release 不在本阶段授权范围内。",
        "",
        "因此，WP10.10 的治理与准入闭环完成，不等于模型训练就绪或发布就绪。",
        "",
    ])


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _write_artifact_manifest(
    destination: Path,
    *,
    generated_at: str,
    manifest_name: str,
    files: Iterable[str],
) -> dict[str, Any]:
    listed = sorted(files)
    artifacts = [
        {
            "path": relative,
            "bytes": (destination / relative).stat().st_size,
            "sha256": sha256_file(destination / relative),
        }
        for relative in listed
    ]
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "stage": "WP10.10",
        "generated_at": generated_at,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    write_json(destination / manifest_name, manifest)
    return manifest


def _write_sha256sums(destination: Path, files: Iterable[str]) -> None:
    lines = [
        f"{sha256_file(destination / relative)}  {relative}"
        for relative in sorted(files)
    ]
    _write_text(destination / "SHA256SUMS", "\n".join(lines) + "\n")


def run_wp10_10_bandgap_dual_route(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    generated_at = utc_now_iso()
    if audit_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = root / f"docs/audit/wp10_10_bandgap_dual_route_{stamp}"
    else:
        destination = Path(audit_dir).expanduser()
        if not destination.is_absolute():
            destination = root / destination
        destination = destination.resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"audit directory is not empty: {destination}")

    protected_before = _snapshot_protected(root)
    baseline = build_baseline(root, generated_at)
    route_a = build_route_a_evidence(root)
    route_b = build_route_b_evidence(root)
    test_evidence = build_test_evidence(generated_at=generated_at, route_a=route_a)
    if not (
        route_a["guard_audit"]["all_checks_passed"]
        and route_a["admission_audit"]["all_checks_passed"]
        and route_a["agent_adaptation"]["all_checks_passed"]
        and test_evidence["all_checks_passed"]
    ):
        raise BandGapDualRouteError("WP10.10 route A evidence checks failed")
    if route_b["candidate_schema"]["verified_count"] != 0:
        raise BandGapDualRouteError(
            "WP10.10 unexpectedly produced verified structure pairings"
        )

    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "WP10_10_0_BASELINE.json", baseline)
    _write_text(
        destination / "WP10_10_0_BASELINE_REPORT.md",
        _baseline_markdown(baseline),
    )
    baseline_manifest_files = (
        "WP10_10_0_BASELINE.json",
        "WP10_10_0_BASELINE_REPORT.md",
    )
    _write_artifact_manifest(
        destination,
        generated_at=generated_at,
        manifest_name="WP10_10_0_ARTIFACT_MANIFEST.json",
        files=baseline_manifest_files,
    )

    write_json(
        destination / "WP10_10_1_INPUT_GUARD_AUDIT.json",
        route_a["guard_audit"],
    )
    write_json(
        destination / "WP10_10_2_RF_ADMISSION_AUDIT.json",
        route_a["admission_audit"],
    )
    write_json(
        destination / "WP10_10_4_AGENT_MCP_ADAPTATION.json",
        route_a["agent_adaptation"],
    )
    write_json(destination / "WP10_10_5_TEST_EVIDENCE.json", test_evidence)
    shutil.copyfile(
        _project_path(root, APPLICABILITY_DOC_REL),
        destination / "BANDGAP_RF_APPLICABILITY.md",
    )

    write_json(
        destination / "WP10_10_6_STRUCTURE_SOURCE_AUDIT.json",
        route_b["source_audit"],
    )
    write_json(
        destination / "WP10_10_7_STRUCTURE_CANDIDATE_SCHEMA.json",
        route_b["candidate_schema"],
    )
    write_jsonl(
        destination / "WP10_10_7_STRUCTURE_CANDIDATE_CATALOG.jsonl",
        route_b["catalog_rows"],
    )
    write_jsonl(
        destination / "WP10_10_7_STRUCTURE_LINK_MANIFEST.jsonl",
        route_b["link_rows"],
    )
    _write_text(
        destination / "WP10_10_7_STRUCTURE_CANDIDATE_REPORT.md",
        route_b["candidate_report"],
    )
    write_json(
        destination / "WP10_10_8_METHOD_COMPATIBILITY_MATRIX.json",
        route_b["method_matrix"],
    )
    _write_text(
        destination / "WP10_10_8_METHOD_COMPATIBILITY_MATRIX.md",
        route_b["method_markdown"],
    )
    write_json(
        destination / "WP10_10_9_STRUCTURE_MODEL_SCHEMA.json",
        route_b["structure_training_schema"],
    )
    write_json(
        destination / "WP10_10_9_DATASET_PREPARATION_RULES.json",
        route_b["dataset_rules"],
    )
    write_json(
        destination / "WP10_10_9_CANDIDATE_DATASET_MANIFEST.json",
        route_b["candidate_dataset_manifest"],
    )
    write_json(
        destination / "WP10_10_10_INDEPENDENT_EVALUATION_DESIGN.json",
        route_b["independent_evaluation"],
    )
    _write_text(
        destination / "WP10_10_10_INDEPENDENT_EVALUATION_DESIGN.md",
        route_b["independent_markdown"],
    )
    _write_text(
        destination / "WP10_10_FINAL_REPORT.md",
        _final_markdown(
            generated_at=generated_at,
            baseline=baseline,
            route_a=route_a,
            route_b=route_b,
        ),
    )
    protected_after = _snapshot_protected(root)
    differences = _snapshot_diff(protected_before, protected_after)
    if differences:
        raise BandGapDualRouteError(
            "protected assets changed during WP10.10 audit: "
            + ", ".join(differences)
        )
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "stage": "WP10.10",
        "generated_at": generated_at,
        "wp10_10_audit_complete": True,
        "route_a_input_guard_implemented": True,
        "route_a_rf_call_admission_verified": bool(
            route_a["admission_audit"]["all_checks_passed"]
        ),
        "route_a_agent_mcp_compatibility_verified": bool(
            route_a["agent_adaptation"]["all_checks_passed"]
        ),
        "route_b_structure_candidate_audit_complete": True,
        "route_b_formal_training_dataset_created": False,
        "verified_structure_pairing_count": route_b["candidate_schema"]["verified_count"],
        "candidate_training_record_count": route_b["candidate_dataset_manifest"][
            "candidate_training_record_count"
        ],
        "independent_evaluation_status": route_b["independent_evaluation"]["status"],
        "training_authorized": False,
        "training_readiness_state": "training_blocked",
        "structure_model_state": "structure_model_blocked",
        "model_training_executed": False,
        "model_weights_modified": False,
        "historical_reports_overwritten": False,
        "protected_assets_before_digest": protected_before["digest"],
        "protected_assets_after_digest": protected_after["digest"],
        "protected_assets_unchanged": True,
        "release_ready": False,
        "boundary": {
            "model_training_executed": False,
            "model_weights_modified": False,
            "data_downloaded": False,
            "dependency_installed": False,
            "service_started_or_stopped": False,
            "production_configuration_modified": False,
            "database_modified": False,
            "holdout_touched": False,
            "formal_training_dataset_created": False,
            "release_manifest_created": False,
            "git_write_operations": False,
        },
    }
    write_json(destination / "WP10_10_ACCEPTANCE.json", acceptance)
    _write_artifact_manifest(
        destination,
        generated_at=generated_at,
        manifest_name="WP10_10_ARTIFACT_MANIFEST.json",
        files=FINAL_ARTIFACT_FILES,
    )
    _write_sha256sums(
        destination,
        [*FINAL_ARTIFACT_FILES, "WP10_10_ARTIFACT_MANIFEST.json"],
    )
    verification = verify_wp10_10_audit(root, destination)
    if not verification["verified"]:
        raise BandGapDualRouteError(
            "WP10.10 artifact verification failed: "
            + "; ".join(verification["errors"])
        )
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "stage": "WP10.10",
        "generated_at": generated_at,
        "audit_dir": _relative(destination, root),
        "wp10_10_audit_complete": True,
        "training_authorized": False,
        "training_readiness_state": "training_blocked",
        "structure_model_state": "structure_model_blocked",
        "release_ready": False,
        "verified_structure_pairing_count": acceptance[
            "verified_structure_pairing_count"
        ],
        "candidate_training_record_count": acceptance[
            "candidate_training_record_count"
        ],
        "artifact_count": len(FINAL_ARTIFACT_FILES),
        "verification": verification,
    }


def verify_wp10_10_audit(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser()
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    errors: list[str] = []
    manifest_path = destination / "WP10_10_ARTIFACT_MANIFEST.json"
    checksum_path = destination / "SHA256SUMS"
    manifest: Mapping[str, Any] = {}
    if not manifest_path.is_file():
        errors.append("WP10_10_ARTIFACT_MANIFEST.json missing")
    else:
        try:
            manifest = read_json(manifest_path)
        except Exception as exc:
            errors.append(f"artifact manifest unreadable: {type(exc).__name__}")
    entries = manifest.get("artifacts", []) if isinstance(manifest, Mapping) else []
    manifest_paths = {str(item.get("path")) for item in entries}
    if manifest_paths != set(FINAL_ARTIFACT_FILES):
        missing = sorted(set(FINAL_ARTIFACT_FILES) - manifest_paths)
        extra = sorted(manifest_paths - set(FINAL_ARTIFACT_FILES))
        if missing:
            errors.append("manifest missing required artifacts: " + ", ".join(missing))
        if extra:
            errors.append("manifest has unexpected artifacts: " + ", ".join(extra))
    hash_checked = 0
    for item in entries:
        relative = str(item.get("path"))
        path = destination / relative
        if not path.is_file():
            errors.append(f"artifact missing: {relative}")
            continue
        if path.stat().st_size != item.get("bytes"):
            errors.append(f"size mismatch: {relative}")
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"sha256 mismatch: {relative}")
        hash_checked += 1
    checksum_entries: dict[str, str] = {}
    if not checksum_path.is_file():
        errors.append("SHA256SUMS missing")
    else:
        for line_number, line in enumerate(
            checksum_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                errors.append(f"SHA256SUMS malformed line {line_number}")
                continue
            checksum_entries[parts[1]] = parts[0]
    expected_checksum_paths = {
        *FINAL_ARTIFACT_FILES,
        "WP10_10_ARTIFACT_MANIFEST.json",
    }
    if set(checksum_entries) != expected_checksum_paths:
        errors.append("SHA256SUMS path set mismatch")
    for relative, expected in checksum_entries.items():
        path = destination / relative
        if not path.is_file():
            errors.append(f"SHA256SUMS file missing: {relative}")
        elif sha256_file(path) != expected:
            errors.append(f"SHA256SUMS mismatch: {relative}")

    acceptance = read_json(destination / "WP10_10_ACCEPTANCE.json") if (
        destination / "WP10_10_ACCEPTANCE.json"
    ).is_file() else {}
    for key, expected in (
        ("wp10_10_audit_complete", True),
        ("training_authorized", False),
        ("training_readiness_state", "training_blocked"),
        ("structure_model_state", "structure_model_blocked"),
        ("verified_structure_pairing_count", 0),
        ("candidate_training_record_count", 0),
        ("release_ready", False),
        ("protected_assets_unchanged", True),
    ):
        if acceptance.get(key) != expected:
            errors.append(f"acceptance invariant mismatch: {key}={acceptance.get(key)!r}")
    for path in destination.rglob("*"):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"unexpected non-text artifact: {path.name}")
            continue
        if "/root/" in text or "/autodl-tmp/" in text:
            errors.append(f"local absolute path leaked in artifact: {path.name}")
    return {
        "schema_version": "mat-ai/wp10.10-verification/v1",
        "stage": "WP10.10",
        "verified": not errors,
        "errors": errors,
        "artifact_count": len(FINAL_ARTIFACT_FILES),
        "artifact_hashes_checked": hash_checked,
        "training_authorized": acceptance.get("training_authorized"),
        "training_readiness_state": acceptance.get("training_readiness_state"),
        "structure_model_state": acceptance.get("structure_model_state"),
        "verified_structure_pairing_count": acceptance.get(
            "verified_structure_pairing_count"
        ),
        "candidate_training_record_count": acceptance.get(
            "candidate_training_record_count"
        ),
        "release_ready": acceptance.get("release_ready"),
    }
