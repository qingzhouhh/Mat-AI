"""Stage 19 read-only release-gate, rollback, and model-extension audit.

This stage does not publish a release or perform a rollback. It records the
actual release blockers, validates a rollback plan only in an isolated
temporary Git fixture, and audits the material model service interfaces.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from agent.secret_safety import sanitize_value
from matcurvs_patch.runtime.release_manifest import (
    RELEASE_SCHEMA,
    build_release_manifest,
    build_rollback_plan,
)
from model_services.active_learning import rank_review_queue
from model_services.bandgap import BandGapService
from model_services.mlip import MLIPService
from model_services.structure import CrystalStructureService


ACCEPTANCE_SCHEMA = "mat-ai/stage19-acceptance/v1"
GATE_SCHEMA = "mat-ai/stage19-release-gate-audit/v1"
ROLLBACK_SCHEMA = "mat-ai/stage19-rollback-readiness/v1"
MODEL_SCHEMA = "mat-ai/stage19-model-extension-audit/v1"
REPORT_DIR_REL = Path("data/reports/stage19")

STAGE8_REPORT_RELS = {
    "acceptance": Path("data/reports/stage8/stage8_acceptance.json"),
    "current_release": Path("data/reports/stage8/current_release_audit.json"),
    "evidence_fusion_holdout": Path(
        "data/reports/stage8/evidence_fusion_live_holdout.json"
    ),
    "rollback": Path("data/reports/stage8/rollback_validation.json"),
}

RELEASE_GATE_TITLES = (
    ("code_checks", "代码检查"),
    ("unit_tests", "单元测试"),
    ("mcp_contract_tests", "MCP 契约测试"),
    ("agent_e2e_tests", "Agent E2E 测试"),
    ("model_loading", "模型加载测试"),
    ("real_model_inference", "模型真实推理测试"),
    ("data_source_and_permissions", "数据来源与权限检查"),
    ("trace", "Trace 检查"),
    ("fault_injection", "故障注入测试"),
    ("security_scan", "安全扫描"),
    ("release_manifest", "Release Manifest 检查"),
    ("rollback_verification", "回滚验证"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _check(
    name: str,
    passed: bool,
    *,
    detail: str,
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "evidence": dict(evidence or {}),
    }


def sanitize_report_value(
    value: Any,
    *,
    root: Path,
    temp_root: Path | None = None,
) -> Any:
    """Remove local absolute roots and secret-like values from report data."""
    clean = sanitize_value(value)
    root_text = str(root.expanduser().resolve()).rstrip("/")
    temp_text = (
        str(temp_root.expanduser().resolve()).rstrip("/")
        if temp_root is not None
        else None
    )

    def replace(text: str) -> str:
        output = text
        if root_text:
            output = output.replace(root_text, "<project>")
        if temp_text:
            output = output.replace(temp_text, "<temp>")
        output = re.sub(r"/root/(?=[A-Za-z0-9_.-])", "<local>/", output)
        output = re.sub(r"/tmp/(?=[A-Za-z0-9_.-])", "<temp>/", output)
        return output

    def visit(candidate: Any) -> Any:
        if isinstance(candidate, Path):
            return replace(str(candidate))
        if isinstance(candidate, str):
            return replace(candidate)
        if isinstance(candidate, Mapping):
            return {
                str(key): visit(item)
                for key, item in candidate.items()
            }
        if isinstance(candidate, (list, tuple, set, frozenset)):
            return [visit(item) for item in candidate]
        return candidate

    return visit(clean)


def _run_git(project_root: Path, *args: str) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return int(completed.returncode), completed.stdout.strip()


def _git_state(project_root: Path) -> dict[str, Any]:
    branch_code, branch = _run_git(project_root, "rev-parse", "--abbrev-ref", "HEAD")
    head_code, head = _run_git(project_root, "rev-parse", "HEAD")
    status_code, status_output = _run_git(
        project_root,
        "status",
        "--porcelain=v1",
    )
    entries = [
        line
        for line in status_output.splitlines()
        if line.strip()
    ]
    return {
        "branch": branch if branch_code == 0 else None,
        "head": head if head_code == 0 else None,
        "working_tree_clean": status_code == 0 and not entries,
        "dirty_entry_count": len(entries) if status_code == 0 else None,
        "status_available": status_code == 0,
    }


def _read_json_file(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, "missing"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(payload, dict):
        return None, "json root must be an object"
    return payload, None


def _discover_release_manifests(project_root: Path) -> dict[str, Any]:
    search_dirs = (
        Path("releases"),
        Path("data/releases"),
        Path("deploy/releases"),
    )
    direct_candidates = (
        Path("release_manifest.json"),
        Path("data/release_manifest.json"),
    )
    paths: list[Path] = []
    for relative in search_dirs:
        directory = project_root / relative
        if directory.is_dir():
            paths.extend(directory.rglob("*.json"))
    for relative in direct_candidates:
        candidate = project_root / relative
        if candidate.is_file():
            paths.append(candidate)

    unique_paths = sorted({path.resolve() for path in paths if path.is_file()})
    official: list[dict[str, Any]] = []
    invalid_candidates = 0
    for path in unique_paths:
        payload, error = _read_json_file(path)
        if error is not None or payload is None:
            invalid_candidates += 1
            continue
        if payload.get("schema_version") != RELEASE_SCHEMA:
            invalid_candidates += 1
            continue
        official.append({
            "path": path.relative_to(project_root.resolve()).as_posix(),
            "sha256": _sha256_file(path),
            "release_id": payload.get("release_id"),
            "git_commit": payload.get("git_commit"),
            "manifest_digest": payload.get("manifest_digest"),
        })
    return {
        "search_directories": [item.as_posix() for item in search_dirs],
        "direct_candidates": [item.as_posix() for item in direct_candidates],
        "candidate_file_count": len(unique_paths),
        "invalid_candidate_count": invalid_candidates,
        "formal_manifest_count": len(official),
        "formal_manifests": official,
        "formal_manifest_found": bool(official),
    }


def _report_summary(project_root: Path, relative: Path) -> dict[str, Any]:
    path = project_root / relative
    payload, error = _read_json_file(path)
    summary: dict[str, Any] = {
        "path": relative.as_posix(),
        "exists": path.is_file(),
        "sha256": _sha256_file(path) if path.is_file() else None,
        "readable": payload is not None,
    }
    if error is not None:
        summary["error"] = error
    if payload is not None:
        summary.update({
            "schema_version": payload.get("schema_version"),
            "status": payload.get("status"),
            "ok": payload.get("ok"),
            "release_ready": payload.get("release_ready"),
        })
    return summary


def audit_stage8_release_state(project_root: Path) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    reports = {
        name: _report_summary(root, relative)
        for name, relative in STAGE8_REPORT_RELS.items()
    }
    acceptance, _ = _read_json_file(root / STAGE8_REPORT_RELS["acceptance"])
    requirements: list[dict[str, Any]] = []
    pending: list[str] = []
    if acceptance is not None:
        for item in acceptance.get("requirements") or []:
            if not isinstance(item, Mapping):
                continue
            requirement_id = str(item.get("id") or "")
            status = str(item.get("status") or "unknown")
            requirements.append({
                "id": requirement_id,
                "status": status,
                "detail": item.get("detail"),
            })
            if requirement_id and status != "verified":
                pending.append(requirement_id)
    release_ready = bool(acceptance.get("release_ready")) if acceptance else False
    return {
        "schema_version": "mat-ai/stage19-stage8-audit/v1",
        "generated_at": _utc_now(),
        "stage8_report_present": acceptance is not None,
        "stage8_status": acceptance.get("status") if acceptance else "missing",
        "stage8_ok": bool(acceptance.get("ok")) if acceptance else False,
        "release_ready": release_ready,
        "pending_requirements": pending,
        "pending_requirement_count": len(pending),
        "requirements": requirements,
        "reports": reports,
        "assessment": (
            "Stage 8 门禁仍未关闭；不得把 Stage 12 或 Stage 18 的行为验收当作正式发布通过。"
            if pending or not release_ready
            else "Stage 8 门禁报告已满足。"
        ),
    }


def _run_security_scan(project_root: Path) -> dict[str, Any]:
    script = project_root / "scripts" / "release_security_check.py"
    if not script.is_file():
        return {
            "executed": False,
            "ok": False,
            "status": "script_missing",
            "failure_count": None,
            "warning_count": None,
            "tracked_files_checked": 0,
        }
    try:
        completed = subprocess.run(
            [sys.executable, str(script)],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        payload = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return {
            "executed": True,
            "ok": False,
            "status": "scan_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "exit_code": None,
            "failure_count": None,
            "warning_count": None,
            "tracked_files_checked": 0,
        }
    if not isinstance(payload, Mapping):
        return {
            "executed": True,
            "ok": False,
            "status": "scan_failed",
            "error": "security scan output must be a JSON object",
            "exit_code": completed.returncode,
            "failure_count": None,
            "warning_count": None,
            "tracked_files_checked": 0,
        }
    failures = [
        item for item in (payload.get("failures") or [])
        if isinstance(item, Mapping)
    ]
    warnings = [
        item for item in (payload.get("warnings") or [])
        if isinstance(item, Mapping)
    ]
    return {
        "executed": True,
        "ok": bool(payload.get("ok")) and completed.returncode == 0,
        "status": "passed" if payload.get("ok") else "findings_present",
        "exit_code": completed.returncode,
        "failure_count": int(payload.get("failure_count") or len(failures)),
        "warning_count": len(warnings),
        "tracked_files_checked": int(payload.get("tracked_files_checked") or 0),
        "failure_kinds": sorted({
            str(item.get("kind") or "unknown") for item in failures
        }),
        "warning_kinds": sorted({
            str(item.get("kind") or "unknown") for item in warnings
        }),
        "values_printed": bool(payload.get("values_printed")),
    }


def _audit_model_assets(project_root: Path) -> dict[str, Any]:
    manifest_path = project_root / "deploy" / "model_assets.manifest.json"
    payload, error = _read_json_file(manifest_path)
    if error is not None or payload is None:
        return {
            "manifest_path": "deploy/model_assets.manifest.json",
            "exists": manifest_path.is_file(),
            "schema_version": None,
            "asset_count": 0,
            "error": error or "model asset manifest unreadable",
            "static_manifest_compatibility": {
                "compatible": False,
                "reasons": ["model_asset_manifest_unreadable"],
            },
            "assets": [],
        }

    root = project_root.resolve()
    assets: list[dict[str, Any]] = []
    first_path_missing = 0
    outside_root = 0
    declared_hash_count = 0
    missing_hash_count = 0
    hash_match_count = 0
    hash_mismatch_count = 0
    symlink_count = 0

    for raw_asset in payload.get("assets") or []:
        if not isinstance(raw_asset, Mapping):
            continue
        asset = dict(raw_asset)
        paths = [str(item) for item in (asset.get("paths") or []) if str(item)]
        first_path = paths[0] if paths else None
        first_abs = project_root / first_path if first_path else None
        first_exists = bool(first_abs and first_abs.exists())
        first_is_file = bool(first_abs and first_abs.is_file())
        first_is_dir = bool(first_abs and first_abs.is_dir())
        first_symlink = bool(first_abs and first_abs.is_symlink())
        first_inside = False
        if first_exists and first_abs is not None:
            try:
                first_inside = first_abs.resolve().is_relative_to(root)
            except OSError:
                first_inside = False

        declared_sha = str(asset.get("sha256") or "").strip().lower() or None
        if declared_sha:
            declared_hash_count += 1
        else:
            missing_hash_count += 1

        actual_sha: str | None = None
        hashed_path: Path | None = None
        if first_is_file and first_abs is not None:
            hashed_path = first_abs
        else:
            for candidate_text in paths[1:]:
                candidate = project_root / candidate_text
                if candidate.is_file():
                    hashed_path = candidate
                    break
        if hashed_path is not None:
            actual_sha = _sha256_file(hashed_path)

        hash_matches: bool | None = None
        if declared_sha and actual_sha:
            hash_matches = declared_sha == actual_sha
            if hash_matches:
                hash_match_count += 1
            else:
                hash_mismatch_count += 1

        if not first_exists:
            first_path_missing += 1
        if first_exists and not first_inside:
            outside_root += 1
        if first_symlink:
            symlink_count += 1

        assets.append({
            "model_id": str(asset.get("id") or ""),
            "role": asset.get("role"),
            "path_count": len(paths),
            "first_path": first_path,
            "first_path_exists": first_exists,
            "first_path_is_file": first_is_file,
            "first_path_is_directory": first_is_dir,
            "first_path_is_symlink": first_symlink,
            "first_path_resolved_inside_project": first_inside,
            "declared_sha256_present": bool(declared_sha),
            "declared_sha256": declared_sha,
            "actual_sha256": actual_sha,
            "hash_matches": hash_matches,
            "hashed_path": (
                hashed_path.relative_to(root).as_posix()
                if hashed_path is not None and hashed_path.resolve().is_relative_to(root)
                else (hashed_path.name if hashed_path is not None else None)
            ),
        })

    reasons: list[str] = []
    if first_path_missing:
        reasons.append("first_declared_path_missing")
    if outside_root:
        reasons.append("resolved_asset_outside_project_root")
    if hash_mismatch_count:
        reasons.append("declared_sha256_mismatch")
    if missing_hash_count:
        reasons.append("model_sha256_missing_for_complete_manifest")
    if not assets:
        reasons.append("model_assets_empty")
    static_compatible = not reasons

    return {
        "manifest_path": "deploy/model_assets.manifest.json",
        "exists": True,
        "schema_version": payload.get("schema_version"),
        "asset_count": len(assets),
        "declared_hash_count": declared_hash_count,
        "missing_hash_count": missing_hash_count,
        "hash_match_count": hash_match_count,
        "hash_mismatch_count": hash_mismatch_count,
        "first_path_missing_count": first_path_missing,
        "resolved_outside_project_count": outside_root,
        "symlink_count": symlink_count,
        "static_manifest_compatibility": {
            "compatible": static_compatible,
            "reasons": reasons,
            "scope": "static compatibility with formal release manifest file checks",
        },
        "assets": assets,
    }


def audit_model_extensions(project_root: Path) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    asset_audit = _audit_model_assets(root)
    formal_manifests = _discover_release_manifests(root)

    bandgap_service = BandGapService(root / "models")
    bandgap = bandgap_service.predict("SiO2")
    bandgap_path = root / "models" / "band_gap_rf.pkl"
    bandgap_contained = False
    if bandgap_path.exists():
        try:
            bandgap_contained = bandgap_path.resolve().is_relative_to(root)
        except OSError:
            bandgap_contained = False

    structure_raw = CrystalStructureService().analyze_file(
        root / "data" / "structures" / "cif" / "si_diamond.cif",
        neighbor_cutoff_A=3.0,
    )
    structure_payload = _mapping(structure_raw.get("structure"))
    structure_symmetry = _mapping(structure_payload.get("symmetry"))
    structure_provenance = _mapping(structure_raw.get("provenance"))
    structure = {
        "status": structure_raw.get("status"),
        "ok": bool(structure_raw.get("ok")),
        "input_sha256": structure_raw.get("input_sha256"),
        "formula": structure_payload.get("formula"),
        "full_formula": structure_payload.get("full_formula"),
        "atom_count": structure_payload.get("atom_count"),
        "space_group_symbol": structure_symmetry.get("space_group_symbol"),
        "space_group_number": structure_symmetry.get("space_group_number"),
        "engine": structure_provenance.get("engine"),
        "method": structure_provenance.get("method"),
        "valid": bool(_mapping(structure_raw.get("validation")).get("valid")),
        "boundary": structure_raw.get("boundary"),
    }

    mlip_service = MLIPService(root)
    mlip_availability = mlip_service.availability()
    mlip_evaluation = mlip_service.evaluate({
        "structure": {"formula": "Si"},
        "energy": True,
        "forces": True,
        "stress": True,
    })
    mlip = {
        "status": mlip_availability.get("status"),
        "ok": bool(mlip_availability.get("ok")),
        "model_file_count": len(mlip_availability.get("model_files") or []),
        "required_outputs": mlip_availability.get("required_outputs"),
        "required_checks": mlip_availability.get("required_checks"),
        "evaluation_status": mlip_evaluation.get("status"),
        "prediction": mlip_evaluation.get("prediction"),
        "review_required": bool(mlip_evaluation.get("review_required")),
    }

    empty_queue = rank_review_queue([])
    fixture_queue = rank_review_queue([
        {
            "candidate_id": "stage19_fixture_a",
            "uncertainty": 0.80,
            "ood_score": 0.40,
            "source": "stage19_contract_fixture",
            "license_status": "fixture_only",
        },
        {
            "candidate_id": "stage19_fixture_b",
            "uncertainty": 0.35,
            "ood_score": 0.90,
            "source": "stage19_contract_fixture",
            "license_status": "fixture_only",
        },
    ])
    fixture_queue["fixture_only"] = True
    fixture_queue["production_candidates_ingested"] = False

    runtime_modules = {
        name: (root / relative).is_file()
        for name, relative in {
            "model_registry": Path("matcurvs_patch/runtime/model_registry.py"),
            "model_runtime": Path("matcurvs_patch/runtime/model_runtime.py"),
            "model_serving": Path("matcurvs_patch/runtime/model_serving.py"),
        }.items()
    }

    checks = [
        _check(
            "bandgap_real_inference",
            bandgap.get("status") == "verified"
            and isinstance(bandgap.get("prediction"), (int, float))
            and bool(re.fullmatch(r"[0-9a-f]{64}", str(bandgap.get("model_sha256") or "")))
            and bandgap.get("uncertainty") is None
            and bandgap.get("uncertainty_status") == "unavailable",
            detail="BandGap 服务完成真实推理并记录模型 SHA-256；未提供校准不确定度。",
            evidence={
                "status": bandgap.get("status"),
                "prediction": bandgap.get("prediction"),
                "unit": bandgap.get("unit"),
                "model_sha256": bandgap.get("model_sha256"),
                "input_hash": bandgap.get("input_hash"),
                "uncertainty": bandgap.get("uncertainty"),
                "uncertainty_status": bandgap.get("uncertainty_status"),
                "model_asset_inside_project": bandgap_contained,
            },
        ),
        _check(
            "crystal_structure_deterministic_parse",
            structure.get("status") == "verified"
            and structure.get("formula") == "Si"
            and structure.get("valid") is True
            and structure.get("engine") == "pymatgen"
            and "deterministic" in str(structure.get("method") or ""),
            detail="晶体结构服务是确定性 CIF/POSCAR 解析与几何校验，不是学习式结构生成。",
            evidence=structure,
        ),
        _check(
            "mlip_interface_fails_closed",
            mlip.get("status") == "requires_live_model"
            and mlip.get("model_file_count") == 0
            and mlip.get("prediction") is None
            and mlip.get("review_required") is True,
            detail="MLIP 接口存在但无真实权重，明确返回 requires_live_model 且不生成伪预测。",
            evidence={
                key: mlip.get(key)
                for key in (
                    "status", "model_file_count", "evaluation_status",
                    "prediction", "review_required", "required_outputs",
                )
            },
        ),
        _check(
            "active_learning_empty_queue_requires_live_dataset",
            empty_queue.get("status") == "requires_live_dataset"
            and empty_queue.get("review_queue") == []
            and empty_queue.get("training_ingestion_allowed") is False,
            detail="空候选队列返回 requires_live_dataset，不构造伪候选。",
            evidence={
                "status": empty_queue.get("status"),
                "ok": empty_queue.get("ok"),
                "training_ingestion_allowed": empty_queue.get(
                    "training_ingestion_allowed"
                ),
            },
        ),
        _check(
            "active_learning_fixture_is_isolated",
            fixture_queue.get("status") == "contract_verified"
            and fixture_queue.get("fixture_only") is True
            and fixture_queue.get("training_ingestion_allowed") is False
            and fixture_queue.get("human_review_required") is True,
            detail="主动学习排序只在明确标记的隔离夹具中验证，不写入训练集或 Holdout。",
            evidence={
                "status": fixture_queue.get("status"),
                "ranked_count": fixture_queue.get("ranked_count"),
                "fixture_only": fixture_queue.get("fixture_only"),
                "production_candidates_ingested": fixture_queue.get(
                    "production_candidates_ingested"
                ),
                "training_ingestion_allowed": fixture_queue.get(
                    "training_ingestion_allowed"
                ),
                "human_review_required": fixture_queue.get(
                    "human_review_required"
                ),
            },
        ),
        _check(
            "model_runtime_interfaces_present",
            all(runtime_modules.values()),
            detail="模型注册、运行时和服务层接口文件存在，延续独立模型服务边界。",
            evidence=runtime_modules,
        ),
    ]
    passed = sum(item["passed"] for item in checks)
    blockers: list[str] = []
    if not asset_audit["static_manifest_compatibility"]["compatible"]:
        blockers.append("model_asset_manifest_release_incompatible")
    if not bandgap_contained:
        blockers.append("bandgap_model_symlink_outside_project_root")

    return {
        "schema_version": MODEL_SCHEMA,
        "generated_at": _utc_now(),
        "ok": passed == len(checks),
        "status": (
            "verified_with_release_asset_boundaries"
            if passed == len(checks) and blockers
            else "verified"
            if passed == len(checks)
            else "needs_review"
        ),
        "check_count": len(checks),
        "passed_check_count": passed,
        "checks": checks,
        "model_asset_manifest": asset_audit,
        "blockers": blockers,
        "release_ready": False,
        "release_binding": {
            "formal_release_manifest_present": bool(
                formal_manifests.get("formal_manifest_found")
            ),
            "model_outputs_release_verified": False,
            "scope": "service interface and local runtime audit only",
        },
        "bandgap_probe": {
            "status": bandgap.get("status"),
            "prediction": bandgap.get("prediction"),
            "unit": bandgap.get("unit"),
            "model_sha256": bandgap.get("model_sha256"),
            "uncertainty_status": bandgap.get("uncertainty_status"),
        },
        "structure_probe": structure,
        "mlip_probe": mlip,
        "active_learning_probe": {
            "empty_status": empty_queue.get("status"),
            "empty_training_ingestion_allowed": empty_queue.get(
                "training_ingestion_allowed"
            ),
            "fixture_status": fixture_queue.get("status"),
            "fixture_only": fixture_queue.get("fixture_only"),
            "fixture_training_ingestion_allowed": fixture_queue.get(
                "training_ingestion_allowed"
            ),
        },
    }


def _temp_git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    return completed.stdout.strip()


def _rollback_fixture() -> dict[str, Any]:
    fixture_root: Path | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="mat_ai_stage19_rollback_") as temp_text:
            fixture_root = Path(temp_text) / "repo"
            fixture_root.mkdir(parents=True)
            _temp_git(fixture_root, "init")
            _temp_git(fixture_root, "config", "user.name", "Stage19 Fixture")
            _temp_git(
                fixture_root,
                "config",
                "user.email",
                "stage19-fixture@example.invalid",
            )

            (fixture_root / "config.json").write_text("{}\n", encoding="utf-8")
            (fixture_root / "model.bin").write_bytes(b"stage19 rollback fixture")
            (fixture_root / "requirements.txt").write_text("", encoding="utf-8")
            model_sha = _sha256_file(fixture_root / "model.bin")
            (fixture_root / "model_assets.json").write_text(
                json.dumps({
                    "schema_version": "materials-agent/model-assets/v1",
                    "assets": [
                        {
                            "id": "fixture-model",
                            "paths": ["model.bin"],
                            "sha256": model_sha,
                        }
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            _temp_git(fixture_root, "add", ".")
            _temp_git(fixture_root, "commit", "-m", "fixture base")
            commit_v1 = _temp_git(fixture_root, "rev-parse", "HEAD")

            manifest_v1 = build_release_manifest(
                fixture_root,
                release_id="fixture-v1",
                config_path="config.json",
                model_manifest_path="model_assets.json",
                dependency_paths=["requirements.txt"],
                git_commit=commit_v1,
            )
            v1_path = fixture_root / "releases" / "v1.json"
            v1_path.parent.mkdir(parents=True)
            v1_path.write_text(
                json.dumps(manifest_v1, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _temp_git(fixture_root, "add", ".")
            _temp_git(fixture_root, "commit", "-m", "fixture v1 manifest")

            (fixture_root / "fixture_change.txt").write_text(
                "fixture v2 change\n",
                encoding="utf-8",
            )
            _temp_git(fixture_root, "add", ".")
            _temp_git(fixture_root, "commit", "-m", "fixture v2 change")
            commit_v2 = _temp_git(fixture_root, "rev-parse", "HEAD")

            manifest_v2 = build_release_manifest(
                fixture_root,
                release_id="fixture-v2",
                config_path="config.json",
                model_manifest_path="model_assets.json",
                dependency_paths=["requirements.txt"],
                previous_manifest_path="releases/v1.json",
                git_commit=commit_v2,
            )
            v2_path = fixture_root / "releases" / "v2.json"
            v2_path.write_text(
                json.dumps(manifest_v2, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _temp_git(fixture_root, "add", ".")
            _temp_git(fixture_root, "commit", "-m", "fixture v2 manifest")

            plan = build_rollback_plan(
                "releases/v2.json",
                root=fixture_root,
                deployment_mode="local",
                verify_files=True,
            )
            return {
                "ok": bool(plan.get("ok")),
                "status": "plan_only_fixture_verified" if plan.get("ok") else "failed",
                "scope": "isolated_temporary_git_fixture",
                "fixture_only": True,
                "production_state_modified": False,
                "current_release": plan.get("current_release"),
                "target_release": plan.get("target_release"),
                "current_git_commit": plan.get("current_git_commit"),
                "target_git_commit": plan.get("target_git_commit"),
                "working_tree_clean": plan.get("working_tree_clean"),
                "command_count": len(plan.get("commands") or []),
                "commands": list(plan.get("commands") or []),
                "errors": list(plan.get("errors") or []),
                "warnings": list(plan.get("warnings") or []),
                "fixture_removed_after_check": True,
            }
    except Exception as exc:
        return {
            "ok": False,
            "status": "failed",
            "scope": "isolated_temporary_git_fixture",
            "fixture_only": True,
            "production_state_modified": False,
            "error": f"{type(exc).__name__}: {exc}",
            "fixture_removed_after_check": (
                fixture_root is None or not fixture_root.exists()
            ),
        }


def audit_rollback_readiness(
    project_root: Path,
    *,
    manifests: Mapping[str, Any] | None = None,
    stage8: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    manifest_audit = (
        dict(manifests)
        if manifests is not None
        else _discover_release_manifests(root)
    )
    stage8_audit = (
        dict(stage8)
        if stage8 is not None
        else audit_stage8_release_state(root)
    )
    head_before = _git_state(root).get("head")
    fixture = _rollback_fixture()
    head_after = _git_state(root).get("head")
    formal_count = int(manifest_audit.get("formal_manifest_count") or 0)
    stage8_rollback = _mapping(
        _mapping(stage8_audit.get("reports")).get("rollback")
    )
    real_plan_available = formal_count > 0 and stage8_rollback.get("ok") is True
    actual_rollback_verified = False
    blockers = []
    if formal_count == 0:
        blockers.append("formal_release_manifest_missing")
    if not real_plan_available:
        blockers.append("current_rollback_plan_unavailable")
    blockers.extend([
        "previous_stable_release_missing",
        "actual_rollback_not_performed",
    ])
    return {
        "schema_version": ROLLBACK_SCHEMA,
        "generated_at": _utc_now(),
        "ok": bool(fixture.get("ok"))
        and bool(fixture.get("fixture_removed_after_check")),
        "status": "audit_complete_actual_rollback_not_verified",
        "actual_rollback_verified": actual_rollback_verified,
        "production_state_modified": False,
        "formal_release_manifest_count": formal_count,
        "current_stable_release": None,
        "previous_stable_release": None,
        "real_rollback_plan_available": real_plan_available,
        "stage8_rollback_validation": {
            "status": stage8_rollback.get("status"),
            "ok": stage8_rollback.get("ok"),
        },
        "isolated_plan_fixture": fixture,
        "fixture_only": True,
        "project_git_head_unchanged": head_before == head_after,
        "blockers": blockers,
        "boundary": (
            "临时 Git 夹具只验证回滚计划生成与目标元数据校验；"
            "没有停止服务、切换项目分支或执行真实回滚。"
        ),
    }


def _gate(
    gate_id: str,
    index: int,
    status: str,
    *,
    release_bound: bool,
    release_blocking: bool,
    evidence: Mapping[str, Any],
) -> dict[str, Any]:
    titles = dict(RELEASE_GATE_TITLES)
    return {
        "index": index,
        "id": gate_id,
        "title": titles.get(gate_id, gate_id),
        "status": status,
        "release_bound": bool(release_bound),
        "release_blocking": bool(release_blocking),
        "evidence": dict(evidence),
    }


def audit_release_gates(
    project_root: Path,
    *,
    git_state: Mapping[str, Any] | None = None,
    stage8: Mapping[str, Any] | None = None,
    model_audit: Mapping[str, Any] | None = None,
    security_scan: Mapping[str, Any] | None = None,
    manifests: Mapping[str, Any] | None = None,
    rollback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    git_info = dict(git_state) if git_state is not None else _git_state(root)
    stage8_info = (
        dict(stage8)
        if stage8 is not None
        else audit_stage8_release_state(root)
    )
    model_info = (
        dict(model_audit)
        if model_audit is not None
        else audit_model_extensions(root)
    )
    security = (
        dict(security_scan)
        if security_scan is not None
        else _run_security_scan(root)
    )
    manifest_info = (
        dict(manifests)
        if manifests is not None
        else _discover_release_manifests(root)
    )
    rollback_info = (
        dict(rollback)
        if rollback is not None
        else audit_rollback_readiness(
            root,
            manifests=manifest_info,
            stage8=stage8_info,
        )
    )

    stage7 = _report_summary(root, Path("data/reports/stage7/stage7_acceptance.json"))
    stage8_live = _report_summary(
        root,
        Path("data/reports/stage8/live_model_acceptance.json"),
    )
    stage8_trace = _report_summary(
        root,
        Path("data/reports/stage8/trace_and_fault_injection.json"),
    )
    stage14 = _report_summary(
        root,
        Path("data/reports/stage14/stage14_acceptance.json"),
    )
    stage18 = _report_summary(
        root,
        Path("data/reports/stage18/stage18_acceptance.json"),
    )
    test_file_count = len(list((root / "agent" / "tests").glob("test_*.py")))
    mcp_registry_payload, _ = _read_json_file(root / "deploy" / "mcp_registry.json")
    server_count = len(_mapping(mcp_registry_payload).get("servers") or [])
    tool_count = sum(
        len(server.get("tools") or [])
        for server in _mapping(mcp_registry_payload).get("servers") or []
        if isinstance(server, Mapping)
    )
    stage8_live_payload, _ = _read_json_file(
        root / "data/reports/stage8/live_model_acceptance.json"
    )
    stage8_trace_payload, _ = _read_json_file(
        root / "data/reports/stage8/trace_and_fault_injection.json"
    )
    stage18_payload, _ = _read_json_file(
        root / "data/reports/stage18/stage18_acceptance.json"
    )
    dirty = not bool(git_info.get("working_tree_clean"))
    formal_count = int(manifest_info.get("formal_manifest_count") or 0)
    model_assets = _mapping(model_info.get("model_asset_manifest"))
    model_compatible = bool(
        _mapping(model_assets.get("static_manifest_compatibility")).get("compatible")
    )
    bandgap_check = next(
        (
            item for item in model_info.get("checks") or []
            if item.get("name") == "bandgap_real_inference"
        ),
        {},
    )
    trace_ok = bool(
        stage8_trace.get("status") == "verified"
        and stage18_payload
        and _mapping(stage18_payload.get("acceptance_levels")).get(
            "trace_persistence_and_replay_verified"
        )
    )
    fault_ok = bool(
        stage8_trace.get("status") == "verified"
        and stage8_trace_payload
        and stage8_trace_payload.get("ok") is True
    )
    e2e_ok = bool(stage18_payload and stage18_payload.get("ok") is True)
    model_loading_ok = bool(
        stage8_live.get("status") == "verified"
        and stage8_live_payload
        and stage8_live_payload.get("all_loaded") is True
    )

    gates = [
        _gate(
            "code_checks",
            1,
            "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "candidate_commit": git_info.get("head"),
                "working_tree_clean": not dirty,
                "release_bound_code_check_report_present": False,
            },
        ),
        _gate(
            "unit_tests",
            2,
            "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "test_files_present": test_file_count,
                "release_bound_aggregate_result_present": False,
            },
        ),
        _gate(
            "mcp_contract_tests",
            3,
            "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "mcp_server_count": server_count,
                "registered_tool_count": tool_count,
                "stage7_report_status": stage7.get("status"),
                "stage7_report_ok": stage7.get("ok"),
                "stage7_result_is_current_commit_bound": False,
                "reason": "当前工作树未提交，Stage 7 报告不能作为正式发布候选的绑定结果。",
            },
        ),
        _gate(
            "agent_e2e_tests",
            4,
            "local_verified_unbound" if e2e_ok else "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "stage18_status": stage18.get("status"),
                "stage18_ok": e2e_ok,
                "seven_e2e_behavior_verified": bool(
                    _mapping(stage18_payload).get("acceptance_levels", {}).get(
                        "seven_e2e_behavior_verified"
                    )
                )
                if stage18_payload
                else False,
                "bound_to_formal_release": False,
            },
        ),
        _gate(
            "model_loading",
            5,
            "partial_local_evidence" if model_loading_ok else "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "stage8_status": stage8_live.get("status"),
                "stage8_all_loaded": stage8_live_payload.get("all_loaded")
                if stage8_live_payload
                else None,
                "stage8_model_count": stage8_live_payload.get("model_count")
                if stage8_live_payload
                else None,
                "current_manifest_asset_count": model_assets.get("asset_count"),
                "static_release_manifest_compatibility": model_compatible,
            },
        ),
        _gate(
            "real_model_inference",
            6,
            "local_verified_unbound"
            if bandgap_check.get("passed")
            else "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "bandgap_real_inference_passed": bool(bandgap_check.get("passed")),
                "bandgap_model_sha256": _mapping(
                    model_info.get("bandgap_probe")
                ).get("model_sha256"),
                "uncertainty_status": _mapping(
                    model_info.get("bandgap_probe")
                ).get("uncertainty_status"),
                "release_bound_model_inference_evidence": False,
            },
        ),
        _gate(
            "data_source_and_permissions",
            7,
            "blocked_for_release",
            release_bound=False,
            release_blocking=True,
            evidence={
                "stage14_status": stage14.get("status"),
                "stage14_ok": stage14.get("ok"),
                "external_data_scope": "local_audit_only",
                "production_exposure_authorized": False,
            },
        ),
        _gate(
            "trace",
            8,
            "local_verified_unbound" if trace_ok else "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "stage8_trace_status": stage8_trace.get("status"),
                "stage18_trace_event": bool(trace_ok),
                "bound_to_formal_release": False,
            },
        ),
        _gate(
            "fault_injection",
            9,
            "local_verified_unbound" if fault_ok else "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "stage8_fault_report_status": stage8_trace.get("status"),
                "stage8_fault_report_ok": fault_ok,
                "bound_to_formal_release": False,
            },
        ),
        _gate(
            "security_scan",
            10,
            "scanned_current_worktree_unbound"
            if security.get("executed")
            else "needs_review",
            release_bound=False,
            release_blocking=True,
            evidence={
                "executed": bool(security.get("executed")),
                "scan_status": security.get("status"),
                "scan_ok": bool(security.get("ok")),
                "failure_count": security.get("failure_count"),
                "warning_count": security.get("warning_count"),
                "tracked_files_checked": security.get("tracked_files_checked"),
            },
        ),
        _gate(
            "release_manifest",
            11,
            "blocked",
            release_bound=False,
            release_blocking=True,
            evidence={
                "formal_manifest_count": formal_count,
                "formal_manifest_found": bool(
                    manifest_info.get("formal_manifest_found")
                ),
                "reason": "没有正式 Release Manifest；本轮明确禁止创建。",
            },
        ),
        _gate(
            "rollback_verification",
            12,
            "blocked",
            release_bound=False,
            release_blocking=True,
            evidence={
                "actual_rollback_verified": bool(
                    rollback_info.get("actual_rollback_verified")
                ),
                "isolated_plan_fixture_ok": bool(
                    _mapping(rollback_info.get("isolated_plan_fixture")).get("ok")
                ),
                "real_rollback_plan_available": bool(
                    rollback_info.get("real_rollback_plan_available")
                ),
                "reason": "当前没有正式版本和上一稳定版本，未执行真实回滚。",
            },
        ),
    ]
    status_counts = dict(sorted(Counter(item["status"] for item in gates).items()))
    release_ready_gate_count = sum(
        item["status"] == "verified_release_bound" and item["release_bound"]
        for item in gates
    )
    return {
        "schema_version": GATE_SCHEMA,
        "generated_at": _utc_now(),
        "ok": len(gates) == len(RELEASE_GATE_TITLES),
        "status": "audit_complete_release_blocked",
        "gate_count": len(gates),
        "status_counts": status_counts,
        "release_ready_gate_count": release_ready_gate_count,
        "release_blocking_gate_count": sum(
            bool(item.get("release_blocking")) for item in gates
        ),
        "release_ready": release_ready_gate_count == len(RELEASE_GATE_TITLES),
        "gates": gates,
        "stage8": stage8_info,
        "boundary": (
            "12 项门禁均已审计；本地行为证据不能替代正式发布候选上的绑定验收。"
        ),
    }


def _targets(output: Path) -> dict[str, Path]:
    return {
        "acceptance": output / "stage19_acceptance.json",
        "acceptance_md": output / "stage19_acceptance.md",
        "release_gates": output / "stage19_release_gate_audit.json",
        "rollback": output / "stage19_rollback_readiness.json",
        "models": output / "stage19_model_extension_audit.json",
    }


def run_stage19_acceptance(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / REPORT_DIR_REL
    )
    targets = _targets(output)
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        relative = ", ".join(
            path.relative_to(root).as_posix()
            if path.is_relative_to(root)
            else path.name
            for path in existing
        )
        raise FileExistsError(f"Stage 19 outputs already exist: {relative}")

    git_before = _git_state(root)
    manifests = _discover_release_manifests(root)
    stage8 = audit_stage8_release_state(root)
    security_scan = _run_security_scan(root)
    model_audit = audit_model_extensions(root)
    rollback_audit = audit_rollback_readiness(
        root,
        manifests=manifests,
        stage8=stage8,
    )
    gate_audit = audit_release_gates(
        root,
        git_state=git_before,
        stage8=stage8,
        model_audit=model_audit,
        security_scan=security_scan,
        manifests=manifests,
        rollback=rollback_audit,
    )
    git_after = _git_state(root)
    manifests_after = _discover_release_manifests(root)

    gates_by_id = {
        str(item.get("id") or ""): item
        for item in gate_audit.get("gates") or []
        if isinstance(item, Mapping)
    }
    data_gate = _mapping(gates_by_id.get("data_source_and_permissions"))
    blockers: list[str] = []
    if not manifests_after.get("formal_manifest_found"):
        blockers.append("formal_release_manifest_missing")
    if not git_before.get("working_tree_clean"):
        blockers.append("working_tree_dirty")
    if not stage8.get("release_ready") or stage8.get("pending_requirements"):
        blockers.append("stage8_release_gate_open")
    blockers.extend(
        f"stage8_pending:{item}"
        for item in stage8.get("pending_requirements") or []
    )
    if rollback_audit.get("current_stable_release") is None:
        blockers.append("previous_stable_release_missing")
    if not rollback_audit.get("actual_rollback_verified"):
        blockers.append("actual_rollback_not_performed")
    if not (
        data_gate.get("status") == "verified_release_bound"
        and data_gate.get("release_bound") is True
    ):
        blockers.append("external_material_data_production_exposure_not_authorized")
    blockers.append("scientific_accuracy_not_release_verified")
    blockers.extend(str(item) for item in model_audit.get("blockers") or [])
    if not security_scan.get("ok"):
        blockers.append("security_scan_findings")
    blockers = [item for item in dict.fromkeys(blockers) if item]

    checks = [
        _check(
            "formal_release_manifest_not_created",
            int(manifests_after.get("formal_manifest_count") or 0) == 0,
            detail="本轮没有创建正式 Release Manifest；发布目录保持空。",
            evidence={
                "formal_manifest_count_before": manifests.get(
                    "formal_manifest_count"
                ),
                "formal_manifest_count_after": manifests_after.get(
                    "formal_manifest_count"
                ),
            },
        ),
        _check(
            "stage8_release_gate_audited",
            stage8.get("stage8_report_present") is True
            and stage8.get("release_ready") is False,
            detail="已读取 Stage 8 报告，并保留其未发布状态与待关闭门禁。",
            evidence={
                "status": stage8.get("stage8_status"),
                "pending_requirements": stage8.get("pending_requirements"),
            },
        ),
        _check(
            "all_twelve_release_gates_audited",
            len(gate_audit.get("gates") or []) == len(RELEASE_GATE_TITLES)
            and all(
                item.get("status") and isinstance(item.get("evidence"), Mapping)
                for item in gate_audit.get("gates") or []
            ),
            detail="12 项正式发布门禁均有明确状态、发布阻断标记和证据来源。",
            evidence={
                "gate_count": gate_audit.get("gate_count"),
                "status_counts": gate_audit.get("status_counts"),
                "release_ready_gate_count": gate_audit.get(
                    "release_ready_gate_count"
                ),
            },
        ),
        _check(
            "release_blockers_explicit",
            bool(blockers)
            and gate_audit.get("release_ready") is False
            and gate_audit.get("release_ready_gate_count") == 0,
            detail="当前发布阻断项已显式列出，未把局部行为验收提升为正式发布。",
            evidence={"blocker_count": len(blockers)},
        ),
        _check(
            "rollback_plan_fixture_verified_only",
            bool(_mapping(rollback_audit.get("isolated_plan_fixture")).get("ok"))
            and rollback_audit.get("actual_rollback_verified") is False
            and bool(rollback_audit.get("project_git_head_unchanged")),
            detail="隔离临时 Git 夹具可生成回滚计划；真实回滚仍未执行。",
            evidence={
                "fixture_status": _mapping(
                    rollback_audit.get("isolated_plan_fixture")
                ).get("status"),
                "actual_rollback_verified": rollback_audit.get(
                    "actual_rollback_verified"
                ),
            },
        ),
        _check(
            "model_extension_interfaces_audited",
            bool(model_audit.get("ok")),
            detail="BandGap、晶体结构、MLIP 与主动学习接口边界已完成审计。",
            evidence={
                "check_count": model_audit.get("check_count"),
                "passed_check_count": model_audit.get("passed_check_count"),
                "status": model_audit.get("status"),
            },
        ),
        _check(
            "security_scan_recorded",
            bool(security_scan.get("executed")),
            detail="发布安全检查已执行，结果与当前未提交工作树绑定。",
            evidence={
                "scan_ok": security_scan.get("ok"),
                "failure_count": security_scan.get("failure_count"),
                "warning_count": security_scan.get("warning_count"),
            },
        ),
        _check(
            "project_git_history_unchanged",
            git_before.get("head") == git_after.get("head")
            and git_before.get("branch") == git_after.get("branch"),
            detail="项目 Git HEAD 与分支在验收前后保持一致，未提交或切换。",
            evidence={
                "branch": git_before.get("branch"),
                "head": git_before.get("head"),
            },
        ),
    ]
    failed_checks = [item["name"] for item in checks if not item["passed"]]
    audit_ok = not failed_checks
    status = (
        "audit_complete_release_blocked"
        if audit_ok
        else "audit_incomplete"
    )

    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": _utc_now(),
        "ok": audit_ok,
        "status": status,
        "review_decision": "hold_release",
        "release_ready": False,
        "formal_release_manifest_created": False,
        "actual_rollback_verified": False,
        "science_verified": False,
        "checks": checks,
        "failed_checks": failed_checks,
        "summary": {
            "release_gate_count": len(gate_audit.get("gates") or []),
            "release_gate_status_counts": gate_audit.get("status_counts"),
            "release_ready_gate_count": gate_audit.get(
                "release_ready_gate_count"
            ),
            "release_blocking_gate_count": gate_audit.get(
                "release_blocking_gate_count"
            ),
            "formal_release_manifest_count": manifests.get(
                "formal_manifest_count"
            ),
            "stage8_pending_requirements": stage8.get(
                "pending_requirements"
            ),
            "model_audit_checks_passed": model_audit.get(
                "passed_check_count"
            ),
            "model_audit_check_count": model_audit.get("check_count"),
            "rollback_fixture_verified": bool(
                _mapping(rollback_audit.get("isolated_plan_fixture")).get("ok")
            ),
            "actual_rollback_verified": False,
            "security_scan_ok": security_scan.get("ok"),
            "blocking_finding_count": len(blockers),
        },
        "blockers": blockers,
        "acceptance_levels": {
            "audit_complete": audit_ok,
            "release_ready": False,
            "formal_release_manifest_verified": False,
            "release_gate_12_of_12_verified": False,
            "actual_rollback_verified": False,
            "rollback_plan_fixture_verified": bool(
                _mapping(rollback_audit.get("isolated_plan_fixture")).get("ok")
            ),
            "model_interfaces_audited": bool(model_audit.get("ok")),
            "science_verified": False,
        },
        "flags": {
            "formal_release_manifest_created": False,
            "release_ready": False,
            "actual_rollback_verified": False,
            "fixture_git_used_in_isolated_temp_only": True,
            "project_git_commit_or_push_performed": False,
            "project_git_head_unchanged": (
                git_before.get("head") == git_after.get("head")
            ),
            "holdout_modified": False,
            "holdout_executed": False,
            "downloads_performed": False,
            "training_started": False,
            "production_models_modified": False,
            "production_services_modified": False,
            "production_data_modified": False,
            "science_verified": False,
        },
        "report_files": {
            "acceptance": targets["acceptance"].name,
            "acceptance_markdown": targets["acceptance_md"].name,
            "release_gate_audit": targets["release_gates"].name,
            "rollback_readiness": targets["rollback"].name,
            "model_extension_audit": targets["models"].name,
        },
        "git": git_before,
        "stage8": stage8,
        "release_gate_audit": gate_audit,
        "rollback_readiness": rollback_audit,
        "model_extension_audit": model_audit,
        "security_scan": security_scan,
        "release_manifest_discovery": manifests,
        "generated_at_utc": _utc_now(),
        "audit_digest": _stable_sha256({
            "checks": checks,
            "summary": {
                "gate_count": gate_audit.get("gate_count"),
                "blockers": blockers,
                "stage8_pending": stage8.get("pending_requirements"),
            },
        }),
    }

    serialized = {
        key: sanitize_report_value(value, root=root)
        for key, value in {
            "acceptance": acceptance,
            "release_gates": gate_audit,
            "rollback": rollback_audit,
            "models": model_audit,
        }.items()
    }
    rendered_json = json.dumps(serialized, ensure_ascii=False, sort_keys=True)
    if str(root) in rendered_json or "/root/" in rendered_json or "/tmp/" in rendered_json:
        raise RuntimeError("stage19 report contains an unsanitized local absolute path")

    markdown = _render_markdown(
        serialized["acceptance"],
        serialized["release_gates"],
        serialized["rollback"],
        serialized["models"],
    )
    targets["acceptance"].parent.mkdir(parents=True, exist_ok=True)
    targets["acceptance"].write_text(
        json.dumps(
            serialized["acceptance"],
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    targets["acceptance_md"].write_text(markdown, encoding="utf-8")
    for key, target_key in (
        ("release_gates", "release_gates"),
        ("rollback", "rollback"),
        ("models", "models"),
    ):
        targets[target_key].write_text(
            json.dumps(
                serialized[key],
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
    return serialized["acceptance"]


def _render_markdown(
    report: Mapping[str, Any],
    gates: Mapping[str, Any],
    rollback: Mapping[str, Any],
    models: Mapping[str, Any],
) -> str:
    lines = [
        "# Stage 19：发布门禁、回滚与模型扩展审计",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- 审计完成：`{str((report.get('acceptance_levels') or {}).get('audit_complete')).lower()}`",
        f"- 发布就绪：`{str(report.get('release_ready')).lower()}`",
        "- 正式 Release Manifest：未创建",
        f"- 真实回滚验证：`{str(report.get('actual_rollback_verified')).lower()}`",
        f"- 科学结论已验证：`{str(report.get('science_verified')).lower()}`",
        "",
        "## 发布门禁",
        "",
        "| # | 门禁 | 状态 | 发布绑定 | 证据摘要 |",
        "|---:|---|---|---|---|",
    ]
    for gate in gates.get("gates") or []:
        evidence = _mapping(gate.get("evidence"))
        gate_id = gate.get("id")
        if gate_id == "code_checks":
            summary = (
                f"提交={str(evidence.get('candidate_commit') or '无')[:12]}，"
                f"工作树干净={evidence.get('working_tree_clean')}"
            )
        elif gate_id == "unit_tests":
            summary = (
                f"测试文件={evidence.get('test_files_present')}，"
                f"候选聚合结果="
                f"{evidence.get('release_bound_aggregate_result_present')}"
            )
        elif gate_id == "model_loading":
            summary = (
                f"Stage 8={evidence.get('stage8_status')}，"
                f"当前清单资产={evidence.get('current_manifest_asset_count')}，"
                f"静态兼容={evidence.get('static_release_manifest_compatibility')}"
            )
        elif gate_id == "real_model_inference":
            summary = (
                f"推理={evidence.get('bandgap_real_inference_passed')}，"
                f"不确定度={evidence.get('uncertainty_status')}，"
                "未绑定正式发布"
            )
        elif gate_id == "data_source_and_permissions":
            summary = (
                f"Stage 14={evidence.get('stage14_status')}，"
                f"作用域={evidence.get('external_data_scope')}，"
                f"生产授权={evidence.get('production_exposure_authorized')}"
            )
        elif gate_id == "trace":
            summary = (
                f"Stage 8={evidence.get('stage8_trace_status')}，"
                f"Stage 18 Trace={evidence.get('stage18_trace_event')}，"
                "未绑定正式发布"
            )
        elif gate_id == "fault_injection":
            summary = (
                f"Stage 8={evidence.get('stage8_fault_report_status')}，"
                f"故障处理={evidence.get('stage8_fault_report_ok')}，"
                "未绑定正式发布"
            )
        elif gate_id == "release_manifest":
            summary = f"正式清单数={evidence.get('formal_manifest_count')}"
        elif gate_id == "rollback_verification":
            summary = (
                f"夹具计划={evidence.get('isolated_plan_fixture_ok')}，"
                f"真实回滚={evidence.get('actual_rollback_verified')}"
            )
        elif gate_id == "security_scan":
            summary = (
                f"扫描={evidence.get('scan_status')}，"
                f"失败={evidence.get('failure_count')}"
            )
        elif gate_id == "agent_e2e_tests":
            summary = (
                f"Stage 18={evidence.get('stage18_status')}，"
                f"7/7={evidence.get('seven_e2e_behavior_verified')}"
            )
        elif gate_id == "mcp_contract_tests":
            summary = (
                f"{evidence.get('mcp_server_count')} 个服务，"
                f"{evidence.get('registered_tool_count')} 个工具；报告未绑定当前提交"
            )
        else:
            summary = "；".join(
                f"{key}={value}" for key, value in evidence.items()
            )[:180]
        lines.append(
            f"| {gate.get('index')} | {gate.get('title')} | "
            f"`{gate.get('status')}` | "
            f"{str(gate.get('release_bound')).lower()} | {summary} |"
        )
    lines.extend([
        "",
        f"12 项门禁中，正式发布绑定通过数为 `{gates.get('release_ready_gate_count')}`。"
        "本阶段完成的是审计，不是发布批准。",
        "",
        "## Stage 8 状态",
        "",
        f"- Stage 8 状态：`{(report.get('stage8') or {}).get('stage8_status')}`",
        f"- `release_ready`：`{str((report.get('stage8') or {}).get('release_ready')).lower()}`",
        "- 待关闭项：" + (
            "、".join(
                f"`{item}`"
                for item in (report.get("stage8") or {}).get(
                    "pending_requirements"
                ) or []
            )
            or "无"
        ),
        "",
        "## 回滚审计",
        "",
        f"- 当前稳定版本：`{rollback.get('current_stable_release') or '无'}`",
        f"- 上一稳定版本：`{rollback.get('previous_stable_release') or '无'}`",
        f"- 隔离临时 Git 夹具计划：`{str((rollback.get('isolated_plan_fixture') or {}).get('ok')).lower()}`",
        f"- 真实回滚已验证：`{str(rollback.get('actual_rollback_verified')).lower()}`",
        f"- 项目 Git HEAD 未变化：`{str(rollback.get('project_git_head_unchanged')).lower()}`",
        "- 临时夹具只验证计划生成，不停止服务、不切换项目分支。",
        "",
        "## 模型扩展接口",
        "",
        f"- 检查状态：`{models.get('status')}`，"
        f"通过 `{models.get('passed_check_count')}/{models.get('check_count')}`。",
        f"- BandGap：`{(models.get('bandgap_probe') or {}).get('status')}`，"
        f"预测 `{(models.get('bandgap_probe') or {}).get('prediction')} "
        f"{(models.get('bandgap_probe') or {}).get('unit')}`，"
        "不确定度状态 `unavailable`。",
        f"- 晶体结构：确定性 CIF/POSCAR 解析，引擎 "
        f"`{(models.get('structure_probe') or {}).get('engine')}`。",
        f"- MLIP：`{(models.get('mlip_probe') or {}).get('status')}`，"
        "无真实权重，不输出能量、力或应力。",
        f"- 主动学习：空队列为 `{(models.get('active_learning_probe') or {}).get('empty_status')}`；"
        "夹具结果仅用于契约验证，禁止自动进入训练。",
        "",
        "## 复现",
        "",
        "```bash",
        '"$MATERIAL_AGENT_PYTHON" scripts/run_stage19_acceptance.py --overwrite --json',
        '"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage19_release_and_rollback.py',
        "```",
        "",
        "输出位于 `data/reports/stage19/`。验收不创建正式发布清单、不修改模型或服务、"
        "不运行 Holdout，也不改变项目 Git 历史。",
        "",
        "## 阻断项",
        "",
    ])
    lines.extend(f"- `{item}`" for item in report.get("blockers") or [])
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ACCEPTANCE_SCHEMA",
    "GATE_SCHEMA",
    "MODEL_SCHEMA",
    "ROLLBACK_SCHEMA",
    "audit_model_extensions",
    "audit_release_gates",
    "audit_rollback_readiness",
    "audit_stage8_release_state",
    "run_stage19_acceptance",
    "sanitize_report_value",
]
