#!/usr/bin/env python3
"""Build the read-only MAT-AI ROADMAP 1.0 Phase 3 governance package."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.phase3_governance import (  # noqa: E402
    PHASE3_VIEW_SCHEMA,
    build_phase3_governance_view,
    input_fingerprints,
)


OUT = ROOT / "docs/roadmap/phase3"
FILES = {
    "matrix": "MAT_AI_DATA_GOVERNANCE_MATRIX.json",
    "acceptance": "MAT_AI_PHASE3_ACCEPTANCE.json",
    "report": "MAT_AI_PHASE3_REPORT.md",
}
REQUIRED = tuple(FILES.values())
CHECKSUMS = "SHA256SUMS"

IMPLEMENTATION_REFS = (
    "matcurvs_patch/data_governance/phase3_governance.py",
    "matcurvs_patch/data_governance/unified_registry.py",
    "matcurvs_patch/data_governance/external_source_review.py",
    "matcurvs_patch/data_governance/validation.py",
    "matcurvs_patch/data_governance/splitting.py",
    "matcurvs_patch/data_governance/licenses.py",
    "materials_data_service/access.py",
    "scripts/build_roadmap_phase3.py",
    "agent/tests/test_roadmap_phase3.py",
)


def now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def implementation_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative in IMPLEMENTATION_REFS:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"required implementation missing: {relative}")
        records.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    return records


def git_snapshot() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    entries = run("status", "--short").splitlines()
    return {
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "worktree_dirty": bool(entries),
        "status_entry_count": len(entries),
        "git_write_operations_performed_by_phase3": False,
    }


def _core_conditions(view: dict[str, Any]) -> dict[str, bool]:
    permissions = view["permission_registry_view"]
    versioning = view["version_and_freeze_governance"]
    components = permissions["component_permission_matrix"]
    pending = [
        row for row in components if row.get("review_status") != "reviewed"
    ]
    return {
        "external_source_review_contract_ok": permissions["review_contract"][
            "ok"
        ] is True,
        "external_registry_contract_ok": permissions["registry_contract"][
            "ok"
        ] is True,
        "component_permission_matrix_populated": len(components) > 0,
        "registry_component_alignment_ok": permissions[
            "external_source_approval_audit"
        ]["registry_alignment_errors"] == [],
        "pending_components_fail_closed": all(
            all(item.get("allowed") is not True for item in row["access_decisions"].values())
            for row in pending
        ),
        "governance_bundle_valid": versioning["governance_dataset_audit"][
            "governance_bundle_valid"
        ] is True,
        "holdout_lock_verified": versioning["governance_dataset_audit"][
            "paper_group_governance"
        ]["holdout_lock_consistent"] is True,
        "duplicate_policy_retains_samples": versioning[
            "governance_dataset_audit"
        ]["paper_group_governance"]["duplicate_policy_ok"] is True,
        "frozen_benchmark_valid": versioning[
            "independent_reference_benchmark_audit"
        ]["freeze_verified"] is True,
        "historical_holdout_not_reused": versioning[
            "independent_reference_benchmark_audit"
        ]["split_governance"]["historical_holdout_boundary_ok"] is True,
        "input_integrity_ok": versioning["change_detection"][
            "input_integrity_ok"
        ] is True,
    }


def report_markdown(
    timestamp: str,
    view: dict[str, Any],
    acceptance: dict[str, Any],
) -> str:
    permissions = view["permission_registry_view"]
    approval = permissions["external_source_approval_audit"]
    governance = view["version_and_freeze_governance"][
        "governance_dataset_audit"
    ]
    benchmark = view["version_and_freeze_governance"][
        "independent_reference_benchmark_audit"
    ]
    dataset = governance["dataset"]
    paper_group = governance["paper_group_governance"]
    freeze = benchmark["freeze"]
    split = benchmark["split_governance"]
    tests = acceptance["automated_test_evidence"]
    permission_rows = "\n".join(
        "| "
        + " | ".join([
            row["dataset_id"],
            row["asset_component"],
            row["review_status"],
            str(row["access_decisions"]["local_only"]["allowed"]).lower(),
            str(row["access_decisions"]["internal_research"]["allowed"]).lower(),
            str(row["access_decisions"]["internal_production"]["allowed"]).lower(),
            str(row["access_decisions"]["external_exposure"]["allowed"]).lower(),
            row["evidence_ceiling"],
        ])
        + " |"
        for row in permissions["component_permission_matrix"]
    )
    unresolved = "\n".join(
        f"- {item}" for item in view["unresolved_items"]
    )
    return f'''# Mat-AI ROADMAP 1.0 Phase 3 实施报告

生成时间：`{timestamp}`  
性质：只读数据治理审计与隔离验证；不下载数据、不安装依赖、不启动服务、不修改权限、Holdout、模型或 Git。

## 结论

- `phase3_core_complete={str(acceptance["phase3_core_complete"]).lower()}`
- `phase3_full_complete={str(acceptance["phase3_full_complete"]).lower()}`
- `roadmap_complete=false`
- `release_ready=false`
- `scientifically_verified=false`
- `access_levels_modified=false`

Phase 3 的统一治理视图已经建立并通过只读校验，但外部数据仍没有组件级生产/对外授权，也没有独立人工图像真值。本阶段没有将审计通过解释为训练、模型晋级或发布授权。

## 组件级许可与权限审计

- 外部 Registry 来源：{permissions["summary"]["registry_source_count"]}
- 完成组件审查的来源：{permissions["summary"]["reviewed_external_source_count"]}
- 组件总数：{permissions["summary"]["component_count"]}
- 已审查组件：{permissions["summary"]["reviewed_component_count"]}
- 待审组件：{permissions["summary"]["pending_component_count"]}
- 仅本地审计允许组件：{permissions["summary"]["local_audit_only_component_count"]}
- 内部研究允许组件：{permissions["summary"]["internal_research_allowed_component_count"]}
- 内部生产允许组件：{permissions["summary"]["internal_production_allowed_component_count"]}
- 对外暴露允许组件：{permissions["summary"]["external_exposure_allowed_component_count"]}
- 完整来源 `service_exposure_approval`：{approval["source_service_exposure_approval_count"]}
- 完整组件 `service_exposure_approval`：{approval["component_service_exposure_approval_count"]}
- 未知或不完整权限继续 fail-closed。

| 来源 | 组件 | 审查 | local_only | research | production | exposure | 证据上限 |
| --- | --- | --- | --- | --- | --- | --- | --- |
{permission_rows}

JARVIS JDFT-3D、STM 图像和原始计算归档分别判断；Starrydata2 CSV/数值曲线、原始论文图像和独立人工标注分别判断。CSV 或数值记录不得被当作图像级人工真值。

## Paper Group、去重与 Holdout

- 数据集版本：`{dataset["dataset_version"]}`
- 样本：{dataset["sample_count"]}
- 曲线：{dataset["curve_count"]}
- 切分样本数：`{json.dumps(dataset["split_counts"], ensure_ascii=False, sort_keys=True)}`
- 切分组数：`{json.dumps(dataset["group_counts"], ensure_ascii=False, sort_keys=True)}`
- Paper Group 键：`{paper_group["group_key"]}`
- 跨集合组泄漏：{paper_group["cross_split_group_leakage_count"]}
- 跨集合样本泄漏：{paper_group["cross_split_sample_leakage_count"]}
- Holdout 锁与 split manifest 一致：{str(paper_group["holdout_lock_consistent"]).lower()}
- 去重策略自动删除：{str(paper_group["automatic_duplicate_deletion"]).lower()}
- 治理包哈希绑定与隔离验证：`{str(governance["governance_bundle_valid"]).lower()}`
- 数据发布资格：`{str(dataset["publication_eligible"]).lower()}`

## 冻结版本与变更审计

- 治理数据集摘要：`{dataset["dataset_digest"]}`
- Holdout lock 摘要：`{dataset["holdout_lock_digest"]}`
- 独立参考 Benchmark：`{benchmark["benchmark_id"]}` / `{benchmark["benchmark_version"]}`
- 冻结文件数：{freeze["file_count"]}
- 外部绑定数：{freeze["external_binding_count"]}
- 冻结根摘要：`{freeze["root_digest"]}`
- 冻结文件校验：`{str(benchmark["freeze_verified"]).lower()}`
- 历史 Round 2 Holdout 复用：`{str(split["historical_round2_holdout_reused"]).lower()}`
- Benchmark 历史 Holdout 边界通过：`{str(split["historical_holdout_boundary_ok"]).lower()}`
- Real-world Consistency 样本数：{split["real_world_consistency_sample_count"]}
- 输入指纹清单摘要：`{view["version_and_freeze_governance"]["input_manifest_digest"]}`
- 历史或冻结输入由本阶段修改：`false`

冻结后任何数据、清单或指标变化都必须生成新版本，不得静默覆盖。Benchmark 建设完成不等于科学验证完成，`g7_ready=false`。

## 自动化验证

- 状态：`{tests["status"]}`
- 命令：`{tests["command"]}`
- 结果：`{tests["summary"]}`
- 核心条件：`{json.dumps(acceptance["core_conditions"], ensure_ascii=False, sort_keys=True)}`

## 安全边界

- 服务启停：{acceptance["safety_boundaries"]["services_started_stopped_or_restarted"]}
- 安装或升级依赖：{acceptance["safety_boundaries"]["dependencies_installed_or_upgraded"]}
- 下载数据或模型：{acceptance["safety_boundaries"]["models_or_data_downloaded"]}
- 修改数据访问级别：{acceptance["safety_boundaries"]["data_access_level_changed"]}
- 修改或重跑 Holdout：{acceptance["safety_boundaries"]["holdout_modified_or_rerun"]}
- 创建正式 Release Manifest：{acceptance["safety_boundaries"]["formal_release_manifest_created"]}
- Git 写操作：{acceptance["safety_boundaries"]["git_write_operations_performed"]}

## 仍未解决

{unresolved}

## 下一阶段边界

Phase 3 完成后停止。若继续进入 Phase 4，必须先由用户确认按 RAG、MatCurvs、BandGap、MLIP 分别制定隔离准入计划；任何训练、下载、安装、服务启停、模型晋级或生产切换仍需单独授权。
'''


def build(
    generated_at: str | None,
    test_status: str,
    test_command: str,
    test_summary: str,
) -> dict[str, Any]:
    timestamp = generated_at or now()
    OUT.mkdir(parents=True, exist_ok=True)
    before = input_fingerprints(ROOT)
    view = build_phase3_governance_view(ROOT, generated_at=timestamp)
    after = input_fingerprints(ROOT)
    if before != after:
        raise RuntimeError("Phase 3 input files changed while building the view")

    conditions = _core_conditions(view)
    core_complete = all(conditions.values())
    summary = view["summary"]
    permission_summary = view["permission_registry_view"]["summary"]
    acceptance = {
        "schema_version": "mat-ai/roadmap-phase3-acceptance/v1",
        "generated_at": timestamp,
        "roadmap_version": "1.0",
        "phase": "Phase 3",
        "phase_status": (
            "phase3_data_governance_core_complete"
            if core_complete
            else "phase3_data_governance_needs_review"
        ),
        "phase3_core_complete": core_complete,
        "phase3_full_complete": False,
        "phase3_full_complete_reason": (
            "external component approvals, public use rights, and an independent "
            "real-world image truth layer are not established"
        ),
        "roadmap_complete": False,
        "repository_snapshot": git_snapshot(),
        "core_conditions": conditions,
        "decision": {
            "component_permission_matrix_defined": (
                permission_summary["component_count"] > 0
            ),
            "unknown_permissions_fail_closed": True,
            "external_source_approval_audited": True,
            "paper_group_isolation_verified": (
                summary["governance_group_leakage_count"] == 0
                and summary["governance_bundle_valid"] is True
            ),
            "holdout_lock_verified": view["version_and_freeze_governance"][
                "governance_dataset_audit"
            ]["paper_group_governance"]["holdout_lock_consistent"],
            "duplicate_policy_verified": view[
                "version_and_freeze_governance"
            ]["governance_dataset_audit"]["paper_group_governance"][
                "duplicate_policy_ok"
            ],
            "freeze_integrity_verified": summary["benchmark_freeze_valid"],
            "version_and_change_audit_defined": True,
            "external_internal_research_approved": (
                permission_summary[
                    "internal_research_allowed_component_count"
                ] > 0
            ),
            "external_internal_production_approved": (
                permission_summary[
                    "internal_production_allowed_component_count"
                ] > 0
            ),
            "external_exposure_approved": (
                permission_summary[
                    "external_exposure_allowed_component_count"
                ] > 0
            ),
            "access_levels_modified": False,
            "second_permission_registry_created": False,
            "second_dataset_store_created": False,
            "live_service_verified": False,
            "scientifically_verified": False,
            "production_approved": False,
            "release_ready": False,
            "next_recommended_phase": (
                "Phase 4: model independent admission, requires explicit confirmation"
            ),
        },
        "summary": {
            **summary,
            "permission_source_count": permission_summary[
                "registry_source_count"
            ],
            "permission_component_count": permission_summary["component_count"],
            "permission_pending_component_count": permission_summary[
                "pending_component_count"
            ],
            "permission_local_audit_only_component_count": permission_summary[
                "local_audit_only_component_count"
            ],
        },
        "source_refs": before,
        "implementation_refs": implementation_records(),
        "deliverables": [],
        "unresolved_items": list(view["unresolved_items"]),
        "safety_boundaries": {
            "services_started_stopped_or_restarted": False,
            "dependencies_installed_or_upgraded": False,
            "models_or_data_downloaded": False,
            "model_training_executed": False,
            "model_weights_modified": False,
            "production_config_database_or_data_modified": False,
            "data_access_level_changed": False,
            "holdout_modified_or_rerun": False,
            "historical_governance_files_modified": False,
            "formal_release_manifest_created": False,
            "git_write_operations_performed": False,
            "wp11_or_production_deployment_started": False,
        },
        "automated_test_evidence": {
            "status": test_status,
            "command": test_command,
            "summary": test_summary,
        },
    }
    matrix_text = json.dumps(view, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    report_text = report_markdown(timestamp, view, acceptance)
    acceptance["deliverables"] = [
        {
            "name": "matrix",
            "path": f"docs/roadmap/phase3/{FILES['matrix']}",
            "sha256": sha256_text(matrix_text),
        },
        {
            "name": "report",
            "path": f"docs/roadmap/phase3/{FILES['report']}",
            "sha256": sha256_text(report_text),
        },
    ]
    acceptance_text = (
        json.dumps(acceptance, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    (OUT / FILES["matrix"]).write_text(matrix_text, encoding="utf-8")
    (OUT / FILES["report"]).write_text(report_text, encoding="utf-8")
    (OUT / FILES["acceptance"]).write_text(acceptance_text, encoding="utf-8")
    checksum_lines = [
        f"{sha256(OUT / name)}  {name}" for name in sorted(REQUIRED)
    ]
    (OUT / CHECKSUMS).write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    return acceptance


def verify() -> list[str]:
    errors: list[str] = []
    checksum_path = OUT / CHECKSUMS
    if not checksum_path.is_file():
        return ["missing SHA256SUMS"]
    recorded: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if "  " not in line:
            errors.append("malformed checksum line")
            continue
        digest, name = line.split("  ", 1)
        recorded[name] = digest
    if set(recorded) != set(REQUIRED):
        errors.append("SHA256SUMS file set mismatch")
    for name, digest in recorded.items():
        path = OUT / name
        if not path.is_file() or sha256(path) != digest:
            errors.append(f"deliverable digest mismatch: {name}")

    try:
        matrix = json.loads(
            (OUT / FILES["matrix"]).read_text(encoding="utf-8")
        )
        acceptance = json.loads(
            (OUT / FILES["acceptance"]).read_text(encoding="utf-8")
        )
    except Exception as exc:
        return [*errors, f"deliverable JSON invalid: {exc}"]

    if matrix.get("schema_version") != PHASE3_VIEW_SCHEMA:
        errors.append("matrix schema mismatch")
    if acceptance.get("phase3_core_complete") is not True:
        errors.append("phase3_core_complete is not true")
    if acceptance.get("phase3_full_complete") is not False:
        errors.append("phase3_full_complete must remain false")
    if acceptance.get("roadmap_complete") is not False:
        errors.append("roadmap_complete must remain false")
    if acceptance.get("automated_test_evidence", {}).get("status") != "passed":
        errors.append("automated_test_evidence.status is not passed")
    for key in (
        "external_internal_research_approved",
        "external_internal_production_approved",
        "external_exposure_approved",
        "access_levels_modified",
        "second_permission_registry_created",
        "second_dataset_store_created",
        "live_service_verified",
        "scientifically_verified",
        "production_approved",
        "release_ready",
    ):
        if acceptance.get("decision", {}).get(key) is not False:
            errors.append(f"decision.{key} must remain false")
    if any(acceptance.get("safety_boundaries", {}).values()):
        errors.append("a safety boundary was changed to true")
    if any(not value for value in acceptance.get("core_conditions", {}).values()):
        errors.append("one or more Phase 3 core conditions failed")

    permission_view = matrix.get("permission_registry_view", {})
    summary = permission_view.get("summary", {})
    expected_summary = {
        "required_external_source_count": 3,
        "registry_source_count": 17,
        "reviewed_external_source_count": 3,
        "component_count": 12,
        "reviewed_component_count": 5,
        "pending_component_count": 7,
        "local_audit_only_component_count": 5,
        "internal_research_allowed_component_count": 0,
        "internal_production_allowed_component_count": 0,
        "external_exposure_allowed_component_count": 0,
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            errors.append(
                f"permission summary mismatch for {key}: "
                f"{summary.get(key)!r} != {expected!r}"
            )
    for row in permission_view.get("component_permission_matrix", []):
        if row.get("review_status") != "reviewed":
            if any(
                item.get("allowed") is True
                for item in row.get("access_decisions", {}).values()
            ):
                errors.append(
                    f"pending component is not fail-closed: {row.get('permission_id')}"
                )
    if permission_view.get("external_source_approval_audit", {}).get(
        "registry_alignment_errors"
    ):
        errors.append("registry component alignment errors are present")

    versioning = matrix.get("version_and_freeze_governance", {})
    governance = versioning.get("governance_dataset_audit", {})
    benchmark = versioning.get("independent_reference_benchmark_audit", {})
    if governance.get("governance_bundle_valid") is not True:
        errors.append("governance bundle is not valid")
    if governance.get("paper_group_governance", {}).get(
        "cross_split_group_leakage_count"
    ) != 0:
        errors.append("Paper Group leakage is present")
    if governance.get("paper_group_governance", {}).get(
        "holdout_lock_consistent"
    ) is not True:
        errors.append("holdout lock is not consistent")
    if governance.get("paper_group_governance", {}).get(
        "automatic_duplicate_deletion"
    ) is not False:
        errors.append("duplicate policy must not delete automatically")
    if benchmark.get("freeze_verified") is not True:
        errors.append("benchmark freeze is not verified")
    if benchmark.get("split_governance", {}).get(
        "historical_round2_holdout_reused"
    ) is not False:
        errors.append("historical Round 2 Holdout reuse must remain false")

    for record in acceptance.get("source_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"source digest mismatch: {record.get('path')}")
    for record in acceptance.get("implementation_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"implementation digest mismatch: {record.get('path')}")

    current_view = build_phase3_governance_view(ROOT)
    if current_view.get("summary") != matrix.get("summary"):
        errors.append("matrix summary no longer matches current governance inputs")
    current_bindings = current_view.get("version_and_freeze_governance", {}).get(
        "version_bindings"
    )
    recorded_bindings = versioning.get("version_bindings")
    if current_bindings != recorded_bindings:
        errors.append("matrix version bindings no longer match current inputs")
    current_inputs = input_fingerprints(ROOT)
    if current_inputs != acceptance.get("source_refs"):
        errors.append("current input fingerprints differ from acceptance")

    for name in REQUIRED:
        text = (OUT / name).read_text(encoding="utf-8")
        if "/root/" in text or "/home/" in text:
            errors.append(f"local absolute path leaked in deliverable: {name}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--generated-at", default="")
    parser.add_argument("--test-status", default="not_run_at_build")
    parser.add_argument("--test-command", default="")
    parser.add_argument("--test-summary", default="")
    args = parser.parse_args()
    if args.check:
        errors = verify()
        if errors:
            print("ROADMAP_PHASE3_CHECK=failed")
            print("\n".join(errors))
            return 1
        print("ROADMAP_PHASE3_CHECK=passed")
        return 0
    acceptance = build(
        args.generated_at or None,
        args.test_status,
        args.test_command,
        args.test_summary,
    )
    print(json.dumps({
        "status": acceptance["phase_status"],
        "phase3_core_complete": acceptance["phase3_core_complete"],
        "phase3_full_complete": acceptance["phase3_full_complete"],
        "roadmap_complete": acceptance["roadmap_complete"],
        "release_ready": acceptance["decision"]["release_ready"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
