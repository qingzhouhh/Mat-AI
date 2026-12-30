#!/usr/bin/env python3
"""Build the read-only MAT-AI ROADMAP 1.0 Phase 4 model admission package."""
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

from matcurvs_patch.runtime.phase4_model_admission import (  # noqa: E402
    PHASE4_VIEW_SCHEMA,
    build_phase4_model_admission_view,
    input_fingerprints,
)


OUT = ROOT / "docs/roadmap/phase4"
FILES = {
    "matrix": "MAT_AI_MODEL_ADMISSION_MATRIX.json",
    "acceptance": "MAT_AI_PHASE4_ACCEPTANCE.json",
    "report": "MAT_AI_PHASE4_REPORT.md",
}
REQUIRED = tuple(FILES.values())
CHECKSUMS = "SHA256SUMS"

IMPLEMENTATION_REFS = (
    "matcurvs_patch/runtime/phase4_model_admission.py",
    "matcurvs_patch/runtime/model_admission.py",
    "matcurvs_patch/runtime/model_registry.py",
    "matcurvs_patch/runtime/model_contracts.py",
    "scripts/build_roadmap_phase4.py",
    "agent/tests/test_roadmap_phase4.py",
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
        "git_write_operations_performed_by_phase4": False,
    }


def _core_conditions(
    view: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> dict[str, bool]:
    families = view.get("families", {})
    summary = view.get("summary", {})
    asset_checks = view.get("asset_checks", {})
    registered_family_assets = [
        item
        for item in asset_checks.values()
        if isinstance(item, dict) and item.get("registered") is True
    ]
    return {
        "input_evidence_loaded_without_errors": view.get("input_load_errors") == [],
        "four_model_families_present": set(families) == {
            "rag",
            "matcurvs",
            "bandgap",
            "mlip",
        },
        "unified_model_registry_reused": view.get("policy", {}).get(
            "source_registry"
        )
        == "matcurvs_patch.runtime.model_registry.ModelRegistry",
        "no_second_model_registry_created": view.get("policy", {}).get(
            "second_model_registry_created"
        )
        is False,
        "ten_registered_family_assets_accounted": summary.get(
            "phase4_registered_asset_count"
        )
        == 10,
        "one_unregistered_mlip_asset_accounted_without_registration": (
            summary.get("phase4_unregistered_observed_asset_count") == 1
            and asset_checks.get("mlip-mace-mp-0b3-medium", {}).get(
                "registered"
            )
            is False
        ),
        "registered_asset_weight_hashes_verified_for_this_audit": (
            summary.get("weight_hash_verification_executed") is True
            and len(registered_family_assets) == 10
            and all(
                item.get("weight_integrity", {}).get("verified") is True
                for item in registered_family_assets
            )
        ),
        "runtime_verified_for_rag_matcurvs_bandgap_only": summary.get(
            "runtime_verified_family_count"
        )
        == 3,
        "dependency_verified_for_rag_matcurvs_bandgap_only": summary.get(
            "dependency_verified_family_count"
        )
        == 3,
        "no_family_passes_data_scientific_candidate_or_production_gates": all(
            summary.get(key) == 0
            for key in (
                "data_ready_family_count",
                "scientifically_evaluated_family_count",
                "candidate_accepted_family_count",
                "production_approved_family_count",
            )
        ),
        "no_family_promotion_allowed": all(
            family.get("promotion_allowed") is False
            for family in families.values()
        ),
        "input_files_unchanged_during_build": before == after,
    }


def _status_word(value: Any) -> str:
    return "通过" if value is True else "阻断"


def _markdown_gate_table(families: dict[str, dict[str, Any]]) -> str:
    rows: list[str] = []
    standard_gates = (
        "data",
        "runtime",
        "dependency",
        "scientific",
        "license",
        "candidate",
        "production",
    )
    for family_id in ("rag", "matcurvs", "bandgap", "mlip"):
        family = families[family_id]
        gates = family["gates"]
        cells = [
            family["label"],
            family["admission_state"],
            str(family["model_asset_summary"]["asset_count"]),
        ]
        for gate_name in standard_gates:
            gate = gates.get(gate_name, {})
            cells.append(_status_word(gate.get("passed")))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _markdown_weight_table(view: dict[str, Any]) -> str:
    rows: list[str] = []
    for asset_id, check in view["asset_checks"].items():
        weight = check["weight_integrity"]
        status = "verified" if weight.get("verified") is True else "blocked"
        observed = weight.get("observed_sha256") or "not_computed"
        expected = weight.get("expected_sha256") or "absent"
        rows.append(
            "| "
            + " | ".join([
                f"`{asset_id}`",
                "yes" if check.get("registered") is True else "no",
                status,
                f"`{observed[:16]}…`" if observed != "not_computed" else observed,
                f"`{expected[:16]}…`" if expected != "absent" else expected,
            ])
            + " |"
        )
    return "\n".join(rows)


def report_markdown(
    timestamp: str,
    view: dict[str, Any],
    acceptance: dict[str, Any],
) -> str:
    summary = view["summary"]
    decision = view["decision"]
    family_lines: list[str] = []
    for family_id in ("rag", "matcurvs", "bandgap", "mlip"):
        family = view["families"][family_id]
        primary_reasons = family["blocking_reasons"][:8]
        family_lines.append(
            f"- **{family['label']}**：`{family['admission_state']}`；"
            f"资产 {family['model_asset_summary']['asset_count']} 个；"
            f"阻断原因：`{', '.join(primary_reasons)}`。"
        )
    unresolved_lines = []
    for item in view["unresolved_items"]:
        unresolved_lines.append(
            f"- `{item['family']}` / `{item['gate']}`："
            f"{', '.join(item['blocking_reasons'][:6])}"
        )
    tests = acceptance["automated_test_evidence"]
    boundaries = acceptance["safety_boundaries"]
    return f'''# MAT-AI ROADMAP 1.0 Phase 4：模型独立准入报告

生成时间：`{timestamp}`

## 结论

- Phase 4 审计核心完成：`{str(acceptance['phase4_core_complete']).lower()}`。
- Phase 4 全量模型准入完成：`{str(acceptance['phase4_full_complete']).lower()}`。
- 原因：四类模型均尚未同时通过数据、科学、许可、候选和生产门禁。
- 发布就绪：`{str(decision['release_ready']).lower()}`；生产晋级：`{str(decision['production_promotion_allowed']).lower()}`。
- 整个 ROADMAP 1.0 未完成：`roadmap_complete=false`。

本阶段复用既有 `ModelRegistry` 和 `model_admission` 契约，没有创建第二套模型 Registry 或 Store。运行验证、权重存在、依赖可用、科学有效、候选接受和生产批准始终分层记录。

## 四类模型独立准入总表

| 模型族 | 当前状态 | 资产数 | 数据 | 运行 | 依赖 | 科学 | 许可 | 候选 | 生产 |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |
{_markdown_gate_table(view["families"])}

## 分族事实

{chr(10).join(family_lines)}

### RAG

- 隔离审计索引门禁：`{str(view["families"]["rag"]["details"].get("index_gate_passed")).lower()}`。
- 真实模型运行和权重哈希有历史实测证据，但当前没有人工 Relevance Gold；候选未接受。
- Controlled Reference 结果不得标记为人工检索准确率。

### MatCurvs

- 六项运行资产有实际推理证据，但独立图像级人工真值与正式科学评测仍缺失。
- 一次性 Round 2 Holdout 已执行且候选未通过 MAE 增幅门禁，决定保持基线，不得重跑。

### BandGap

- 历史 RF 可运行且历史指标可复现，但旧测试集存在化学体系重叠，不能作为独立泛化证明。
- 当前 `training_authorized=false`、`accepted_candidate_count=0`；结构配对 verified 数量为 0。

### MLIP

- `mace-mp-0b3-medium.model` 文件存在，但未登记、未加载、未推理，缺少 MACE 依赖、来源/许可和隔离运行授权。
- 文件 SHA-256 与历史审计记录一致不等于运行或科学验证通过。

## 权重指纹核验

本轮实际执行权重哈希核验：`{str(summary['weight_hash_verification_executed']).lower()}`。

- Phase 4 模型资产：{summary['phase4_model_asset_count']}（已登记 {summary['phase4_registered_asset_count']}，未登记观测 {summary['phase4_unregistered_observed_asset_count']}）。
- 通过文件摘要核验的已登记资产：{summary['weight_integrity_verified_asset_count']}。
- 核验范围：RAG 主权重 `model.safetensors`、MatCurvs 已登记 checkpoint、BandGap RF 与 metadata；MLIP 仅比对历史审计摘要，不视为已登记资产完整性通过。

| 资产 | Manifest 登记 | 完整性门禁 | 本轮观测 SHA-256 | 期望 SHA-256 |
| --- | --- | --- | --- | --- |
{_markdown_weight_table(view)}

哈希核验只证明当前文件与绑定摘要一致，不证明模型运行、科学正确或生产获准。

## 未关闭门禁

{chr(10).join(unresolved_lines)}

## 自动化验证

- 状态：`{tests['status']}`。
- 命令：`{tests['command']}`。
- 结果：`{tests['summary']}`。
- 核心条件：`{json.dumps(acceptance['core_conditions'], ensure_ascii=False, sort_keys=True)}`。

## 安全边界

- 启停服务：{boundaries['services_started_stopped_or_restarted']}。
- 安装或升级依赖：{boundaries['dependencies_installed_or_upgraded']}。
- 下载数据或模型：{boundaries['models_or_data_downloaded']}。
- 训练或调参：{boundaries['model_training_or_tuning_executed']}。
- 修改模型权重或 Manifest：{boundaries['model_weights_or_manifest_modified']}。
- 修改生产配置、数据库或服务：{boundaries['production_config_database_or_service_modified']}。
- 操作 MatCurvs Holdout：{boundaries['holdout_modified_or_rerun']}。
- 创建正式 Release Manifest：{boundaries['formal_release_manifest_created']}。
- Git 写操作：{boundaries['git_write_operations_performed']}。
- 进入 Phase 5 或生产部署：{boundaries['phase5_or_production_deployment_started']}。

## 下一阶段边界

Phase 4 完成后停止。四类模型均未获得生产晋级；不得自动进入 Phase 5、WP11、正式 Release Manifest、服务启停或生产部署。后续若需补人工 Relevance Gold、MatCurvs 独立图像级真值、BandGap 许可/标签审核/独立评测、MLIP 依赖与隔离运行授权，必须分别申请授权并保留原始证据。
'''


def _acceptance_view_signature(view: dict[str, Any]) -> dict[str, Any]:
    return {
        family_id: {
            "admission_state": family.get("admission_state"),
            "gates": {
                name: {
                    "passed": gate.get("passed"),
                    "status": gate.get("status"),
                    "blocking_reasons": gate.get("blocking_reasons"),
                }
                for name, gate in family.get("gates", {}).items()
                if name != "weight_integrity"
            },
        }
        for family_id, family in view.get("families", {}).items()
    }


def build(
    generated_at: str | None,
    test_status: str,
    test_command: str,
    test_summary: str,
) -> dict[str, Any]:
    timestamp = generated_at or now()
    OUT.mkdir(parents=True, exist_ok=True)
    before = input_fingerprints(ROOT)
    view = build_phase4_model_admission_view(
        ROOT,
        generated_at=timestamp,
        verify_weights=True,
    )
    after = input_fingerprints(ROOT)
    if before != after:
        raise RuntimeError("Phase 4 input files changed while building the view")

    conditions = _core_conditions(view, before, after)
    core_complete = all(conditions.values())
    acceptance = {
        "schema_version": "mat-ai/roadmap-phase4-acceptance/v1",
        "generated_at": timestamp,
        "roadmap_version": "1.0",
        "phase": "Phase 4",
        "phase_status": (
            "phase4_model_admission_audit_complete_with_open_gates"
            if core_complete
            else "phase4_model_admission_audit_incomplete"
        ),
        "phase4_core_complete": core_complete,
        "phase4_full_complete": False,
        "phase4_full_complete_reason": (
            "none of the four model families has closed data, scientific, "
            "license, candidate and production gates"
        ),
        "roadmap_complete": False,
        "repository_snapshot": git_snapshot(),
        "core_conditions": conditions,
        "decision": {
            **view["decision"],
            "model_admission_matrix_defined": True,
            "separate_family_gates_evaluated": True,
            "model_manifest_reused": True,
            "second_model_registry_created": False,
            "second_admission_contract_created": False,
            "release_ready": False,
            "next_phase_authorized": False,
            "next_recommended_phase": (
                "Hold; close model-specific blockers and authorize Phase 5 separately"
            ),
        },
        "summary": view["summary"],
        "family_states": {
            family_id: {
                "admission_state": family["admission_state"],
                "promotion_allowed": family["promotion_allowed"],
                "scientifically_evaluated": family["scientifically_evaluated"],
                "candidate_accepted": family["candidate_accepted"],
                "production_approved": family["production_approved"],
                "blocking_reasons": family["blocking_reasons"],
            }
            for family_id, family in view["families"].items()
        },
        "gate_summary": view["gate_summary"],
        "weight_verification_scope": {
            "executed": view["summary"]["weight_hash_verification_executed"],
            "verified_asset_count": view["summary"][
                "weight_integrity_verified_asset_count"
            ],
            "scope": "primary RAG tensor files, registered MatCurvs checkpoints, BandGap RF and metadata, plus MLIP digest comparison against prior audit",
            "model_weights_modified": False,
            "model_manifest_modified": False,
        },
        "source_refs": before,
        "implementation_refs": implementation_records(),
        "deliverables": [],
        "unresolved_items": list(view["unresolved_items"]),
        "safety_boundaries": {
            "services_started_stopped_or_restarted": False,
            "dependencies_installed_or_upgraded": False,
            "models_or_data_downloaded": False,
            "model_training_or_tuning_executed": False,
            "model_weights_or_manifest_modified": False,
            "production_config_database_or_service_modified": False,
            "holdout_modified_or_rerun": False,
            "formal_release_manifest_created": False,
            "git_write_operations_performed": False,
            "phase5_or_production_deployment_started": False,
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
            "path": f"docs/roadmap/phase4/{FILES['matrix']}",
            "sha256": sha256_text(matrix_text),
        },
        {
            "name": "report",
            "path": f"docs/roadmap/phase4/{FILES['report']}",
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
        f"{sha256_text(matrix_text)}  {FILES['matrix']}",
        f"{sha256_text(acceptance_text)}  {FILES['acceptance']}",
        f"{sha256_text(report_text)}  {FILES['report']}",
    ]
    (OUT / CHECKSUMS).write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return acceptance


def verify(reverify_weights: bool = False) -> list[str]:
    errors: list[str] = []
    for name in REQUIRED:
        if not (OUT / name).is_file():
            errors.append(f"missing deliverable: {name}")
    if errors:
        return errors
    matrix = json.loads((OUT / FILES["matrix"]).read_text(encoding="utf-8"))
    acceptance = json.loads((OUT / FILES["acceptance"]).read_text(encoding="utf-8"))

    if matrix.get("schema_version") != PHASE4_VIEW_SCHEMA:
        errors.append("unexpected matrix schema version")
    if acceptance.get("phase4_core_complete") is not True:
        errors.append("phase4_core_complete is not true")
    if acceptance.get("phase4_full_complete") is not False:
        errors.append("phase4_full_complete must remain false")
    if acceptance.get("roadmap_complete") is not False:
        errors.append("roadmap_complete must remain false")
    if acceptance.get("decision", {}).get("release_ready") is not False:
        errors.append("release_ready must remain false")

    summary = matrix.get("summary", {})
    expected_summary = {
        "family_count": 4,
        "phase4_model_asset_count": 11,
        "phase4_registered_asset_count": 10,
        "phase4_unregistered_observed_asset_count": 1,
        "runtime_verified_family_count": 3,
        "dependency_verified_family_count": 3,
        "data_ready_family_count": 0,
        "scientifically_evaluated_family_count": 0,
        "candidate_accepted_family_count": 0,
        "production_approved_family_count": 0,
        "weight_hash_verification_executed": True,
        "weight_integrity_verified_asset_count": 10,
        "blocked_family_count": 4,
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            errors.append(
                f"summary mismatch for {key}: {summary.get(key)!r} != {expected!r}"
            )
    if any(
        family.get("promotion_allowed") is not False
        for family in matrix.get("families", {}).values()
    ):
        errors.append("a family unexpectedly allows promotion")

    for record in acceptance.get("source_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"source digest mismatch: {record.get('path')}")
    for record in acceptance.get("implementation_refs", []):
        path = ROOT / str(record.get("path") or "")
        if not path.is_file() or sha256(path) != record.get("sha256"):
            errors.append(f"implementation digest mismatch: {record.get('path')}")
    current_inputs = input_fingerprints(ROOT)
    if current_inputs != acceptance.get("source_refs"):
        errors.append("current input fingerprints differ from acceptance")

    for deliverable in acceptance.get("deliverables", []):
        path = ROOT / str(deliverable.get("path") or "")
        if not path.is_file() or sha256(path) != deliverable.get("sha256"):
            errors.append(f"deliverable digest mismatch: {deliverable.get('path')}")

    current_view = build_phase4_model_admission_view(ROOT, verify_weights=False)
    if _acceptance_view_signature(current_view) != _acceptance_view_signature(matrix):
        errors.append("current family gate decisions no longer match matrix")
    for asset_id, recorded in matrix.get("asset_checks", {}).items():
        recorded_size = recorded.get("weight_integrity", {}).get("size_bytes")
        current_size = (
            current_view.get("asset_checks", {})
            .get(asset_id, {})
            .get("weight_integrity", {})
            .get("size_bytes")
        )
        if recorded_size is not None and current_size != recorded_size:
            errors.append(f"weight size changed: {asset_id}")

    if reverify_weights:
        current_weighted = build_phase4_model_admission_view(
            ROOT,
            verify_weights=True,
        )
        for asset_id, recorded in matrix.get("asset_checks", {}).items():
            current = current_weighted.get("asset_checks", {}).get(asset_id, {})
            if current.get("weight_integrity", {}).get("observed_sha256") != recorded.get(
                "weight_integrity", {}
            ).get("observed_sha256"):
                errors.append(f"weight hash changed: {asset_id}")

    checksum_file = OUT / CHECKSUMS
    if not checksum_file.is_file():
        errors.append("missing SHA256SUMS")
    else:
        for line in checksum_file.read_text(encoding="utf-8").splitlines():
            parts = line.split("  ", 1)
            if len(parts) != 2:
                errors.append("invalid SHA256SUMS line")
                continue
            expected, name = parts
            path = OUT / name
            if not path.is_file() or sha256(path) != expected:
                errors.append(f"checksum mismatch: {name}")

    for name in REQUIRED:
        text = (OUT / name).read_text(encoding="utf-8")
        if "/root/" in text or "/home/" in text:
            errors.append(f"local absolute path leaked in deliverable: {name}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reverify-weights", action="store_true")
    parser.add_argument("--generated-at", default="")
    parser.add_argument("--test-status", default="not_run_at_build")
    parser.add_argument("--test-command", default="")
    parser.add_argument("--test-summary", default="")
    args = parser.parse_args()
    if args.check:
        errors = verify(reverify_weights=args.reverify_weights)
        if errors:
            print("ROADMAP_PHASE4_CHECK=failed")
            print("\n".join(errors))
            return 1
        print("ROADMAP_PHASE4_CHECK=passed")
        return 0
    acceptance = build(
        args.generated_at or None,
        args.test_status,
        args.test_command,
        args.test_summary,
    )
    print(json.dumps({
        "status": acceptance["phase_status"],
        "phase4_core_complete": acceptance["phase4_core_complete"],
        "phase4_full_complete": acceptance["phase4_full_complete"],
        "roadmap_complete": acceptance["roadmap_complete"],
        "release_ready": acceptance["decision"]["release_ready"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
