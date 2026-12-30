"""Stage 16 acceptance for source-scoped material alignment and comparison.

This acceptance distinguishes deterministic contract checks and a read-only
audit of the local MP/JARVIS/Starrydata2 files from scientific equivalence.
No independent identity gold set exists, so ``science_verified`` remains false.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)
from materials_data_service.contracts import (
    DEFAULT_REGISTRY_REL,
    LOCAL_AUDIT_ACCESS_MODE,
    PRODUCTION_ACCESS_MODE,
    relative_project_path,
)
from materials_data_service.entity_alignment import (
    align_material_candidates,
    assess_candidate_pair,
    candidate_from_source_record,
    normalize_formula_identity,
)
from materials_data_service.service import (
    DEFAULT_JARVIS_ARCHIVE_REL,
    DEFAULT_MP_SUMMARY_REL,
    DEFAULT_STARRY_STAGING_REL,
    MaterialsDataService,
)
from materials_data_service.unit_comparison import (
    assess_property_comparability,
    compare_quantities,
    convert_value,
)


ACCEPTANCE_SCHEMA = "mat-ai/stage16-acceptance/v1"
AUDIT_SCHEMA = "mat-ai/stage16-entity-alignment-audit/v1"
REPORT_DIR_REL = "data/reports/stage16"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _check(
    name: str,
    passed: bool,
    *,
    detail: str,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "evidence": evidence or {},
    }


def _first_starry_sample_key(staging_dir: Path) -> str:
    path = staging_dir / "BatteryMaterials_curves.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle), None)
    if row is None:
        raise ValueError("Starrydata2 curves table is empty")
    sid = str(row.get("SID") or "").strip()
    sample_id = str(row.get("sample_id") or "").strip()
    if not sid or not sample_id:
        raise ValueError("Starrydata2 first curve has no sample identity")
    return f"{sid}:{sample_id}"


def _input_stat_snapshot(root: Path) -> dict[str, dict[str, int]]:
    paths = [
        root / DEFAULT_REGISTRY_REL,
        root / DEFAULT_MP_SUMMARY_REL,
        root / DEFAULT_JARVIS_ARCHIVE_REL,
        root / DEFAULT_STARRY_STAGING_REL / "BatteryMaterials_papers.csv.gz",
        root / DEFAULT_STARRY_STAGING_REL / "BatteryMaterials_samples.csv.gz",
        root / DEFAULT_STARRY_STAGING_REL / "BatteryMaterials_curves.csv.gz",
        root / DEFAULT_STARRY_STAGING_REL / "staging_manifest.json",
    ]
    snapshot: dict[str, dict[str, int]] = {}
    for path in paths:
        stat = path.stat()
        snapshot[relative_project_path(path, root)] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return snapshot


def _contract_checks() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    first = normalize_formula_identity("LiFePO4")
    second = normalize_formula_identity("FeLiPO4")
    checks.append(_check(
        "formula_identity_normalization",
        bool(
            first.get("valid")
            and second.get("valid")
            and first.get("canonical_formula") == second.get("canonical_formula")
        ),
        detail="化学式标准化不依赖元素书写顺序。",
        evidence={"canonical_formula": first.get("canonical_formula")},
    ))

    converted = convert_value(3200, "meV", "eV")
    quantity = compare_quantities(
        {"value": 3200, "unit": "meV"},
        {"value": 3.2, "unit": "eV"},
    )
    unknown = compare_quantities(
        {"value": 1.0, "unit": "pending_review"},
        {"value": 1.0, "unit": "eV"},
    )
    checks.append(_check(
        "unit_conversion_and_unknown_boundary",
        bool(
            converted.get("converted") is True
            and abs(float(converted.get("value") or 0.0) - 3.2) < 1e-9
            and quantity.get("comparable") is True
            and unknown.get("comparable") is False
            and unknown.get("reason") == "unit_pending_review"
        ),
        detail="只有明确可转换单位会归一化；pending 或未知单位保持 needs_review。",
    ))

    mp_candidate = candidate_from_source_record({
        "material_id": "mp-1",
        "source": "materials_project",
        "details": {"formula": "LiFePO4", "identity": {
            "formula": "LiFePO4",
            "crystal_system": "Orthorhombic",
            "space_group_symbol": "Pnma",
            "lattice_parameters": {
                "abc": [10.3, 6.0, 4.7],
                "angles": [90.0, 90.0, 90.0],
            },
        }},
    })
    jarvis_candidate = candidate_from_source_record({
        "material_id": "JVASP-100",
        "source": "jarvis",
        "details": {"formula": "LiFePO4", "identity": {
            "formula": "LiFePO4",
            "crystal_system": "Orthorhombic",
            "space_group_symbol": "Pnma",
            "lattice_parameters": {
                "abc": [10.25, 5.98, 4.72],
                "angles": [90.0, 90.0, 90.0],
            },
            "reference": "mp-1",
        }},
    })
    formula_only_candidate = candidate_from_source_record({
        "material_id": "JVASP-101",
        "source": "jarvis",
        "details": {"formula": "LiFePO4", "identity": {"formula": "LiFePO4"}},
    })
    sample_candidate = candidate_from_source_record({
        "material_id": "42:7",
        "source": "starrydata2",
        "details": {"sample": {"formula": "LiFePO4"}},
        "warnings": ["material_identity_is_paper_sample_scoped"],
    })
    matched_pair = assess_candidate_pair(mp_candidate, jarvis_candidate)
    formula_only_pair = assess_candidate_pair(mp_candidate, formula_only_candidate)
    sample_pair = assess_candidate_pair(mp_candidate, sample_candidate)
    alignment = align_material_candidates([mp_candidate, jarvis_candidate])
    checks.append(_check(
        "source_scoped_entity_alignment",
        bool(
            matched_pair.get("status") == "matched"
            and formula_only_pair.get("status") == "candidate"
            and sample_pair.get("status") == "needs_review"
            and alignment.get("status") == "ok"
            and any(
                cluster.get("member_count") == 2
                for cluster in alignment.get("clusters", [])
            )
        ),
        detail="结构证据充分时形成候选实体；仅化学式相同不会强制合并，Starry 样品保持独立身份。",
        evidence={
            "matched_score_kind": matched_pair.get("score_kind"),
            "formula_only_status": formula_only_pair.get("status"),
            "paper_sample_status": sample_pair.get("status"),
        },
    ))

    computed_left = {
        "source": "materials_project",
        "property": "band_gap",
        "value": 3.2,
        "unit": "eV",
        "calculation_method": None,
    }
    computed_right = {
        "source": "jarvis",
        "property": "optb88vdw_bandgap",
        "value": 3.1,
        "unit": "eV",
        "calculation_method": "OptB88vdW",
    }
    assessed = assess_property_comparability(computed_left, computed_right)
    checks.append(_check(
        "property_and_method_boundary",
        bool(
            assessed.get("status") == "needs_review"
            and "calculation_method_not_verified_equivalent" in assessed.get("reasons", [])
            and (assessed.get("quantity_comparison") or {}).get("comparable") is True
        ),
        detail="单位相容不消除计算方法和物理语义差异；缺失方法时不得宣称等价。",
    ))
    return checks


def _run_real_audit(
    root: Path,
    *,
    use_index_cache: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    staging_dir = root / DEFAULT_STARRY_STAGING_REL
    sample_key = _first_starry_sample_key(staging_dir)
    production = MaterialsDataService(
        project_root=root,
        access_mode=PRODUCTION_ACCESS_MODE,
        use_index_cache=use_index_cache,
    )
    production_mp = production.get_material_properties(
        "TiO2",
        properties=["band_gap"],
        sources=["materials_project"],
        limit=2,
        trace_id="stage16-production-mp",
    )
    production_jarvis = production.get_material_properties(
        "TiO2",
        properties=["optb88vdw_bandgap"],
        sources=["jarvis"],
        limit=2,
        trace_id="stage16-production-jarvis",
    )

    local = MaterialsDataService(
        project_root=root,
        access_mode=LOCAL_AUDIT_ACCESS_MODE,
        use_index_cache=use_index_cache,
    )
    mp_formula = local.get_material_properties(
        "TiO2",
        properties=["band_gap"],
        sources=["materials_project"],
        limit=10,
        trace_id="stage16-real-mp-formula",
    )
    jarvis_formula = local.get_material_properties(
        "TiO2",
        properties=["optb88vdw_bandgap"],
        sources=["jarvis"],
        limit=10,
        trace_id="stage16-real-jarvis-formula",
    )
    mp_structure = local.get_crystal_structure(
        "TiO2",
        source="materials_project",
        limit=10,
        trace_id="stage16-real-mp-structure",
    )
    comparison = local.compare_computed_properties(
        "TiO2",
        "band_gap",
        right_property_name="optb88vdw_bandgap",
        left_source="materials_project",
        right_source="jarvis",
        limit=10,
        trace_id="stage16-real-comparison",
    )
    starry_curves = local.query_experimental_curves(
        sample_key,
        property=None,
        source="starrydata2",
        limit=1,
        trace_id="stage16-real-starry",
    )

    mp_source_meta = (mp_formula.get("metadata") or {}).get("sources", {}).get(
        "materials_project", {}
    )
    jarvis_source_meta = (jarvis_formula.get("metadata") or {}).get("sources", {}).get(
        "jarvis", {}
    )
    comparison_meta = comparison.get("metadata") or {}
    alignment = comparison_meta.get("identity_alignment") or {}
    comparison_rows = (comparison_meta.get("comparison") or {}).get("comparisons") or []
    matched_clusters = [
        cluster for cluster in alignment.get("clusters", [])
        if int(cluster.get("member_count") or 0) > 1
    ]
    first_curve = (starry_curves.get("records") or [{}])[0]
    starry_candidate = candidate_from_source_record(first_curve)

    audit = {
        "schema_version": AUDIT_SCHEMA,
        "generated_at": _utc_now(),
        "access_mode": LOCAL_AUDIT_ACCESS_MODE,
        "production_access_blocked": bool(
            production_mp.get("status") == "blocked_by_access_policy"
            and production_jarvis.get("status") == "blocked_by_access_policy"
        ),
        "formula_queries": {
            "materials_project": {
                "identifier": "TiO2",
                "status": mp_formula.get("status"),
                "record_count": len(mp_formula.get("records") or []),
                "candidate_count": mp_source_meta.get("candidate_count"),
                "warnings": list(mp_formula.get("warnings") or [])[:8],
            },
            "jarvis": {
                "identifier": "TiO2",
                "status": jarvis_formula.get("status"),
                "record_count": len(jarvis_formula.get("records") or []),
                "candidate_count": jarvis_source_meta.get("candidate_count"),
                "warnings": list(jarvis_formula.get("warnings") or [])[:8],
            },
        },
        "structure_query": {
            "source": "materials_project",
            "status": mp_structure.get("status"),
            "record_count": len(mp_structure.get("records") or []),
        },
        "cross_source_comparison": {
            "status": comparison.get("status"),
            "candidate_pair_count": len(alignment.get("pair_assessments") or []),
            "matched_cluster_count": len(matched_clusters),
            "comparison_count": len(comparison_rows),
            "canonical_units": sorted({
                str(row.get("canonical_unit"))
                for row in comparison_rows
                if row.get("canonical_unit")
            }),
            "comparison_statuses": sorted({
                str(row.get("status")) for row in comparison_rows
            }),
            "reason": (comparison_meta.get("comparison") or {}).get("reason"),
            "sample_matched_candidates": [
                cluster.get("member_candidate_ids") for cluster in matched_clusters[:3]
            ],
        },
        "starrydata2_sample_boundary": {
            "status": starry_curves.get("status"),
            "record_count": len(starry_curves.get("records") or []),
            "sample_key": sample_key,
            "identity_scope": starry_candidate.get("identity_scope"),
            "formula_status": (
                starry_candidate.get("formula_identity") or {}
            ).get("status"),
            "cross_source_material_entity_verified": False,
        },
        "boundary": (
            "审计只读本地文件；候选匹配分数是确定性规则证据，不是实体等价概率。"
        ),
    }

    mp_candidates = mp_source_meta.get("candidate_count") or 0
    jarvis_candidates = jarvis_source_meta.get("candidate_count") or 0
    checks = [
        _check(
            "production_access_fails_closed",
            audit["production_access_blocked"] is True,
            detail="默认 production 模式对 MP 与 JARVIS 均按共享 Registry 阻断。",
        ),
        _check(
            "formula_property_query_returns_candidates",
            bool(
                mp_formula.get("status") == "ok"
                and len(mp_formula.get("records") or []) >= 2
                and jarvis_formula.get("status") == "ok"
                and len(jarvis_formula.get("records") or []) >= 2
            ),
            detail="TiO2 化学式查询在两个计算库均返回候选性质，不只取第一条。",
            evidence={
                "mp_candidates": mp_candidates,
                "jarvis_candidates": jarvis_candidates,
            },
        ),
        _check(
            "formula_structure_query_returns_candidates",
            bool(
                mp_structure.get("status") == "ok"
                and len(mp_structure.get("records") or []) >= 2
            ),
            detail="TiO2 晶体结构查询保留多个来源内候选结构。",
        ),
        _check(
            "cross_source_identity_and_unit_boundary",
            bool(
                matched_clusters
                and comparison_rows
                and comparison.get("status") == "needs_review"
                and all(row.get("canonical_unit") == "eV" for row in comparison_rows)
                and all(row.get("comparable") is False for row in comparison_rows)
            ),
            detail="存在结构证据支持的候选实体和统一单位值，但计算方法未核验等价，因此保持 needs_review。",
            evidence={
                "matched_clusters": len(matched_clusters),
                "comparisons": len(comparison_rows),
            },
        ),
        _check(
            "starrydata2_identity_not_force_merged",
            bool(
                starry_curves.get("status") == "ok"
                and starry_candidate.get("identity_scope") == "paper_sample"
                and audit["starrydata2_sample_boundary"][
                    "cross_source_material_entity_verified"
                ] is False
            ),
            detail="Starrydata2 曲线身份保持 paper/sample 作用域，未自动转为材料实体。",
        ),
    ]
    return audit, checks


def _render_acceptance_markdown(report: dict[str, Any]) -> str:
    levels = report.get("acceptance_levels") or {}
    lines = [
        "# Stage 16 验收报告",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- 规则与本地真实数据审计：`{report.get('ok')}`",
        f"- 科学实体等价已验证：`{levels.get('science_verified')}`",
        f"- 正式发布就绪：`{levels.get('release_ready')}`",
        "",
        "## 验收项",
        "",
    ]
    for item in report.get("checks") or []:
        marker = "通过" if item.get("passed") else "未通过"
        lines.append(f"- {marker}：`{item.get('name')}` — {item.get('detail')}")
    lines.extend([
        "",
        "## 能力边界",
        "",
        "- 化学式相同只构成候选证据，不等同于同一材料实体。",
        "- MP 与 JARVIS 的计算方法不同或未记录时，即使单位一致仍保持 `needs_review`。",
        "- Starrydata2 样品身份保留论文/样品作用域，不直接并入计算材料实体。",
        "- 未发现独立人工实体金标准，因此本阶段不宣称科学等价准确率。",
        "",
        "## 阻塞项",
        "",
    ])
    for blocker in report.get("blockers") or []:
        lines.append(f"- `{blocker}`")
    lines.append("")
    return "\n".join(lines)


def _render_audit_markdown(audit: dict[str, Any]) -> str:
    comparison = audit.get("cross_source_comparison") or {}
    starry = audit.get("starrydata2_sample_boundary") or {}
    formulas = audit.get("formula_queries") or {}
    lines = [
        "# Stage 16 材料实体对齐只读审计",
        "",
        "## 本地数据探测",
        "",
        f"- production 访问阻断：`{audit.get('production_access_blocked')}`",
        f"- MP `TiO2` 化学式查询：状态 `{(formulas.get('materials_project') or {}).get('status')}`，"
        f"候选数 `{(formulas.get('materials_project') or {}).get('candidate_count')}`",
        f"- JARVIS `TiO2` 化学式查询：状态 `{(formulas.get('jarvis') or {}).get('status')}`，"
        f"候选数 `{(formulas.get('jarvis') or {}).get('candidate_count')}`",
        f"- MP/JARVIS 跨源比较：状态 `{comparison.get('status')}`，"
        f"结构证据匹配簇 `{comparison.get('matched_cluster_count')}`，"
        f"可比记录对 `{comparison.get('comparison_count')}`",
        f"- Starrydata2 样品：`{starry.get('sample_key')}`，"
        f"身份作用域 `{starry.get('identity_scope')}`",
        "",
        "## 结论",
        "",
        "本地查询、候选保留、单位归一化和实体边界规则均按设计工作。"
        "跨源比较仍因计算方法未验证等价而返回 `needs_review`；"
        "Starrydata2 样品也不能仅凭组成字符串绑定到 MP/JARVIS 材料实体。",
        "",
    ]
    return "\n".join(lines)


def run_stage16_acceptance(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    use_index_cache: bool = True,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / REPORT_DIR_REL
    )
    targets = {
        "acceptance": output / "stage16_acceptance.json",
        "acceptance_md": output / "stage16_acceptance.md",
        "audit": output / "stage16_entity_alignment_audit.json",
        "audit_md": output / "stage16_entity_alignment_audit.md",
    }
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        relative = ", ".join(relative_project_path(path, root) for path in existing)
        raise FileExistsError(f"Stage 16 outputs already exist: {relative}")

    registry_path = root / DEFAULT_REGISTRY_REL
    registry_sha_before = sha256_file(registry_path)
    inputs_before = _input_stat_snapshot(root)
    contract_checks = _contract_checks()
    audit, real_checks = _run_real_audit(root, use_index_cache=use_index_cache)
    inputs_after = _input_stat_snapshot(root)
    registry_sha_after = sha256_file(registry_path)

    serialized = json.dumps(audit, ensure_ascii=False)
    safety_checks = [
        _check(
            "input_assets_unchanged",
            inputs_before == inputs_after and registry_sha_before == registry_sha_after,
            detail="审计前后本地数据文件 stat 和 Registry SHA-256 一致。",
            evidence={"tracked_assets": len(inputs_before)},
        ),
        _check(
            "audit_does_not_leak_absolute_paths",
            str(root) not in serialized,
            detail="审计输出不包含本机绝对路径。",
        ),
        _check(
            "production_exposure_not_enabled",
            audit.get("production_access_blocked") is True
            and read_json(registry_path).get("schema_version")
            == "mat-ai/external-dataset-registry/v1",
            detail="未修改共享 Registry，也未开放生产数据访问。",
        ),
    ]
    checks = [*contract_checks, *real_checks, *safety_checks]
    failed = [item["name"] for item in checks if not item["passed"]]
    generated_at = _utc_now()

    audit_digest = stable_sha256(audit)
    report = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "ok": not failed,
        "status": (
            "contract_and_local_audit_verified_science_pending"
            if not failed
            else "failed"
        ),
        "acceptance_levels": {
            "formula_and_unit_contract_verified": not failed,
            "source_scoped_entity_alignment_verified": not failed,
            "real_local_query_audited": not failed,
            "cross_source_comparison_boundary_verified": not failed,
            "production_exposure_verified": False,
            "science_entity_equivalence_verified": False,
            "accuracy_verified": False,
            "release_ready": False,
        },
        "checks": checks,
        "failed_checks": failed,
        "blockers": [
            "independent_cross_source_entity_gold_set_missing",
            "mp_and_jarvis_calculation_methods_not_verified_equivalent",
            "starrydata2_sample_to_material_crosswalk_missing",
            "stage8_release_gate_still_open",
        ],
        "flags": {
            "downloads_performed": False,
            "training_started": False,
            "holdout_modified": False,
            "production_models_modified": False,
            "production_services_modified": False,
            "production_data_exposed": False,
            "formal_release_manifest_created": False,
            "git_commit_or_push_performed": False,
            "science_verified": False,
            "release_ready": False,
        },
        "source_integrity": {
            "registry_sha256_unchanged": registry_sha_before == registry_sha_after,
            "local_input_stats_unchanged": inputs_before == inputs_after,
            "input_file_count": len(inputs_before),
        },
        "audit_digest": audit_digest,
        "audit_summary": audit,
    }

    write_json(targets["acceptance"], report)
    targets["acceptance_md"].write_text(
        _render_acceptance_markdown(report),
        encoding="utf-8",
    )
    write_json(targets["audit"], audit)
    targets["audit_md"].write_text(
        _render_audit_markdown(audit),
        encoding="utf-8",
    )
    return report


__all__ = ["run_stage16_acceptance"]
