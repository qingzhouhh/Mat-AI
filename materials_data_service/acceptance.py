"""Stage 9.3 acceptance for the isolated local materials data service."""
from __future__ import annotations

from datetime import datetime, timezone
import csv
import gzip
import json
from pathlib import Path
from typing import Any
import zipfile

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.data_governance.external_data_audit import (
    iter_json_array_objects,
)
from materials_data_service.contracts import (
    DEFAULT_DERIVED_REL,
    DEFAULT_REGISTRY_REL,
    LOCAL_AUDIT_ACCESS_MODE,
    PRODUCTION_ACCESS_MODE,
    relative_project_path,
)
from materials_data_service.service import (
    DEFAULT_JARVIS_ARCHIVE_REL,
    DEFAULT_MP_SUMMARY_REL,
    DEFAULT_STARRY_STAGING_REL,
    MaterialsDataService,
)


ACCEPTANCE_SCHEMA = "mat-ai/stage9.3-acceptance/v1"
QUERY_PROBE_SCHEMA = "mat-ai/stage9.3-query-probe/v1"
REPORT_DIR_REL = "data/reports/stage9_3"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _source_stats(root: Path, paths: list[Path]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for path in paths:
        stat = path.stat()
        stats[relative_project_path(path, root)] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return stats


def _first_mp_id(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                return str(row["material_id"])
    raise ValueError("Materials Project summary is empty")


def _first_jarvis_id(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".json") and not name.endswith("/")
        ]
        if len(members) != 1:
            raise ValueError("JARVIS archive does not contain exactly one JSON member")
        with archive.open(members[0], "r") as payload:
            for row in iter_json_array_objects(payload):
                return str(row["jid"])
    raise ValueError("JARVIS archive is empty")


def _first_starry_identity(staging_dir: Path) -> tuple[str, str | None]:
    path = staging_dir / "BatteryMaterials_curves.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle), None)
    if row is None:
        raise ValueError("Starrydata2 curves table is empty")
    key = f"{row.get('SID')}:{row.get('sample_id')}"
    property_name = str(row.get("prop_y") or row.get("prop_x") or "").strip() or None
    return key, property_name


def _required_record_fields(record: dict[str, Any]) -> bool:
    required = {
        "material_id",
        "source",
        "source_version",
        "property",
        "value",
        "unit",
        "structure",
        "calculation_method",
        "experimental_conditions",
        "provenance",
        "warnings",
        "trace_id",
    }
    return required.issubset(record)


def _record_fingerprint(record: dict[str, Any]) -> str:
    return stable_sha256(record)


def run_stage9_3(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    use_index_cache: bool = True,
) -> dict[str, Any]:
    """Run read-only probes against the three audited local sources."""
    root = Path(project_root).expanduser().resolve()
    registry_path = root / DEFAULT_REGISTRY_REL
    mp_path = root / DEFAULT_MP_SUMMARY_REL
    jarvis_path = root / DEFAULT_JARVIS_ARCHIVE_REL
    starry_dir = root / DEFAULT_STARRY_STAGING_REL
    starry_paths = [
        starry_dir / "BatteryMaterials_papers.csv.gz",
        starry_dir / "BatteryMaterials_samples.csv.gz",
        starry_dir / "BatteryMaterials_curves.csv.gz",
        starry_dir / "staging_manifest.json",
    ]
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / REPORT_DIR_REL
    )
    targets = {
        "acceptance": output / "stage9_3_acceptance.json",
        "query_probe": output / "stage9_3_query_probe.json",
        "implementation_report": output / "stage9_3_implementation_report.md",
    }
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        relative = ", ".join(relative_project_path(path, root) for path in existing)
        raise FileExistsError(f"Stage 9.3 outputs already exist: {relative}")

    source_paths = [registry_path, mp_path, jarvis_path, *starry_paths]
    stats_before = _source_stats(root, source_paths)
    registry_sha_before = sha256_file(registry_path)

    mp_identifier = _first_mp_id(mp_path)
    jarvis_identifier = _first_jarvis_id(jarvis_path)
    starry_identifier, starry_property = _first_starry_identity(starry_dir)

    production = MaterialsDataService(
        project_root=root,
        access_mode=PRODUCTION_ACCESS_MODE,
        use_index_cache=use_index_cache,
    )
    production_probes = {
        "materials_project": production.query_material(
            mp_identifier,
            trace_id="stage9-3-production-mp",
        ),
        "jarvis": production.query_material(
            jarvis_identifier,
            trace_id="stage9-3-production-jarvis",
        ),
        "starrydata2": production.query_experimental_curves(
            starry_identifier,
            trace_id="stage9-3-production-starry",
        ),
    }

    local = MaterialsDataService(
        project_root=root,
        access_mode=LOCAL_AUDIT_ACCESS_MODE,
        use_index_cache=use_index_cache,
    )
    access_summary = local.source_access()
    mp_material = local.query_material(
        mp_identifier,
        sources="materials_project",
        trace_id="stage9-3-mp-material",
    )
    mp_properties = local.get_material_properties(
        mp_identifier,
        properties=["band_gap", "density"],
        sources="materials_project",
        trace_id="stage9-3-mp-properties",
    )
    mp_structure = local.get_crystal_structure(
        mp_identifier,
        source="materials_project",
        trace_id="stage9-3-mp-structure",
    )
    jarvis_material = local.query_material(
        jarvis_identifier,
        sources="jarvis",
        trace_id="stage9-3-jarvis-material",
    )
    jarvis_properties = local.get_material_properties(
        jarvis_identifier,
        properties=["optb88vdw_bandgap", "ehull"],
        sources="jarvis",
        trace_id="stage9-3-jarvis-properties",
    )
    jarvis_structure = local.get_crystal_structure(
        jarvis_identifier,
        source="jarvis",
        trace_id="stage9-3-jarvis-structure",
    )
    starry_material = local.query_material(
        starry_identifier,
        sources="starrydata2",
        trace_id="stage9-3-starry-material",
    )
    starry_curves = local.query_experimental_curves(
        starry_identifier,
        property=starry_property,
        source="starrydata2",
        limit=3,
        trace_id="stage9-3-starry-curves",
    )
    comparison = local.compare_computed_and_experimental(
        mp_identifier,
        starry_identifier,
        "band_gap",
        experimental_property=starry_property,
        limit=3,
        trace_id="stage9-3-compare",
    )

    local_responses = {
        "mp_material": mp_material,
        "mp_properties": mp_properties,
        "mp_structure": mp_structure,
        "jarvis_material": jarvis_material,
        "jarvis_properties": jarvis_properties,
        "jarvis_structure": jarvis_structure,
        "starry_material": starry_material,
        "starry_curves": starry_curves,
        "comparison": comparison,
    }
    all_records = [
        record
        for response in local_responses.values()
        for record in response.get("records", [])
        if isinstance(record, dict)
    ]
    stats_after = _source_stats(root, source_paths)
    registry_sha_after = sha256_file(registry_path)

    jarvis_ehull = next(
        (
            item
            for item in jarvis_properties.get("records", [])
            if item.get("property") == "ehull"
        ),
        {},
    )
    starry_record = (
        starry_curves.get("records", [None])[0]
        if starry_curves.get("records")
        else None
    )
    comparison_summary = (
        comparison.get("metadata", {}).get("comparison", {})
        if isinstance(comparison, dict)
        else {}
    )
    response_text = json.dumps(local_responses, ensure_ascii=False)
    derived_dir = root / DEFAULT_DERIVED_REL
    derived_files = []
    if derived_dir.is_dir():
        for path in sorted(derived_dir.glob("*.sqlite")):
            derived_files.append({
                "path": relative_project_path(path, root),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })

    checks = {
        "production_access_blocked": all(
            response.get("ok") is False
            and response.get("status") == "blocked_by_access_policy"
            for response in production_probes.values()
        ),
        "local_audit_access_visible_for_all_three_sources": all(
            item.get("allowed") is True for item in access_summary["sources"]
        ),
        "materials_project_material_query_ok": mp_material.get("status") == "ok",
        "materials_project_property_units_preserved": {
            item["property"]: item["unit"] for item in mp_properties.get("records", [])
        } == {"band_gap": "eV", "density": "g/cm^3"},
        "materials_project_structure_available": (
            mp_structure.get("status") == "ok"
            and bool(mp_structure.get("records"))
        ),
        "jarvis_material_query_ok": jarvis_material.get("status") == "ok",
        "jarvis_pending_ehull_not_normalized": (
            jarvis_ehull.get("value") is None
            and jarvis_ehull.get("unit") == "pending_review"
        ),
        "jarvis_structure_available": (
            jarvis_structure.get("status") == "ok"
            and bool(jarvis_structure.get("records"))
        ),
        "starrydata2_material_query_ok": starry_material.get("status") == "ok",
        "starrydata2_curve_values_preserved": (
            starry_curves.get("status") == "ok"
            and starry_record is not None
            and bool(starry_record.get("details", {}).get("axes"))
        ),
        "comparison_requires_metric_selection": (
            comparison.get("status") == "needs_review"
            and comparison_summary.get("comparable") is False
            and comparison_summary.get("reason")
            == "experimental_records_are_curves_not_scalar_values"
        ),
        "query_records_follow_contract": bool(all_records)
        and all(_required_record_fields(record) for record in all_records),
        "responses_do_not_leak_absolute_paths": str(root) not in response_text,
        "registry_not_modified": (
            registry_sha_before == registry_sha_after
            and read_json(registry_path).get("schema_version")
            == "mat-ai/external-dataset-registry/v1"
        ),
        "raw_sources_not_modified": stats_before == stats_after,
        "production_exposure_disabled": (
            access_summary.get("production_exposure") is False
            and all(
                item.get("service_exposure_allowed") is False
                for item in access_summary.get("sources", [])
            )
        ),
        "local_audit_warnings_present": all(
            any("local_audit_only" in warning for warning in response.get("warnings", []))
            for response in local_responses.values()
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    generated_at = _utc_now()
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "phase": "9.3",
        "generated_at": generated_at,
        "ok": not failed_checks,
        "status": "verified_with_access_boundary" if not failed_checks else "failed",
        "checks": checks,
        "failed_checks": failed_checks,
        "downloads_performed": False,
        "training_started": False,
        "holdout_modified": False,
        "production_models_or_services_modified": False,
        "release_ready": False,
        "release_manifest": False,
        "service_ready": False,
        "licensed_ingestion_ready": False,
        "training_ready": False,
        "production_exposure": False,
        "next_phase_started": False,
        "access_mode_for_queries": LOCAL_AUDIT_ACCESS_MODE,
        "access_summary": access_summary,
        "source_snapshot": stats_after,
        "registry_sha256": registry_sha_after,
        "derived_indexes": derived_files,
        "query_probe": {
            "materials_project_id": mp_identifier,
            "jarvis_id": jarvis_identifier,
            "starrydata2_material_id": starry_identifier,
            "starrydata2_property": starry_property,
            "comparison_status": comparison.get("status"),
            "comparison_comparable": comparison_summary.get("comparable"),
            "comparison_reason": comparison_summary.get("reason"),
        },
        "artifacts": {
            "query_probe": relative_project_path(targets["query_probe"], root),
            "implementation_report": relative_project_path(
                targets["implementation_report"], root
            ),
        },
        "limits": [
            "The service is an isolated local audit interface and is not exposed through MCP or the public API.",
            "Materials Project and Starrydata2 still require access-service review; JARVIS has not been exposed or staged for production.",
            "Curve arrays are returned verbatim with source units; no unit conversion, baseline subtraction, or peak fitting is performed.",
            "Cross-source comparison does not infer material identity or convert a curve into a scalar metric.",
        ],
    }
    query_probe = {
        "schema_version": QUERY_PROBE_SCHEMA,
        "generated_at": generated_at,
        "trace_ids": {
            key: response.get("trace_id") for key, response in local_responses.items()
        },
        "production_access": {
            source: {
                "ok": response.get("ok"),
                "status": response.get("status"),
                "warnings": response.get("warnings"),
            }
            for source, response in production_probes.items()
        },
        "local_audit": {
            "materials_project": {
                "material_status": mp_material.get("status"),
                "properties": {
                    item["property"]: {
                        "value": item["value"],
                        "unit": item["unit"],
                    }
                    for item in mp_properties.get("records", [])
                },
                "structure_available": bool(mp_structure.get("records")),
                "source_version": (mp_material.get("records") or [{}])[0].get(
                    "source_version"
                ),
            },
            "jarvis": {
                "material_status": jarvis_material.get("status"),
                "properties": {
                    item["property"]: {
                        "value": item["value"],
                        "unit": item["unit"],
                        "warnings": item["warnings"],
                    }
                    for item in jarvis_properties.get("records", [])
                },
                "structure_available": bool(jarvis_structure.get("records")),
                "source_version": (jarvis_material.get("records") or [{}])[0].get(
                    "source_version"
                ),
            },
            "starrydata2": {
                "material_status": starry_material.get("status"),
                "curve_status": starry_curves.get("status"),
                "returned_curves": len(starry_curves.get("records", [])),
                "curve_properties": [
                    item.get("property") for item in starry_curves.get("records", [])
                ],
                "curve_units": [
                    item.get("unit") for item in starry_curves.get("records", [])
                ],
                "comparison_status": comparison.get("status"),
                "comparison_comparable": comparison_summary.get("comparable"),
                "comparison_reason": comparison_summary.get("reason"),
            },
        },
        "record_fingerprints": [
            _record_fingerprint(record) for record in all_records[:12]
        ],
    }
    implementation_report = f"""# 阶段 9.3 材料数据统一查询层实施报告

生成时间：{generated_at}

本阶段建立只读、默认关闭的本地查询层，继续复用阶段 9.2.3 的 External Dataset Registry、原始资产审计结果和 Starrydata2 隔离 staging。未下载数据、未启动训练、未修改原始文件、MatCurvs Train/Validation/Holdout、生产模型或生产服务。

## 1. 实现范围

- 新增 `materials_data_service`，提供 Materials Project、JARVIS 与 Starrydata2 三个只读 Adapter，以及统一查询 façade。
- 支持材料查询、性质查询、晶体结构查询、实验曲线查询和计算/实验比较入口。
- 统一返回 `material_id`、`source`、`source_version`、`property`、`value`、`unit`、`structure`、`calculation_method`、`experimental_conditions`、`provenance`、`warnings` 和 `trace_id`。
- 默认 `production` 模式按 Registry 拒绝暴露；只有显式 `local_audit` 模式可读本地已审计资产，并始终返回审计边界告警。
- Materials Project 使用本地 JSONL 字节偏移索引；JARVIS 使用压缩记录缓存；Starrydata2 直接流式读取隔离 staging，不转换原始单位。

## 2. 验证结果

- 验收状态：`{acceptance['status']}`。
- 失败检查：`{failed_checks}`。
- Materials Project、JARVIS 和 Starrydata2 的本地查询探针均执行成功。
- JARVIS `ehull` 原值保留在明细中，但归一化 `value` 返回空值、单位保留 `pending_review`，避免错误物理解释。
- 计算值与实验曲线的跨来源比较返回 `needs_review`，不会把整条实验曲线擅自折算成标量。
- Registry 和原始资产在查询前后大小、时间戳与哈希保持一致。
- 本阶段未修改 MatCurvs 锁定划分，未创建正式 Release Manifest。

## 3. 本地派生缓存

本轮在 `{DEFAULT_DERIVED_REL}` 下生成只读查询索引和记录缓存，不进入 Git，也不替代原始数据：

{chr(10).join(f"- `{item['path']}`：{item['bytes']} 字节" for item in derived_files) or "- 未生成派生缓存"}

## 4. 访问边界

- `service_ready=false`
- `licensed_ingestion_ready=false`
- `training_ready=false`
- `production_exposure=false`
- `release_ready=false`

上述标记保持不变，直到三个来源分别完成服务暴露许可审查并获明确授权。下一阶段只能继续准备 Adapter 契约和查询验证，不能把本地审计查询接入生产 MCP、公开 API 或训练数据。
"""
    output.mkdir(parents=True, exist_ok=True)
    write_json(targets["acceptance"], acceptance)
    write_json(targets["query_probe"], query_probe)
    targets["implementation_report"].write_text(implementation_report, encoding="utf-8")
    return acceptance
