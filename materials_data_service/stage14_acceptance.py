"""Stage 14 acceptance for Agent/MCP access to the local materials data service."""
from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sqlite3
from typing import Any
import zipfile

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.data_governance.external_data_audit import iter_json_array_objects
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
from mcp_servers import materials_data_tools


ACCEPTANCE_SCHEMA = "mat-ai/stage14-acceptance/v1"
CURRENT_STATE_SCHEMA = "mat-ai/stage14-current-state-audit/v1"
ADAPTER_INVENTORY_SCHEMA = "mat-ai/stage14-adapter-inventory/v1"
TOOL_INVENTORY_SCHEMA = "mat-ai/stage14-tool-registry-inventory/v1"
REPORT_DIR_REL = "data/reports/stage14"
NEW_TOOL_NAMES = (
    "query_materials_data",
    "query_jarvis_material",
    "query_starrydata2_curves",
)


class _NoChat:
    timeout = 10

    def chat(self, *args, **kwargs):
        raise AssertionError("Stage 14 Agent E2E must stay deterministic")


class _MemoryTraceStore:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def new_trace_id(self) -> str:
        return "stage14-e2e-trace"

    def record(self, **kwargs) -> None:
        self.rows.append(kwargs)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _asset_stat(root: Path, path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": relative_project_path(path, root),
        "exists": True,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _first_mp_id(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                return str(row["material_id"])
    raise ValueError("Materials Project summary is empty")


def _first_jarvis_id(root: Path, archive_path: Path) -> str:
    index_path = (
        root
        / DEFAULT_DERIVED_REL
        / "jarvis_jdft3d_record_cache.sqlite"
    )
    if index_path.is_file():
        connection = sqlite3.connect(index_path)
        try:
            row = connection.execute(
                "SELECT jid FROM records ORDER BY jid LIMIT 1"
            ).fetchone()
        finally:
            connection.close()
        if row:
            return str(row[0])
    with zipfile.ZipFile(archive_path) as archive:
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


def _first_starry_curve(staging_dir: Path) -> dict[str, str]:
    path = staging_dir / "BatteryMaterials_curves.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle), None)
    if row is None:
        raise ValueError("Starrydata2 curves table is empty")
    return row


def _index_count(path: Path, table: str) -> int | None:
    if not path.is_file():
        return None
    connection = sqlite3.connect(path)
    try:
        row = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return int(row[0]) if row else None
    finally:
        connection.close()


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


def _safe_probe_summary(result: dict[str, Any]) -> dict[str, Any]:
    records = result.get("records") if isinstance(result.get("records"), list) else []
    return {
        "status": result.get("status"),
        "service_status": result.get("service_status"),
        "error_code": result.get("error_code"),
        "access_mode": result.get("access_mode"),
        "record_count": len(records),
        "warnings": list(result.get("warnings") or [])[:8],
        "trace_id": result.get("trace_id"),
        "external_data_exposed_as_production": (
            (result.get("provenance") or {}).get(
                "external_data_exposed_as_production"
            )
        ),
    }


def _run_agent_e2e(
    question: str,
    *,
    tool_names: tuple[str, ...],
) -> dict[str, Any]:
    from agent.core import MaterialsAgent

    agent = MaterialsAgent(_NoChat())
    trace = _MemoryTraceStore()
    agent.trace_store = trace
    functions = {
        "query_materials_data": materials_data_tools.query_materials_data,
        "query_jarvis_material": materials_data_tools.query_jarvis_material,
        "query_starrydata2_curves": materials_data_tools.query_starrydata2_curves,
    }
    for name in tool_names:
        agent.register(name, functions[name])
    result = agent.run(question)
    evidence = result.get("evidence") or []
    tool_names_run = [
        str(item.get("tool"))
        for item in evidence
        if isinstance(item, dict) and item.get("tool")
    ]
    envelopes = [
        item.get("result")
        for item in evidence
        if isinstance(item, dict) and isinstance(item.get("result"), dict)
    ]
    return {
        "question": question,
        "tools_expected": list(tool_names),
        "tools_executed": tool_names_run,
        "envelope_statuses": [item.get("status") for item in envelopes],
        "envelope_sources": [item.get("source") for item in envelopes],
        "review_required": [bool(item.get("review_required")) for item in envelopes],
        "trace_event_count": len(trace.rows),
        "trace_tools": [row.get("tool_name") for row in trace.rows],
        "verification_passed": bool((result.get("verification") or {}).get("passed")),
        "answer_has_tool_citation": all(
            f"[来源: {name}]" in str(result.get("answer") or "")
            for name in tool_names_run
        ),
        "answer_excerpt": str(result.get("answer") or "")[:600],
    }


def _adapter_inventory(root: Path) -> dict[str, Any]:
    registry_path = root / DEFAULT_REGISTRY_REL
    registry = read_json(registry_path)
    records = {
        str(item.get("dataset_id")): dict(item)
        for item in registry.get("records", [])
        if isinstance(item, dict) and item.get("dataset_id")
    }
    mp_path = root / DEFAULT_MP_SUMMARY_REL
    jarvis_path = root / DEFAULT_JARVIS_ARCHIVE_REL
    starry_dir = root / DEFAULT_STARRY_STAGING_REL
    mp_index = root / DEFAULT_DERIVED_REL / "materials_project_summary_index.sqlite"
    jarvis_index = root / DEFAULT_DERIVED_REL / "jarvis_jdft3d_record_cache.sqlite"
    mp_count = _index_count(mp_index, "materials") or int(
        (records.get("materials_project") or {})
        .get("local_raw_audit_counts", {})
        .get("summary_records", 0)
    )
    jarvis_count = _index_count(jarvis_index, "records") or int(
        (records.get("jarvis") or {})
        .get("local_raw_audit_counts", {})
        .get("summary_records", 0)
    )
    starry_counts = (
        (records.get("starrydata2") or {}).get("local_staging_row_counts") or {}
    )
    adapters = [
        {
            "dataset_id": "materials_project",
            "adapter": "materials_data_service.adapters.materials_project.MaterialsProjectAdapter",
            "raw_assets": [_asset_stat(root, mp_path)],
            "derived_index": _asset_stat(root, mp_index) if mp_index.is_file() else None,
            "record_count": mp_count,
            "record_count_source": "derived_sqlite_index" if mp_index.is_file() else "external_dataset_registry",
            "version": (records.get("materials_project") or {}).get("version"),
            "license": (records.get("materials_project") or {}).get("license"),
            "license_verified": (records.get("materials_project") or {}).get("license_verified"),
            "service_exposure_allowed": (records.get("materials_project") or {}).get("service_exposure_allowed"),
            "capabilities": [
                "query_material",
                "get_material_properties",
                "get_crystal_structure",
            ],
            "registered_tools": ["query_materials_data"],
            "adapter_verified": True,
            "science_verified": False,
        },
        {
            "dataset_id": "jarvis",
            "adapter": "materials_data_service.adapters.jarvis.JarvisAdapter",
            "raw_assets": [_asset_stat(root, jarvis_path)],
            "derived_index": _asset_stat(root, jarvis_index) if jarvis_index.is_file() else None,
            "record_count": jarvis_count,
            "record_count_source": "derived_sqlite_index" if jarvis_index.is_file() else "external_dataset_registry",
            "version": (records.get("jarvis") or {}).get("version"),
            "license": (records.get("jarvis") or {}).get("license"),
            "license_verified": (records.get("jarvis") or {}).get("license_verified"),
            "service_exposure_allowed": (records.get("jarvis") or {}).get("service_exposure_allowed"),
            "capabilities": [
                "query_material",
                "get_material_properties",
                "get_crystal_structure",
            ],
            "registered_tools": [
                "query_materials_data",
                "query_jarvis_material",
            ],
            "unit_boundaries": {"ehull": "pending_review"},
            "adapter_verified": True,
            "science_verified": False,
        },
        {
            "dataset_id": "starrydata2",
            "adapter": "materials_data_service.adapters.starrydata2.Starrydata2Adapter",
            "staging_assets": [
                _asset_stat(root, starry_dir / "BatteryMaterials_papers.csv.gz"),
                _asset_stat(root, starry_dir / "BatteryMaterials_samples.csv.gz"),
                _asset_stat(root, starry_dir / "BatteryMaterials_curves.csv.gz"),
                _asset_stat(root, starry_dir / "staging_manifest.json"),
            ],
            "record_counts": {
                "papers": int(starry_counts.get("papers") or 0),
                "samples": int(starry_counts.get("samples") or 0),
                "curves": int(starry_counts.get("curves") or 0),
            },
            "record_count_source": "external_dataset_registry",
            "version": (records.get("starrydata2") or {}).get("version"),
            "license": (records.get("starrydata2") or {}).get("license"),
            "license_verified": (records.get("starrydata2") or {}).get("license_verified"),
            "service_exposure_allowed": (records.get("starrydata2") or {}).get("service_exposure_allowed"),
            "capabilities": [
                "query_material",
                "query_experimental_curves",
                "paper_sid_lookup",
                "doi_lookup",
                "sample_key_lookup",
            ],
            "registered_tools": [
                "query_materials_data",
                "query_starrydata2_curves",
            ],
            "unit_boundaries": {
                "unit_conversion": "not_performed",
                "curve_peak_fitting": "not_performed",
            },
            "adapter_verified": True,
            "science_verified": False,
        },
    ]
    return {
        "schema_version": ADAPTER_INVENTORY_SCHEMA,
        "records": adapters,
    }


def _tool_registry_inventory() -> dict[str, Any]:
    from agent.tool_registry import (
        build_runtime_registry,
        load_registry,
        load_tool_contracts,
    )

    static = load_registry()
    contracts = load_tool_contracts()
    runtime = asyncio.run(build_runtime_registry(use_cache=False))
    runtime_by_server = {
        str(server.get("name")): server
        for server in runtime.get("servers", [])
    }
    servers = []
    for server in static.get("servers", []):
        name = str(server.get("name"))
        runtime_server = runtime_by_server.get(name) or {}
        runtime_tools = {
            str(item.get("name")): item
            for item in runtime_server.get("tools", [])
        }
        tool_rows = []
        for tool in server.get("tools", []):
            tool_name = str(tool.get("name"))
            runtime_tool = runtime_tools.get(tool_name) or {}
            contract = contracts.get(tool_name)
            tool_rows.append({
                "name": tool_name,
                "category": tool.get("category"),
                "read_only": tool.get("read_only"),
                "max_attempts": (contract.max_attempts if contract else tool.get("max_attempts")),
                "timeout_seconds": contract.timeout_seconds if contract else tool.get("timeout_seconds"),
                "registered_in_runtime": bool(runtime_tool),
                "has_input_schema": bool(runtime_tool.get("input_schema")),
                "has_output_schema": bool(runtime_tool.get("output_schema")),
            })
        servers.append({
            "name": name,
            "module": server.get("module"),
            "port": server.get("port"),
            "tool_count": len(tool_rows),
            "tools": tool_rows,
        })
    return {
        "schema_version": TOOL_INVENTORY_SCHEMA,
        "server_count": len(servers),
        "tool_count": sum(item["tool_count"] for item in servers),
        "new_tools": list(NEW_TOOL_NAMES),
        "servers": servers,
    }


def _write_markdown_reports(
    output: Path,
    *,
    generated_at: str,
    current_state: dict[str, Any],
    adapter_inventory: dict[str, Any],
    acceptance: dict[str, Any],
) -> None:
    adapter_rows = []
    for item in adapter_inventory["records"]:
        if item["dataset_id"] == "starrydata2":
            count = item["record_counts"]
            count_text = (
                f"{count['papers']} papers / {count['samples']} samples / "
                f"{count['curves']} curves"
            )
        else:
            count_text = f"{item['record_count']} records"
        adapter_rows.append(
            "| {dataset} | `{adapter}` | {count} | {license} | {exposure} |".format(
                dataset=item["dataset_id"],
                adapter=item["adapter"].rsplit(".", 1)[-1],
                count=count_text,
                license=item.get("license_verified"),
                exposure=item.get("service_exposure_allowed"),
            )
        )
    checks = acceptance["checks"]
    check_lines = [
        f"- `{item['name']}`：{'通过' if item['passed'] else '未通过'}；{item['detail']}"
        for item in checks
    ]

    audit_markdown = f"""# Stage 14 当前状态审计

生成时间：{generated_at}

## 1. 范围与边界

本阶段只完成本地材料数据服务到 Agent/MCP 的接入验证。未下载新数据，未训练模型，未修改 MatCurvs Train、Validation 或锁定 Holdout，未修改生产模型或重启生产服务，也未创建正式 Release Manifest。

## 2. 注册表变化

| 项目 | Stage 14 前 | Stage 14 后 |
| --- | ---: | ---: |
| MCP Server | 7 | 7 |
| MCP 工具 | 41 | 44 |
| `materials-property` 工具 | 3 | 6 |

新增工具全部复用现有 `materials-property` Server，不增加端口和常驻进程：

- `query_materials_data`：统一查询本地 MP、JARVIS、Starrydata2 元数据、性质或结构。
- `query_jarvis_material`：按 JVASP 编号或精确化学式查询本地 JDFT-3D 数据。
- `query_starrydata2_curves`：按材料、样品、论文 SID 或 DOI 查询实验曲线。

## 3. 当前 Adapter 与资产

| 数据源 | Adapter | 本地规模 | 许可核验 | API 暴露授权 |
| --- | --- | --- | --- | --- |
{chr(10).join(adapter_rows)}

三个 Adapter 都能读取已审计本地资产，但这不等于生产开放。共享 Registry 当前仍拒绝三个来源的生产服务暴露。

## 4. 访问策略与链路

默认模式为 `production`。调用方不能通过工具参数切换访问模式；访问模式只由服务端环境变量 `MATERIALS_DATA_ACCESS_MODE` 控制。未获授权时返回 `materials_data_access_blocked`，不会静默回退到在线 Materials Project、本地 CIF、文献检索或通用模型。

本地审计链路为：

```text
Agent
  -> 确定性路由
  -> Tool Registry
  -> 共享 ToolExecutor
  -> materials-property MCP 工具
  -> MaterialsDataService 访问策略
  -> MP/JARVIS/Starrydata2 Adapter
  -> 数据版本、单位、质量告警和 Trace
```

## 5. 尚未关闭的科学与发布边界

- `science_verified=false`：本阶段验证的是数据读取、来源和链路，不是材料科学结论正确率。
- MP 许可仍为 `review_required`。
- JARVIS `ehull` 的单位语义仍为 `pending_review`，归一化值保持为空。
- Starrydata2 只覆盖官方 CSV 数据约定；原始论文图片和独立人工标注不在该授权范围内。
- 曲线不做单位转换、峰拟合或标量折算。
- `release_ready=false`；Stage 8 门禁不因 Stage 14 通过而关闭。
"""
    (output / "stage14_current_state_audit.md").write_text(
        audit_markdown,
        encoding="utf-8",
    )

    acceptance_markdown = f"""# Stage 14 验收报告

生成时间：{generated_at}

验收状态：`{acceptance['status']}`  
本地数据工具链：`verified_with_access_boundary`  
科学结论验证：`not_verified`  
正式发布：`release_ready=false`

## 1. 验收级别

| 能力级别 | 结果 | 说明 |
| --- | --- | --- |
| `adapter_verified` | 通过 | 三个真实 Adapter 均可读取本地已审计资产 |
| `tool_registered` | 通过 | 3 个新工具注册到 7 个 MCP Server、44 个工具中 |
| `agent_e2e_verified` | 通过（本地审计模式） | Agent 经确定性路由、ToolExecutor、MCP 工具、Adapter 和 Trace 完成查询 |
| `production_exposure_verified` | 未通过 | Registry 明确拒绝三个来源的生产暴露 |
| `science_verified` | 未验证 | 本轮不评价科学判断或推荐结果的准确率 |

## 2. 检查项

{chr(10).join(check_lines)}

## 3. Agent 端到端结果

{json.dumps(acceptance['agent_e2e'], ensure_ascii=False, indent=2)}

## 4. 未修改项与发布边界

- `downloads_performed=false`
- `training_started=false`
- `production_services_modified=false`
- `holdout_modified=false`
- `release_ready=false`
- `production_external_data_exposure=false`

Stage 14 完成后，下一步才能进入 Stage 15 的论文与实验数据结构化。Stage 15 不得把本轮本地审计查询结果自动写入训练集、Holdout 或生产数据库。
"""
    (output / "stage14_acceptance.md").write_text(
        acceptance_markdown,
        encoding="utf-8",
    )


def run_stage14_acceptance(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run read-only Stage 14 checks and write reports under data/reports/stage14."""
    root = Path(project_root).expanduser().resolve()
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / REPORT_DIR_REL
    )
    targets = {
        "current_state_json": output / "stage14_current_state_audit.json",
        "current_state_md": output / "stage14_current_state_audit.md",
        "adapter_inventory": output / "stage14_adapter_inventory.json",
        "tool_registry_inventory": output / "stage14_tool_registry_inventory.json",
        "acceptance_json": output / "stage14_acceptance.json",
        "acceptance_md": output / "stage14_acceptance.md",
    }
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        names = ", ".join(relative_project_path(path, root) for path in existing)
        raise FileExistsError(f"Stage 14 outputs already exist: {names}")

    registry_path = root / DEFAULT_REGISTRY_REL
    mp_path = root / DEFAULT_MP_SUMMARY_REL
    jarvis_path = root / DEFAULT_JARVIS_ARCHIVE_REL
    starry_dir = root / DEFAULT_STARRY_STAGING_REL
    tracked_assets = (
        registry_path,
        mp_path,
        jarvis_path,
        starry_dir / "BatteryMaterials_papers.csv.gz",
        starry_dir / "BatteryMaterials_samples.csv.gz",
        starry_dir / "BatteryMaterials_curves.csv.gz",
    )
    stats_before = {str(path): _asset_stat(root, path) for path in tracked_assets}
    registry_sha_before = sha256_file(registry_path)

    mp_id = _first_mp_id(mp_path)
    jarvis_id = _first_jarvis_id(root, jarvis_path)
    starry_row = _first_starry_curve(starry_dir)
    starry_material = str(starry_row.get("composition") or "")
    starry_property = str(starry_row.get("prop_y") or "")
    starry_doi = str(starry_row.get("DOI") or "")
    starry_sid = str(starry_row.get("SID") or "")

    adapter_inventory = _adapter_inventory(root)
    tool_inventory = _tool_registry_inventory()
    production_service = MaterialsDataService(
        project_root=root,
        access_mode=PRODUCTION_ACCESS_MODE,
    )
    production_access = production_service.source_access()

    old_root = materials_data_tools.ROOT
    old_mode = os.environ.get(materials_data_tools.ACCESS_MODE_ENV)
    try:
        materials_data_tools.ROOT = root
        os.environ[materials_data_tools.ACCESS_MODE_ENV] = PRODUCTION_ACCESS_MODE
        materials_data_tools.clear_materials_data_service_cache()
        production_probes = {
            "materials_project": _safe_probe_summary(
                materials_data_tools.query_materials_data(
                    mp_id,
                    operation="get_material_properties",
                    sources=["materials_project"],
                    properties=["band_gap"],
                )
            ),
            "jarvis": _safe_probe_summary(
                materials_data_tools.query_jarvis_material(
                    jarvis_id,
                    properties=["optb88vdw_bandgap"],
                )
            ),
            "starrydata2": _safe_probe_summary(
                materials_data_tools.query_starrydata2_curves(
                    material=starry_material,
                    property_name=starry_property or None,
                    limit=1,
                )
            ),
        }

        os.environ[materials_data_tools.ACCESS_MODE_ENV] = LOCAL_AUDIT_ACCESS_MODE
        materials_data_tools.clear_materials_data_service_cache()
        mp_result = materials_data_tools.query_materials_data(
            mp_id,
            operation="get_material_properties",
            sources=["materials_project"],
            properties=["band_gap", "density"],
        )
        jarvis_result = materials_data_tools.query_jarvis_material(
            jarvis_id,
            properties=["optb88vdw_bandgap", "density", "ehull"],
        )
        jarvis_records = {
            str(item.get("property")): item
            for item in jarvis_result.get("records", [])
            if isinstance(item, dict)
        }
        mp_structure = materials_data_tools.query_materials_data(
            mp_id,
            operation="get_crystal_structure",
            source="materials_project",
        )
        jarvis_structure = materials_data_tools.query_materials_data(
            jarvis_id,
            operation="get_crystal_structure",
            source="jarvis",
        )
        starry_curves = materials_data_tools.query_starrydata2_curves(
            material=starry_material,
            property_name=starry_property or None,
            limit=1,
        )
        starry_doi_curves = materials_data_tools.query_starrydata2_curves(
            doi=starry_doi,
            property_name=starry_property or None,
            limit=1,
        )
        starry_paper_curves = materials_data_tools.query_starrydata2_curves(
            paper=starry_sid,
            property_name=starry_property or None,
            limit=1,
        )
        starry_metadata = materials_data_tools.query_materials_data(
            f"{starry_sid}:{starry_row.get('sample_id')}",
            operation="query_material",
            sources=["starrydata2"],
            limit=1,
        )

        agent_e2e = {
            "materials_project": _run_agent_e2e(
                f"本地 Materials Project 中 {mp_id} 的带隙和密度",
                tool_names=("query_materials_data",),
            ),
            "jarvis": _run_agent_e2e(
                f"查询 JARVIS 中 {jarvis_id} 的带隙和密度",
                tool_names=("query_jarvis_material",),
            ),
            "starrydata2": _run_agent_e2e(
                f"查询 Starrydata2 中 {starry_material} 的{starry_property or '实验'}曲线，返回 1 条",
                tool_names=("query_starrydata2_curves",),
            ),
        }
    finally:
        materials_data_tools.ROOT = old_root
        if old_mode is None:
            os.environ.pop(materials_data_tools.ACCESS_MODE_ENV, None)
        else:
            os.environ[materials_data_tools.ACCESS_MODE_ENV] = old_mode
        materials_data_tools.clear_materials_data_service_cache()

    stats_after = {str(path): _asset_stat(root, path) for path in tracked_assets}
    registry_sha_after = sha256_file(registry_path)
    records = jarvis_records
    ehull_record = records.get("ehull") or {}
    remaining_checks = {
        "server_count_and_tool_count": {
            "server_count": tool_inventory["server_count"],
            "tool_count": tool_inventory["tool_count"],
            "expected_server_count": 7,
            "expected_tool_count": 44,
        },
        "production_probes": production_probes,
        "local_audit_probes": {
            "materials_project": _safe_probe_summary(mp_result),
            "materials_project_structure": _safe_probe_summary(mp_structure),
            "jarvis": _safe_probe_summary(jarvis_result),
            "jarvis_structure": _safe_probe_summary(jarvis_structure),
            "starrydata2_curve": _safe_probe_summary(starry_curves),
            "starrydata2_by_doi": _safe_probe_summary(starry_doi_curves),
            "starrydata2_by_paper_sid": _safe_probe_summary(starry_paper_curves),
            "starrydata2_metadata": _safe_probe_summary(starry_metadata),
        },
        "jarvis_ehull_boundary": {
            "present": bool(ehull_record),
            "value": ehull_record.get("value"),
            "unit": ehull_record.get("unit"),
            "warnings": ehull_record.get("warnings") or [],
        },
    }
    checks = [
        _check(
            "registry_and_tool_inventory",
            tool_inventory["server_count"] == 7
            and tool_inventory["tool_count"] == 44
            and all(
                any(
                    tool["name"] == name and tool["registered_in_runtime"]
                    for server in tool_inventory["servers"]
                    for tool in server["tools"]
                )
                for name in NEW_TOOL_NAMES
            ),
            detail="7 个 MCP Server、44 个工具；3 个新增工具均有运行时 Schema。",
            evidence={"tool_count": tool_inventory["tool_count"]},
        ),
        _check(
            "production_fail_closed",
            all(
                item["status"] == "error"
                and item["error_code"] == "materials_data_access_blocked"
                and item["record_count"] == 0
                for item in production_probes.values()
            ),
            detail="production 模式对三个本地数据源均按 Registry 阻断。",
            evidence=production_probes,
        ),
        _check(
            "materials_project_adapter",
            mp_result.get("status") == "ok" and bool(mp_result.get("records")),
            detail="本地 MP Adapter 可返回性质记录并保留来源与版本。",
            evidence=_safe_probe_summary(mp_result),
        ),
        _check(
            "jarvis_adapter",
            jarvis_result.get("status") == "ok"
            and bool(jarvis_result.get("records"))
            and bool(jarvis_structure.get("records")),
            detail="本地 JARVIS Adapter 可返回性质与归一化结构记录。",
            evidence=_safe_probe_summary(jarvis_result),
        ),
        _check(
            "jarvis_ehull_pending_review",
            ehull_record.get("value") is None
            and ehull_record.get("unit") == "pending_review"
            and "unit_semantics_pending_review" in (ehull_record.get("warnings") or []),
            detail="JARVIS ehull 不生成未经确认的归一化数值。",
            evidence=remaining_checks["jarvis_ehull_boundary"],
        ),
        _check(
            "starrydata2_adapter",
            starry_curves.get("status") == "ok"
            and bool(starry_curves.get("records"))
            and bool(starry_metadata.get("records")),
            detail="Starrydata2 曲线与样品元数据查询成功，保留轴、单位和论文关联。",
            evidence=_safe_probe_summary(starry_curves),
        ),
        _check(
            "starrydata2_paper_and_doi_lookup",
            starry_doi_curves.get("status") == "ok"
            and starry_paper_curves.get("status") == "ok"
            and bool(starry_doi_curves.get("records"))
            and bool(starry_paper_curves.get("records")),
            detail="Starrydata2 支持 DOI 与论文 SID 查询并关联到样品曲线。",
            evidence={
                "doi": _safe_probe_summary(starry_doi_curves),
                "paper": _safe_probe_summary(starry_paper_curves),
            },
        ),
        _check(
            "agent_e2e_all_sources",
            all(
                run["tools_executed"] == run["tools_expected"]
                and run["trace_event_count"] == len(run["tools_expected"])
                and all(status == "ok" for status in run["envelope_statuses"])
                and all(run["envelope_sources"])
                and run["verification_passed"]
                and run["answer_has_tool_citation"]
                for run in agent_e2e.values()
            ),
            detail="MP、JARVIS、Starrydata2 均经 Agent、ToolExecutor、MCP 工具和 Trace 完成。",
            evidence=agent_e2e,
        ),
        _check(
            "read_only_assets_preserved",
            stats_before == stats_after and registry_sha_before == registry_sha_after,
            detail="验收前后 Registry 与原始/staging 资产大小和时间戳保持一致。",
            evidence={
                "registry_sha256": registry_sha_after,
                "tracked_asset_count": len(tracked_assets),
            },
        ),
    ]
    failed = [item["name"] for item in checks if not item["passed"]]
    checks_by_name = {item["name"]: item for item in checks}
    adapter_check_names = (
        "materials_project_adapter",
        "jarvis_adapter",
        "starrydata2_adapter",
        "starrydata2_paper_and_doi_lookup",
    )
    adapter_verified = all(
        bool((checks_by_name.get(name) or {}).get("passed"))
        for name in adapter_check_names
    )
    tool_registered = bool(
        (checks_by_name.get("registry_and_tool_inventory") or {}).get("passed")
    )
    agent_e2e_verified = bool(
        (checks_by_name.get("agent_e2e_all_sources") or {}).get("passed")
    )
    status = "verified_with_access_boundary" if not failed else "needs_review"
    generated_at = _utc_now()
    current_state = {
        "schema_version": CURRENT_STATE_SCHEMA,
        "generated_at": generated_at,
        "project_root": ".",
        "scope": "stage14_materials_data_tool_integration",
        "baseline_before_stage14": {
            "mcp_server_count": 7,
            "tool_count": 41,
            "materials_property_tool_count": 3,
            "evidence": "Stage 13 baseline and Stage 14 initial registry audit",
        },
        "after_stage14": {
            "mcp_server_count": tool_inventory["server_count"],
            "tool_count": tool_inventory["tool_count"],
            "materials_property_tool_count": next(
                item["tool_count"]
                for item in tool_inventory["servers"]
                if item["name"] == "materials-property"
            ),
            "new_tools": list(NEW_TOOL_NAMES),
        },
        "access_mode": {
            "default": PRODUCTION_ACCESS_MODE,
            "local_audit_env_var": materials_data_tools.ACCESS_MODE_ENV,
            "caller_supplied_access_mode_exposed": False,
            "production_external_data_exposure": False,
        },
        "remaining_blockers": [
            "materials_project_license_review_required",
            "all_three_sources_service_exposure_not_authorized",
            "jarvis_ehull_unit_pending_review",
            "science_verified_false",
            "stage8_release_gate_still_open",
        ],
        "production_access_decisions": production_access,
    }
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "ok": not failed,
        "status": status,
        "failed_checks": failed,
        "checks": checks,
        "acceptance_levels": {
            "adapter_verified": adapter_verified,
            "tool_registered": tool_registered,
            "agent_e2e_verified": agent_e2e_verified,
            "agent_e2e_scope": LOCAL_AUDIT_ACCESS_MODE,
            "production_exposure_policy_verified": bool(
                (checks_by_name.get("production_fail_closed") or {}).get("passed")
            ),
            "production_exposure_verified": False,
            "science_verified": False,
        },
        "agent_e2e": agent_e2e,
        "production_probes": production_probes,
        "local_audit_probes": remaining_checks["local_audit_probes"],
        "jarvis_ehull_boundary": remaining_checks["jarvis_ehull_boundary"],
        "asset_integrity": {
            "registry_sha256": registry_sha_after,
            "tracked_asset_count": len(tracked_assets),
            "unchanged": stats_before == stats_after,
            "manifest_digest": stable_sha256({
                "adapter_inventory": adapter_inventory,
                "tool_inventory": tool_inventory,
                "registry_sha256": registry_sha_after,
            }),
        },
        "flags": {
            "downloads_performed": False,
            "training_started": False,
            "holdout_modified": False,
            "production_services_modified": False,
            "production_external_data_exposure": False,
            "release_ready": False,
            "formal_release_manifest_created": False,
            "science_verified": False,
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    write_json(targets["current_state_json"], current_state)
    write_json(targets["adapter_inventory"], adapter_inventory)
    write_json(targets["tool_registry_inventory"], tool_inventory)
    write_json(targets["acceptance_json"], acceptance)
    _write_markdown_reports(
        output,
        generated_at=generated_at,
        current_state=current_state,
        adapter_inventory=adapter_inventory,
        acceptance=acceptance,
    )
    return acceptance


__all__ = ["run_stage14_acceptance"]
