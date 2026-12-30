from __future__ import annotations

import asyncio
import csv
import gzip
import json
from pathlib import Path

import pytest

from agent.core import MaterialsAgent
from agent.materials_data_route import plan_materials_data_request
from agent.request_router import route_request
from agent.tool_registry import (
    build_runtime_registry,
    load_tool_policies,
)
from materials_data_service.contracts import MaterialsDataError
from materials_data_service.stage14_acceptance import run_stage14_acceptance
from mcp_servers import materials_data_tools


class _NoChat:
    timeout = 10

    def chat(self, *args, **kwargs):
        raise AssertionError("deterministic materials-data route must not call an LLM")


class _Trace:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def new_trace_id(self) -> str:
        return "trace-stage14"

    def record(self, **kwargs) -> None:
        self.rows.append(kwargs)


def _write_gzip_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    registry_path = (
        root
        / "data"
        / "external"
        / "registry"
        / "stage9_2_3_external_dataset_registry.json"
    )
    registry = {
        "schema_version": "mat-ai/external-dataset-registry/v1",
        "registry_digest": "b" * 64,
        "records": [
            {
                "dataset_id": "materials_project",
                "registry_status": "raw_audited_license_pending",
                "license_status": "review_required",
                "license_verified": False,
                "service_exposure_allowed": False,
                "isolated_from_existing_splits": True,
                "local_raw_files_present": True,
                "local_raw_audit_report_path": "data/reports/stage9_2_3/mp.json",
                "version": "MP-test-v1",
            },
            {
                "dataset_id": "jarvis",
                "registry_status": "raw_audit_verified_not_staged",
                "license_status": "public_open",
                "license_verified": True,
                "service_exposure_allowed": False,
                "isolated_from_existing_splits": True,
                "local_raw_files_present": True,
                "local_raw_audit_report_path": "data/reports/stage9_2_3/jarvis.json",
                "version": "JARVIS-test-v1",
            },
            {
                "dataset_id": "starrydata2",
                "registry_status": "staged_isolated_subset",
                "license_status": "public_open",
                "license_verified": True,
                "service_exposure_allowed": False,
                "isolated_from_existing_splits": True,
                "staging_status": "verified",
                "version": "Starry-test-v1",
            },
        ],
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry), encoding="utf-8")

    mp_row = {
        "material_id": "mp-1",
        "formula_pretty": "LiFePO4",
        "band_gap": 3.2,
        "energy_above_hull": 0.0,
        "formation_energy_per_atom": -2.3,
        "density": 3.6,
        "volume": 290.0,
        "total_magnetization": 0.0,
        "num_sites": 24,
        "is_stable": True,
        "is_metal": False,
        "symmetry": {"crystal_system": "Orthorhombic", "symbol": "Pnma"},
        "structure": {"@class": "Structure", "lattice": {"a": 10.3}},
        "builder_meta": {"database_version": "2026.09.28"},
    }
    mp_path = (
        root
        / "data"
        / "external"
        / "raw"
        / "materials_project"
        / "expanded_20261225"
        / "summary"
        / "summary.jsonl"
    )
    mp_path.parent.mkdir(parents=True, exist_ok=True)
    mp_path.write_text(json.dumps(mp_row) + "\n", encoding="utf-8")

    jarvis_row = {
        "jid": "JVASP-100",
        "formula": "LiFePO4",
        "reference": "mp-1",
        "func": "OptB88vdW",
        "optb88vdw_bandgap": 3.1,
        "mbj_bandgap": 3.4,
        "formation_energy_peratom": -2.1,
        "density": 3.55,
        "ehull": "0.012",
        "nat": 24,
        "spg_number": "62",
        "spg_symbol": "Pnma",
        "crys": "orthorhombic",
        "dimensionality": "3D-bulk",
        "atoms": {
            "lattice_mat": [[10.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 5.0]],
            "coords": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "elements": ["Li", "Fe"],
            "abc": [10.0, 6.0, 5.0],
            "angles": [90.0, 90.0, 90.0],
            "cartesian": True,
        },
    }
    jarvis_path = (
        root
        / "data"
        / "external"
        / "raw"
        / "jarvis"
        / "energy_20261225"
        / "jdft_3d-12-12-2022.json.zip"
    )
    jarvis_path.parent.mkdir(parents=True, exist_ok=True)
    import zipfile

    with zipfile.ZipFile(jarvis_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "jdft_3d-12-12-2022.json",
            json.dumps([jarvis_row]),
        )

    staging = (
        root
        / "data"
        / "external"
        / "staging"
        / "stage9_2_2"
        / "starrydata2"
        / "data-20261224"
        / "BatteryMaterials"
    )
    _write_gzip_csv(
        staging / "BatteryMaterials_papers.csv.gz",
        ["SID", "DOI", "title", "container_title", "issued"],
        [{
            "SID": "42",
            "DOI": "10.1000/stage14",
            "title": "Stage14 curve paper",
            "container_title": "Test Journal",
            "issued": "2026",
        }],
    )
    _write_gzip_csv(
        staging / "BatteryMaterials_samples.csv.gz",
        [
            "sample_name",
            "sample_id",
            "composition",
            "composition_details",
            "SID",
            "DOI",
            "sample_info",
        ],
        [{
            "sample_name": "LiS-sample",
            "sample_id": "7",
            "composition": "Li|S",
            "composition_details": "fixture sample",
            "SID": "42",
            "DOI": "10.1000/stage14",
            "sample_info": json.dumps({"Cathode": {"category": "S|Sulfur"}}),
        }],
    )
    curve_fields = [
        "SID",
        "DOI",
        "composition",
        "sample_id",
        "figure_id",
        "figure_name",
        "prop_x",
        "prop_y",
        "unit_x",
        "unit_y",
        "x",
        "y",
    ]
    _write_gzip_csv(
        staging / "BatteryMaterials_curves.csv.gz",
        curve_fields,
        [{
            "SID": "42",
            "DOI": "10.1000/stage14",
            "composition": "Li|S",
            "sample_id": "7",
            "figure_id": "3",
            "figure_name": "rate",
            "prop_x": "C rate",
            "prop_y": "Discharge capacity",
            "unit_x": "-",
            "unit_y": "A*s/kg",
            "x": "[0.2, 0.5, 1.0]",
            "y": "[900, 820, 700]",
        }],
    )
    (staging / "staging_manifest.json").write_text(
        json.dumps({
            "schema_version": "mat-ai/stage9.2.2-starrydata-staging-manifest/v1",
            "dataset_id": "starrydata2",
        }),
        encoding="utf-8",
    )
    return root


@pytest.fixture
def local_data(monkeypatch, tmp_path: Path):
    root = _build_fixture(tmp_path)
    monkeypatch.setattr(materials_data_tools, "ROOT", root)
    monkeypatch.setenv("MATERIALS_DATA_ACCESS_MODE", "local_audit")
    materials_data_tools.clear_materials_data_service_cache()
    yield root
    materials_data_tools.clear_materials_data_service_cache()


def test_stage14_registers_three_data_tools_in_existing_property_server() -> None:
    runtime = asyncio.run(build_runtime_registry(use_cache=False))
    server = next(
        item for item in runtime["servers"] if item["name"] == "materials-property"
    )
    tools = {item["name"]: item for item in server["tools"]}
    assert {
        "query_materials_data",
        "query_jarvis_material",
        "query_starrydata2_curves",
    }.issubset(tools)
    assert len(runtime["servers"]) == 7
    assert sum(len(item["tools"]) for item in runtime["servers"]) == 44
    assert tools["query_materials_data"]["policy"]["max_attempts"] == 1
    assert tools["query_jarvis_material"]["input_schema"]["properties"]["identifier"]
    assert "material" in tools["query_starrydata2_curves"]["input_schema"]["properties"]


def test_production_mode_fails_closed_for_all_three_sources(
    monkeypatch,
    tmp_path: Path,
) -> None:
    root = _build_fixture(tmp_path)
    monkeypatch.setattr(materials_data_tools, "ROOT", root)
    monkeypatch.setenv("MATERIALS_DATA_ACCESS_MODE", "production")
    materials_data_tools.clear_materials_data_service_cache()
    try:
        results = [
            materials_data_tools.query_materials_data("mp-1"),
            materials_data_tools.query_jarvis_material("JVASP-100"),
            materials_data_tools.query_starrydata2_curves(material="Li|S"),
        ]
    finally:
        materials_data_tools.clear_materials_data_service_cache()
    for result in results:
        assert result["status"] == "error"
        assert result["error_code"] == "materials_data_access_blocked"
        assert result["service_status"] == "blocked_by_access_policy"
        assert result["records"] == []
        assert result["provenance"]["external_data_exposed_as_production"] is False


def test_local_audit_service_queries_real_adapter_records(local_data: Path) -> None:
    mp = materials_data_tools.query_materials_data(
        "mp-1",
        operation="get_material_properties",
        sources=["materials_project"],
        properties=["band_gap", "density"],
    )
    assert mp["status"] == "ok"
    assert {item["property"]: item["value"] for item in mp["records"]} == {
        "band_gap": 3.2,
        "density": 3.6,
    }
    assert mp["review_required"] is True
    assert "local_audit_only" in " ".join(mp["warnings"])

    jarvis = materials_data_tools.query_jarvis_material(
        "JVASP-100",
        properties=["optb88vdw_bandgap", "ehull"],
    )
    by_property = {item["property"]: item for item in jarvis["records"]}
    assert by_property["optb88vdw_bandgap"]["value"] == 3.1
    assert by_property["optb88vdw_bandgap"]["unit"] == "eV"
    assert by_property["ehull"]["value"] is None
    assert by_property["ehull"]["unit"] == "pending_review"
    assert "unit_semantics_pending_review" in by_property["ehull"]["warnings"]

    structure = materials_data_tools.query_materials_data(
        "JVASP-100",
        operation="get_crystal_structure",
        source="jarvis",
    )
    assert structure["status"] == "ok"
    assert structure["records"][0]["structure"]["coordinate_unit"] == "angstrom"
    assert str(local_data) not in json.dumps(mp, ensure_ascii=False)


def test_starrydata2_curves_resolve_material_paper_and_doi(local_data: Path) -> None:
    by_material = materials_data_tools.query_starrydata2_curves(
        material="Li|S",
        property_name="Discharge capacity",
        limit=1,
    )
    by_paper = materials_data_tools.query_starrydata2_curves(paper="42", limit=1)
    by_doi = materials_data_tools.query_starrydata2_curves(
        doi="10.1000/stage14",
        limit=1,
    )
    for result in (by_material, by_paper, by_doi):
        assert result["status"] == "ok"
        record = result["records"][0]
        assert record["material_id"] == "42:7"
        assert record["details"]["axes"]["y"]["values"] == [900, 820, 700]
        assert record["details"]["paper"]["DOI"] == "10.1000/stage14"
        assert record["unit"] == "A*s/kg"


def test_invalid_requests_are_structured_and_do_not_leak_paths(local_data: Path) -> None:
    with pytest.raises(MaterialsDataError) as caught:
        materials_data_tools._service().query_material(" ")
    assert caught.value.code == "invalid_material_query"

    amb = materials_data_tools.query_starrydata2_curves(
        material="Li|S",
        doi="10.1000/stage14",
    )
    assert amb["status"] == "error"
    assert amb["error_code"] == "ambiguous_starrydata2_query"
    assert str(local_data) not in json.dumps(amb, ensure_ascii=False)


def test_agent_jarvis_e2e_uses_route_registry_executor_adapter_and_trace(
    local_data: Path,
) -> None:
    agent = MaterialsAgent(_NoChat())
    trace = _Trace()
    agent.trace_store = trace
    agent.register(
        "query_jarvis_material",
        materials_data_tools.query_jarvis_material,
        policy=load_tool_policies()["query_jarvis_material"],
    )
    result = agent.run("查询 JARVIS 中 JVASP-100 的带隙和密度")

    assert [item["tool"] for item in result["evidence"]] == ["query_jarvis_material"]
    envelope = result["evidence"][0]["result"]
    assert envelope["status"] == "ok"
    assert envelope["source"] == "materials-data-service"
    assert envelope["review_required"] is True
    assert "JVASP-100" in result["answer"]
    assert "3.1 eV" in result["answer"]
    assert "3.55 g/cm^3" in result["answer"]
    assert "local_audit" in result["answer"]
    assert result["verification"]["passed"] is True
    assert len(trace.rows) == 1
    assert trace.rows[0]["tool_name"] == "query_jarvis_material"
    assert trace.rows[0]["status"] == "ok"
    assert trace.rows[0]["max_attempts"] == 1


def test_agent_starry_curve_answer_preserves_axes_units_and_provenance(
    local_data: Path,
) -> None:
    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()
    agent.register(
        "query_starrydata2_curves",
        materials_data_tools.query_starrydata2_curves,
    )
    result = agent.run(
        "查询 Starrydata2 中 Li|S 的放电容量曲线，返回 1 条"
    )

    assert [item["tool"] for item in result["evidence"]] == [
        "query_starrydata2_curves"
    ]
    assert "点数=3" in result["answer"]
    assert "x=C rate" in result["answer"]
    assert "y=Discharge capacity (A*s/kg)" in result["answer"]
    assert "10.1000/stage14" in result["answer"]
    assert "未自动做单位转换" in result["answer"]
    assert result["verification"]["passed"] is True


def test_agent_cross_source_metadata_query_and_cpu_queue_plan(
    local_data: Path,
) -> None:
    question = "跨 MP/JARVIS 查询 LiFePO4"
    route = route_request(question)
    assert route["route"] == "structured_materials_data"
    assert route["resource_class"] == "cpu"
    assert route["requires_model"] is False
    assert route["planned_tool"] == "query_materials_data"
    plan = plan_materials_data_request(question)
    assert plan is not None
    assert plan["args"]["sources"] == ["materials_project", "jarvis"]

    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()
    agent.register(
        "query_materials_data",
        materials_data_tools.query_materials_data,
    )
    result = agent.run(question)
    assert [item["tool"] for item in result["evidence"]] == ["query_materials_data"]
    assert "materials_project" in result["answer"]
    assert "jarvis" in result["answer"]
    assert "mp-1" in result["answer"]
    assert "JVASP-100" in result["answer"]


def test_agent_production_block_never_falls_back_to_online_or_model(
    monkeypatch,
    tmp_path: Path,
) -> None:
    root = _build_fixture(tmp_path)
    monkeypatch.setattr(materials_data_tools, "ROOT", root)
    monkeypatch.setenv("MATERIALS_DATA_ACCESS_MODE", "production")
    materials_data_tools.clear_materials_data_service_cache()
    online_calls: list[dict] = []
    agent = MaterialsAgent(_NoChat())
    trace = _Trace()
    agent.trace_store = trace
    agent.register(
        "query_jarvis_material",
        materials_data_tools.query_jarvis_material,
    )

    def fake_online(**kwargs):
        online_calls.append(kwargs)
        raise AssertionError("online MP fallback must not be called")

    agent.register("discover_materials", fake_online)
    try:
        result = agent.run("查询 JARVIS 中 JVASP-100 的带隙")
    finally:
        materials_data_tools.clear_materials_data_service_cache()

    assert online_calls == []
    assert [item["tool"] for item in result["evidence"]] == ["query_jarvis_material"]
    assert result["evidence"][0]["result"]["status"] == "error"
    assert "共享 Registry 策略拒绝" in result["answer"]
    assert "未静默回退" in result["answer"]
    assert len(trace.rows) == 1


def test_data_route_does_not_hijack_plain_online_mp_or_concept_questions() -> None:
    assert plan_materials_data_request("mp-149的带隙") is None
    assert plan_materials_data_request("什么是 JARVIS？") is None
    assert route_request("mp-149的带隙")["route"] == "structured_materials_project"


def test_stage14_acceptance_writes_reports_without_enabling_production(
    local_data: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "stage14-reports"
    report = run_stage14_acceptance(local_data, output_dir=output)

    assert report["ok"] is True
    assert report["status"] == "verified_with_access_boundary"
    assert report["failed_checks"] == []
    assert report["acceptance_levels"]["production_exposure_verified"] is False
    assert report["acceptance_levels"]["science_verified"] is False
    assert report["flags"]["release_ready"] is False
    assert all(
        item["tools_executed"] == item["tools_expected"]
        and item["verification_passed"] is True
        for item in report["agent_e2e"].values()
    )
    assert {
        path.name for path in output.iterdir()
    } == {
        "stage14_acceptance.json",
        "stage14_acceptance.md",
        "stage14_adapter_inventory.json",
        "stage14_current_state_audit.json",
        "stage14_current_state_audit.md",
        "stage14_tool_registry_inventory.json",
    }
