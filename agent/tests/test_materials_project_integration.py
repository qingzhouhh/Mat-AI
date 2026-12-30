from __future__ import annotations

import json
from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

import agent.materials_project as mp
from agent.core import MaterialsAgent, _compact_structured_tool_result
from agent.materials_project_route import (
    format_materials_project_answer,
    plan_materials_project_request,
)
from agent.tool_registry import load_registry
from mcp_servers.property import (
    compare_materials,
    discover_materials,
)


class _Response:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return self._payload


class _NoChat:
    timeout = 10

    def chat(self, *args, **kwargs):
        raise AssertionError("deterministic Materials Project route must not call LLM")


class _Trace:
    def new_trace_id(self) -> str:
        return "trace_materials_project"

    def record(self, **kwargs) -> None:
        return None


def _row(material_id: str, formula: str, band_gap: float, hull: float) -> dict[str, Any]:
    structure = Structure(
        Lattice.cubic(5.0),
        ["Na", "Cl"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    return {
        "material_id": material_id,
        "formula_pretty": formula,
        "chemsys": "Cl-Na",
        "elements": ["Na", "Cl"],
        "nelements": 2,
        "nsites": 2,
        "volume": 125.0,
        "density": 2.16,
        "density_atomic": 1.2,
        "symmetry": {
            "crystal_system": "Cubic",
            "symbol": "Fm-3m",
            "number": 225,
        },
        "band_gap": band_gap,
        "energy_above_hull": hull,
        "formation_energy_per_atom": -1.23,
        "is_stable": hull == 0.0,
        "is_metal": False,
        "total_magnetization": 0.0,
        "ordering": "NM",
        "bulk_modulus": {"voigt": 70.0, "reuss": 68.0, "vrh": 69.0},
        "shear_modulus": {"voigt": 30.0, "reuss": 28.0, "vrh": 29.0},
        "deprecated": False,
        "theoretical": False,
        "structure": structure.as_dict(),
    }


def test_rest_query_normalizes_and_caches_without_exposing_key(monkeypatch) -> None:
    mp.clear_materials_project_cache()
    monkeypatch.setenv("MATERIALS_PROJECT_API_KEY", "unit-secret-key")
    calls: list[dict[str, Any]] = []

    def fake_get(url, *, headers, params, timeout):
        calls.append({"url": url, "headers": headers, "params": params, "timeout": timeout})
        return _Response({
            "data": [_row("mp-1020122", "MgS2O7", 5.5211, 0.0)],
            "meta": {
                "api_version": "0.88.4",
                "time_stamp": "2026-12-18T15:34:22Z",
                "total_doc": 1,
            },
        })

    monkeypatch.setattr("requests.get", fake_get)
    first = mp.query_materials_project(material_id="MP-1020122")
    second = mp.query_materials_project(material_id="mp-1020122")

    assert first["status"] == "ok"
    assert first["result"]["matches"][0]["formula"] == "MgS2O7"
    assert first["result"]["matches"][0]["band_gap_eV"] == 5.5211
    assert first["result"]["matches"][0]["crystal_system"] == "Cubic"
    assert first["result"]["cache_hit"] is False
    assert second["result"]["cache_hit"] is True
    assert len(calls) == 1
    assert calls[0]["headers"]["X-API-KEY"] == "unit-secret-key"
    assert calls[0]["params"]["id_format"] == "legacy"
    assert "unit-secret-key" not in json.dumps(first, ensure_ascii=False)


def test_rest_unauthorized_is_stable_and_secret_free(monkeypatch) -> None:
    mp.clear_materials_project_cache()
    monkeypatch.setenv("MATERIALS_PROJECT_API_KEY", "unit-secret-key")
    monkeypatch.setattr(
        "requests.get",
        lambda *args, **kwargs: _Response({"detail": "invalid API key"}, 401),
    )
    result = mp.query_materials_project(material_id="mp-1020122")
    assert result["status"] == "error"
    assert result["error"]["code"] == "materials_project_unauthorized"
    assert "unit-secret-key" not in json.dumps(result, ensure_ascii=False)


def test_screen_sends_structured_filters_and_returns_ranking(monkeypatch) -> None:
    mp.clear_materials_project_cache()
    monkeypatch.setenv("MATERIALS_PROJECT_API_KEY", "unit-secret-key")
    captured: dict[str, Any] = {}

    def fake_get(url, *, headers, params, timeout):
        captured.update(params)
        return _Response({
            "data": [
                _row("mp-1", "LiFeO2", 1.2, 0.01),
                _row("mp-2", "LiFeO2", 2.1, 0.0),
            ],
            "meta": {
                "api_version": "0.88.4",
                "time_stamp": "2026-12-18T15:34:22Z",
                "total_doc": 413,
            },
        })

    monkeypatch.setattr("requests.get", fake_get)
    result = mp.screen_materials_project(
        elements=["Li", "Fe", "O"],
        band_gap_min=1.0,
        band_gap_max=2.5,
        energy_above_hull_max=0.05,
        sort_by="energy_above_hull",
        limit=10,
    )
    assert result["status"] == "ok"
    assert result["result"]["total_doc"] == 413
    assert captured["elements"] == "Li,Fe,O"
    assert captured["band_gap_min"] == 1.0
    assert captured["band_gap_max"] == 2.5
    assert captured["energy_above_hull_max"] == 0.05
    assert captured["_sort_fields"] == "energy_above_hull"
    assert [item["material_id"] for item in result["result"]["matches"]] == [
        "mp-2", "mp-1"
    ]


def test_compare_materials_keeps_scientific_boundaries(monkeypatch) -> None:
    mp.clear_materials_project_cache()
    monkeypatch.setenv("MATERIALS_PROJECT_API_KEY", "unit-secret-key")

    def fake_get(url, *, headers, params, timeout):
        material_id = params["material_ids"]
        gap = 5.5211 if material_id == "mp-1020122" else 0.61
        return _Response({
            "data": [_row(material_id, "MgS2O7" if material_id == "mp-1020122" else "Si", gap, 0.0)],
            "meta": {
                "api_version": "0.88.4",
                "time_stamp": "2026-12-18T15:34:22Z",
                "total_doc": 1,
            },
        })

    monkeypatch.setattr("requests.get", fake_get)
    compared = mp.compare_materials_project(
        identifiers=["mp-1020122", "mp-149"],
        properties=["band_gap_eV", "energy_above_hull_eV_per_atom"],
    )
    assert compared["status"] == "ok"
    assert compared["result"]["found_count"] == 2


def test_compare_materials_registry_example_and_raw_aliases_work(
    monkeypatch,
) -> None:
    """Tool Lab 样例与 Materials Project 原始字段都必须走同一执行契约。"""
    mp.clear_materials_project_cache()
    monkeypatch.setenv("MATERIALS_PROJECT_API_KEY", "unit-secret-key")

    def fake_get(url, *, headers, params, timeout):
        material_id = params["material_ids"]
        gap = 5.5211 if material_id == "mp-1020122" else 0.61
        formula = "MgS2O7" if material_id == "mp-1020122" else "Si"
        return _Response({
            "data": [_row(material_id, formula, gap, 0.0)],
            "meta": {
                "api_version": "0.88.4",
                "time_stamp": "2026-12-18T15:34:22Z",
                "total_doc": 1,
            },
        })

    monkeypatch.setattr("requests.get", fake_get)
    registry = load_registry()
    compare_tool = next(
        tool
        for server in registry["servers"]
        for tool in server.get("tools", [])
        if tool["name"] == "compare_materials"
    )

    sample = mp.compare_materials_project(**compare_tool["example_args"])
    assert sample["status"] == "ok"
    assert sample["result"]["properties"] == [
        "band_gap_eV",
        "formation_energy_per_atom_eV",
    ]
    assert sample["result"]["rows"][0]["values"]["band_gap_eV"] == 5.5211
    assert sample["result"]["rows"][1]["values"][
        "formation_energy_per_atom_eV"
    ] == -1.23

    aliases = mp.compare_materials_project(
        identifiers=["mp-1020122", "mp-19017"],
        properties=[
            "band_gap",
            "formation_energy_per_atom",
            "symmetry",
        ],
    )
    assert aliases["status"] == "ok"
    assert aliases["result"]["properties"] == [
        "band_gap_eV",
        "formation_energy_per_atom_eV",
        "crystal_system",
        "space_group_symbol",
        "space_group_number",
    ]
    assert aliases["result"]["property_aliases"] == {
        "band_gap": ["band_gap_eV"],
        "formation_energy_per_atom": ["formation_energy_per_atom_eV"],
        "symmetry": [
            "crystal_system",
            "space_group_symbol",
            "space_group_number",
        ],
    }
    assert aliases["result"]["rows"][0]["values"]["space_group_symbol"] == "Fm-3m"


def test_materials_project_is_internal_provider_not_independent_mcp_server() -> None:
    registry = load_registry()
    servers = {server["name"]: server for server in registry["servers"]}

    assert len(servers) == 7
    assert "materials-project" not in servers
    assert all(int(server.get("port") or 0) != 8110 for server in servers.values())
    property_server = servers["materials-property"]
    assert property_server["port"] == 8107
    assert {
        tool["name"] for tool in property_server["tools"]
    } == {
        "predict_property",
        "discover_materials",
        "compare_materials",
        "query_materials_data",
        "query_jarvis_material",
        "query_starrydata2_curves",
    }
    # The REST provider owns bounded HTTP retries. Keeping the outer Agent
    # retry at one attempt prevents nested retry multiplication on timeouts.
    property_tools = {tool["name"]: tool for tool in property_server["tools"]}
    for name in ("discover_materials", "compare_materials"):
        assert int(property_tools[name]["max_attempts"]) == 1


def test_discover_materials_exposes_lookup_and_screen_contracts(monkeypatch) -> None:
    monkeypatch.setattr(mp, "query_materials_project", lambda **kwargs: {
        "status": "ok",
        "source": "materials_project_rest_v2",
        "result": {
            "source": "materials_project_rest_v2",
            "api_version": "0.88.4",
            "retrieved_at": "2026-12-18T15:34:22Z",
            "cache_hit": False,
            "query": {"material_id": "mp-1020122"},
            "total_doc": 1,
            "matches": [{
                "material_id": "mp-1020122",
                "formula": "MgS2O7",
                "band_gap_eV": 5.5211,
                "energy_above_hull_eV_per_atom": 0.0,
                "formation_energy_per_atom_eV": -2.1451,
                "is_stable": True,
            }],
            "units": {"band_gap_eV": "eV"},
        },
        "caveat": "DFT database only.",
    })

    lookup = discover_materials(material_id="mp-1020122")
    assert lookup["status"] == "ok"
    lookup_data = lookup["result"]
    assert lookup_data["mode"] == "lookup"
    assert lookup_data["profile"]["formula"] == "MgS2O7"
    assert lookup_data["criteria"] == {
        "target_type": "material_id",
        "target": "mp-1020122",
    }
    assert lookup_data["decision_summary"]["headline"].startswith("mp-1020122")
    assert lookup_data["provenance"]["source"] == "materials_project_rest_v2"

    conflict = discover_materials(material_id="mp-1020122", elements=["Li"])
    assert conflict["status"] == "error"
    assert conflict["error"]["code"] == "materials_query_mode_conflict"

    captured: dict[str, Any] = {}

    def fake_screen(**kwargs):
        captured.update(kwargs)
        return {
            "status": "ok",
            "source": "materials_project_rest_v2",
            "result": {
                "source": "materials_project_rest_v2",
                "api_version": "0.88.4",
                "retrieved_at": "2026-12-18T15:34:22Z",
                "cache_hit": False,
                "query": {"criteria": {
                    "elements": ["Li", "Fe", "O"],
                    "band_gap_max_eV": 2.5,
                    "is_stable": None,
                }},
                "total_doc": 12,
                "truncated": True,
                "sort_by": "energy_above_hull",
                "descending": False,
                "matches": [{
                    "material_id": "mp-2",
                    "formula": "LiFeO2",
                    "band_gap_eV": 1.2,
                    "energy_above_hull_eV_per_atom": 0.0,
                    "formation_energy_per_atom_eV": -1.8,
                    "is_stable": True,
                }],
                "units": {"band_gap_eV": "eV"},
            },
        }

    monkeypatch.setattr(mp, "screen_materials_project", fake_screen)
    screened = discover_materials(
        elements=["Li", "Fe", "O"],
        band_gap_max=2.5,
        limit=1,
    )
    screened_data = screened["result"]
    assert captured["elements"] == ["Li", "Fe", "O"]
    assert captured["band_gap_max"] == 2.5
    assert screened_data["mode"] == "screen"
    assert screened_data["profile"] is None
    assert screened_data["criteria"] == {
        "elements": ["Li", "Fe", "O"],
        "band_gap_max_eV": 2.5,
    }
    assert screened_data["candidates"][0]["material_id"] == "mp-2"
    assert screened_data["truncated"] is True
    assert "energy_above_hull" in screened_data["selection_rule"]


def test_discover_materials_rejects_concept_word_and_empty_query(monkeypatch) -> None:
    """mp-id 只是字段名，空查询也不能被当成全库筛选。"""
    calls: list[str] = []
    monkeypatch.setattr(
        mp,
        "query_materials_project",
        lambda **kwargs: calls.append("lookup") or {"status": "ok", "result": {}},
    )
    monkeypatch.setattr(
        mp,
        "screen_materials_project",
        lambda **kwargs: calls.append("screen") or {"status": "ok", "result": {}},
    )

    for payload in (
        discover_materials(),
        discover_materials(material_id="mp-id"),
        discover_materials(material_id="mp-ids"),
    ):
        assert payload["status"] == "error"
        assert payload["error"]["code"] == "materials_project_query_required"
    assert calls == []


def test_compare_materials_builds_deterministic_matrix_and_tradeoffs(monkeypatch) -> None:
    monkeypatch.setattr(mp, "compare_materials_project", lambda **kwargs: {
        "status": "ok",
        "source": "materials_project_rest_v2",
        "result": {
            "source": "materials_project_rest_v2",
            "api_version": "0.88.4",
            "retrieved_at": "2026-12-18T15:34:22Z",
            "cache_hit": False,
            "properties": ["formula", "band_gap_eV", "is_stable"],
            "units": {"band_gap_eV": "eV"},
            "rows": [
                {
                    "identifier": "mp-1",
                    "found": True,
                    "material_id": "mp-1",
                    "candidate_count": 1,
                    "selection_rule": None,
                    "values": {
                        "formula": "Si",
                        "band_gap_eV": 1.0,
                        "is_stable": True,
                    },
                },
                {
                    "identifier": "mp-2",
                    "found": True,
                    "material_id": "mp-2",
                    "candidate_count": 1,
                    "selection_rule": None,
                    "values": {
                        "formula": "MgS2O7",
                        "band_gap_eV": 3.0,
                        "is_stable": False,
                    },
                },
            ],
            "found_count": 2,
            "requested_count": 2,
        },
        "caveat": "Selection uses explicit IDs.",
    })

    compared = compare_materials(
        identifiers=["mp-1", "mp-2"],
        properties=["formula", "band_gap_eV", "is_stable"],
    )
    assert compared["status"] == "ok"
    data = compared["result"]
    assert len(data["matrix"]) == 2
    assert data["matrix"][1]["band_gap_eV"] == 3.0
    tradeoffs = {item["property"]: item for item in data["tradeoffs"]}
    assert tradeoffs["band_gap_eV"]["kind"] == "numeric"
    assert tradeoffs["band_gap_eV"]["min_material_ids"] == ["mp-1"]
    assert tradeoffs["band_gap_eV"]["max_material_ids"] == ["mp-2"]
    assert tradeoffs["band_gap_eV"]["spread"] == 2.0
    assert tradeoffs["is_stable"]["true_material_ids"] == ["mp-1"]
    assert tradeoffs["is_stable"]["false_material_ids"] == ["mp-2"]
    assert data["decision_summary"]["headline"] == "共请求 2 个材料，命中 2 个。"
    assert "不计算主观总分" in data["selection_rule"]


def test_compare_router_keeps_parenthetical_formula_as_annotation() -> None:
    plan = plan_materials_project_request(
        "对比 mp-19017（Fe2O3）和 mp-19770（Fe3O4）的带隙与 e_hull。"
    )
    assert plan is not None
    assert plan["tool"] == "compare_materials"
    assert plan["args"] == {
        "identifiers": ["mp-19017", "mp-19770"],
        "properties": [
            "band_gap_eV",
            "energy_above_hull_eV_per_atom",
        ],
    }
    assert [item["annotated_formula"] for item in plan["comparison_annotations"]] == [
        "Fe2O3",
        "Fe3O4",
    ]


def test_compare_formatter_reports_annotation_mismatch_without_duplicate_entity() -> None:
    plan = plan_materials_project_request(
        "对比 mp-19017（Fe2O3）和 mp-19770（Fe3O4）的带隙与 e_hull。"
    )
    envelope = {
        "status": "ok",
        "result": {
            "properties": ["band_gap_eV", "energy_above_hull_eV_per_atom"],
            "matrix": [
                {
                    "identifier": "mp-19017",
                    "found": True,
                    "material_id": "mp-19017",
                    "formula": "LiFePO4",
                    "band_gap_eV": 3.9,
                    "energy_above_hull_eV_per_atom": 0.0,
                },
                {
                    "identifier": "mp-19770",
                    "found": True,
                    "material_id": "mp-19770",
                    "formula": "Fe2O3",
                    "band_gap_eV": 0.0,
                    "energy_above_hull_eV_per_atom": 0.0,
                },
            ],
            "found_count": 2,
            "requested_count": 2,
            "tradeoffs": [],
            "provenance": {
                "source": "materials_project_rest_v2",
                "api_version": "0.88.4",
                "cache_hit": False,
            },
        },
    }
    answer = format_materials_project_answer(
        "compare_materials",
        envelope,
        comparison_annotations=plan["comparison_annotations"],
    )
    assert "mp-19017（LiFePO4）" in answer
    assert "mp-19770（Fe2O3）" in answer
    assert "mp-19017 的括号标注为 Fe2O3" in answer
    assert "mp-19770 的括号标注为 Fe3O4" in answer
    assert "括号内容未作为独立比较对象" in answer
    assert "（Fe3O4）" not in answer


@pytest.mark.parametrize(
    ("question", "tool", "expected_args"),
    [
        (
            "mp-1020122 的化学式、带隙、能量高于凸包（energy above hull）分别是多少？数据来自哪里？",
            "discover_materials",
            {"material_id": "mp-1020122"},
        ),
        (
            "找含 Li、Fe、O 且带隙在 1–2.5 eV、energy above hull < 0.05 eV/atom 的材料，列前 10 个",
            "discover_materials",
            {
                "elements": ["Li", "Fe", "O"],
                "band_gap_min": 1.0,
                "band_gap_max": 2.5,
                "energy_above_hull_max": 0.05,
                "limit": 10,
            },
        ),
        (
            "筛选化学体系为 Li-Fe-P-O、形成能在 -3 到 -1 eV/atom 之间的材料",
            "discover_materials",
            {
                "chemsys": "Li-Fe-P-O",
                "formation_energy_per_atom_min": -3.0,
                "formation_energy_per_atom_max": -1.0,
                "limit": 10,
            },
        ),
        (
            "查找化学体系：Li-Fe-P-O 且形成能在 -3 至 -1 eV/atom 的材料，列前 5 个",
            "discover_materials",
            {
                "chemsys": "Li-Fe-P-O",
                "formation_energy_per_atom_min": -3.0,
                "formation_energy_per_atom_max": -1.0,
                "limit": 5,
            },
        ),
        (
            "对比 mp-1020122 和 mp-149 的带隙、形成能和稳定性",
            "compare_materials",
            {"identifiers": ["mp-1020122", "mp-149"]},
        ),
    ],
)
def test_deterministic_router_covers_core_materials_project_intents(
    question: str,
    tool: str,
    expected_args: dict[str, Any],
) -> None:
    plan = plan_materials_project_request(question)
    assert plan is not None
    assert plan["tool"] == tool
    for key, value in expected_args.items():
        assert plan["args"][key] == value


def test_materials_project_system_scope_remains_chemsys_not_elements() -> None:
    plan = plan_materials_project_request(
        "筛选化学体系为 Li-Fe-P-O、形成能在 -3 到 -1 eV/atom 之间的材料"
    )
    assert plan is not None
    assert plan["args"]["chemsys"] == "Li-Fe-P-O"
    assert "elements" not in plan["args"]


@pytest.mark.parametrize(
    "question",
    [
        "在 TaS₂ 中考虑阴离子空位，应该选哪个元素？如果是阳离子空位呢？",
        "MgS₂O₇ 里的 S 是阳离子还是阴离子？如果某个平台把它标成阳离子，你会怎么处理？",
        "空位形成能为 7.48 eV 说明什么？这个空位容易自发形成吗？",
        "对比 H2O 和 CO2 的分子结构",
        "Materials Project 的 mp-id 是什么？",
        "Materials Project 里的 mp-id 格式和含义是什么？",
    ],
)
def test_materials_project_router_ignores_generic_chemistry_questions(
    question: str,
) -> None:
    assert plan_materials_project_request(question) is None


@pytest.mark.parametrize(
    "question",
    [
        "分析 mp-1020122 的空位缺陷候选",
        "分析 TaS2 的空位缺陷候选",
    ],
)
def test_materials_project_router_does_not_route_retired_vacancy_requests(
    question: str,
) -> None:
    assert plan_materials_project_request(question) is None


@pytest.mark.parametrize(
    "question",
    [
        "mp-19017的带隙",
        "mp-19017带隙是多少",
    ],
)
def test_materials_project_router_accepts_mp_id_adjacent_to_chinese(
    question: str,
) -> None:
    assert plan_materials_project_request(question) == {
        "tool": "discover_materials",
        "args": {"material_id": "mp-19017"},
    }


def test_compact_tool_evidence_preserves_nested_profile_scalars() -> None:
    result = {
        "verbose_metadata": ["metadata"] * 80,
        "profile": {
            "material_id": "mp-19017",
            "formula": "LiFePO4",
            "band_gap_eV": 3.9224,
            "energy_above_hull_eV_per_atom": 0.0,
        },
    }
    compact = json.loads(_compact_structured_tool_result(
        result,
        question="mp-19017的带隙",
        max_chars=500,
    ))
    assert compact["profile.band_gap_eV"] == 3.9224
    assert compact["profile.formula"] == "LiFePO4"


def test_final_answer_keeps_nested_mp_profile_in_model_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    agent.temperature = 0.2
    agent.think = False
    captured: dict[str, object] = {}

    def fake_chat(messages, **kwargs):
        captured["messages"] = messages
        return "LiFePO4 的带隙为 3.9224 eV。[来源: discover_materials]"

    monkeypatch.setattr(agent, "_chat_with_retry", fake_chat)
    evidence = [{
        "tool": "discover_materials",
        "result": {
            "status": "ok",
            "result": {
                "verbose_metadata": ["metadata"] * 80,
                "profile": {
                    "material_id": "mp-19017",
                    "formula": "LiFePO4",
                    "band_gap_eV": 3.9224,
                },
            },
        },
    }]
    agent._final_answer("mp-19017的带隙", evidence)
    user_prompt = captured["messages"][1]["content"]
    compact = json.loads(user_prompt.split("工具证据：\n", 1)[1])
    structured = json.loads(compact[0]["evidence"])
    assert structured["profile.band_gap_eV"] == 3.9224


def test_agent_routes_chinese_adjacent_mp_id_to_deterministic_lookup() -> None:
    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()
    calls: list[dict[str, Any]] = []

    def fake_discover(**kwargs):
        calls.append(kwargs)
        return {
            "status": "ok",
            "source": "materials_project_rest_v2",
            "result": {
                "mode": "lookup",
                "profile": {
                    "material_id": "mp-19017",
                    "formula": "LiFePO4",
                    "band_gap_eV": 3.9224,
                    "energy_above_hull_eV_per_atom": 0.0,
                    "formation_energy_per_atom_eV": -2.479896,
                    "is_stable": True,
                    "is_metal": False,
                    "crystal_system": "Orthorhombic",
                    "space_group_symbol": "Pnma",
                    "space_group_number": 62,
                    "density_g_cm3": 3.6831458,
                },
                "polymorphs": [],
                "provenance": {
                    "source": "materials_project_rest_v2",
                    "api_version": "test",
                    "cache_hit": False,
                },
            },
        }

    agent.register("discover_materials", fake_discover)
    result = agent.run("mp-19017的带隙", answer_mode="auto")
    assert calls == [{"material_id": "mp-19017"}]
    assert "3.9224 eV" in result["answer"]
    assert "[来源: discover_materials]" in result["answer"]
    assert result["evidence"][0]["tool"] == "discover_materials"


def test_agent_routes_mp_id_before_formula_parser_and_llm() -> None:
    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()

    def fake_discover(**kwargs):
        profile = {
            "material_id": "mp-1020122",
            "formula": "MgS2O7",
            "band_gap_eV": 5.5211,
            "energy_above_hull_eV_per_atom": 0.0,
            "formation_energy_per_atom_eV": -2.1451,
            "is_stable": True,
            "is_metal": False,
            "crystal_system": "Triclinic",
            "space_group_symbol": "P-1",
            "space_group_number": 2,
            "density_g_cm3": 2.4932,
        }
        return {
            "status": "ok",
            "source": "materials_project_rest_v2",
            "result": {
                "mode": "lookup",
                "criteria": {"target_type": "material_id", "target": "mp-1020122"},
                "profile": profile,
                "polymorphs": [],
                "candidates": [],
                "returned": 1,
                "total_doc": 1,
                "truncated": False,
                "selection_rule": "按 material_id 精确匹配。",
                "provenance": {
                    "source": "materials_project_rest_v2",
                    "api_version": "0.88.4",
                    "retrieved_at": "2026-12-18T15:34:22Z",
                    "cache_hit": False,
                },
                "source": "materials_project_rest_v2",
                "api_version": "0.88.4",
                "cache_hit": False,
            },
        }

    agent.register("discover_materials", fake_discover)
    result = agent.run(
        "mp-1020122 的化学式、带隙、能量高于凸包（energy above hull）分别是多少？数据来自哪里？",
        answer_mode="auto",
    )
    assert "mp-1020122" in result["answer"]
    assert "MgS2O7" in result["answer"]
    assert "5.5211 eV" in result["answer"]
    assert "[来源: discover_materials]" in result["answer"]
    assert result["evidence"][0]["tool"] == "discover_materials"
    assert result["verification"]["passed"] is True


def test_agent_routes_chemsys_screen_before_llm_planner() -> None:
    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()
    calls: list[dict[str, Any]] = []

    def fake_discover(**kwargs):
        calls.append(kwargs)
        return {
            "status": "ok",
            "source": "materials_project_rest_v2",
            "result": {
                "mode": "screen",
                "criteria": {
                    "chemsys": "Li-Fe-P-O",
                    "formation_energy_per_atom_min_eV": -3.0,
                    "formation_energy_per_atom_max_eV": -1.0,
                },
                "candidates": [{
                    "material_id": "mp-example",
                    "formula": "LiFePO4",
                    "band_gap_eV": 3.2,
                    "energy_above_hull_eV_per_atom": 0.0,
                    "formation_energy_per_atom_eV": -2.1,
                    "is_stable": True,
                }],
                "returned": 1,
                "total_doc": 1,
                "truncated": False,
                "sort_by": "energy_above_hull",
                "descending": False,
                "provenance": {
                    "source": "materials_project_rest_v2",
                    "api_version": "test",
                    "retrieved_at": "2026-12-24T00:00:00Z",
                    "cache_hit": False,
                },
            },
        }

    agent.register("discover_materials", fake_discover)
    result = agent.run(
        "筛选化学体系为 Li-Fe-P-O、形成能在 -3 到 -1 eV/atom 之间的材料",
        answer_mode="auto",
    )

    assert calls == [{
        "limit": 10,
        "sort_by": "energy_above_hull",
        "descending": False,
        "chemsys": "Li-Fe-P-O",
        "formation_energy_per_atom_min": -3.0,
        "formation_energy_per_atom_max": -1.0,
    }]
    assert "化学体系=Li-Fe-P-O" in result["answer"]
    assert "形成能 -3–-1 eV/atom" in result["answer"]
    assert result["evidence"][0]["tool"] == "discover_materials"
    assert result["verification"]["passed"] is True


def test_agent_routes_observed_xrd_peak_list_before_llm_planner() -> None:
    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()
    calls: list[dict[str, Any]] = []

    def fake_match(**kwargs):
        calls.append(kwargs)
        return {
            "status": "ok",
            "source": "cif_phase_db+pymatgen",
            "result": {
                "status": "ok",
                "observed_peaks": [
                    {"two_theta_deg": value}
                    for value in kwargs["observed_peaks"]
                ],
                "library_scope": {
                    "available_phase_count": 3,
                    "note": "本地小库",
                },
                "candidates": [{
                    "rank": 1,
                    "phase_id": "sio2-alpha-quartz",
                    "formula": "SiO2",
                    "phase": "alpha-quartz",
                    "candidate_label": "候选物相（需人工确认）",
                    "score": 0.845,
                    "matched_observed_count": 8,
                    "matched_strong_reference_count": 7,
                    "strong_reference_count": 8,
                }],
                "ambiguity_reason": None,
            },
        }

    agent.register("match_xrd_phases", fake_match)
    result = agent.run(
        "输入实测 2θ 峰位：20.8°, 26.6°, 36.5°, 39.5°, 40.3°, "
        "42.4°, 45.8°, 50.1°（Cu Kα），请筛查本地库中的候选物相。",
        answer_mode="auto",
    )
    assert calls == [{
        "observed_peaks": [20.8, 26.6, 36.5, 39.5, 40.3, 42.4, 45.8, 50.1],
    }]
    assert result["evidence"][0]["tool"] == "match_xrd_phases"
    assert "SiO2" in result["answer"]
    assert "不是最终物相鉴定" in result["answer"]
    assert result["verification"]["passed"] is True


class _RepeatedPlannerClient:
    backend = "test"
    model = "test"
    timeout = 10

    def __init__(self, repeated_tool: str = "demo_tool") -> None:
        self.planner_calls = 0
        self.answer_calls = 0
        self.repeated_tool = repeated_tool

    def chat(self, messages, **kwargs):
        if kwargs.get("json_mode"):
            self.planner_calls += 1
            return json.dumps({
                "thought": "调用工具",
                "tool": self.repeated_tool,
                "args": {"formula": "TaS2"},
            }, ensure_ascii=False)
        self.answer_calls += 1
        return "已完成示例回答。[来源: search_literature]"


class _MpIdConceptPlannerClient:
    backend = "test"
    model = "test"
    timeout = 10

    def __init__(self) -> None:
        self.planner_calls = 0
        self.answer_calls = 0

    def chat(self, messages, **kwargs):
        if kwargs.get("json_mode"):
            self.planner_calls += 1
            return json.dumps({
                "thought": "查一下数据库",
                "tool": "discover_materials",
                "args": {"material_id": "mp-id"},
            }, ensure_ascii=False)
        self.answer_calls += 1
        return "mp-id 是 Materials Project 给每个材料分配的唯一编号，不是 API Key。"


def test_mp_id_concept_question_answers_without_database_or_formula_parser() -> None:
    client = _MpIdConceptPlannerClient()
    agent = MaterialsAgent(client)
    agent.trace_store = _Trace()
    discover_calls = 0

    def _discover(**kwargs):
        nonlocal discover_calls
        discover_calls += 1
        return {"status": "ok", "result": {}}

    def _literature(query: str, top_k: int = 3):
        return {
            "results": [{
                "text": "Materials Project 使用 mp- 加数字作为材料编号。",
                "source": "local.md",
                "score": 1.0,
            }],
            "meta": {},
        }

    agent.register("discover_materials", _discover)
    agent.register("search_literature", _literature)
    result = agent.run("Materials Project 的 mp-id 格式", answer_mode="auto")

    assert discover_calls == 0
    assert client.planner_calls == 0
    assert "mp-id" in result["answer"]
    assert "mp- 加数字" in result["answer"]
    assert "API Key" in result["answer"]
    assert any(
        "mp-id 概念题" in str(item.get("thought", ""))
        for item in result["trace"]
    )
    # `id` 不能被化学式解析器拆成 I+D，伪装成材料配方。
    assert MaterialsAgent._formula_from_question(
        "Materials Project 的 mp-id 是什么？"
    ) is None


def test_repeated_planner_call_finishes_instead_of_spinning() -> None:
    client = _RepeatedPlannerClient(repeated_tool="demo_tool")
    agent = MaterialsAgent(client)
    agent.trace_store = _Trace()
    agent.max_iterations = 4
    demo_calls = 0

    def _demo(formula: str):
        nonlocal demo_calls
        demo_calls += 1
        return {"status": "ok", "result": {"formula": formula}}

    def _literature(query: str, top_k: int = 3):
        return {
            "results": [{
                "text": "示例证据。",
                "source": "local.md",
                "score": 1.0,
            }],
            "meta": {},
        }

    agent.register("demo_tool", _demo)
    agent.register("search_literature", _literature)
    result = agent.run("执行一次示例操作", answer_mode="auto")

    assert demo_calls == 1
    assert client.planner_calls == 2
    assert any(item.get("tool") == "skip" for item in result["trace"])
    assert not any(
        item.get("tool") == "demo_tool"
        and item.get("kind") != "tool_call"
        and item.get("step", 0) > 1
        for item in result["trace"]
    )
