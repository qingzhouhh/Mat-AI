from __future__ import annotations

from unittest import mock

from agent.core import MaterialsAgent
from agent.xrd_phase_db import public_phase_catalog
from mcp_servers.materials_calc import predict_xrd_peaks


def test_sio2_requires_an_explicit_polymorph() -> None:
    result = predict_xrd_peaks("SIO2")
    assert result["status"] == "needs_review"
    assert result["result"]["resolution"] == "phase_selection_required"
    assert not result["result"].get("peaks")
    assert "alpha-quartz" in {
        item["phase"] for item in result["result"]["candidate_phases"]
    }


def test_alpha_quartz_uses_correct_crystal_cell_and_peaks() -> None:
    result = predict_xrd_peaks("SIO2", phase="alpha-quartz")
    assert result["status"] == "ok"
    data = result["result"]
    assert data["canonical_formula"] == "SiO2"
    assert data["phase"] == "alpha-quartz"
    parameters = data["structure_parameters"]
    assert parameters["space_group"] == "P3_221"
    assert parameters["space_group_number"] == 154
    assert parameters["lattice"]["a"] == 4.9134
    assert parameters["lattice"]["c"] == 5.4052
    assert data["provenance"]["cif_file"] == "cif/sio2_alpha_quartz.cif"
    assert data["provenance"]["sha256"]
    strongest = max(data["peaks"], key=lambda item: item["intensity"])
    assert strongest["two_theta"] == 26.66
    assert strongest["intensity"] == 100.0
    first = min(data["peaks"], key=lambda item: item["two_theta"])
    assert first["two_theta"] == 20.88


def test_unknown_formula_never_falls_back_to_nacl_placeholder() -> None:
    result = predict_xrd_peaks("LiCoO2")
    assert result["status"] == "needs_review"
    assert result["result"]["resolution"] == "unsupported_phase_library"
    assert not result["result"].get("peaks")


def test_agent_routes_text_xrd_without_llm() -> None:
    class _NoChat:
        timeout = 10

        def chat(self, *args, **kwargs):
            raise AssertionError("XRD phase calculation must not call the LLM")

    class _Trace:
        def new_trace_id(self):
            return "trace_xrd"

        def record(self, **kwargs):
            return None

    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()
    agent.register("predict_xrd_peaks", predict_xrd_peaks)

    selection = agent.run("输出SIO2的XRD", answer_mode="auto")
    assert "不能仅凭 SiO2 输出唯一" in selection["answer"]
    assert "未生成峰位" in selection["answer"]

    unsupported = agent.run(
        "模拟 Fe3O4（磁铁矿）的 XRD 图谱，并与实验谱对比",
        answer_mode="auto",
    )
    assert "本地物相库没有该化学式的已验证 CIF" in unsupported["answer"]
    assert "缺失的是当前已验证晶胞" in unsupported["answer"]
    assert "未包含实验谱文件或观测峰表" in unsupported["answer"]
    assert "未生成替代性峰位" in unsupported["answer"]

    quartz = agent.run(
        "输出SIO2 alpha-quartz的XRD",
        answer_mode="auto",
    )
    assert "alpha-quartz" in quartz["answer"]
    assert "26.66" in quartz["answer"]
    assert "a=4.9134 Å" in quartz["answer"]


def test_local_catalog_is_default_and_materials_project_is_opt_in() -> None:
    catalog = public_phase_catalog()
    assert catalog["default_source"] == "local"
    assert catalog["materials_project"]["network_used_by_default"] is False
    assert {
        item["phase"]
        for item in catalog["phases"]
        if item["available"]
    } == {"rock-salt", "diamond", "alpha-quartz"}

    with mock.patch.dict(
        "os.environ",
        {"MATERIALS_PROJECT_API_KEY": ""},
        clear=False,
    ):
        result = predict_xrd_peaks(
            "SiO2",
            source="materials_project",
            material_id="mp-22862",
        )
    assert result["status"] == "needs_review"
    assert result["result"]["resolution"] == (
        "materials_project_not_configured"
    )
    assert not result["result"].get("peaks")


def _discover_fe3o4_result(*, material_id: str = "mp-19306") -> dict:
    return {
        "tool": "discover_materials",
        "status": "ok",
        "source": "materials_project_rest_v2",
        "result": {
            "mode": "lookup",
            "criteria": {"target_type": "formula", "target": "Fe3O4"},
            "selection_rule": (
                "精确化学式匹配后按 energy_above_hull 升序；profile 使用第一条记录。"
            ),
            "profile": {
                "material_id": material_id,
                "formula": "Fe3O4",
                "energy_above_hull_eV_per_atom": 0.01305925,
            },
            "total_doc": 30,
            "returned": 10,
        },
    }


def _predict_fe3o4_result(
    *,
    material_id: str,
    source: str,
    formula: str,
    max_two_theta: int,
) -> dict:
    return {
        "tool": "predict_xrd_peaks",
        "status": "ok",
        "source": "local_engine:materials_project+pymatgen",
        "caveat": (
            "理想粉末衍射计算；Materials Project 为 DFT 弛豫结构快照，不是实验 CIF"
        ),
        "result": {
            "canonical_formula": formula,
            "phase": material_id,
            "structure_parameters": {
                "space_group": "Fd-3m",
                "lattice": {
                    "a": 8.396,
                    "b": 8.396,
                    "c": 8.396,
                },
                "volume_A3": 591.86,
                "density_g_cm3": 5.2,
            },
            "provenance": {
                "source": "materials_project_rest_v2",
                "requested_material_id": material_id,
                "source_id": material_id,
                "structure_type": "dft_relaxed",
            },
            "range_2theta_degree": [10.0, float(max_two_theta)],
            "peaks": [{"two_theta": 35.4, "intensity": 100.0}],
        },
    }


def test_agent_resolves_explicit_materials_project_formula_then_predicts_xrd() -> None:
    class _NoChat:
        timeout = 10

        def chat(self, *args, **kwargs):
            raise AssertionError("XRD Materials Project route must not call the LLM")

    class _Trace:
        def new_trace_id(self):
            return "trace_mp_xrd"

        def record(self, **kwargs):
            return None

    calls: list[tuple[str, dict]] = []
    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()

    def fake_discover(**kwargs):
        calls.append(("discover_materials", kwargs))
        return _discover_fe3o4_result()

    def fake_predict(**kwargs):
        calls.append(("predict_xrd_peaks", kwargs))
        return _predict_fe3o4_result(**kwargs)

    agent.register("discover_materials", fake_discover)
    agent.register("predict_xrd_peaks", fake_predict)
    result = agent.run(
        "模拟 Fe3O4 的 XRD，明确使用 Materials Project。",
        answer_mode="auto",
    )

    assert calls == [
        ("discover_materials", {"formula": "Fe3O4", "limit": 10}),
        ("predict_xrd_peaks", {
            "formula": "Fe3O4",
            "max_two_theta": 80,
            "source": "materials_project",
            "material_id": "mp-19306",
        }),
    ]
    assert [item["tool"] for item in result["evidence"]] == [
        "discover_materials",
        "predict_xrd_peaks",
    ]
    assert "选择依据" in result["answer"]
    assert "mp-19306" in result["answer"]
    assert "不是实验 CIF" in result["answer"]
    assert result["verification"]["passed"] is True


def test_agent_resolves_mp_id_only_before_xrd_prediction() -> None:
    class _NoChat:
        timeout = 10

        def chat(self, *args, **kwargs):
            raise AssertionError("XRD Materials Project route must not call the LLM")

    class _Trace:
        def new_trace_id(self):
            return "trace_mp_id_xrd"

        def record(self, **kwargs):
            return None

    calls: list[tuple[str, dict]] = []
    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()

    def fake_discover(**kwargs):
        calls.append(("discover_materials", kwargs))
        return _discover_fe3o4_result(material_id="mp-19306")

    def fake_predict(**kwargs):
        calls.append(("predict_xrd_peaks", kwargs))
        return _predict_fe3o4_result(**kwargs)

    agent.register("discover_materials", fake_discover)
    agent.register("predict_xrd_peaks", fake_predict)
    result = agent.run(
        "用 Materials Project 模拟 mp-19306 的 XRD",
        answer_mode="auto",
    )

    assert calls[0] == ("discover_materials", {"material_id": "mp-19306"})
    assert calls[1][0] == "predict_xrd_peaks"
    assert calls[1][1]["formula"] == "Fe3O4"
    assert calls[1][1]["material_id"] == "mp-19306"
    assert result["verification"]["passed"] is True


def test_materials_project_xrd_failure_does_not_fall_back_to_local() -> None:
    class _NoChat:
        timeout = 10

        def chat(self, *args, **kwargs):
            raise AssertionError("No model fallback is allowed")

    class _Trace:
        def new_trace_id(self):
            return "trace_mp_xrd_error"

        def record(self, **kwargs):
            return None

    prediction_calls: list[dict] = []
    agent = MaterialsAgent(_NoChat())
    agent.trace_store = _Trace()
    agent.register(
        "discover_materials",
        lambda **kwargs: {
            "status": "error",
            "source": "materials_project_rest_v2",
            "result": {"error": "materials_project_not_configured"},
            "error": {
                "code": "materials_project_not_configured",
                "detail": "未配置 MATERIALS_PROJECT_API_KEY",
            },
        },
    )
    agent.register(
        "predict_xrd_peaks",
        lambda **kwargs: prediction_calls.append(kwargs),
    )

    result = agent.run(
        "模拟 Fe3O4 的 XRD，明确使用 Materials Project。",
        answer_mode="auto",
    )
    assert prediction_calls == []
    assert [item["tool"] for item in result["evidence"]] == ["discover_materials"]
    assert "Materials Project 未配置 API Key" in result["answer"]
    assert "未生成峰位" in result["answer"]
    assert "也未回退到本地 CIF" in result["answer"]
    assert result["verification"]["passed"] is True
