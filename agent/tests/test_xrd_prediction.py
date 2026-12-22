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
