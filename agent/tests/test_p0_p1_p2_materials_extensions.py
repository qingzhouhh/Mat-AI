from __future__ import annotations

import csv
import json
import math
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from agent import cif_library, recipe_extractor, review_store, worker
from agent.api import app
from agent.contracts import sha256_file
from agent.tool_contracts import wrap_tool_callable
from agent.xrd_phase_db import (
    BUNDLED_STRUCTURES_ROOT,
    load_phase_catalog,
    load_local_structure,
)
from mcp_servers import literature, materials_calc


ROOT = Path(__file__).resolve().parents[2]


def _csv_curve(path: Path, rows: list[list[float]], *, header: bool = True) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if header:
            writer.writerow(["x", "y"])
        writer.writerows(rows)
    return path


def _write_micrograph(path: Path) -> Path:
    image = np.full((180, 220), 225, dtype=np.uint8)
    cv2.rectangle(image, (25, 25), (75, 75), 25, 3)
    cv2.rectangle(image, (100, 35), (175, 105), 40, 3)
    cv2.circle(image, (125, 135), 22, 20, 3)
    assert cv2.imwrite(str(path), image)
    return path


def test_sem_without_scale_bar_keeps_complete_uncalibrated_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_micrograph(tmp_path / "sem.png")
    monkeypatch.setattr(materials_calc, "_scale_bar_ocr_payload", lambda **_: None)
    envelope = materials_calc.analyze_image(image_path=str(image_path), mode="particles")
    result = envelope["result"]
    for key in (
        "scale_bar_present",
        "scale_bar_text",
        "scale_bar_pixels",
        "scale_bar_value",
        "scale_bar_unit",
        "pixels_per_unit",
        "pixels_per_um",
        "physical_size_available",
        "calibration_status",
        "scale_bar_method",
        "physical_metrics",
        "mean_particle_size_um",
    ):
        assert key in result
    assert result["scale_bar_present"] is False
    assert result["physical_size_available"] is False
    assert result["calibration_status"] == "uncalibrated"
    assert result["mean_particle_size_um"] is None
    assert result["physical_metrics"] is None
    assert result["analysis_contract"]["status"] == "degraded"
    assert envelope["status"] == "degraded"


def test_sem_explicit_scale_bar_converts_pixels_to_micrometres(tmp_path: Path) -> None:
    image_path = _write_micrograph(tmp_path / "sem-calibrated.png")
    envelope = materials_calc.analyze_image(
        image_path=str(image_path),
        mode="particles",
        scale_bar_value=1.0,
        scale_bar_unit="um",
        scale_bar_pixels=100.0,
    )
    result = envelope["result"]
    assert result["scale_bar_present"] is True
    assert result["pixels_per_um"] == pytest.approx(100.0)
    assert result["physical_size_available"] is True
    assert result["mean_particle_size_um"] is not None
    assert result["analysis_contract"]["status"] == "ok"


def test_image_second_opinion_fields_are_exposed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_micrograph(tmp_path / "routing.png")
    monkeypatch.setattr(materials_calc, "_scale_bar_ocr_payload", lambda **_: None)
    result = materials_calc.detect_image_type(image_path=str(image_path))["result"]
    assert result["recommended_route"] in {"chart", "micrograph"}
    assert result["recommended_tool"] in {"extract_curves", "analyze_xrd_image", "analyze_image"}
    assert isinstance(result["classification_conflict"], bool)
    assert "second_opinion_class" in result


def test_review_store_accepts_and_lists_decisions(tmp_path: Path) -> None:
    db = tmp_path / "reviews.db"
    created = review_store.register_review(
        user_id="u1",
        job_id="job1",
        operation="tool.run",
        item_key="panel1",
        display_name="panel1",
        reasons=["degraded"],
        payload={"score": 0.51},
        db_path=db,
    )
    assert created["status"] == "pending"
    updated = review_store.decide_review(
        created["review_id"],
        decision="accept",
        reviewer="reviewer-a",
        notes="checked",
        corrections={"curve_count": 2},
        db_path=db,
    )
    assert updated is not None
    assert updated["status"] == "accepted"
    listed = review_store.list_reviews(status="accepted", db_path=db)
    assert listed["count"] == 1


def test_batch_resume_reuses_only_matching_ok_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload = tmp_path / "item.png"
    upload.write_bytes(b"same-input")
    digest = sha256_file(upload)
    previous_root = tmp_path / "job_prev" / "batch_delivery"
    previous_root.mkdir(parents=True)
    cached_result_file = tmp_path / "cached_result.json"
    cached_result_file.write_text(
        json.dumps({"result": {"status": "ok", "answer": "cached", "evidence": []}}),
        encoding="utf-8",
    )
    previous_state = {
        "schema_version": "materials-agent/batch-state/v1",
        "job_id": "job_prev",
        "items": [{
            "index": 1,
            "display_name": "item.png",
            "input_sha256": digest,
            "status": "ok",
            "result_file": str(cached_result_file),
        }],
    }
    (previous_root / "batch_state.json").write_text(
        json.dumps(previous_state), encoding="utf-8"
    )

    class FakeAgent:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, prompt, *, context=None, answer_mode=None):
            self.calls += 1
            return {"status": "ok", "answer": "executed", "evidence": []}

    fake_agent = FakeAgent()
    monkeypatch.setattr(worker, "get_job", lambda *args, **kwargs: {
        "job_id": "job_prev",
        "user_id": "batch-user",
        "operation": "agent.batch",
        "task_id": "task_prev",
        "request_id": "req_prev",
        "session_id": "session_prev",
    })
    monkeypatch.setattr(worker, "_output_dir", lambda job, name: tmp_path / job["job_id"] / name)
    monkeypatch.setattr(worker, "_input_path", lambda *args, **kwargs: upload)
    monkeypatch.setattr(worker, "set_job_progress", lambda *args, **kwargs: None)

    result = worker._agent_batch(
        {
            "message": "分析",
            "answer_mode": "deterministic",
            "resume_from_job_id": "job_prev",
            "items": [{"attachment_path": "item.png", "display_name": "item.png"}],
        },
        {
            "job_id": "job_new",
            "user_id": "batch-user",
            "request_id": "req_new",
            "session_id": "session_new",
            "workflow_id": "tech_new",
            "task_id": "task_new",
        },
        agent=fake_agent,
    )
    assert result["resumed_from_job_id"] == "job_prev"
    assert result["reused_items"] == 1
    assert result["executed_items"] == 0
    assert fake_agent.calls == 0
    assert result["items"][0]["reused"] is True


def _gaussian_curve(path: Path) -> Path:
    rows = []
    for index in range(701):
        x = 10.0 + index * 0.1
        y = 5.0 + 10.0 * math.exp(-0.5 * ((x - 30.0) / 0.4) ** 2)
        rows.append([x, y])
    return _csv_curve(path, rows)


def test_curve_analysis_attaches_xrd_contract_and_d_spacing(tmp_path: Path) -> None:
    curve = _gaussian_curve(tmp_path / "xrd.csv")
    envelope = materials_calc.analyze_curve_file(
        str(curve), task="peaks", analysis_type="XRD", prominence_fraction=0.05
    )
    result = envelope["result"]
    contract = result["analysis_contract"]
    assert contract["schema_version"] == "materials-analysis/v1"
    assert contract["analysis_type"] == "XRD"
    assert contract["status"] == "ok"
    assert any(metric["name"] == "peak_position" for metric in contract["metrics"])
    assert any(metric["name"] == "d_spacing" for metric in contract["metrics"])


def test_gcd_contract_rejects_missing_physical_inputs(tmp_path: Path) -> None:
    curve = _csv_curve(tmp_path / "gcd.csv", [[0, 3], [1, 3.5], [2, 4]])
    envelope = materials_calc.analyze_curve_file(str(curve), task="gcd_metrics")
    assert envelope["result"]["status"] == "insufficient_input"
    assert envelope["status"] == "needs_review"
    assert "current_a" in envelope["result"]["error"]


def test_gcd_metrics_computes_capacity_and_energy_with_explicit_units(tmp_path: Path) -> None:
    curve = _csv_curve(tmp_path / "gcd-full.csv", [[0, 3.0], [0.5, 3.5], [1.0, 4.0]])
    envelope = materials_calc.analyze_curve_file(
        str(curve),
        task="gcd_metrics",
        current_a=1.0,
        sample_mass_g=1.0,
        time_unit="h",
        voltage_unit="V",
    )
    result = envelope["result"]
    assert result["specific_capacity_mAh_g"] == pytest.approx(1000.0)
    assert result["energy_density_Wh_kg"] == pytest.approx(3500.0)
    names = {metric["name"] for metric in result["metrics"]}
    assert names == {"specific_capacity", "energy_density"}


def test_scherrer_applies_instrument_broadening_correction(tmp_path: Path) -> None:
    curve = _csv_curve(tmp_path / "peak.csv", [[10, 1], [20, 2], [30, 1]])
    result = materials_calc.analyze_curve_file(
        str(curve),
        task="scherrer_size",
        x_center=20.0,
        fwhm_deg=1.0,
        instrument_fwhm_deg=0.6,
        wavelength_A=1.5406,
        shape_factor_k=0.9,
    )["result"]
    assert result["fwhm_deg_observed"] == 1.0
    assert result["fwhm_deg_corrected"] == pytest.approx(0.8)
    assert result["wavelength_A"] == pytest.approx(1.5406)
    assert result["shape_factor_K"] == pytest.approx(0.9)


def test_raman_ratio_reports_mode_and_baseline(tmp_path: Path) -> None:
    rows = []
    for index in range(551):
        x = 1200.0 + index
        y = (
            5.0
            + 2.0 * math.exp(-0.5 * ((x - 1335.0) / 30.0) ** 2)
            + 1.0 * math.exp(-0.5 * ((x - 1580.0) / 30.0) ** 2)
        )
        rows.append([x, y])
    curve = _csv_curve(tmp_path / "raman.csv", rows)
    result = materials_calc.analyze_curve_file(
        str(curve),
        task="raman_id_ig_ratio",
        ratio_mode="area",
        baseline_method="linear_endpoints",
    )["result"]
    assert result["ratio_mode"] == "area"
    assert result["baseline_method"] == "linear_endpoints"
    assert result["id_ig_ratio"] > 0
    assert result["analysis_contract"]["analysis_type"] == "Raman"


def test_eis_metrics_are_explicitly_geometric_estimates(tmp_path: Path) -> None:
    curve = _csv_curve(
        tmp_path / "eis.csv",
        [[1, -2], [5, -1], [10, 1], [20, 5], [40, 8], [60, 2], [70, -2]],
    )
    result = materials_calc.analyze_curve_file(str(curve), task="eis_metrics")["result"]
    assert result["nyquist_geometry_only"] is True
    names = {metric["name"] for metric in result["metrics"]}
    assert {"Rs", "nyquist_x_at_max_abs_y", "Rct_geometric_estimate"} <= names
    assert any("等效电路" in warning for warning in result["warnings"])


def test_cif_upload_is_audited_and_only_approved_cif_is_used_by_xrd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library_root = tmp_path / "cif_library"
    monkeypatch.setenv("MATERIAL_AGENT_CIF_LIBRARY_ROOT", str(library_root))
    monkeypatch.setattr(
        cif_library,
        "register_review",
        lambda **kwargs: {"review_id": "rev_fake_cif"},
    )
    cif_bytes = (BUNDLED_STRUCTURES_ROOT / "cif/nacl_rock_salt.cif").read_bytes()
    uploaded = cif_library.ingest_cif_bytes(
        cif_bytes,
        original_filename="nacl.cif",
        user_id="cif-user",
        source="unit-test",
        license="CC0",
    )
    phase_id = uploaded["cif"]["phase_id"]
    assert uploaded["cif"]["status"] == "pending_review"
    assert not any(
        item.get("id") == phase_id
        for item in load_phase_catalog().get("phases", [])
    )
    duplicate = cif_library.ingest_cif_bytes(
        cif_bytes,
        original_filename="nacl-copy.cif",
        user_id="cif-user",
        source="unit-test",
        license="CC0",
    )
    assert duplicate["deduplicated"] is True
    approved = cif_library.review_cif_phase(
        phase_id,
        decision="accept",
        reviewer="reviewer-a",
        sync_review_record=False,
        is_admin=True,
    )
    assert approved is not None and approved["status"] == "approved"
    catalog = load_phase_catalog().get("phases", [])
    entry = next(item for item in catalog if item.get("id") == phase_id)
    structure, provenance = load_local_structure(entry)
    assert structure.composition.reduced_formula == "NaCl"
    assert provenance["cif_root"] == "cif_library"
    prediction = materials_calc.predict_xrd_peaks(
        formula="NaCl", phase=phase_id, max_two_theta=60
    )
    assert prediction["result"]["peaks"]


def test_cif_api_uploads_pending_then_approves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MATERIAL_AGENT_CIF_LIBRARY_ROOT", str(tmp_path / "cif-api"))
    monkeypatch.setattr(
        cif_library,
        "register_review",
        lambda **kwargs: {"review_id": "rev_api_cif"},
    )
    monkeypatch.setattr(cif_library, "decide_review", lambda *args, **kwargs: {})
    client = TestClient(app)
    cif_bytes = (BUNDLED_STRUCTURES_ROOT / "cif/si_diamond.cif").read_bytes()
    uploaded = client.post(
        "/v1/cif/upload",
        headers={"X-User-Id": "cif-api-user"},
        files={"file": ("si.cif", cif_bytes, "chemical/x-cif")},
        data={"source": "unit-test", "license": "CC0"},
    )
    assert uploaded.status_code == 200
    phase_id = uploaded.json()["cif"]["phase_id"]
    listed = client.get(
        "/v1/cif/library", headers={"X-User-Id": "cif-api-user"}
    )
    assert listed.status_code == 200
    assert listed.json()["count"] == 1
    reviewed = client.post(
        f"/v1/cif/{phase_id}/review",
        headers={"X-User-Id": "cif-api-user"},
        json={"decision": "accept", "reviewer": "api-reviewer"},
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["cif"]["status"] == "approved"


def test_pdf_recipe_extraction_produces_evidence_and_eln_preview(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = tmp_path / "recipe.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Experimental section", fontsize=14)
    page.insert_text(
        (72, 110),
        "LiCoO2 was synthesized from 2.0 g Li2CO3 and 1.0 g Co3O4 in 20 mL ethanol.",
        fontsize=11,
    )
    page.insert_text(
        (72, 135),
        "The mixture was ball-milled for 4 h, dried at 80 °C for 2 h, and annealed at 800 °C for 5 h in air.",
        fontsize=11,
    )
    document.set_metadata({"title": "Synthesis of LiCoO2"})
    document.save(pdf_path)
    document.close()

    draft = recipe_extractor.extract_recipe_from_pdf(str(pdf_path))
    assert draft["schema_version"] == "materials-agent/recipe-draft/v1"
    assert draft["sample"]["formula"] == "LiCoO2"
    assert draft["review_required"] is True
    precursor_names = [item["name"] for item in draft["recipe"]["precursors"]]
    assert precursor_names == ["Li2CO3", "Co3O4"]
    assert "ethanol" not in precursor_names
    assert draft["recipe"]["solvents"] == ["ethanol"]
    assert draft["recipe"]["solvent_details"][0]["amount"] == 20.0
    assert draft["recipe"]["solvent_details"][0]["unit"] == "mL"
    assert [item["formula"] for item in draft["sample"]["formula_candidates"]] == ["LiCoO2"]
    steps = {step["operation"]: step for step in draft["process"]["steps"]}
    assert steps["ball_milling"]["duration_min"] == 240.0
    assert steps["ball_milling"]["temperature_c"] is None
    assert steps["drying"]["temperature_c"] == 80.0
    assert steps["drying"]["duration_min"] == 120.0
    assert steps["annealing"]["temperature_c"] == 800.0
    assert steps["annealing"]["duration_min"] == 300.0
    assert steps["annealing"]["atmosphere"] == "air"
    assert draft["evidence"]
    preview = recipe_extractor.draft_to_eln_record(
        draft, project_id="proj", sample_id="sample"
    )
    assert preview["project_id"] == "proj"
    assert preview["recipe"] == draft["recipe"]
    assert preview["result"]["review_required"] is True
    validation = materials_calc.validate_recipe_record(preview)
    assert validation["result"]["valid"] is True
    assert validation["result"]["input_shape"] == "eln_preview"
    assert validation["result"]["warnings"] == []

    from mcp_servers import document_tool

    tool = wrap_tool_callable(
        document_tool.extract_pdf_recipe,
        name="extract_pdf_recipe",
    )
    envelope = tool(str(pdf_path), project_id="proj", sample_id="sample")
    assert envelope.status == "ok"
    assert envelope.source == "local_engine:pymupdf+rules+pymatgen"
    assert envelope.result["source"]["sha256"]
    assert envelope.result["eln_record_preview"]["project_id"] == "proj"


def test_online_literature_deduplicates_and_survives_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_provider(provider, query, limit, since_year, timeout, fetched_at):
        if provider == "crossref":
            raise TimeoutError("provider timeout")
        if provider == "openalex":
            return [{
                "source": "openalex",
                "source_id": "w1",
                "title": "A material paper",
                "doi": "10.1000/test",
                "url": "https://example.org/paper",
                "year": 2025,
                "published_at": "2025-01-01",
                "authors": ["A. Author"],
                "abstract": "test",
                "license": "CC0",
                "fetched_at": fetched_at,
                "corpus_mode": "online_open_sources",
                "freshness_verified": True,
            }]
        if provider == "arxiv":
            return [{
                "source": "arxiv",
                "source_id": "2501.00001",
                "title": "A material paper duplicate",
                "doi": "10.1000/TEST",
                "url": "https://arxiv.org/abs/2501.00001",
                "year": 2025,
                "published_at": "2025-01-01",
                "authors": [],
                "abstract": "duplicate",
                "license": None,
                "fetched_at": fetched_at,
                "corpus_mode": "online_open_sources",
                "freshness_verified": True,
            }]
        return [{
            "source": "europe_pmc",
            "source_id": "MED:1",
            "title": "Another paper",
            "doi": None,
            "url": "https://europepmc.org/article/MED/1",
            "year": 2024,
            "published_at": "2024-01-01",
            "authors": [],
            "abstract": None,
            "license": None,
            "fetched_at": fetched_at,
            "corpus_mode": "online_open_sources",
            "freshness_verified": True,
        }]

    monkeypatch.setattr(literature, "_online_provider_search", fake_provider)
    payload = literature.search_online_literature("LiCoO2", top_k=5)
    assert payload["status"] == "degraded"
    assert payload["meta"]["freshness_verified"] is True
    assert payload["providers"]["crossref"]["status"] == "error"
    assert len(payload["results"]) == 2
    assert payload["results"][0]["also_found_in"] == ["arxiv"]


def test_online_literature_all_providers_failed_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        literature,
        "_online_provider_search",
        lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("down")),
    )
    payload = literature.search_online_literature(
        "XRD", providers="openalex,crossref"
    )
    assert payload["status"] == "error"
    assert payload["meta"]["freshness_verified"] is False
    assert payload["error"] == "all_online_providers_failed"


def test_online_record_accepts_list_or_dict_license() -> None:
    record = literature._online_record(
        source="openalex",
        source_id="W1",
        title="Licensed work",
        license_value=[{"url": "https://license.example/cc-by"}],
        fetched_at="2026-12-15T00:00:00+00:00",
    )
    assert record["license"]
    empty = literature._online_record(
        source="openalex",
        source_id="W2",
        title="No license",
        license_value={},
        fetched_at="2026-12-15T00:00:00+00:00",
    )
    assert empty["license"] is None
