from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.chart_analyzer import analyze_chart
from agent.materials_metrics import build_sem_contract, contract_from_curve_result
from agent.review_store import (
    list_reviews,
    register_from_worker_result,
)
from agent.research_readiness import (
    SCHEMA_VERSION,
    assess_analysis_contract,
    assess_extraction_result,
    summarize_readiness,
)
from mcp_servers import materials_calc


def _readiness_curve_data(**overrides):
    data = {
        "status": "ok",
        "coordinate_space": "x_real_y_pixel",
        "n_curves": 1,
        "curves": [{
            "label": "sample",
            "coordinate_space": "x_real_y_pixel",
            "x_real_y_pixel_points": [[20.0, 45.0], [30.0, 20.0]],
        }],
        "calibration": {
            "coordinate_space": "x_real_y_pixel",
            "x_axis_calibrated": True,
            "y_axis_calibrated": False,
            "x_quality": {"calibrated": True, "confidence": 0.92},
        },
        "semantic_context": {
            "technique": "XRD",
            "axis_unit": "degree",
            "series_label_confidence": 0.91,
        },
        "review_required": False,
        "review_reasons": [],
    }
    data.update(overrides)
    return data


def test_calibrated_extraction_is_usable_with_explicit_limits() -> None:
    readiness = assess_extraction_result(_readiness_curve_data())

    assert readiness["schema_version"] == SCHEMA_VERSION
    assert readiness["level"] == "usable_with_limits"
    assert readiness["confidence_model"] == (
        "rule_based_triage_not_calibrated_probability"
    )
    assert any("2θ" in item for item in readiness["can_use_for"])
    assert any("定相" in item for item in readiness["do_not_use_for"])
    assert readiness["evidence"]["x_axis_calibrated"] is True
    assert readiness["evidence"]["y_axis_calibrated"] is False


def test_xps_survey_summary_does_not_overclaim_quantitative_use() -> None:
    readiness = assess_extraction_result(_readiness_curve_data(
        semantic_context={
            "technique": "XPS",
            "figure_kind": "xps_survey",
            "axis_unit": "eV",
            "series_label_confidence": 0.91,
        },
    ))

    assert readiness["level"] == "usable_with_limits"
    assert readiness["family"] == "XPS"
    assert "元素初筛" in readiness["summary"]
    assert "不能据此判断" in readiness["summary"]
    assert "候选定量分析" not in readiness["summary"]
    assert readiness["evidence"]["figure_kind"] == "xps_survey"


@pytest.mark.parametrize("coordinate_space", ["pixel", "normalized_manual"])
def test_uncalibrated_extraction_is_trend_only(coordinate_space: str) -> None:
    data = _readiness_curve_data(
        coordinate_space=coordinate_space,
        calibration={"coordinate_space": coordinate_space},
    )

    readiness = assess_extraction_result(data)

    assert readiness["level"] == "trend_only"
    assert readiness["can_use_for"] == ["曲线形状、峰数量级位置和相对趋势"]
    assert any("真实物理单位" in item for item in readiness["do_not_use_for"])
    assert any("横轴" in item for item in readiness["next_actions"])


def test_missing_curves_and_tool_errors_are_insufficient_input() -> None:
    no_curves = _readiness_curve_data(n_curves=0, curves=[])
    error = _readiness_curve_data(status="error", error="curve tracer failed")

    assert assess_extraction_result(no_curves)["level"] == "insufficient_input"
    assert assess_extraction_result(error)["level"] == "insufficient_input"


@pytest.mark.parametrize(
    ("overrides", "expected_issue"),
    [
        ({"review_required": True}, None),
        (
            {"review_reasons": ["xps_spin_orbit_order_conflict"]},
            "xps_spin_orbit_order_conflict",
        ),
        ({"analysis_contract": {"passed": False}}, "analysis_contract_failed"),
        (
            {
                "semantic_context": {
                    "technique": "XRD",
                    "series_labels": ["A", "B"],
                    "series_label_confidence": 0.31,
                }
            },
            "low_label_binding_confidence",
        ),
    ],
)
def test_review_conflicts_never_get_usable_label(
    overrides: dict,
    expected_issue: str | None,
) -> None:
    readiness = assess_extraction_result(_readiness_curve_data(**overrides))

    assert readiness["level"] == "needs_review"
    if expected_issue:
        assert expected_issue in {
            item["code"] for item in readiness["issues"]
        }


def test_analysis_contract_distinguishes_trend_review_and_sufficient() -> None:
    base = {
        "schema_version": "materials-analysis/v1",
        "analysis_type": "XRD",
        "status": "ok",
        "metrics": [{"name": "peak_position", "value": 30.0, "unit": "degree"}],
        "warnings": [],
        "review_required": False,
        "provenance": {
            "coordinate_space": "x_real_y_pixel",
            "x_calibrated": True,
            "y_calibrated": False,
        },
    }

    usable = assess_analysis_contract(base)
    trend = assess_analysis_contract({
        **base,
        "status": "degraded",
        "review_required": True,
        "provenance": {
            "coordinate_space": "pixel",
            "x_calibrated": False,
            "y_calibrated": False,
        },
    })
    review = assess_analysis_contract({
        **base,
        "status": "degraded",
        "review_required": True,
    })
    insufficient = assess_analysis_contract({
        **base,
        "status": "insufficient_input",
        "metrics": [],
        "review_required": True,
    })

    assert usable["level"] == "usable_with_limits"
    assert trend["level"] == "trend_only"
    assert review["level"] == "needs_review"
    assert insufficient["level"] == "insufficient_input"


def test_sem_contract_requires_reliable_scale_for_physical_dimensions() -> None:
    uncalibrated = build_sem_contract(
        result={
            "particle_count": 18,
            "image_size_px": [640, 480],
            "physical_size_available": False,
        },
        source_file="sem.png",
        caveat="scale bar missing",
    )
    calibrated = build_sem_contract(
        result={
            "particle_count": 18,
            "image_size_px": [640, 480],
            "scale_bar_present": True,
            "scale_bar_pixels": 100.0,
            "scale_bar_value": 1.0,
            "scale_bar_unit": "um",
            "pixels_per_um": 100.0,
            "physical_size_available": True,
            "mean_particle_size_um": 0.42,
        },
        source_file="sem.png",
        caveat="scale bar detected",
    )

    assert uncalibrated["research_readiness"]["level"] == "trend_only"
    assert calibrated["research_readiness"]["level"] == "usable_with_limits"


@pytest.mark.parametrize(
    ("physical", "expected_level"),
    [(False, "trend_only"), (True, "usable_with_limits")],
)
def test_chart_analyzer_preserves_sem_contract_readiness(
    physical: bool,
    expected_level: str,
) -> None:
    result = {
        "particle_count": 18,
        "image_size_px": [640, 480],
        "scale_bar_present": physical,
        "physical_size_available": physical,
        "pixels_per_um": 100.0 if physical else None,
        "mean_particle_size_um": 0.42 if physical else None,
    }
    contract = build_sem_contract(
        result=result,
        source_file="sem.png",
        caveat="SEM measurement",
    )
    chart = analyze_chart({
        **result,
        "analysis_contract": contract,
        "research_readiness": contract["research_readiness"],
    })

    assert chart["chart_family"] == "SEM"
    assert chart["research_readiness"]["level"] == expected_level


def test_chart_and_curve_contracts_propagate_canvas_readiness() -> None:
    chart = analyze_chart(_readiness_curve_data(), "分析一下这个图")
    contract = contract_from_curve_result(
        task="peaks",
        params={"analysis_type": "XRD", "wavelength_A": 1.5406},
        raw_result={"peaks": [{"x": 30.0, "prominence": 0.5}]},
        coordinate_space="x_real_y_pixel",
    )

    assert chart["research_readiness"]["level"] == "usable_with_limits"
    assert contract["research_readiness"]["level"] == "usable_with_limits"
    assert contract["research_readiness"]["family"] == "XRD"
    assert contract["units"]["x"] == "degree"
    assert any(metric["name"] == "d_spacing" for metric in contract["metrics"])


def test_materials_calc_envelope_exposes_research_readiness(tmp_path: Path) -> None:
    curve = tmp_path / "xrd.csv"
    curve.write_text(
        "x,y\n"
        "20,1\n25,1\n30,12\n35,1\n40,1\n",
        encoding="utf-8",
    )

    envelope = materials_calc.analyze_curve_file(
        str(curve),
        task="peaks",
        analysis_type="XRD",
        prominence_fraction=0.1,
    )

    readiness = envelope["result"]["research_readiness"]
    assert readiness["level"] == "usable_with_limits"
    assert readiness["family"] == "XRD"


def test_rejected_calculation_keeps_source_coordinate_space(tmp_path: Path) -> None:
    curve = tmp_path / "partial.json"
    curve.write_text(
        json.dumps({
            "curves": [{
                "label": "sample",
                "coordinate_space": "x_real_y_pixel",
                "x_real_y_pixel_points": [
                    [0.0, 100.0],
                    [1.0, 80.0],
                    [2.0, 60.0],
                ],
            }],
        }),
        encoding="utf-8",
    )

    envelope = materials_calc.analyze_curve_file(
        str(curve),
        task="gcd_metrics",
        analysis_type="GCD",
    )
    readiness = envelope["result"]["research_readiness"]

    assert envelope["result"]["coordinate_space"] == "x_real_y_pixel"
    assert readiness["level"] == "insufficient_input"
    assert readiness["evidence"]["coordinate_space"] == "x_real_y_pixel"


def test_needs_review_readiness_registers_worker_review(tmp_path: Path) -> None:
    database = tmp_path / "reviews.db"
    result = {
        "status": "ok",
        "review_required": False,
        "research_readiness": assess_extraction_result(
            _readiness_curve_data(review_required=True)
        ),
    }
    job = {
        "job_id": "job-readiness",
        "user_id": "researcher",
        "operation": "agent.chat",
    }

    registered = register_from_worker_result(result, job, db_path=database)
    queue = list_reviews(user_id="researcher", db_path=database)

    assert len(registered) == 1
    assert "research_readiness_needs_review" in registered[0]["reasons"]
    assert queue["count"] == 1
    assert queue["items"][0]["scope"] == "job"


def test_batch_readiness_registers_one_review_per_item(tmp_path: Path) -> None:
    database = tmp_path / "reviews.db"
    needs_review = assess_extraction_result(
        _readiness_curve_data(review_required=True)
    )
    usable = assess_extraction_result(_readiness_curve_data())
    result = {
        "status": "degraded",
        "items": [
            {
                "display_name": "sample-a.png",
                "status": "ok",
                "result": {
                    "delivery": {"research_readiness": needs_review}
                },
            },
            {
                "display_name": "sample-b.png",
                "status": "ok",
                "result": {
                    "delivery": {"research_readiness": usable}
                },
            },
        ],
    }
    job = {
        "job_id": "job-batch-readiness",
        "user_id": "researcher",
        "operation": "agent.batch",
    }

    registered = register_from_worker_result(result, job, db_path=database)

    assert len(registered) == 1
    assert registered[0]["display_name"] == "sample-a.png"
    assert registered[0]["scope"] == "batch_item"


def test_summarize_readiness_aggregates_pdf_panels() -> None:
    usable = assess_extraction_result(_readiness_curve_data())
    review = assess_extraction_result(
        _readiness_curve_data(review_required=True)
    )
    trend = assess_extraction_result(
        _readiness_curve_data(
            coordinate_space="pixel",
            calibration={"coordinate_space": "pixel"},
        )
    )

    summary = summarize_readiness({
        "extraction": {
            "panels": [
                {"research_readiness": usable},
                {"research_readiness": review},
                {"research_readiness": trend},
            ]
        }
    })

    assert summary["count"] == 3
    assert summary["level"] == "needs_review"
    assert summary["levels"] == {
        "usable_with_limits": 1,
        "needs_review": 1,
        "trend_only": 1,
    }
    assert summary["next_actions"]


def test_batch_training_record_uses_nested_panel_readiness() -> None:
    from agent.worker import _batch_training_record

    panel_readiness = assess_extraction_result(
        _readiness_curve_data(review_required=True)
    )
    record = _batch_training_record(
        {
            "index": 1,
            "display_name": "paper.pdf",
            "status": "degraded",
        },
        {
            "outcome_class": "degraded",
            "review_required": True,
            "evidence": [{
                "tool": "process_pdf_document_figures",
                "result": {
                    "status": "degraded",
                    "result": {
                        "panels": [{
                            "research_readiness": panel_readiness,
                        }],
                    },
                },
            }],
        },
        job_id="batch-job",
    )

    summary = record["analysis"]["research_readiness"]
    assert summary["level"] == "needs_review"
    assert summary["count"] == 1
