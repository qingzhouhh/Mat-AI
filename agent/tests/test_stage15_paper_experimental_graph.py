from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from agent.paper_experiment_graph import (
    _condition_identity,
    _link_condition_to_sample,
    build_paper_experiment_graph,
)
from agent.paper_processor import process_paper


def _reference_checks(value: Any, evidence_ids: set[str]) -> list[str]:
    missing: list[str] = []
    if isinstance(value, dict):
        refs = value.get("evidence_refs")
        if isinstance(refs, list):
            missing.extend(
                str(ref)
                for ref in refs
                if str(ref) not in evidence_ids
            )
        for item in value.values():
            missing.extend(_reference_checks(item, evidence_ids))
    elif isinstance(value, list):
        for item in value:
            missing.extend(_reference_checks(item, evidence_ids))
    return missing


def _curve_result() -> dict[str, Any]:
    return {
        "extraction": {
            "result": {
                "coordinate_space": "x_real_y_pixel",
                "calibration": {
                    "coordinate_space": "x_real_y_pixel",
                    "x_axis_calibrated": True,
                    "x_tick_range": [10.0, 50.0],
                    "x": {"kind": "linear"},
                },
                "curves": [{
                    "label": "sample A",
                    "pixel_points": [[0, 20], [100, 10]],
                    "real_points": [[10.0, 20], [50.0, 10]],
                    "confidence": 0.92,
                }],
            }
        }
    }


def _recipe() -> dict[str, Any]:
    return {
        "status": "draft",
        "review_required": True,
        "sample": {
            "formula": "LiFePO4",
            "formula_candidates": [{"formula": "LiFePO4", "count": 2}],
            "confidence": 0.72,
        },
        "recipe": {
            "precursors": [{
                "name": "Li2CO3",
                "formula": "Li2CO3",
                "amount": 1.0,
                "unit": "mol",
                "evidence_ref": "r_ev_1",
            }],
            "solvents": ["water"],
        },
        "process": {
            "steps": [{
                "step": 1,
                "operation": "calcination",
                "temperature_c": 800,
                "duration_min": 720,
                "atmosphere": "Ar",
                "raw_clause": "heated at 800 °C for 12 h under Ar",
                "evidence_ref": "r_ev_1",
            }],
        },
        "evidence": [{
            "evidence_id": "r_ev_1",
            "kind": "process",
            "page": 2,
            "section": "Methods",
            "text": "LiFePO4 was heated at 800 °C for 12 h under Ar.",
            "source_file": "recipe_draft.json",
        }],
        "confidence": {"overall": 0.72},
    }


def _brief() -> dict[str, Any]:
    return {
        "materials": {
            "formulas": ["LiFePO4"],
            "types": [{
                "name_en": "cathode material",
                "name_zh": "正极材料",
                "mentions": 1,
            }],
        },
        "experimental_conditions": [
            {
                "category": "temperature",
                "value": "800",
                "unit": "°C",
                "page": 2,
                "evidence": "heated at 800 °C for 12 h",
            },
            {
                "category": "time",
                "value": "12",
                "unit": "h",
                "page": 2,
                "evidence": "heated at 800 °C for 12 h",
            },
            {
                "category": "voltage",
                "value": "2.0-4.0",
                "unit": "V",
                "page": 2,
                "evidence": "cycled between 2.0-4.0 V",
            },
            {
                "category": "cycles",
                "value": "100",
                "unit": "cycles",
                "page": 2,
                "evidence": "100 cycles",
            },
        ],
        "techniques": [{"name": "XRD"}],
    }


def test_stage15_builds_traceable_graph_with_geometry_and_curves(tmp_path: Path) -> None:
    output_dir = tmp_path / "paper-output"
    result_file = output_dir / "curves" / "p2_f1" / "p2_f1_1.json"
    result_file.parent.mkdir(parents=True)
    result_file.write_text(json.dumps(_curve_result()), encoding="utf-8")

    graph = build_paper_experiment_graph(
        paper_id="paper-stage15",
        source={"filename": "fixture.pdf", "sha256": "abc123"},
        metadata={
            "title": "LiFePO4 battery paper",
            "authors": ["A. Author"],
            "journal": "Fixture Journal",
            "year": 2026,
            "doi": "10.0000/fixture",
        },
        summary={"abstract": "LiFePO4 was prepared and tested."},
        sections=[],
        page_text=[
            {"page": 1, "text": "LiFePO4 battery paper. LiFePO4 was synthesized."},
            {
                "page": 2,
                "text": (
                    "LiFePO4 was heated at 800 °C for 12 h under Ar. "
                    "The cell was cycled between 2.0-4.0 V for 100 cycles at 1 C. "
                    "XRD was used. Figure 1. XRD patterns."
                ),
            },
        ],
        paper_brief=_brief(),
        recipe=_recipe(),
        figures=[{
            "figure_id": "p2_f1",
            "label": "1",
            "page": 2,
            "caption": "Figure 1. XRD patterns of LiFePO4.",
            "caption_bbox_pdf": [50.0, 510.0, 320.0, 532.0],
            "caption_association": {
                "method": "same_page_vertical_gap",
                "confidence": 0.94,
                "gap_points": 10.0,
            },
            "render_bbox_pdf": [40.0, 200.0, 500.0, 500.0],
            "image": str(output_dir / "figures" / "p2_f1.png"),
            "page_width": 595,
            "page_height": 842,
            "panels": [{
                "panel_id": "p2_f1_p1",
                "bbox_pixel": [20, 30, 400, 300],
                "bbox_normalized": [0.04, 0.06, 0.8, 0.6],
                "bbox_pdf": [50.0, 220.0, 420.0, 410.0],
                "bbox_source": "fixture_geometry",
                "bbox_confidence": 0.93,
                "chart_family": "XRD",
                "n_curves": 1,
                "coordinate_spaces": ["x_real_y_pixel"],
                "result": str(result_file),
            }],
        }],
        output_dir=output_dir,
    )

    assert graph["status"] == "ready_with_review_flags"
    assert graph["samples"][0]["sample_id"] == "sample_001"
    assert graph["materials"][0]["material_id"] == "mat_001"
    assert graph["captions"][0]["caption_id"] == "caption_p2_f1"
    assert graph["panels"][0]["panel_id"] == "p2_f1_p1"
    assert graph["axes"][0]["axis_id"] == "axis_p2_f1_p1"
    assert graph["curves"][0]["curve_id"] == "curve_p2_f1_p1_01"
    assert graph["panels"][0]["geometry_complete"] is True
    assert graph["panels"][0]["bbox_pdf"] == [50.0, 220.0, 420.0, 410.0]
    assert graph["figures"][0]["bbox_pdf"] == [40.0, 200.0, 500.0, 500.0]
    assert graph["curves"][0]["artifact_file"] == "curves/p2_f1/p2_f1_1.json"
    assert graph["curves"][0]["review_required"] is False

    relation_types = {item["type"] for item in graph["relations"]}
    assert {
        "paper_mentions_material",
        "material_has_sample",
        "sample_has_condition",
        "figure_has_caption",
        "paper_contains_figure",
        "figure_contains_panel",
        "panel_has_axis",
        "panel_has_curve",
    } <= relation_types

    evidence_ids = {item["evidence_id"] for item in graph["evidence"]}
    assert _reference_checks(graph, evidence_ids) == []
    serialized = json.dumps(graph, ensure_ascii=False)
    assert str(tmp_path) not in serialized
    assert "/root/" not in serialized


def test_stage15_deduplicates_equivalent_conditions_and_links_single_sample() -> None:
    graph = build_paper_experiment_graph(
        paper_id="dedupe",
        source={"filename": "fixture.pdf"},
        metadata={"title": "LiFePO4"},
        summary={"abstract": "LiFePO4 was prepared."},
        sections=[],
        page_text=[{
            "page": 2,
            "text": (
                "LiFePO4 was heated at 800 °C for 12 h. "
                "The cell was cycled at 1 C for 100 cycles at 1 C between 2.0-4.0 V. "
                "XRD was used."
            ),
        }],
        paper_brief=_brief(),
        recipe=_recipe(),
    )

    temperatures = [item for item in graph["conditions"] if item["field"] == "temperature"]
    times = [item for item in graph["conditions"] if item["field"] == "time"]
    assert len(temperatures) == 1
    assert len(times) == 1

    voltage = next(item for item in graph["conditions"] if item["field"] == "voltage")
    assert voltage["linked_sample_id"] == "sample_001"
    assert voltage["linkage_status"] == "single_sample_context"
    assert voltage["linkage_confidence"] == 0.65

    sample = graph["samples"][0]
    assert sample["sample_name"] is None
    assert "pressure" in sample["missing_fields"]

    assert _condition_identity("temperature", "800", "°C") == ("800", "c")
    assert _condition_identity("temperature", "800", "C") == ("800", "c")
    assert _condition_identity("time", "12", "h") == _condition_identity("time", "720", "min")
    assert _condition_identity("cycle_count", "100", "cycles") == _condition_identity(
        "cycle_count", "100", "cycle"
    )
    assert _condition_identity("c_rate", "1", "C") == ("1", "c")


def test_stage15_multi_sample_context_does_not_guess() -> None:
    samples = [{"sample_id": "sample_001"}, {"sample_id": "sample_002"}]
    linked, status, confidence = _link_condition_to_sample(
        samples,
        "cycled at 1 C for 100 cycles",
        field="c_rate",
        scope="measurement",
    )
    assert linked is None
    assert status == "not_explicitly_linked"
    assert confidence == 0.0


def test_stage15_supports_legacy_panel_fields_and_flags_missing_curve_artifact() -> None:
    graph = build_paper_experiment_graph(
        paper_id="legacy",
        source={"filename": "legacy.pdf"},
        metadata={"title": "Legacy figure"},
        summary={},
        sections=[],
        page_text=[{"page": 3, "text": "Figure 2. Legacy chart."}],
        figures=[{
            "label": "2",
            "page": 3,
            "caption": "Figure 2. Legacy chart.",
            "bbox": [20.0, 30.0, 300.0, 220.0],
            "panels": [{
                "bbox_pixel": [0, 0, 120, 80],
                "bbox_normalized": [0.0, 0.0, 0.4, 0.4],
                "n_curves": 2,
            }],
        }],
    )

    assert graph["figures"][0]["figure_id"] == "p3_f2"
    assert graph["panels"][0]["panel_id"] == "p3_f2_p01"
    assert graph["panels"][0]["unresolved_curve_count"] == 2
    assert graph["panels"][0]["review_required"] is True
    assert graph["axes"][0]["review_required"] is True
    assert graph["review_required"] is True
    assert "panel_geometry_or_curve_mapping_requires_review" in graph["review_reasons"]


def test_stage15_process_paper_writes_records_to_json_markdown_and_bundle(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF-1.4 fixture")
    manifest = tmp_path / "document.json"
    manifest.write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    output = tmp_path / "paper"

    manifest_payload = {
        "status": "ok",
        "backend": "pymupdf_fallback",
        "pages": 2,
        "page_text": [
            {
                "page": 1,
                "text": (
                    "LiFePO4 battery paper\nAbstract\n"
                    "LiFePO4 was synthesized and tested. Figure 1 shows XRD patterns."
                ),
            },
            {
                "page": 2,
                "text": (
                    "Experimental\nLiFePO4 was heated at 800 °C for 12 h under Ar. "
                    "Figure 1. XRD patterns."
                ),
            },
        ],
        "images": [],
        "figures": [],
    }

    def fake_extract(path: str, output_dir: str | None = None):
        return {**manifest_payload, "manifest_file": str(manifest)}

    def fake_find(*args, **kwargs):
        return {
            "status": "ok",
            "figures": [{
                "label": "1",
                "page": 2,
                "caption": "Figure 1. XRD patterns.",
                "chart_family": "XRD",
                "chart_families": ["XRD"],
                "panels": [{"classification": {"chart_type": "line_chart"}}],
            }],
        }

    def fake_recipe(path: str, output_dir: str | None = None, **kwargs):
        draft = _recipe()
        target = Path(output_dir or tmp_path) / "recipe_draft.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(draft, ensure_ascii=False), encoding="utf-8")
        return {
            "status": "ok",
            "result": draft,
            "source": "fixture",
            "review_required": True,
        }

    monkeypatch.setattr("mcp_servers.document_tool.extract_pdf_document", fake_extract)
    monkeypatch.setattr("mcp_servers.document_tool.find_pdf_figures", fake_find)
    monkeypatch.setattr("mcp_servers.document_tool.extract_pdf_recipe", fake_recipe)

    result = process_paper(
        str(pdf),
        output_dir=str(output),
        mode="summary",
        extract_recipe=True,
    )

    assert result["status"] == "ok"
    records_file = output / "experimental_records.json"
    assert records_file.is_file()
    assert result["experimental_records_file"] == str(records_file)
    paper = json.loads((output / "paper.json").read_text(encoding="utf-8"))
    assert paper["experimental_records"]["samples"][0]["formula"] == "LiFePO4"
    assert "## 结构化实验数据" in (output / "paper.md").read_text(encoding="utf-8")
    with zipfile.ZipFile(output / "paper_bundle.zip") as archive:
        assert "experimental_records.json" in set(archive.namelist())
