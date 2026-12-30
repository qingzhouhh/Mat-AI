"""Stage 15 structural acceptance for paper-to-experiment data graphs.

The checks in this module verify deterministic contracts, artifact persistence,
source reference integrity and structural coverage on the local paper corpus.
They do not measure extraction accuracy: no independent human gold set exists
for Stage 15, so accuracy and scientific verification remain explicitly false.
"""
from __future__ import annotations

import json
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from agent.paper_experiment_graph import (
    _condition_identity,
    _link_condition_to_sample,
    build_paper_experiment_graph,
)
from agent.paper_processor import process_paper
from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)


ACCEPTANCE_SCHEMA = "mat-ai/stage15-acceptance/v1"
CONTRACT_SCHEMA = "mat-ai/stage15-contract-metrics/v1"
AUDIT_SCHEMA = "mat-ai/stage15-real-paper-audit/v1"
REPORT_DIR_REL = "data/reports/stage15"
KNOWLEDGE_BLOCKER = "independent_paper_extraction_gold_set_missing"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except (OSError, ValueError):
        return path.name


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


def _iter_evidence_refs(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "evidence_refs" and isinstance(item, list):
                for ref in item:
                    if ref is not None:
                        yield str(ref)
            elif key == "evidence_ref" and item is not None:
                yield str(item)
            else:
                yield from _iter_evidence_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_evidence_refs(item)


def _missing_evidence_refs(graph: dict[str, Any]) -> list[str]:
    evidence_ids = {
        str(item.get("evidence_id"))
        for item in graph.get("evidence") or []
        if isinstance(item, dict) and item.get("evidence_id")
    }
    return sorted({
        ref for ref in _iter_evidence_refs(graph)
        if ref not in evidence_ids
    })


def _absolute_path_violations(value: Any, trail: str = "$") -> list[dict[str, str]]:
    """Find absolute paths only in path-bearing fields, not in quoted paper text."""

    violations: list[dict[str, str]] = []
    path_keys = {
        "source_path",
        "artifact_file",
        "image",
        "filename",
        "paper_bundle_file",
        "paper_json_file",
        "paper_markdown_file",
        "experimental_records_file",
        "bundle_file",
    }
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{trail}.{key}"
            if key in path_keys and isinstance(item, str):
                unix_absolute = item.startswith("/")
                windows_absolute = (
                    len(item) >= 3
                    and item[1] == ":"
                    and item[2] in {"\\", "/"}
                )
                uri_path = item.lower().startswith("file://")
                if unix_absolute or windows_absolute or uri_path:
                    violations.append({"path": child, "value": item})
            elif key in path_keys and isinstance(item, list):
                for index, nested in enumerate(item):
                    if not isinstance(nested, str):
                        continue
                    if nested.startswith("/") or (
                        len(nested) >= 3
                        and nested[1] == ":"
                        and nested[2] in {"\\", "/"}
                    ):
                        violations.append({
                            "path": f"{child}[{index}]",
                            "value": nested,
                        })
            else:
                violations.extend(_absolute_path_violations(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            violations.extend(_absolute_path_violations(item, f"{trail}[{index}]"))
    return violations


def _curve_result_fixture() -> dict[str, Any]:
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
                    "real_points": [[10.0, 20.0], [50.0, 10.0]],
                    "confidence": 0.92,
                }],
            }
        }
    }


def _recipe_fixture() -> dict[str, Any]:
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


def _brief_fixture() -> dict[str, Any]:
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


def _build_fixture_graph(tmp_path: Path, *, include_curve: bool = True) -> dict[str, Any]:
    output_dir = tmp_path / "paper-output"
    result_file = output_dir / "curves" / "p2_f1" / "p2_f1_1.json"
    if include_curve:
        result_file.parent.mkdir(parents=True, exist_ok=True)
        result_file.write_text(
            json.dumps(_curve_result_fixture()),
            encoding="utf-8",
        )
    panel = {
        "panel_id": "p2_f1_p1",
        "bbox_pixel": [20, 30, 400, 300],
        "bbox_normalized": [0.04, 0.06, 0.8, 0.6],
        "bbox_pdf": [50.0, 220.0, 420.0, 410.0],
        "bbox_source": "fixture_geometry",
        "bbox_confidence": 0.93,
        "chart_family": "XRD",
        "n_curves": 1,
        "coordinate_spaces": ["x_real_y_pixel"],
    }
    if include_curve:
        panel["result"] = str(result_file)
    return build_paper_experiment_graph(
        paper_id="stage15-contract-fixture",
        source={"filename": "fixture.pdf", "sha256": "fixture-sha256"},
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
        paper_brief=_brief_fixture(),
        recipe=_recipe_fixture(),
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
            "panels": [panel],
        }],
        output_dir=output_dir,
    )


def _artifact_persistence_contract(tmp_path: Path) -> dict[str, Any]:
    from mcp_servers import document_tool as doc

    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF-1.4 fixture")
    manifest = tmp_path / "document.json"
    manifest.write_text(
        json.dumps({
            "status": "ok",
            "backend": "fixture",
            "pages": 2,
            "page_text": [],
            "images": [],
            "figures": [],
        }),
        encoding="utf-8",
    )
    output = tmp_path / "processed-paper"
    manifest_payload = {
        "status": "ok",
        "backend": "fixture",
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
                    "Experimental\nLiFePO4 was heated at 800 C for 12 h under Ar. "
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
        draft = _recipe_fixture()
        target = Path(output_dir or tmp_path) / "recipe_draft.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(draft, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "status": "ok",
            "result": draft,
            "source": "fixture",
            "review_required": True,
        }

    saved = {
        name: getattr(doc, name)
        for name in ("extract_pdf_document", "find_pdf_figures", "extract_pdf_recipe")
    }
    try:
        doc.extract_pdf_document = fake_extract
        doc.find_pdf_figures = fake_find
        doc.extract_pdf_recipe = fake_recipe
        result = process_paper(
            str(pdf),
            output_dir=str(output),
            mode="summary",
            extract_recipe=True,
        )
    finally:
        for name, value in saved.items():
            setattr(doc, name, value)

    records_file = output / "experimental_records.json"
    paper_file = output / "paper.json"
    markdown_file = output / "paper.md"
    bundle_file = output / "paper_bundle.zip"
    bundle_names: set[str] = set()
    if bundle_file.is_file():
        with zipfile.ZipFile(bundle_file) as archive:
            bundle_names = set(archive.namelist())
    paper = read_json(paper_file) if paper_file.is_file() else {}
    markdown = markdown_file.read_text(encoding="utf-8") if markdown_file.is_file() else ""
    passed = bool(
        result.get("status") == "ok"
        and records_file.is_file()
        and isinstance(paper.get("experimental_records"), dict)
        and "## 结构化实验数据" in markdown
        and "experimental_records.json" in bundle_names
    )
    return {
        "passed": passed,
        "detail": "process_paper writes and bundles experimental_records.json",
        "result_status": result.get("status"),
        "records_file_exists": records_file.is_file(),
        "paper_json_embedded": isinstance(paper.get("experimental_records"), dict),
        "markdown_section_present": "## 结构化实验数据" in markdown,
        "bundle_member_present": "experimental_records.json" in bundle_names,
    }


def _run_contract_audit() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="mat-ai-stage15-") as raw_tmp:
        tmp_path = Path(raw_tmp)
        graph = _build_fixture_graph(tmp_path)
        missing_refs = _missing_evidence_refs(graph)
        absolute_paths = _absolute_path_violations(graph)
        relation_types = {
            str(item.get("type"))
            for item in graph.get("relations") or []
            if isinstance(item, dict)
        }
        expected_relations = {
            "paper_mentions_material",
            "material_has_sample",
            "sample_has_condition",
            "figure_has_caption",
            "paper_contains_figure",
            "figure_contains_panel",
            "panel_has_axis",
            "panel_has_curve",
        }
        checks.extend([
            _check(
                "stable_ids_generated",
                bool(
                    (graph.get("materials") or [{}])[0].get("material_id") == "mat_001"
                    and (graph.get("samples") or [{}])[0].get("sample_id") == "sample_001"
                    and (graph.get("captions") or [{}])[0].get("caption_id") == "caption_p2_f1"
                    and (graph.get("panels") or [{}])[0].get("panel_id") == "p2_f1_p1"
                    and (graph.get("curves") or [{}])[0].get("curve_id") == "curve_p2_f1_p1_01"
                ),
                detail="Materials, samples, captions, panels and curves use stable IDs",
            ),
            _check(
                "relation_graph_complete",
                expected_relations <= relation_types,
                detail="Paper/Material/Sample/Condition/Figure/Panel/Axis/Curve relations exist",
                evidence={"missing_relation_types": sorted(expected_relations - relation_types)},
            ),
            _check(
                "panel_geometry_mapping",
                bool(
                    (graph.get("panels") or [{}])[0].get("geometry_complete")
                    and (graph.get("figures") or [{}])[0].get("bbox_pdf")
                    and (graph.get("panels") or [{}])[0].get("bbox_pdf")
                ),
                detail="Panel pixel/normalized/PDF geometry is linked to the figure",
            ),
            _check(
                "condition_equivalence_deduplication",
                bool(
                    len([x for x in graph.get("conditions") or [] if x.get("field") == "temperature"]) == 1
                    and len([x for x in graph.get("conditions") or [] if x.get("field") == "time"]) == 1
                    and _condition_identity("temperature", "800", "°C")
                    == _condition_identity("temperature", "800", "C")
                    and _condition_identity("time", "12", "h")
                    == _condition_identity("time", "720", "min")
                ),
                detail="Equivalent conditions such as 800 °C/800 C and 12 h/720 min deduplicate",
            ),
            _check(
                "single_sample_context_linkage",
                any(
                    item.get("field") == "voltage"
                    and item.get("linked_sample_id") == "sample_001"
                    and item.get("linkage_status") == "single_sample_context"
                    and item.get("linkage_confidence") == 0.65
                    for item in graph.get("conditions") or []
                ),
                detail="Single-sample measurement context is linked with explicit heuristic status",
            ),
            _check(
                "multi_sample_no_implicit_link",
                _link_condition_to_sample(
                    [{"sample_id": "sample_001"}, {"sample_id": "sample_002"}],
                    "cycled at 1 C for 100 cycles",
                    field="c_rate",
                    scope="measurement",
                ) == (None, "not_explicitly_linked", 0.0),
                detail="Multiple samples are not attributed from context alone",
            ),
            _check(
                "evidence_reference_integrity",
                not missing_refs,
                detail="Every evidence_ref resolves to a graph evidence record",
                evidence={"missing_refs": missing_refs[:20]},
            ),
            _check(
                "no_absolute_paths",
                not absolute_paths,
                detail="Graph path-bearing fields contain relative paths only",
                evidence={"violation_count": len(absolute_paths)},
            ),
            _check(
                "missing_artifacts_require_review",
                (
                    lambda legacy: bool(
                        legacy.get("review_required")
                        and (legacy.get("panels") or [{}])[0].get("unresolved_curve_count") == 2
                    )
                )(_build_legacy_fixture(tmp_path)),
                detail="Missing curve artifacts and unresolved curves remain review-required",
            ),
        ])
        persistence = _artifact_persistence_contract(tmp_path)
        checks.append(_check(
            "artifact_persistence",
            persistence["passed"],
            detail=persistence["detail"],
            evidence=persistence,
        ))

    failed = [item["name"] for item in checks if not item["passed"]]
    return {
        "schema_version": CONTRACT_SCHEMA,
        "ok": not failed,
        "status": "passed" if not failed else "failed",
        "failed_checks": failed,
        "checks": checks,
        "metrics": {
            "contract_checks_total": len(checks),
            "contract_checks_passed": len(checks) - len(failed),
            "stable_id_contract": True if not failed else False,
            "relation_graph_contract": not any(
                name in failed
                for name in ("stable_ids_generated", "relation_graph_complete")
            ),
            "geometry_contract": "panel_geometry_mapping" not in failed,
            "condition_deduplication_contract": "condition_equivalence_deduplication" not in failed,
            "single_sample_context_contract": "single_sample_context_linkage" not in failed,
            "multi_sample_guard_contract": "multi_sample_no_implicit_link" not in failed,
            "missing_artifact_review_contract": "missing_artifacts_require_review" not in failed,
            "artifact_persistence_contract": persistence["passed"],
            "accuracy_verified": False,
            "science_verified": False,
        },
    }


def _build_legacy_fixture(tmp_path: Path) -> dict[str, Any]:
    return build_paper_experiment_graph(
        paper_id="stage15-legacy-fixture",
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
        output_dir=tmp_path,
    )


def _paper_artifacts(root: Path) -> list[dict[str, Path]]:
    papers_root = root / "data" / "papers"
    items: list[dict[str, Path]] = []
    for paper_json in sorted(papers_root.glob("*/paper.json")):
        directory = paper_json.parent
        items.append({
            "directory": directory,
            "paper_json": paper_json,
            "document_json": directory / "document.json",
            "recipe_json": directory / "recipe_draft.json",
        })
    return items


def _fingerprints(root: Path, artifacts: list[dict[str, Path]]) -> dict[str, str]:
    values: dict[str, str] = {}
    for item in artifacts:
        for key in ("paper_json", "document_json", "recipe_json"):
            path = item[key]
            if path.is_file():
                values[_safe_relative(path, root)] = sha256_file(path)
    return values


def _audit_one_paper(root: Path, item: dict[str, Path]) -> dict[str, Any]:
    directory = item["directory"]
    paper = read_json(item["paper_json"])
    document = read_json(item["document_json"]) if item["document_json"].is_file() else {}
    recipe = read_json(item["recipe_json"]) if item["recipe_json"].is_file() else {}
    if not recipe:
        recipe = paper.get("recipe") if isinstance(paper.get("recipe"), dict) else {}
    graph = build_paper_experiment_graph(
        paper_id=str(paper.get("paper_id") or directory.name),
        source=paper.get("source") if isinstance(paper.get("source"), dict) else {},
        metadata=paper.get("metadata") if isinstance(paper.get("metadata"), dict) else {},
        summary=paper.get("summary") if isinstance(paper.get("summary"), dict) else {},
        sections=(
            (paper.get("document") or {}).get("sections")
            if isinstance(paper.get("document"), dict)
            else []
        ),
        page_text=document.get("page_text") if isinstance(document, dict) else [],
        figures=paper.get("figures") if isinstance(paper.get("figures"), list) else [],
        figure_catalog=(
            paper.get("figure_catalog")
            if isinstance(paper.get("figure_catalog"), list)
            else []
        ),
        paper_brief=(
            paper.get("paper_brief")
            if isinstance(paper.get("paper_brief"), dict)
            else None
        ),
        recipe=recipe,
        output_dir=directory,
    )
    coverage = graph.get("coverage") if isinstance(graph.get("coverage"), dict) else {}
    panels = graph.get("panels") if isinstance(graph.get("panels"), list) else []
    axes = graph.get("axes") if isinstance(graph.get("axes"), list) else []
    curves = graph.get("curves") if isinstance(graph.get("curves"), list) else []
    samples = graph.get("samples") if isinstance(graph.get("samples"), list) else []
    conditions = graph.get("conditions") if isinstance(graph.get("conditions"), list) else []
    missing_refs = _missing_evidence_refs(graph)
    path_violations = _absolute_path_violations(graph)
    missing_field_counts: dict[str, int] = {}
    for sample in samples:
        for field in sample.get("missing_fields") or []:
            missing_field_counts[str(field)] = missing_field_counts.get(str(field), 0) + 1
    return {
        "paper_id": str(paper.get("paper_id") or directory.name),
        "relative_directory": _safe_relative(directory, root),
        "paper_status": paper.get("status"),
        "graph_status": graph.get("status"),
        "record_counts": coverage.get("record_counts") or {},
        "traceable_record_count": coverage.get("traceable_record_count"),
        "total_record_count": coverage.get("total_record_count"),
        "source_traceability_ratio": coverage.get("source_traceability_ratio"),
        "missing_evidence_ref_count": len(missing_refs),
        "missing_evidence_refs": missing_refs[:20],
        "absolute_path_violation_count": len(path_violations),
        "panels_total": len(panels),
        "geometry_complete_panels": sum(
            1 for panel in panels if panel.get("geometry_complete")
        ),
        "axes_total": len(axes),
        "axis_calibrated_records": sum(
            1 for axis in axes if axis.get("calibrated")
        ),
        "curves_total": len(curves),
        "curves_with_artifact": sum(
            1 for curve in curves if curve.get("artifact_file")
        ),
        "samples_total": len(samples),
        "samples_with_formula": sum(
            1 for sample in samples if sample.get("formula")
        ),
        "conditions_total": len(conditions),
        "condition_counts": coverage.get("condition_field_counts") or {},
        "sample_missing_field_counts": dict(sorted(missing_field_counts.items())),
        "review_required": bool(graph.get("review_required")),
        "review_reasons": list(graph.get("review_reasons") or []),
    }


def _audit_real_papers(root: Path) -> dict[str, Any]:
    artifacts = _paper_artifacts(root)
    before = _fingerprints(root, artifacts)
    papers: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for item in artifacts:
        try:
            papers.append(_audit_one_paper(root, item))
        except Exception as exc:
            failures.append({
                "relative_directory": _safe_relative(item["directory"], root),
                "error": f"{type(exc).__name__}: {exc}",
            })
    after = _fingerprints(root, artifacts)

    def _sum(key: str) -> int:
        return sum(int(item.get(key) or 0) for item in papers)

    total_records = _sum("total_record_count")
    traceable_records = _sum("traceable_record_count")
    panels_total = _sum("panels_total")
    geometry_complete_panels = _sum("geometry_complete_panels")
    review_reasons: dict[str, int] = {}
    condition_counts: dict[str, int] = {}
    missing_field_counts: dict[str, int] = {}
    for paper in papers:
        for reason in paper.get("review_reasons") or []:
            review_reasons[str(reason)] = review_reasons.get(str(reason), 0) + 1
        for field, count in (paper.get("condition_counts") or {}).items():
            condition_counts[str(field)] = condition_counts.get(str(field), 0) + int(count)
        for field, count in (paper.get("sample_missing_field_counts") or {}).items():
            missing_field_counts[str(field)] = (
                missing_field_counts.get(str(field), 0) + int(count)
            )
    total_missing_refs = _sum("missing_evidence_ref_count")
    total_abs_paths = _sum("absolute_path_violation_count")
    return {
        "schema_version": AUDIT_SCHEMA,
        "generated_at": _utc_now(),
        "scope": "read_only_local_paper_artifacts",
        "paper_root": "data/papers",
        "gold_set": {
            "present": False,
            "independent_human_labels": False,
            "accuracy_verified": False,
            "science_verified": False,
            "note": (
                "No independent human-labelled paper extraction gold set was found; "
                "traceability and structural coverage are not extraction accuracy."
            ),
        },
        "summary": {
            "papers_discovered": len(artifacts),
            "papers_parsed": len(papers),
            "papers_failed": len(failures),
            "graph_status_counts": {
                status: sum(1 for paper in papers if paper.get("graph_status") == status)
                for status in sorted({str(paper.get("graph_status")) for paper in papers})
            },
            "record_count_totals": {
                key: sum(
                    int(((paper.get("record_counts") or {}).get(key)) or 0)
                    for paper in papers
                )
                for key in (
                    "materials",
                    "samples",
                    "conditions",
                    "captions",
                    "figures",
                    "panels",
                    "axes",
                    "curves",
                    "relations",
                    "evidence",
                )
            },
            "traceable_records": traceable_records,
            "total_records": total_records,
            "source_traceability_ratio": (
                round(traceable_records / total_records, 6)
                if total_records else None
            ),
            "missing_evidence_refs": total_missing_refs,
            "absolute_path_violations": total_abs_paths,
            "panels_total": panels_total,
            "geometry_complete_panels": geometry_complete_panels,
            "panel_geometry_complete_ratio": (
                round(geometry_complete_panels / panels_total, 6)
                if panels_total else None
            ),
            "axes_total": _sum("axes_total"),
            "axis_calibrated_records": _sum("axis_calibrated_records"),
            "curves_total": _sum("curves_total"),
            "curves_with_artifact": _sum("curves_with_artifact"),
            "samples_total": _sum("samples_total"),
            "samples_with_formula": _sum("samples_with_formula"),
            "condition_counts": dict(sorted(condition_counts.items())),
            "review_reason_counts": dict(sorted(review_reasons.items())),
            "sample_missing_field_counts": dict(sorted(missing_field_counts.items())),
            "input_artifacts_unchanged": before == after,
            "input_artifact_count": len(before),
        },
        "papers": papers,
        "failures": failures,
        "limitations": [
            "Structure traceability is not extraction accuracy.",
            "Legacy paper artifacts may predate panel geometry fields; audit is read-only.",
            "No independent human gold set is available for accuracy or science verification.",
        ],
    }


def _write_markdown_reports(
    output: Path,
    *,
    generated_at: str,
    contract: dict[str, Any],
    audit: dict[str, Any],
    acceptance: dict[str, Any],
) -> None:
    contract_lines = [
        f"| `{item['name']}` | {'通过' if item['passed'] else '失败'} | {item['detail']} |"
        for item in contract.get("checks") or []
    ]
    audit_summary = audit.get("summary") or {}
    paper_lines = []
    for paper in audit.get("papers") or []:
        counts = paper.get("record_counts") or {}
        paper_lines.append(
            f"| `{paper.get('paper_id')}` | {paper.get('graph_status')} | "
            f"{counts.get('samples', 0)} | {counts.get('conditions', 0)} | "
            f"{counts.get('figures', 0)}/{counts.get('panels', 0)}/{counts.get('curves', 0)} | "
            f"{paper.get('source_traceability_ratio')} | "
            f"{paper.get('missing_evidence_ref_count')} |"
        )

    audit_md = f"""# Stage 15 真实论文结构审计

生成时间：{generated_at}

审计范围：`data/papers` 下已有论文产物，只读构建实验数据图。

## 汇总

| 指标 | 数值 |
| --- | ---: |
| 发现论文 | {audit_summary.get('papers_discovered', 0)} |
| 成功构建图 | {audit_summary.get('papers_parsed', 0)} |
| 构建失败 | {audit_summary.get('papers_failed', 0)} |
| 来源可追溯记录 | {audit_summary.get('traceable_records', 0)} / {audit_summary.get('total_records', 0)} |
| 来源可追溯率 | {audit_summary.get('source_traceability_ratio')} |
| 证据引用缺失 | {audit_summary.get('missing_evidence_refs', 0)} |
| 绝对路径泄漏 | {audit_summary.get('absolute_path_violations', 0)} |
| Panel 几何完整 | {audit_summary.get('geometry_complete_panels', 0)} / {audit_summary.get('panels_total', 0)} |
| 曲线记录 / 有 artifact | {audit_summary.get('curves_with_artifact', 0)} / {audit_summary.get('curves_total', 0)} |
| 输入产物未修改 | {audit_summary.get('input_artifacts_unchanged')} |

## 逐论文结果

| Paper ID | 图状态 | Sample | Condition | Figure/Panel/Curve | 来源可追溯率 | 缺失引用 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
{chr(10).join(paper_lines) if paper_lines else '| — | — | 0 | 0 | — | — | — |'}

## 边界

- 来源可追溯率只表示记录能否回到文本或产物来源，不是提取准确率。
- 旧论文产物缺少 Panel 几何字段时保持缺失并进入复核，不补造坐标。
- 没有独立人工金标准，因此 `accuracy_verified=false`、`science_verified=false`。
"""
    output.joinpath("stage15_real_paper_audit.md").write_text(audit_md, encoding="utf-8")

    columns = "\n".join([
        "| 能力级别 | 结果 | 说明 |",
        "| --- | --- | --- |",
        *[
            f"| `{key}` | {value if isinstance(value, bool) else value} | — |"
            for key, value in (acceptance.get("acceptance_levels") or {}).items()
        ],
    ])
    acceptance_md = f"""# Stage 15 验收报告

生成时间：{generated_at}

验收状态：`{acceptance['status']}`

## 验收级别

{columns}

## 结构契约检查

| 检查项 | 结果 | 说明 |
| --- | --- | --- |
{chr(10).join(contract_lines)}

## 真实论文审计

- 论文数：{audit_summary.get('papers_discovered', 0)}
- 成功构建实验数据图：{audit_summary.get('papers_parsed', 0)}
- 来源可追溯率：{audit_summary.get('source_traceability_ratio')}
- 证据引用缺失：{audit_summary.get('missing_evidence_refs', 0)}
- 绝对路径泄漏：{audit_summary.get('absolute_path_violations', 0)}
- 输入产物未修改：{audit_summary.get('input_artifacts_unchanged')}

## 未关闭的科学与发布门禁

{chr(10).join(f'- `{item}`' for item in acceptance.get('blockers') or [])}

- 本阶段没有修改生产模型、生产服务或 MatCurvs 锁定 Holdout。
- 本阶段没有执行 Git 提交、推送或合并。
"""
    output.joinpath("stage15_acceptance.md").write_text(acceptance_md, encoding="utf-8")


def run_stage15_acceptance(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run Stage 15 structural acceptance and write new Stage 15 reports."""

    root = Path(project_root).expanduser().resolve()
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / REPORT_DIR_REL
    )
    targets = {
        "acceptance_json": output / "stage15_acceptance.json",
        "acceptance_md": output / "stage15_acceptance.md",
        "contract_json": output / "stage15_contract_metrics.json",
        "audit_json": output / "stage15_real_paper_audit.json",
        "audit_md": output / "stage15_real_paper_audit.md",
    }
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        names = ", ".join(_safe_relative(path, root) for path in existing)
        raise FileExistsError(f"Stage 15 outputs already exist: {names}")

    generated_at = _utc_now()
    contract = _run_contract_audit()
    audit = _audit_real_papers(root)
    audit_summary = audit.get("summary") or {}
    checks = [
        _check(
            "contract_fixture",
            bool(contract.get("ok")),
            detail="Deterministic graph, geometry, dedupe and artifact contracts pass",
            evidence={"failed_checks": contract.get("failed_checks") or []},
        ),
        _check(
            "real_paper_corpus_available",
            int(audit_summary.get("papers_parsed") or 0) > 0,
            detail="Existing local paper artifacts can be audited",
            evidence={
                "papers_discovered": audit_summary.get("papers_discovered"),
                "papers_parsed": audit_summary.get("papers_parsed"),
            },
        ),
        _check(
            "real_paper_graphs_built",
            int(audit_summary.get("papers_failed") or 0) == 0,
            detail="All parsed local papers build a deterministic experiment graph",
            evidence={"failures": audit.get("failures") or []},
        ),
        _check(
            "real_paper_evidence_integrity",
            int(audit_summary.get("missing_evidence_refs") or 0) == 0,
            detail="Every graph evidence reference resolves to an evidence record",
            evidence={"missing_refs": audit_summary.get("missing_evidence_refs")},
        ),
        _check(
            "real_paper_no_absolute_paths",
            int(audit_summary.get("absolute_path_violations") or 0) == 0,
            detail="Graph outputs do not expose absolute local paths",
            evidence={"violations": audit_summary.get("absolute_path_violations")},
        ),
        _check(
            "real_paper_inputs_unchanged",
            bool(audit_summary.get("input_artifacts_unchanged")),
            detail="Audit is read-only and leaves source artifacts unchanged",
            evidence={"artifact_count": audit_summary.get("input_artifact_count")},
        ),
    ]
    failed = [item["name"] for item in checks if not item["passed"]]
    checks_by_name = {item["name"]: item for item in checks}
    geometry_complete = int(audit_summary.get("geometry_complete_panels") or 0)
    panels_total = int(audit_summary.get("panels_total") or 0)
    blockers = [KNOWLEDGE_BLOCKER, "stage8_release_gate_still_open"]
    if panels_total and geometry_complete < panels_total:
        blockers.insert(
            1,
            "legacy_paper_artifacts_need_reprocessing_for_panel_geometry",
        )
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "ok": not failed,
        "status": (
            "structural_verified_science_pending"
            if not failed
            else "needs_review"
        ),
        "failed_checks": failed,
        "checks": checks,
        "acceptance_levels": {
            "document_structure_contract_verified": bool(
                (checks_by_name.get("contract_fixture") or {}).get("passed")
            ),
            "figure_panel_curve_relation_verified": bool(
                (contract.get("metrics") or {}).get("relation_graph_contract")
                and (contract.get("metrics") or {}).get("geometry_contract")
            ),
            "artifact_persistence_verified": bool(
                (contract.get("metrics") or {}).get("artifact_persistence_contract")
            ),
            "real_paper_structure_audited": bool(
                (checks_by_name.get("real_paper_corpus_available") or {}).get("passed")
                and (checks_by_name.get("real_paper_graphs_built") or {}).get("passed")
            ),
            "source_traceability_verified": bool(
                (checks_by_name.get("real_paper_evidence_integrity") or {}).get("passed")
                and (audit_summary.get("total_records") or 0) > 0
            ),
            "accuracy_verified": False,
            "science_verified": False,
            "release_ready": False,
        },
        "real_audit_summary": audit_summary,
        "blockers": blockers,
        "flags": {
            "downloads_performed": False,
            "training_started": False,
            "holdout_modified": False,
            "production_models_modified": False,
            "production_services_modified": False,
            "formal_release_manifest_created": False,
            "git_commit_or_push_performed": False,
            "release_ready": False,
            "accuracy_verified": False,
            "science_verified": False,
        },
        "report_digests": {
            "contract_metrics": stable_sha256(contract),
            "real_paper_audit": stable_sha256(audit),
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    write_json(targets["contract_json"], contract)
    write_json(targets["audit_json"], audit)
    write_json(targets["acceptance_json"], acceptance)
    _write_markdown_reports(
        output,
        generated_at=generated_at,
        contract=contract,
        audit=audit,
        acceptance=acceptance,
    )
    return acceptance


__all__ = ["run_stage15_acceptance"]
