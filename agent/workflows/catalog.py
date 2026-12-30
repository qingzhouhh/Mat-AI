"""Catalog of deterministic task routes and the four core research workflows."""
from __future__ import annotations

from typing import Any

from agent.workflows.contracts import WorkflowSpec


TASK_DEFAULTS: dict[str, dict[str, Any]] = {
    "literature_search": {
        "required_tools": ("search_literature",),
        "required_inputs": ("query",),
        "execution_plan": (
            {"stage": "retrieve", "tool": "search_literature", "required": True},
            {"stage": "verify_sources", "required": True},
        ),
        "verification_requirements": (
            "tool_success",
            "source_provenance",
            "citation_support",
        ),
        "expected_artifacts": ("evidence.json", "answer.json"),
        "workflow_id": "multi_source_evidence_qa",
    },
    "pdf_parse": {
        "required_tools": ("extract_pdf_document",),
        "required_inputs": ("pdf_path",),
        "execution_plan": (
            {"stage": "parse_pdf", "tool": "extract_pdf_document", "required": True},
            {"stage": "catalog_figures", "tool": "find_pdf_figures", "required": False},
            {"stage": "extract_recipe", "tool": "extract_pdf_recipe", "required": False},
        ),
        "verification_requirements": (
            "tool_success",
            "page_provenance",
            "review_low_confidence",
        ),
        "expected_artifacts": (
            "document.json",
            "document.md",
            "figure_catalog.json",
            "recipe_draft.json",
        ),
        "workflow_id": "paper_to_knowledge",
    },
    "knowledge_qa": {
        "required_tools": ("search_literature",),
        "required_inputs": ("question",),
        "execution_plan": (
            {"stage": "retrieve_evidence", "tool": "search_literature", "required": True},
            {"stage": "verify_support", "required": True},
        ),
        "verification_requirements": (
            "tool_success",
            "source_provenance",
            "citation_support",
            "reject_unsupported_claims",
        ),
        "expected_artifacts": ("evidence.json", "answer.json"),
        "workflow_id": "multi_source_evidence_qa",
    },
    "material_structure": {
        "required_tools": ("parse_composition",),
        "required_inputs": ("formula",),
        "execution_plan": (
            {"stage": "parse_composition", "tool": "parse_composition", "required": True},
            {"stage": "resolve_phase", "tool": "resolve_material", "required": False},
            {"stage": "calculate_structure", "tool": "analyze_structure", "required": False},
        ),
        "verification_requirements": (
            "tool_success",
            "unit_consistency",
            "source_provenance",
        ),
        "expected_artifacts": ("composition.json", "structure_summary.json"),
        "workflow_id": "material_structure_xrd",
    },
    "material_property": {
        "required_tools": ("discover_materials",),
        "required_inputs": ("formula_or_material_id",),
        "execution_plan": (
            {"stage": "query_property", "tool": "discover_materials", "required": True},
            {"stage": "verify_units", "required": True},
        ),
        "verification_requirements": (
            "tool_success",
            "unit_consistency",
            "source_provenance",
            "database_version",
        ),
        "expected_artifacts": ("material_profiles.json", "answer.json"),
        "workflow_id": "multi_source_evidence_qa",
    },
    "curve_extraction": {
        "required_tools": ("extract_curves",),
        "required_inputs": ("curve_source",),
        "execution_plan": (
            {"stage": "locate_figure", "tool": "find_pdf_figures", "required": False},
            {"stage": "extract_curves", "tool": "extract_curves", "required": True},
        ),
        "verification_requirements": (
            "tool_success",
            "coordinate_space",
            "degradation_visibility",
            "review_low_confidence",
        ),
        "expected_artifacts": (
            "curve_catalog.json",
            "curve_points.csv",
            "curve_overlay.png",
        ),
        "workflow_id": "paper_figures_to_curves",
    },
    "xrd_analysis": {
        "required_tools": ("predict_xrd_peaks",),
        "required_inputs": ("formula_or_peaks",),
        "execution_plan": (
            {"stage": "structure_input", "tool": "parse_composition", "required": False},
            {"stage": "calculate_pattern", "tool": "predict_xrd_peaks", "required": True},
            {"stage": "compare_phases", "tool": "match_xrd_phases", "required": False},
        ),
        "verification_requirements": (
            "tool_success",
            "coordinate_space",
            "wavelength_recorded",
            "source_provenance",
        ),
        "expected_artifacts": ("xrd_peaks.json", "phase_matches.json"),
        "workflow_id": "material_structure_xrd",
    },
    "spectrum_analysis": {
        "required_tools": (),
        "required_inputs": ("spectrum_source",),
        "execution_plan": (
            {"stage": "detect_spectrum", "tool": "detect_image_type", "required": False},
            {"stage": "extract_signal", "tool": "extract_curves", "required": False},
            {"stage": "mark_illustrative_boundary", "required": True},
        ),
        "verification_requirements": (
            "coordinate_space",
            "illustrative_template_boundary",
            "review_low_confidence",
        ),
        "expected_artifacts": ("spectrum_curves.json", "spectrum_overlay.png"),
        "workflow_id": None,
    },
    "data_governance": {
        "required_tools": (),
        "required_inputs": ("dataset_path_or_manifest",),
        "execution_plan": (
            {"stage": "audit_manifest", "required": True},
            {"stage": "audit_license", "required": True},
            {"stage": "audit_duplicates", "required": True},
        ),
        "verification_requirements": (
            "manifest_integrity",
            "license_review",
            "split_isolation",
            "no_automatic_ingestion",
        ),
        "expected_artifacts": (
            "dataset_quality_report.json",
            "license_audit.json",
            "duplicate_report.json",
        ),
        "workflow_id": None,
    },
    "eln": {
        "required_tools": ("record_experiment",),
        "required_inputs": ("experiment_record",),
        "execution_plan": (
            {"stage": "validate_record", "tool": "validate_recipe_record", "required": False},
            {"stage": "persist_record", "tool": "record_experiment", "required": True},
            {"stage": "record_approval", "tool": "record_approval", "required": False},
        ),
        "verification_requirements": (
            "tool_success",
            "human_confirmation",
            "source_provenance",
        ),
        "expected_artifacts": ("experiment_record.json", "approval_trace.json"),
        "workflow_id": None,
    },
}


WORKFLOW_CATALOG: dict[str, WorkflowSpec] = {
    "paper_to_knowledge": WorkflowSpec(
        workflow_id="paper_to_knowledge",
        task_types=("pdf_parse",),
        input_modalities=("pdf",),
        stages=(
            "pdf_parse",
            "metadata_extraction",
            "section_extraction",
            "figure_and_table_catalog",
            "citation_index",
            "human_review_queue",
        ),
        tool_sequence=(
            "extract_pdf_document",
            "find_pdf_figures",
            "extract_pdf_recipe",
            "search_pdf_document",
        ),
        verification_requirements=(
            "page_provenance",
            "section_traceability",
            "low_confidence_review",
            "no_fabricated_citations",
        ),
        expected_artifacts=(
            "document.json",
            "document.md",
            "figure_catalog.json",
            "recipe_draft.json",
        ),
        live_requirements=("authorized_multipage_pdf",),
    ),
    "paper_figures_to_curves": WorkflowSpec(
        workflow_id="paper_figures_to_curves",
        task_types=("curve_extraction",),
        input_modalities=("pdf_figure", "chart_image"),
        stages=(
            "figure_selection",
            "panel_split",
            "curve_tracking",
            "axis_evidence",
            "legend_binding",
            "evidence_fusion",
            "physical_unit_check",
            "artifact_export",
        ),
        tool_sequence=(
            "find_pdf_figures",
            "extract_pdf_figure_curves",
            "extract_curves",
        ),
        verification_requirements=(
            "input_image_retained",
            "coordinate_space_recorded",
            "degradation_visibility",
            "no_unjustified_physical_conversion",
        ),
        expected_artifacts=(
            "figure_catalog.json",
            "curve_catalog.json",
            "curve_overlay.png",
        ),
        live_requirements=("chart_image_or_pdf_figure",),
    ),
    "material_structure_xrd": WorkflowSpec(
        workflow_id="material_structure_xrd",
        task_types=("material_structure", "xrd_analysis"),
        input_modalities=("formula", "mp_id", "structure_file"),
        stages=(
            "structure_retrieval",
            "composition_check",
            "structure_validation",
            "xrd_calculation_or_measurement_parse",
            "pattern_comparison",
            "verification",
        ),
        tool_sequence=(
            "parse_composition",
            "resolve_material",
            "predict_xrd_peaks",
            "match_xrd_phases",
        ),
        verification_requirements=(
            "structure_source_recorded",
            "wavelength_or_measurement_space_recorded",
            "ideal_model_boundary",
            "no_interface_template_as_calculation",
        ),
        expected_artifacts=("xrd_peaks.json", "phase_matches.json"),
        live_requirements=("local_cif_or_live_materials_source",),
    ),
    "multi_source_evidence_qa": WorkflowSpec(
        workflow_id="multi_source_evidence_qa",
        task_types=("literature_search", "knowledge_qa", "material_property"),
        input_modalities=("question", "formula", "mp_id"),
        stages=(
            "intent_and_route",
            "literature_retrieval",
            "structured_database_query",
            "scientific_tool_execution",
            "evidence_fusion",
            "result_verification",
            "answer_with_citations",
        ),
        tool_sequence=(
            "search_literature",
            "discover_materials",
            "compare_materials",
        ),
        verification_requirements=(
            "tool_success",
            "source_provenance",
            "unit_consistency",
            "conflict_visibility",
            "citation_support",
        ),
        expected_artifacts=("evidence.json", "answer.json"),
        live_requirements=("question_and_optional_live_material_query",),
    ),
}
