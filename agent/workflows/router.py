"""Deterministic task routing with semantic fallback only for ambiguity."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from agent.materials_data_route import plan_materials_data_request
from agent.materials_project_route import plan_materials_project_request
from agent.request_router import route_request
from agent.spectrum_intent import spectrum_template_families
from agent.workflows.catalog import TASK_DEFAULTS
from agent.workflows.contracts import TASK_TYPES, TaskRoute
from agent.xrd_phase_match import plan_local_xrd_match_request
from agent.xrd_prediction_route import plan_xrd_prediction_request


SemanticRouter = Callable[[str, tuple[str, ...]], Mapping[str, Any] | str]

PDF_SUFFIXES = frozenset({".pdf"})
IMAGE_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff",
})

OPERATION_ALIASES = {
    "parse_pdf": "pdf_parse",
    "pdf_analysis": "pdf_parse",
    "literature_retrieval": "literature_search",
    "local_literature_search": "literature_search",
    "online_literature_search": "literature_search",
    "question_answering": "knowledge_qa",
    "structure_query": "material_structure",
    "property_query": "material_property",
    "curve_tracking": "curve_extraction",
    "chart_curve_extraction": "curve_extraction",
    "xrd_pattern_analysis": "xrd_analysis",
    "spectrum_analysis": "spectrum_analysis",
    "dataset_audit": "data_governance",
    "record_experiment": "eln",
}

TOOL_TASK_MAP = {
    "search_literature": "literature_search",
    "search_online_literature": "literature_search",
    "extract_pdf_document": "pdf_parse",
    "extract_pdf_document_mineru": "pdf_parse",
    "extract_pdf_document_docling": "pdf_parse",
    "parse_composition": "material_structure",
    "resolve_material": "material_structure",
    "build_crystal": "material_structure",
    "predict_property": "material_property",
    "discover_materials": "material_property",
    "compare_materials": "material_property",
    "query_materials_data": "material_property",
    "query_jarvis_material": "material_property",
    "query_starrydata2_curves": "material_property",
    "extract_curves": "curve_extraction",
    "extract_curves_precision": "curve_extraction",
    "predict_xrd_peaks": "xrd_analysis",
    "match_xrd_phases": "xrd_analysis",
    "analyze_xrd_image": "xrd_analysis",
    "record_experiment": "eln",
    "get_experiment": "eln",
    "search_experiments": "eln",
    "record_approval": "eln",
}

ATTACHMENT_TYPE_MAP = {
    "pdf": "pdf_parse",
    "pdf_document": "pdf_parse",
    "xrd": "xrd_analysis",
    "xrd_image": "xrd_analysis",
    "spectrum": "spectrum_analysis",
    "spectrum_image": "spectrum_analysis",
    "chart": "curve_extraction",
    "chart_image": "curve_extraction",
    "curve": "curve_extraction",
    "image": "curve_extraction",
}


def _normalized(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _base_route(task_type: str, *, reason: str) -> TaskRoute:
    spec = TASK_DEFAULTS[task_type]
    return TaskRoute(
        task_type=task_type,
        required_tools=tuple(spec.get("required_tools") or ()),
        required_inputs=tuple(spec.get("required_inputs") or ()),
        execution_plan=tuple(spec.get("execution_plan") or ()),
        verification_requirements=tuple(
            spec.get("verification_requirements") or ()
        ),
        expected_artifacts=tuple(spec.get("expected_artifacts") or ()),
        status="contract_verified",
        route_source="deterministic",
        reason=reason,
        workflow_id=spec.get("workflow_id"),
    )


def _with_tool(route: TaskRoute, tool: str, *, reason: str) -> TaskRoute:
    """Narrow a task route to an explicitly requested registered tool."""
    task_type = TOOL_TASK_MAP.get(tool, route.task_type)
    base = _base_route(task_type, reason=reason) if task_type != route.task_type else route
    tool_step = {
        "stage": "selected_tool",
        "tool": tool,
        "required": True,
    }
    remaining = tuple(
        step
        for step in base.execution_plan
        if step.get("tool") != tool
    )
    return TaskRoute(
        task_type=base.task_type,
        required_tools=(tool,),
        required_inputs=base.required_inputs,
        execution_plan=(tool_step, *remaining),
        verification_requirements=base.verification_requirements,
        expected_artifacts=base.expected_artifacts,
        status="contract_verified",
        route_source=base.route_source,
        reason=reason,
        workflow_id=base.workflow_id,
        metadata={**base.metadata, "selected_tool": tool},
    )


class TaskRouter:
    """Route skills, tools and attachments without invoking model inference.

    Structured task fields and explicit tools take precedence.  Existing
    deterministic intent planners provide domain-specific fast paths.  If the
    request is still ambiguous, an optional semantic router may classify it;
    otherwise the route is returned as ``unclassified`` for the caller to send
    to the existing PlannerRouter.  This class deliberately introduces no
    filename, sample or phrase-specific exception table.
    """

    def route(
        self,
        question: str,
        *,
        explicit_task_type: str | None = None,
        requested_operation: str | None = None,
        attachment_path: str | None = None,
        attachment_type: str | None = None,
        answer_mode: str = "auto",
        semantic_router: SemanticRouter | None = None,
    ) -> TaskRoute:
        text = str(question or "").strip()

        explicit = _normalized(explicit_task_type)
        if explicit:
            if explicit not in TASK_TYPES:
                return self._unclassified(
                    reason=f"unknown_explicit_task_type:{explicit}",
                    metadata={"explicit_task_type": explicit},
                )
            return _base_route(
                explicit,
                reason="explicit_task_type",
            )

        operation = _normalized(requested_operation)
        if operation:
            task_type = OPERATION_ALIASES.get(operation, operation)
            if task_type in TASK_TYPES:
                return _base_route(task_type, reason="requested_operation")
            if operation in TOOL_TASK_MAP:
                base = _base_route(
                    TOOL_TASK_MAP[operation],
                    reason="requested_tool",
                )
                return _with_tool(base, operation, reason="requested_tool")

        attachment_kind = _normalized(attachment_type)
        if attachment_kind in ATTACHMENT_TYPE_MAP:
            return _base_route(
                ATTACHMENT_TYPE_MAP[attachment_kind],
                reason="structured_attachment_type",
            )

        suffix = (
            Path(str(attachment_path)).suffix.lower()
            if attachment_path else ""
        )
        if suffix in PDF_SUFFIXES:
            return _base_route("pdf_parse", reason="pdf_attachment")
        if suffix in IMAGE_SUFFIXES:
            return _base_route(
                "curve_extraction",
                reason="image_attachment",
            )

        data_plan = plan_materials_data_request(text)
        if data_plan and data_plan.get("tool") in TOOL_TASK_MAP:
            tool = str(data_plan["tool"])
            base = _base_route("material_property", reason="materials_data_planner")
            return _with_tool(base, tool, reason="materials_data_planner")

        xrd_match = plan_local_xrd_match_request(text)
        if xrd_match and xrd_match.get("tool") == "match_xrd_phases":
            route = _base_route("xrd_analysis", reason="xrd_phase_planner")
            return _with_tool(route, "match_xrd_phases", reason="xrd_phase_planner")

        xrd_prediction = plan_xrd_prediction_request(text)
        if xrd_prediction and xrd_prediction.get("tool") == "predict_xrd_peaks":
            route = _base_route("xrd_analysis", reason="xrd_prediction_planner")
            return _with_tool(route, "predict_xrd_peaks", reason="xrd_prediction_planner")

        material_plan = plan_materials_project_request(text)
        if material_plan and material_plan.get("tool"):
            tool = str(material_plan["tool"])
            if tool in TOOL_TASK_MAP:
                base = _base_route(
                    TOOL_TASK_MAP[tool],
                    reason="materials_project_planner",
                )
                return _with_tool(
                    base,
                    tool,
                    reason="materials_project_planner",
                )

        families = spectrum_template_families(text)
        if families:
            base = _base_route(
                "spectrum_analysis",
                reason="spectrum_template_intent",
            )
            return TaskRoute(
                task_type=base.task_type,
                required_tools=base.required_tools,
                required_inputs=base.required_inputs,
                execution_plan=base.execution_plan,
                verification_requirements=base.verification_requirements,
                expected_artifacts=base.expected_artifacts,
                status=base.status,
                route_source=base.route_source,
                reason=base.reason,
                workflow_id=base.workflow_id,
                metadata={"spectrum_families": families},
            )

        attachment_present = attachment_path is not None or attachment_type is not None
        request_route = route_request(
            text,
            attachment_path=attachment_path,
            answer_mode=answer_mode,
        )
        route_name = str(request_route.get("route") or "")
        if route_name in {
            "illustrative_spectrum_template",
            "illustrative_spectrum_template_batch",
        }:
            return _base_route(
                "spectrum_analysis",
                reason="existing_request_router_template",
            )
        if route_name in {"structured_material", "structured_material_batch"}:
            return _base_route(
                "material_structure",
                reason="existing_request_router_structured_material",
            )
        if attachment_present and route_name in {
            "deterministic_pdf",
            "pdf_with_explanation",
        }:
            return _base_route("pdf_parse", reason="existing_request_router_pdf")
        if answer_mode == "knowledge":
            return _base_route(
                "knowledge_qa",
                reason="explicit_knowledge_answer_mode",
            )

        if semantic_router is not None and text:
            semantic = semantic_router(text, TASK_TYPES)
            if isinstance(semantic, str):
                task_type = _normalized(semantic)
                metadata: dict[str, Any] = {}
            elif isinstance(semantic, Mapping):
                task_type = _normalized(
                    semantic.get("task_type")
                    or semantic.get("type")
                    or ""
                )
                metadata = dict(semantic.get("metadata") or {})
                if semantic.get("confidence") is not None:
                    metadata["semantic_confidence"] = semantic.get("confidence")
            else:
                task_type = ""
                metadata = {}
            if task_type in TASK_TYPES:
                base = _base_route(
                    task_type,
                    reason="semantic_router",
                )
                return TaskRoute(
                    task_type=base.task_type,
                    required_tools=base.required_tools,
                    required_inputs=base.required_inputs,
                    execution_plan=base.execution_plan,
                    verification_requirements=base.verification_requirements,
                    expected_artifacts=base.expected_artifacts,
                    status="contract_verified",
                    route_source="semantic_router",
                    reason="semantic_router",
                    workflow_id=base.workflow_id,
                    metadata=metadata,
                )

        return self._unclassified(
            reason="requires_semantic_planner",
            metadata={
                "existing_request_route": route_name or None,
                "requires_semantic_routing": True,
            },
        )

    @staticmethod
    def _unclassified(
        *,
        reason: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> TaskRoute:
        return TaskRoute(
            task_type="unclassified",
            required_tools=(),
            required_inputs=(),
            execution_plan=(),
            verification_requirements=(
                "semantic_route_required",
            ),
            expected_artifacts=(),
            status="needs_review",
            route_source="deterministic",
            reason=reason,
            workflow_id=None,
            metadata=dict(metadata or {}),
        )
