"""Build executable plans for the four core research workflows."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from agent.planning.contracts import ExecutionPlan, PlanStep
from agent.workflows.contracts import WORKFLOW_IDS


def _optional_args(
    values: Mapping[str, Any],
    keys: tuple[str, ...],
) -> dict[str, Any]:
    return {
        key: values[key]
        for key in keys
        if values.get(key) is not None
    }


def _paper_to_knowledge(inputs: Mapping[str, Any]) -> ExecutionPlan:
    pdf_path = str(inputs.get("pdf_path") or "").strip()
    if not pdf_path:
        raise ValueError("workflow paper_to_knowledge requires pdf_path")
    shared = {"pdf_path": pdf_path, **_optional_args(
        inputs,
        ("output_dir", "query"),
    )}
    output_dir = inputs.get("output_dir")
    figure_args = {
        "pdf_path": pdf_path,
        **({"output_dir": output_dir} if output_dir else {}),
        **_optional_args(inputs, ("query", "render_dpi")),
    }
    recipe_args = {
        "pdf_path": pdf_path,
        **({"output_dir": output_dir} if output_dir else {}),
        **_optional_args(
            inputs,
            ("project_id", "sample_id", "max_pages"),
        ),
    }
    steps = [
        PlanStep(
            step_id="parse",
            tool="extract_pdf_document",
            args={
                "pdf_path": pdf_path,
                **({"output_dir": output_dir} if output_dir else {}),
                **_optional_args(
                    inputs,
                    ("max_images", "min_image_height", "min_image_width"),
                ),
            },
            description="解析 PDF 文本、页码与图像",
        ),
        PlanStep(
            step_id="figures",
            tool="find_pdf_figures",
            args=figure_args,
            depends_on=["parse"],
            description="建立带图注与页码的 Figure 目录",
        ),
        PlanStep(
            step_id="recipe",
            tool="extract_pdf_recipe",
            args=recipe_args,
            depends_on=["parse"],
            description="提取实验配方草稿，保留人工审核边界",
        ),
    ]
    query = str(inputs.get("query") or "").strip()
    document_json = inputs.get("document_json")
    if document_json is None and output_dir:
        document_json = str(output_dir).rstrip("/\\") + "/document.json"
    if query and document_json:
        steps.append(PlanStep(
            step_id="search",
            tool="search_pdf_document",
            args={
                "document_json": str(document_json),
                "query": query,
                "top_k": int(inputs.get("top_k") or 5),
            },
            depends_on=["parse"],
            description="在解析后的页码级文档中检索证据",
        ))
    return ExecutionPlan(
        goal=str(inputs.get("goal") or "PDF 论文到可追溯知识"),
        planner_format="workflow_template",
        steps=steps,
        metadata={"workflow_id": "paper_to_knowledge"},
    )


def _paper_figures_to_curves(inputs: Mapping[str, Any]) -> ExecutionPlan:
    pdf_path = str(inputs.get("pdf_path") or "").strip()
    image_path = str(inputs.get("image_path") or "").strip()
    if not pdf_path and not image_path:
        raise ValueError(
            "workflow paper_figures_to_curves requires pdf_path or image_path"
        )
    steps: list[PlanStep] = []
    if pdf_path:
        steps.append(PlanStep(
            step_id="figures",
            tool="find_pdf_figures",
            args={
                "pdf_path": pdf_path,
                **_optional_args(
                    inputs,
                    ("query", "page", "output_dir", "render_dpi"),
                ),
            },
            description="定位待分析 Figure 及页码",
        ))
        steps.append(PlanStep(
            step_id="pdf_curves",
            tool="extract_pdf_figure_curves",
            args={
                "pdf_path": pdf_path,
                **_optional_args(
                    inputs,
                    (
                        "query", "page", "figure_label", "panel_id",
                        "output_dir", "curve_count", "render_dpi",
                    ),
                ),
            },
            depends_on=["figures"],
            description="执行论文图表到曲线的完整抽取工作流",
        ))
    if image_path:
        steps.append(PlanStep(
            step_id="image_curves",
            tool="extract_curves",
            args={
                "image_path": image_path,
                **_optional_args(
                    inputs,
                    (
                        "curve_count", "marker_hints", "output_id",
                        "progress_file", "pixel_only",
                    ),
                ),
            },
            description="从图像提取曲线并保留坐标空间",
        ))
    return ExecutionPlan(
        goal=str(inputs.get("goal") or "论文图表到材料曲线"),
        planner_format="workflow_template",
        steps=steps,
        metadata={"workflow_id": "paper_figures_to_curves"},
    )


def _material_structure_xrd(inputs: Mapping[str, Any]) -> ExecutionPlan:
    formula = str(inputs.get("formula") or "").strip()
    observed_peaks = inputs.get("observed_peaks")
    if not formula and not observed_peaks:
        raise ValueError(
            "workflow material_structure_xrd requires formula or observed_peaks"
        )
    steps: list[PlanStep] = []
    if formula:
        steps.append(PlanStep(
            step_id="composition",
            tool="parse_composition",
            args={"formula": formula},
            description="解析组成与元素信息",
        ))
        steps.append(PlanStep(
            step_id="xrd",
            tool="predict_xrd_peaks",
            args={
                "formula": formula,
                **_optional_args(
                    inputs,
                    ("phase", "a", "max_two_theta", "source", "material_id"),
                ),
            },
            depends_on=["composition"],
            description="从本地 CIF 或显式材料源计算理想粉末 XRD",
        ))
    if observed_peaks:
        steps.append(PlanStep(
            step_id="phase_match",
            tool="match_xrd_phases",
            args={
                "observed_peaks": list(observed_peaks),
                **_optional_args(
                    inputs,
                    (
                        "candidate_formula", "peak_tolerance_deg",
                        "min_relative_intensity", "max_two_theta", "top_k",
                    ),
                ),
            },
            description="用实测峰位筛查本地已验证 CIF 物相",
        ))
    return ExecutionPlan(
        goal=str(inputs.get("goal") or "材料结构与 XRD 分析"),
        planner_format="workflow_template",
        steps=steps,
        metadata={"workflow_id": "material_structure_xrd"},
    )


def _multi_source_evidence_qa(
    inputs: Mapping[str, Any],
) -> ExecutionPlan:
    steps: list[PlanStep] = []
    query = str(inputs.get("query") or inputs.get("question") or "").strip()
    if query:
        steps.append(PlanStep(
            step_id="literature",
            tool="search_literature",
            args={
                "query": query,
                "top_k": int(inputs.get("top_k") or 5),
            },
            description="检索本地文献快照并保留来源",
        ))
    formula = str(inputs.get("formula") or "").strip()
    if formula and inputs.get("include_composition", False):
        steps.append(PlanStep(
            step_id="composition",
            tool="parse_composition",
            args={"formula": formula},
            description="解析化学式，补齐结构化组成证据",
        ))
    identifiers = inputs.get("identifiers")
    if identifiers:
        steps.append(PlanStep(
            step_id="comparison",
            tool="compare_materials",
            args={
                "identifiers": list(identifiers),
                "properties": list(inputs.get("properties") or []),
            },
            description="查询多材料确定性性质矩阵",
        ))
    elif formula and inputs.get("include_property", False):
        steps.append(PlanStep(
            step_id="property",
            tool="discover_materials",
            args={
                "formula": formula,
                **(
                    {"properties": list(inputs.get("properties") or [])}
                    if inputs.get("properties") else {}
                ),
            },
            description="查询结构化材料性质",
        ))
    if not steps:
        raise ValueError(
            "workflow multi_source_evidence_qa requires query, formula or identifiers"
        )
    return ExecutionPlan(
        goal=str(inputs.get("goal") or "多源证据材料问答"),
        planner_format="workflow_template",
        steps=steps,
        metadata={"workflow_id": "multi_source_evidence_qa"},
    )


BUILDERS = {
    "paper_to_knowledge": _paper_to_knowledge,
    "paper_figures_to_curves": _paper_figures_to_curves,
    "material_structure_xrd": _material_structure_xrd,
    "multi_source_evidence_qa": _multi_source_evidence_qa,
}


def build_workflow_plan(
    workflow_id: str,
    inputs: Mapping[str, Any],
) -> ExecutionPlan:
    """Create a validated-shape plan for one supported workflow."""
    normalized = str(workflow_id or "").strip()
    if normalized not in WORKFLOW_IDS or normalized not in BUILDERS:
        raise ValueError(f"unsupported workflow_id: {normalized}")
    if not isinstance(inputs, Mapping):
        raise TypeError("workflow inputs must be a mapping")
    return BUILDERS[normalized](inputs)
