"""Task-level execution for the research-task evaluation set.

The runner maps generic task types and structured operation fields to real
tools.  It does not special-case case identifiers: missing inputs, unavailable
network permissions, write confirmations and data-license boundaries are
reported as explicit blocked outcomes instead of being turned into fake
successes.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

from agent.execution import ToolExecutor
from agent.secret_safety import sanitize_value
from agent.tool_contracts import ToolCallPolicy
from agent.tool_registry import (
    load_callable_tools,
    load_tool_contracts,
    load_tool_policies,
)
from agent.trace_store import ToolTraceStore
from agent.workflows.contracts import TaskRoute
from agent.workflows.router import TaskRouter
from agent.workflows.trace_bundle import TraceBundleBuilder, collect_artifacts
from agent.workflows.verifier import AgentTaskVerifier


RESEARCH_TASK_RESULT_SCHEMA = "mat-ai/research-task-execution/v1"
BLOCKED_VERIFICATION_SCHEMA = "mat-ai/agent-verification/v1"

DEFAULT_GOVERNANCE_DATASET_REL = "data/governance/matcurvs_l1_stage4_v1"
DEFAULT_EXTERNAL_REGISTRY_REL = (
    "data/external/registry/stage9_2_3_external_dataset_registry.json"
)

NETWORK_TOOLS = frozenset({
    "search_online_literature",
    "discover_materials",
    "compare_materials",
})

NETWORK_DATA_SOURCE_TOOLS = frozenset({
    "discover_materials",
    "compare_materials",
})

_FORMULA_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])(?:[A-Z][a-z]?\d*)+(?![A-Za-z])"
)
_MP_ID_RE = re.compile(r"\bmp-[a-z0-9]*\d[a-z0-9]*\b", re.IGNORECASE)
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_identifier(value: str) -> str:
    normalized = _SAFE_ID_RE.sub("_", str(value or "").strip()).strip("._")
    return normalized[:120] or "task"


def _normalize_operation(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _question(inputs: Mapping[str, Any]) -> str:
    return str(
        inputs.get("question")
        or inputs.get("query")
        or inputs.get("prompt")
        or ""
    ).strip()


def _infer_formula(text: str) -> str | None:
    """Extract a formula candidate without treating English words as elements."""
    try:
        from mcp_servers.structure import normalize_formula
    except Exception:
        return None
    for match in _FORMULA_TOKEN_RE.finditer(str(text or "")):
        token = match.group(0)
        normalized = normalize_formula(token)
        if not normalized:
            continue
        # Prefer formulas with an explicit count or multiple element symbols.
        if re.search(r"\d", normalized) or len(normalized) >= 2:
            return normalized
    return None


def _formula_from_inputs(inputs: Mapping[str, Any]) -> str | None:
    explicit = str(inputs.get("formula") or "").strip()
    if explicit:
        return explicit
    return _infer_formula(_question(inputs))


def _properties_from_inputs(inputs: Mapping[str, Any]) -> list[str]:
    explicit = inputs.get("properties")
    if isinstance(explicit, Sequence) and not isinstance(explicit, (str, bytes)):
        values = [str(item).strip() for item in explicit if str(item).strip()]
        if values:
            return list(dict.fromkeys(values))
    text = _question(inputs).lower()
    found: list[str] = []
    rules = (
        (("带隙", "band_gap", "band gap", "bandgap"), "band_gap"),
        (("密度", "density"), "density"),
        (("形成能", "formation energy", "formation_energy"), "formation_energy_per_atom"),
        (("高于凸包", "凸包", "e_hull", "energy_above_hull"), "energy_above_hull"),
        (("体积", "volume"), "volume"),
        (("晶体体系", "晶系", "crystal_system"), "crystal_system"),
        (("空间群", "space_group"), "space_group"),
    )
    for tokens, property_name in rules:
        if any(token in text for token in tokens) and property_name not in found:
            found.append(property_name)
    return found


def _target_from_inputs(inputs: Mapping[str, Any]) -> str:
    explicit = str(inputs.get("target") or "").strip()
    if explicit:
        return explicit
    properties = _properties_from_inputs(inputs)
    return properties[0] if properties else "band_gap"


def _curve_task_from_inputs(inputs: Mapping[str, Any]) -> str:
    explicit = str(inputs.get("task") or "").strip()
    if explicit:
        return explicit
    text = _question(inputs).lower()
    if "raman" in text or "拉曼" in text:
        if "id/ig" in text or "i_d" in text or "i/g" in text or "面积比" in text:
            return "raman_id_ig_ratio"
        return "raman_top3_peaks"
    if "xrd" in text or "衍射" in text:
        return "peaks"
    return "peaks"


def _curve_count_from_inputs(inputs: Mapping[str, Any]) -> int | None:
    explicit = inputs.get("curve_count")
    if explicit is not None:
        try:
            return max(1, int(explicit))
        except (TypeError, ValueError):
            return None
    text = _question(inputs)
    patterns = (
        (r"两条|2\s*条|two\s+curves?", 2),
        (r"三条|3\s*条|three\s+curves?", 3),
        (r"四条|4\s*条|four\s+curves?", 4),
    )
    for pattern, count in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return count
    return None


def _with_optional(
    values: Mapping[str, Any],
    keys: Sequence[str],
) -> dict[str, Any]:
    return {
        key: values[key]
        for key in keys
        if values.get(key) is not None
    }


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def _redact_paths(value: Any, root: Path) -> Any:
    """Keep project paths relative and reduce external absolute paths to names."""
    root_resolved = root.resolve()
    if isinstance(value, Mapping):
        return {
            str(key): _redact_paths(nested, root_resolved)
            for key, nested in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_paths(item, root_resolved) for item in value]
    if isinstance(value, str) and value.startswith(os.sep):
        try:
            candidate = Path(value).expanduser().resolve()
            return candidate.relative_to(root_resolved).as_posix()
        except (OSError, ValueError):
            return Path(value).name
    return value


def _safe_payload(value: Any, root: Path) -> Any:
    return sanitize_value(_redact_paths(value, root))


def _structure_service(
    path: str,
    neighbor_cutoff_A: float = 3.0,
) -> dict[str, Any]:
    from model_services.structure import CrystalStructureService

    report = CrystalStructureService().analyze_file(
        path,
        neighbor_cutoff_A=float(neighbor_cutoff_A),
    )
    status = "ok" if report.get("ok") else "needs_review"
    return {
        "status": status,
        "result": report,
        "source": "model_services.structure:CrystalStructureService",
        "review_required": not bool(report.get("ok")),
        "caveat": "结果仅包含结构解析和几何检查，不表示能量、力或化学键能预测。",
    }


def _spectrum_template_generator(
    families: Sequence[str],
    output_dir: str,
) -> dict[str, Any]:
    from agent.spectrum_templates import render_spectrum_templates

    normalized = [str(item).strip().lower() for item in families if str(item).strip()]
    files = render_spectrum_templates(normalized, output_dir)
    if not files:
        return {
            "status": "needs_review",
            "result": {
                "families": normalized,
                "figure_files": [],
                "illustrative_only": True,
            },
            "source": "local_renderer:spectrum_template_generator",
            "review_required": True,
            "caveat": "未识别到可生成的谱图家族。",
        }
    return {
        "status": "ok",
        "result": {
            "families": normalized,
            "figure_files": files,
            "artifact_files": files,
            "illustrative_only": True,
        },
        "source": "local_renderer:spectrum_template_generator",
        "caveat": "示意图模板，不是实测谱图，不进入定量分析链路。",
    }


def _governance_dataset_audit(output_dir: str) -> dict[str, Any]:
    from matcurvs_patch.data_governance.validation import (
        validate_governance_dataset,
    )

    report = validate_governance_dataset(output_dir)
    ok = bool(report.get("ok"))
    return {
        "status": "ok" if ok else "needs_review",
        "result": report,
        "source": "local_governance:validate_governance_dataset",
        "review_required": not ok,
        "caveat": "只读治理审计；结果不自动授权公开分发或修改既有数据划分。",
    }


def _external_dataset_registry_audit(registry_path: str) -> dict[str, Any]:
    path = Path(registry_path).expanduser().resolve()
    if not path.is_file():
        return {
            "status": "error",
            "error": "registry_missing",
            "source": "local_governance:external_dataset_registry_audit",
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "error",
            "error": f"registry_invalid_json: {type(exc).__name__}",
            "source": "local_governance:external_dataset_registry_audit",
        }
    records = payload.get("records") if isinstance(payload, Mapping) else None
    if not isinstance(records, list):
        records = []
    required = (
        "dataset_id",
        "source_url",
        "version",
        "license_status",
        "access_method",
        "review_status",
    )
    summarized: list[dict[str, Any]] = []
    pending_ids: list[str] = []
    missing_by_id: dict[str, list[str]] = {}
    for item in records:
        if not isinstance(item, Mapping):
            continue
        dataset_id = str(item.get("dataset_id") or "<missing>")
        missing = [key for key in required if item.get(key) in {None, ""}]
        if missing:
            missing_by_id[dataset_id] = missing
        license_status = str(item.get("license_status") or "unknown")
        review_status = str(item.get("review_status") or "pending_review")
        if (
            license_status in {"unknown", "pending_review", "review_required"}
            or review_status in {"unknown", "pending_review"}
            or item.get("license_verified") is not True
        ):
            pending_ids.append(dataset_id)
        summarized.append({
            "dataset_id": dataset_id,
            "source_url": item.get("source_url"),
            "version": item.get("version"),
            "access_method": item.get("access_method"),
            "license_status": license_status,
            "license_verified": item.get("license_verified"),
            "commercial_use": item.get("commercial_use"),
            "redistribution": item.get("redistribution"),
            "download_allowed": item.get("download_allowed"),
            "training_allowed": item.get("training_allowed"),
            "evaluation_allowed": item.get("evaluation_allowed"),
            "service_exposure_allowed": item.get("service_exposure_allowed"),
            "review_status": review_status,
        })
    schema_ok = (
        isinstance(payload, Mapping)
        and payload.get("schema_version")
        == "mat-ai/external-dataset-registry/v1"
    )
    status = "ok" if schema_ok and not missing_by_id and not pending_ids else "needs_review"
    return {
        "status": status,
        "result": {
            "schema_version": payload.get("schema_version"),
            "schema_valid": schema_ok,
            "registry_sha256": _sha256_file(path),
            "record_count": len(summarized),
            "records": summarized,
            "missing_fields": missing_by_id,
            "pending_license_review": pending_ids,
            "downloads_performed": False,
            "registry_modified": False,
        },
        "source": "local_governance:external_dataset_registry_audit",
        "review_required": status != "ok",
        "caveat": "只读许可与接入审计；未确认许可的字段保持 pending，不执行下载或训练。",
    }


@dataclass(frozen=True)
class PlannedToolCall:
    step_id: str
    tool: str
    args: dict[str, Any]
    environment: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CaseExecutionPlan:
    calls: tuple[PlannedToolCall, ...] = ()
    blocked_execution_status: str | None = None
    blocked_reason: dict[str, Any] | None = None
    boundary: str = ""


def _blocked(
    execution_status: str,
    code: str,
    message: str,
    *,
    missing_fields: Sequence[str] = (),
    boundary: str = "",
) -> CaseExecutionPlan:
    reason: dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if missing_fields:
        reason["missing_fields"] = list(missing_fields)
    return CaseExecutionPlan(
        blocked_execution_status=execution_status,
        blocked_reason=reason,
        boundary=boundary,
    )


class ResearchTaskRunner:
    """Execute one generic research-task case through existing tools."""

    def __init__(
        self,
        root: str | Path,
        *,
        output_dir: str | Path | None = None,
        tools: Mapping[str, Callable[..., Any]] | None = None,
        policies: Mapping[str, ToolCallPolicy] | None = None,
        contracts: Mapping[str, Any] | None = None,
        include_online: bool = False,
        allow_confirmed_writes: bool = False,
        verifier: AgentTaskVerifier | None = None,
        trace_builder: TraceBundleBuilder | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.output_dir = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else self.root / "data/reports/stage11"
        )
        self.artifact_root = self.output_dir / "task_artifacts"
        self.include_online = bool(include_online)
        self.allow_confirmed_writes = bool(allow_confirmed_writes)
        self.verifier = verifier or AgentTaskVerifier()
        self.trace_builder = trace_builder or TraceBundleBuilder()
        self.router = TaskRouter()
        self.contracts = (
            dict(contracts)
            if contracts is not None
            else load_tool_contracts()
        )
        self.policies = (
            dict(policies)
            if policies is not None
            else load_tool_policies()
        )
        self.tools = self._build_tools(tools)
        self.executor = ToolExecutor(
            tools=self.tools,
            policies=self.policies,
            versions={
                str(name): str(getattr(contract, "version", "1.0"))
                for name, contract in self.contracts.items()
            },
            default_timeout_seconds=300,
            fallback_max_tries=1,
            default_backoff_seconds=0.0,
        )

    def _build_tools(
        self,
        injected: Mapping[str, Callable[..., Any]] | None,
    ) -> dict[str, Callable[..., Any]]:
        available: dict[str, Callable[..., Any]] = {}
        if injected is None:
            available.update(load_callable_tools())
        available.update({
            "structure_service": _structure_service,
            "spectrum_template_generator": _spectrum_template_generator,
            "governance_dataset_audit": _governance_dataset_audit,
            "external_dataset_registry_audit": _external_dataset_registry_audit,
        })
        if injected is not None:
            available.update(dict(injected))
        return available

    def _artifact_dir(self, case_id: str, *parts: str) -> Path:
        return self.artifact_root.joinpath(_safe_identifier(case_id), *parts)

    def _resolve_input_file(
        self,
        inputs: Mapping[str, Any],
        keys: Sequence[str],
    ) -> tuple[Path | None, str | None, str | None]:
        for key in keys:
            raw = inputs.get(key)
            if raw is None or str(raw).strip() == "":
                continue
            candidate = Path(str(raw)).expanduser()
            if not candidate.is_absolute():
                candidate = self.root / candidate
            candidate = candidate.resolve()
            if not candidate.is_file():
                try:
                    display = candidate.relative_to(self.root).as_posix()
                except ValueError:
                    display = candidate.name
                return None, key, f"输入文件不存在：{display}"
            return candidate, key, None
        return None, None, None

    def _resolve_directory(
        self,
        inputs: Mapping[str, Any],
        keys: Sequence[str],
    ) -> tuple[Path | None, str | None, str | None]:
        for key in keys:
            raw = inputs.get(key)
            if raw is None or str(raw).strip() == "":
                continue
            candidate = Path(str(raw)).expanduser()
            if not candidate.is_absolute():
                candidate = self.root / candidate
            candidate = candidate.resolve()
            if not candidate.is_dir():
                try:
                    display = candidate.relative_to(self.root).as_posix()
                except ValueError:
                    display = candidate.name
                return None, key, f"输入目录不存在：{display}"
            return candidate, key, None
        return None, None, None

    @staticmethod
    def _expected_tools(case: Mapping[str, Any]) -> tuple[str, ...]:
        value = case.get("expected_tools")
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            return ()
        return tuple(str(item) for item in value if str(item).strip())

    def _plan_case(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        task_type = str(case.get("task_type") or "").strip()
        planners = {
            "literature_search": self._plan_literature,
            "pdf_parse": self._plan_pdf,
            "knowledge_qa": self._plan_knowledge_qa,
            "material_structure": self._plan_structure,
            "material_property": self._plan_property,
            "curve_extraction": self._plan_curve_extraction,
            "xrd_analysis": self._plan_xrd,
            "spectrum_analysis": self._plan_spectrum,
            "data_governance": self._plan_governance,
            "eln": self._plan_eln,
        }
        planner = planners.get(task_type)
        if planner is None:
            return _blocked(
                "blocked_requires_input",
                "unsupported_task_type",
                f"任务类型没有可执行处理器：{task_type or '<empty>'}",
            )
        return planner(case, inputs)

    def _plan_literature(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        query = _question(inputs)
        if not query:
            return _blocked(
                "blocked_requires_input",
                "missing_query",
                "文献检索需要 question 或 query。",
                missing_fields=("question",),
            )
        expected = self._expected_tools(case)
        operation = _normalize_operation(inputs.get("requested_operation"))
        online = (
            operation == "online_literature_search"
            or "search_online_literature" in expected
        )
        tool = "search_online_literature" if online else "search_literature"
        args: dict[str, Any] = {
            "query": query,
            "top_k": int(inputs.get("top_k") or 5),
        }
        if online:
            args.update(_with_optional(
                inputs,
                ("providers", "since_year", "timeout_seconds"),
            ))
        else:
            index_path, _, error = self._resolve_input_file(
                inputs,
                ("index_path",),
            )
            if error:
                return _blocked(
                    "blocked_requires_input",
                    "invalid_index_path",
                    error,
                )
            if index_path is not None:
                args["index_path"] = str(index_path)
        return CaseExecutionPlan(
            calls=(PlannedToolCall("retrieve", tool, args),),
            boundary="本地检索只代表当前静态索引快照；在线检索需要显式开启网络。",
        )

    def _plan_pdf(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        pdf_path, _, error = self._resolve_input_file(
            inputs,
            ("pdf_path", "document_path", "attachment_path"),
        )
        if error:
            return _blocked("blocked_requires_input", "invalid_pdf_path", error)
        if pdf_path is None:
            return _blocked(
                "blocked_requires_input",
                "missing_pdf_path",
                "PDF 解析任务没有提供实际文件路径。",
                missing_fields=("pdf_path",),
            )
        expected = self._expected_tools(case) or ("extract_pdf_document",)
        output_dir = self._artifact_dir(
            str(case.get("case_id") or "pdf"),
            "pdf",
        )
        calls: list[PlannedToolCall] = []
        for index, tool in enumerate(expected, 1):
            if tool == "extract_pdf_document":
                args = {
                    "pdf_path": str(pdf_path),
                    "output_dir": str(output_dir),
                    **_with_optional(
                        inputs,
                        ("max_images", "min_image_height", "min_image_width"),
                    ),
                }
            elif tool == "find_pdf_figures":
                args = {
                    "pdf_path": str(pdf_path),
                    "output_dir": str(output_dir),
                    **_with_optional(inputs, ("query", "page", "render_dpi")),
                }
            elif tool == "extract_pdf_recipe":
                args = {
                    "pdf_path": str(pdf_path),
                    "output_dir": str(output_dir),
                    **_with_optional(
                        inputs,
                        ("project_id", "sample_id", "max_pages"),
                    ),
                }
            elif tool == "search_pdf_document":
                document_json = inputs.get("document_json") or (
                    output_dir / "document.json"
                )
                query = _question(inputs)
                if not query:
                    return _blocked(
                        "blocked_requires_input",
                        "missing_pdf_query",
                        "PDF 文档检索缺少 query。",
                        missing_fields=("query",),
                    )
                args = {
                    "document_json": str(document_json),
                    "query": query,
                    "top_k": int(inputs.get("top_k") or 5),
                }
            elif tool == "extract_pdf_figure_curves":
                args = {
                    "pdf_path": str(pdf_path),
                    "output_dir": str(output_dir),
                    **_with_optional(
                        inputs,
                        (
                            "query",
                            "page",
                            "figure_label",
                            "panel_id",
                            "curve_count",
                            "render_dpi",
                        ),
                    ),
                }
            else:
                return _blocked(
                    "blocked_requires_input",
                    "unsupported_pdf_tool",
                    f"当前 PDF 处理器不支持工具：{tool}",
                )
            calls.append(PlannedToolCall(f"pdf_{index}", tool, args))
        return CaseExecutionPlan(
            calls=tuple(calls),
            boundary="PDF 产物保留页码、图注和人工复核边界，不把配方草稿当成已确认实验。",
        )

    def _plan_knowledge_qa(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        question = _question(inputs)
        if not question:
            return _blocked(
                "blocked_requires_input",
                "missing_question",
                "知识问答需要 question。",
                missing_fields=("question",),
            )
        return CaseExecutionPlan(
            calls=(
                PlannedToolCall(
                    "retrieve_evidence",
                    "search_literature",
                    {"query": question, "top_k": int(inputs.get("top_k") or 5)},
                ),
            ),
            boundary="本地知识问答只以检索到的索引片段作为证据，不伪装为实时数据库。",
        )

    def _plan_structure(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        expected = self._expected_tools(case)
        wants_structure_file = (
            "structure_service" in expected
            or _normalize_operation(inputs.get("attachment_type")) == "cif"
            or bool(inputs.get("structure_path") or inputs.get("cif_path"))
        )
        if wants_structure_file:
            path, _, error = self._resolve_input_file(
                inputs,
                ("structure_path", "cif_path", "attachment_path"),
            )
            if error:
                return _blocked("blocked_requires_input", "invalid_structure_path", error)
            if path is None:
                return _blocked(
                    "blocked_requires_input",
                    "missing_structure_path",
                    "结构文件任务没有提供 CIF/POSCAR 文件路径。",
                    missing_fields=("structure_path",),
                )
            args = {
                "path": str(path),
                "neighbor_cutoff_A": float(inputs.get("neighbor_cutoff_A") or 3.0),
            }
            return CaseExecutionPlan(
                calls=(
                    PlannedToolCall("analyze_structure_file", "structure_service", args),
                ),
                boundary="只返回结构解析、晶格和周期邻居图；邻居距离不能当作键能。",
            )

        formula = _formula_from_inputs(inputs)
        if not formula:
            return _blocked(
                "blocked_requires_input",
                "missing_formula",
                "结构查询缺少化学式。",
                missing_fields=("formula",),
            )
        tools = expected or ("parse_composition", "analyze_structure")
        calls: list[PlannedToolCall] = []
        for index, tool in enumerate(tools, 1):
            if tool in {"parse_composition", "analyze_structure", "resolve_material"}:
                calls.append(
                    PlannedToolCall(
                        f"structure_{index}",
                        tool,
                        {"formula": formula}
                        if tool != "resolve_material"
                        else {"query": formula},
                    )
                )
            else:
                return _blocked(
                    "blocked_requires_input",
                    "unsupported_structure_tool",
                    f"当前结构处理器不支持工具：{tool}",
                )
        return CaseExecutionPlan(
            calls=tuple(calls),
            boundary="化学式解析与结构检查是确定性结果，不包含稳定性或实验性能结论。",
        )

    def _plan_property(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        expected = self._expected_tools(case)
        operation = _normalize_operation(inputs.get("requested_operation"))
        if not operation and expected:
            operation = _normalize_operation(expected[0])

        if operation == "predict_property":
            formula = _formula_from_inputs(inputs)
            if not formula:
                return _blocked(
                    "blocked_requires_input",
                    "missing_formula",
                    "性质预测需要化学式。",
                    missing_fields=("formula",),
                )
            args = {
                "formula": formula,
                "target": _target_from_inputs(inputs),
            }
            if inputs.get("model_path"):
                args["model_path"] = str(inputs["model_path"])
            return CaseExecutionPlan(
                calls=(
                    PlannedToolCall("predict_property", "predict_property", args),
                ),
                boundary="模型预测仅适用于其训练范围和组成特征，不代表实验测量或校准置信度。",
            )

        if operation == "discover_materials":
            material_id = str(inputs.get("material_id") or "").strip()
            if not material_id:
                matches = _MP_ID_RE.findall(_question(inputs))
                material_id = matches[0] if matches else ""
            formula = _formula_from_inputs(inputs)
            args: dict[str, Any] = {}
            if material_id:
                args["material_id"] = material_id
            elif formula:
                args["formula"] = formula
            args.update(_with_optional(
                inputs,
                (
                    "elements",
                    "exclude_elements",
                    "chemsys",
                    "band_gap_min",
                    "band_gap_max",
                    "energy_above_hull_min",
                    "energy_above_hull_max",
                    "formation_energy_per_atom_min",
                    "formation_energy_per_atom_max",
                    "is_stable",
                    "is_metal",
                    "crystal_system",
                    "nelements_min",
                    "nelements_max",
                    "sort_by",
                    "descending",
                    "limit",
                ),
            ))
            if not args:
                return _blocked(
                    "blocked_requires_input",
                    "missing_material_query",
                    "Materials Project 查询缺少 mp-id、化学式或筛选条件。",
                    missing_fields=("material_id_or_formula",),
                )
            return CaseExecutionPlan(
                calls=(PlannedToolCall("discover_property", "discover_materials", args),),
                boundary="Materials Project 查询结果来自其计算数据库，不是实验测量。",
            )

        if operation == "compare_materials":
            raw_identifiers = inputs.get("identifiers")
            identifiers: list[str] = []
            if isinstance(raw_identifiers, Sequence) and not isinstance(
                raw_identifiers, (str, bytes)
            ):
                identifiers = [str(item).strip() for item in raw_identifiers if str(item).strip()]
            if not identifiers:
                identifiers = list(dict.fromkeys(_MP_ID_RE.findall(_question(inputs))))
            if len(identifiers) < 2:
                return _blocked(
                    "blocked_requires_input",
                    "missing_compare_identifiers",
                    "材料对比至少需要两个明确的材料标识或化学式。",
                    missing_fields=("identifiers",),
                )
            args = {"identifiers": identifiers}
            properties = _properties_from_inputs(inputs)
            if properties:
                args["properties"] = properties
            return CaseExecutionPlan(
                calls=(PlannedToolCall("compare_properties", "compare_materials", args),),
                boundary="多材料性质矩阵只做确定性并排和来源标注，不生成无偏好排序。",
            )

        return _blocked(
            "blocked_requires_input",
            "unsupported_property_operation",
            "材料性质任务缺少可识别的 requested_operation。",
            missing_fields=("requested_operation",),
        )

    def _image_curve_call(
        self,
        case_id: str,
        inputs: Mapping[str, Any],
        image_path: Path,
        step_id: str,
    ) -> PlannedToolCall:
        args: dict[str, Any] = {
            "image_path": str(image_path),
            "output_id": str(inputs.get("output_id") or f"stage11_{_safe_identifier(case_id)}"),
        }
        curve_count = _curve_count_from_inputs(inputs)
        if curve_count is not None:
            args["curve_count"] = curve_count
        args.update(_with_optional(
            inputs,
            ("curve_count_source", "pixel_only", "marker_hints", "progress_file"),
        ))
        return PlannedToolCall(
            step_id,
            "extract_curves",
            args,
            environment={
                "MATCURVS_CACHE_ROOT": str(
                    self._artifact_dir(case_id, "matcurvs_cache")
                ),
                "MATCURVS_OUTPUT_ROOT": str(
                    self._artifact_dir(case_id, "matcurvs_outputs")
                ),
            },
        )

    def _plan_curve_extraction(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        case_id = str(case.get("case_id") or "curve")
        expected = self._expected_tools(case)
        attachment_type = _normalize_operation(inputs.get("attachment_type"))
        pdf_operation = (
            attachment_type == "pdf"
            or "extract_pdf_figure_curves" in expected
        )
        if pdf_operation:
            pdf_path, _, error = self._resolve_input_file(
                inputs,
                ("pdf_path", "document_path", "attachment_path"),
            )
            if error:
                return _blocked("blocked_requires_input", "invalid_pdf_path", error)
            if pdf_path is None:
                return _blocked(
                    "blocked_requires_input",
                    "missing_pdf_path",
                    "论文 Figure 曲线提取缺少 PDF 路径。",
                    missing_fields=("pdf_path",),
                )
            output_dir = self._artifact_dir(case_id, "pdf_figures")
            calls: list[PlannedToolCall] = []
            for index, tool in enumerate(
                expected or ("find_pdf_figures", "extract_pdf_figure_curves"),
                1,
            ):
                if tool == "find_pdf_figures":
                    args = {
                        "pdf_path": str(pdf_path),
                        "output_dir": str(output_dir),
                        **_with_optional(inputs, ("query", "page", "render_dpi")),
                    }
                elif tool == "extract_pdf_figure_curves":
                    args = {
                        "pdf_path": str(pdf_path),
                        "output_dir": str(output_dir),
                        **_with_optional(
                            inputs,
                            (
                                "query",
                                "page",
                                "figure_label",
                                "panel_id",
                                "curve_count",
                                "render_dpi",
                            ),
                        ),
                    }
                else:
                    return _blocked(
                        "blocked_requires_input",
                        "unsupported_pdf_curve_tool",
                        f"当前 Figure 曲线处理器不支持工具：{tool}",
                    )
                calls.append(PlannedToolCall(f"curve_{index}", tool, args))
            return CaseExecutionPlan(
                calls=tuple(calls),
                boundary="Figure、页码和坐标空间必须同时保留；像素坐标不能写成真实物理量。",
            )

        image_path, _, error = self._resolve_input_file(
            inputs,
            (
                "image_path",
                "chart_image_path",
                "spectrum_image_path",
                "attachment_path",
            ),
        )
        if error:
            return _blocked("blocked_requires_input", "invalid_image_path", error)
        if image_path is None:
            return _blocked(
                "blocked_requires_input",
                "missing_image_path",
                "曲线提取任务没有提供实际图像路径。",
                missing_fields=("image_path",),
            )
        return CaseExecutionPlan(
            calls=(
                self._image_curve_call(
                    case_id,
                    inputs,
                    image_path,
                    "extract_curves",
                ),
            ),
            boundary="提取结果保留坐标空间和降级原因；未标定的像素坐标不换算成物理量。",
        )

    def _plan_xrd(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        case_id = str(case.get("case_id") or "xrd")
        expected = self._expected_tools(case)
        observed = inputs.get("observed_peaks")
        if observed is not None or "match_xrd_phases" in expected:
            if not isinstance(observed, Sequence) or isinstance(observed, (str, bytes)):
                observed = []
            peaks: list[float] = []
            for item in observed:
                try:
                    peaks.append(float(item))
                except (TypeError, ValueError):
                    continue
            if len(peaks) < 2:
                return _blocked(
                    "blocked_requires_input",
                    "missing_observed_peaks",
                    "物相筛查至少需要两个实测 2θ 峰位。",
                    missing_fields=("observed_peaks",),
                )
            args = {"observed_peaks": peaks}
            args.update(_with_optional(
                inputs,
                (
                    "candidate_formula",
                    "peak_tolerance_deg",
                    "min_relative_intensity",
                    "max_two_theta",
                    "top_k",
                ),
            ))
            return CaseExecutionPlan(
                calls=(PlannedToolCall("match_xrd_phases", "match_xrd_phases", args),),
                boundary="候选物相只来自本地已验证 CIF 库，不能仅凭峰位断言唯一物相。",
            )

        image_path, _, error = self._resolve_input_file(
            inputs,
            ("image_path", "xrd_image_path", "attachment_path"),
        )
        image_requested = (
            "analyze_xrd_image" in expected
            or _normalize_operation(inputs.get("attachment_type")) == "xrd_image"
        )
        if image_requested:
            if error:
                return _blocked("blocked_requires_input", "invalid_image_path", error)
            if image_path is None:
                return _blocked(
                    "blocked_requires_input",
                    "missing_xrd_image_path",
                    "XRD 图像分析缺少图像路径。",
                    missing_fields=("image_path",),
                )
            args = {
                "image_path": str(image_path),
                "top_n": int(inputs.get("top_n") or 8),
            }
            return CaseExecutionPlan(
                calls=(PlannedToolCall("analyze_xrd_image", "analyze_xrd_image", args),),
                boundary="图像峰位保留像素坐标；没有可读刻度时拒绝换算为 2θ 或结合能。",
            )

        formula = _formula_from_inputs(inputs)
        if not formula:
            return _blocked(
                "blocked_requires_input",
                "missing_xrd_formula_or_peaks",
                "XRD 任务缺少化学式、实测峰位或图像路径。",
                missing_fields=("formula_or_observed_peaks",),
            )
        args = {
            "formula": formula,
            "source": str(inputs.get("source") or "local"),
            "max_two_theta": float(inputs.get("max_two_theta") or 90.0),
        }
        args.update(_with_optional(inputs, ("phase", "a")))
        return CaseExecutionPlan(
            calls=(PlannedToolCall("predict_xrd_peaks", "predict_xrd_peaks", args),),
            boundary="理想粉末衍射计算不包含应变、织构、择优取向或非晶相。",
        )

    def _plan_spectrum(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        from agent.spectrum_intent import spectrum_template_families

        case_id = str(case.get("case_id") or "spectrum")
        expected = self._expected_tools(case)
        question = _question(inputs)
        families = spectrum_template_families(question)
        if (
            _normalize_operation(inputs.get("requested_operation")) == "spectrum_analysis"
            or "spectrum_template_generator" in expected
        ):
            if not families:
                return _blocked(
                    "blocked_requires_input",
                    "missing_spectrum_families",
                    "无法从问题中识别要生成示例的谱图家族。",
                    missing_fields=("spectrum_families",),
                )
            output_dir = self._artifact_dir(case_id, "spectrum_templates")
            return CaseExecutionPlan(
                calls=(
                    PlannedToolCall(
                        "generate_templates",
                        "spectrum_template_generator",
                        {
                            "families": families,
                            "output_dir": str(output_dir),
                        },
                    ),
                ),
                boundary="输出明确标注 illustrative_only；示意图不是实测数据。",
            )

        calls: list[PlannedToolCall] = []
        if "extract_curves" in expected or not expected:
            image_path, _, error = self._resolve_input_file(
                inputs,
                (
                    "image_path",
                    "chart_image_path",
                    "spectrum_image_path",
                    "attachment_path",
                ),
            )
            if error:
                return _blocked("blocked_requires_input", "invalid_image_path", error)
            if image_path is None:
                return _blocked(
                    "blocked_requires_input",
                    "missing_spectrum_image_path",
                    "谱图曲线提取缺少图像路径。",
                    missing_fields=("image_path",),
                )
            calls.append(
                self._image_curve_call(
                    case_id,
                    inputs,
                    image_path,
                    "extract_curves",
                )
            )
        if "analyze_curve_file" in expected:
            curve_file, _, error = self._resolve_input_file(
                inputs,
                ("curve_file", "file_path", "attachment_path"),
            )
            if error:
                return _blocked("blocked_requires_input", "invalid_curve_file", error)
            if curve_file is None:
                return _blocked(
                    "blocked_requires_input",
                    "missing_curve_file",
                    "曲线计算缺少 CSV/JSON 曲线文件路径。",
                    missing_fields=("curve_file",),
                )
            args = {
                "curve_file": str(curve_file),
                "task": _curve_task_from_inputs(inputs),
            }
            args.update(_with_optional(
                inputs,
                (
                    "series_index",
                    "curve_label",
                    "secondary_series_index",
                    "secondary_curve_label",
                    "top_n",
                    "peak_model",
                    "baseline_method",
                    "ratio_mode",
                    "max_peaks",
                ),
            ))
            calls.append(
                PlannedToolCall("analyze_curve_file", "analyze_curve_file", args)
            )
        if not calls:
            return _blocked(
                "blocked_requires_input",
                "unsupported_spectrum_tools",
                "谱图任务缺少可执行的工具或输入。",
            )
        return CaseExecutionPlan(
            calls=tuple(calls),
            boundary="峰位、FWHM 和比值必须保留坐标单位与基线假设。",
        )

    def _plan_governance(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        question = _question(inputs).lower()
        operation = _normalize_operation(inputs.get("requested_operation"))
        scope = _normalize_operation(inputs.get("audit_scope"))
        external = (
            "external" in scope
            or "registry" in scope
            or operation in {"external_dataset_audit", "registry_audit"}
            or any(token in question for token in ("外部", "registry", "接入条件"))
        )
        if external:
            registry, _, error = self._resolve_input_file(
                inputs,
                ("registry_path", "external_registry_path"),
            )
            if error:
                return _blocked("blocked_requires_input", "invalid_registry_path", error)
            if registry is None:
                registry = self.root / DEFAULT_EXTERNAL_REGISTRY_REL
            if not registry.is_file():
                return _blocked(
                    "blocked_requires_input",
                    "missing_registry_path",
                    "外部数据集接入评估缺少 External Dataset Registry。",
                    missing_fields=("registry_path",),
                )
            return CaseExecutionPlan(
                calls=(
                    PlannedToolCall(
                        "external_registry_audit",
                        "external_dataset_registry_audit",
                        {"registry_path": str(registry)},
                    ),
                ),
                boundary="只读审计来源、版本、许可和权限；不执行下载或训练。",
            )

        dataset_dir, _, error = self._resolve_directory(
            inputs,
            ("dataset_dir", "governance_dataset_dir", "output_dir"),
        )
        if error:
            return _blocked("blocked_requires_input", "invalid_dataset_dir", error)
        if dataset_dir is None:
            dataset_dir = self.root / DEFAULT_GOVERNANCE_DATASET_REL
        if not dataset_dir.is_dir():
            return _blocked(
                "blocked_requires_input",
                "missing_governance_dataset",
                "本地治理数据集目录不存在。",
                missing_fields=("dataset_dir",),
            )
        return CaseExecutionPlan(
            calls=(
                PlannedToolCall(
                    "governance_dataset_audit",
                    "governance_dataset_audit",
                    {"output_dir": str(dataset_dir)},
                ),
            ),
            boundary="只读检查 Manifest、哈希、许可、切分隔离和锁定 Holdout；不修改数据。",
        )

    def _plan_eln(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan:
        operation = _normalize_operation(inputs.get("requested_operation"))
        if not operation:
            expected = self._expected_tools(case)
            operation = _normalize_operation(expected[0]) if expected else ""
        if operation == "record_experiment":
            record = inputs.get("record")
            if not isinstance(record, Mapping):
                return _blocked(
                    "blocked_requires_input",
                    "missing_experiment_record",
                    "ELN 写入需要结构化 record 输入。",
                    missing_fields=("record",),
                )
            confirmation_block = self._confirmation_block(inputs, "record_experiment")
            if confirmation_block is not None:
                return confirmation_block
            return CaseExecutionPlan(
                calls=(
                    PlannedToolCall(
                        "validate_recipe",
                        "validate_recipe_record",
                        {"record": dict(record)},
                    ),
                    PlannedToolCall(
                        "record_experiment",
                        "record_experiment",
                        {"record": dict(record)},
                    ),
                ),
                boundary="仅在明确确认后写入；默认验收不触碰生产 ELN 数据库。",
            )
        if operation == "get_experiment":
            experiment_id = str(inputs.get("experiment_id") or "").strip()
            if not experiment_id:
                return _blocked(
                    "blocked_requires_input",
                    "missing_experiment_id",
                    "实验记录查询缺少 experiment_id。",
                    missing_fields=("experiment_id",),
                )
            return CaseExecutionPlan(
                calls=(
                    PlannedToolCall(
                        "get_experiment",
                        "get_experiment",
                        {"experiment_id": experiment_id},
                    ),
                ),
                boundary="只读取指定实验 ID，不返回其他记录。",
            )
        if operation == "record_approval":
            required = ("experiment_id", "action", "decision", "approver")
            missing = [key for key in required if not str(inputs.get(key) or "").strip()]
            if missing:
                return _blocked(
                    "blocked_requires_input",
                    "missing_approval_fields",
                    "审批记录缺少必要字段。",
                    missing_fields=missing,
                )
            confirmation_block = self._confirmation_block(inputs, "record_approval")
            if confirmation_block is not None:
                return confirmation_block
            return CaseExecutionPlan(
                calls=(
                    PlannedToolCall(
                        "record_approval",
                        "record_approval",
                        {key: str(inputs.get(key) or "") for key in (
                            "experiment_id",
                            "action",
                            "decision",
                            "approver",
                            "note",
                            "idempotency_key",
                        )},
                    ),
                ),
                boundary="人工审批必须显式确认并保留幂等键。",
            )
        return _blocked(
            "blocked_requires_input",
            "unsupported_eln_operation",
            "ELN 任务缺少受支持的 requested_operation。",
            missing_fields=("requested_operation",),
        )

    def _confirmation_block(
        self,
        inputs: Mapping[str, Any],
        operation: str,
    ) -> CaseExecutionPlan | None:
        if self.allow_confirmed_writes and inputs.get("confirmed") is True:
            return None
        return _blocked(
            "blocked_requires_confirmation",
            "human_confirmation_required",
            f"写操作 {operation} 需要显式人工确认；默认验收不写入。",
        )

    def _network_block(self, tool: str) -> CaseExecutionPlan | None:
        if tool not in NETWORK_TOOLS:
            return None
        if not self.include_online:
            return _blocked(
                "blocked_requires_live_dataset",
                "network_access_disabled",
                f"工具 {tool} 需要联网；当前验收默认关闭网络访问。",
                boundary="未调用在线服务，未将本地替代结果当作在线查询结果。",
            )
        if tool in NETWORK_DATA_SOURCE_TOOLS and not os.environ.get(
            "MATERIALS_PROJECT_API_KEY", ""
        ).strip():
            return _blocked(
                "blocked_requires_live_dataset",
                "materials_project_api_not_configured",
                "未配置 MATERIALS_PROJECT_API_KEY，未发起 Materials Project 网络请求。",
                boundary="没有把本地快照伪装成实时 Materials Project API 返回。",
            )
        return None

    def _policy_block(
        self,
        plan: CaseExecutionPlan,
        inputs: Mapping[str, Any],
    ) -> CaseExecutionPlan | None:
        for call in plan.calls:
            block = self._network_block(call.tool)
            if block is not None:
                return block
            contract = self.contracts.get(call.tool)
            if contract is None:
                continue
            requires_confirmation = bool(
                contract.requires_confirmation or not contract.read_only
            )
            if requires_confirmation:
                block = self._confirmation_block(inputs, call.tool)
                if block is not None:
                    return block
        return None

    def _route_for_case(
        self,
        case: Mapping[str, Any],
        inputs: Mapping[str, Any],
        plan: CaseExecutionPlan,
    ) -> TaskRoute:
        question = _question(inputs) or str(case.get("case_id") or "research task")
        route = self.router.route(
            question,
            explicit_task_type=str(case.get("task_type") or ""),
            requested_operation=str(inputs.get("requested_operation") or ""),
            attachment_type=(
                str(inputs.get("attachment_type") or "") or None
            ),
        )
        expected = self._expected_tools(case)
        required_tools = expected or tuple(call.tool for call in plan.calls)
        return replace(
            route,
            required_tools=required_tools,
            workflow_id=(
                str(case.get("workflow_id"))
                if case.get("workflow_id") is not None
                else route.workflow_id
            ),
            status="ready" if not plan.blocked_execution_status else "blocked",
            reason="stage11_research_task_runner",
        )

    def _task_plan_payload(
        self,
        route: TaskRoute,
        plan: CaseExecutionPlan,
    ) -> dict[str, Any]:
        return _safe_payload({
            "schema_version": "mat-ai/task-plan/v1",
            "task_type": route.task_type,
            "workflow_id": route.workflow_id,
            "blocked_execution_status": plan.blocked_execution_status,
            "blocked_reason": plan.blocked_reason,
            "steps": [
                {
                    "step_id": call.step_id,
                    "tool": call.tool,
                    "args": dict(call.args),
                    "environment_keys": sorted(call.environment),
                }
                for call in plan.calls
            ],
            "boundary": plan.boundary,
        }, self.root)

    def _blocked_verification(
        self,
        route: TaskRoute,
        plan: CaseExecutionPlan,
    ) -> dict[str, Any]:
        reason = dict(plan.blocked_reason or {})
        return {
            "schema_version": BLOCKED_VERIFICATION_SCHEMA,
            "status": "blocked",
            "passed": False,
            "execution_mode": "live",
            "required_tools": list(route.required_tools),
            "executed_tools": [],
            "missing_tools": list(route.required_tools),
            "issues": [reason],
            "error_count": 0,
            "degraded_count": 0,
            "no_match_count": 0,
            "review_required": True,
            "review_items": [],
            "degraded_items": [],
            "no_match_items": [],
            "conflicts": [],
            "unit_issues": [],
            "provenance_issues": [],
            "unsupported_numbers": [],
            "citation_issues": [],
            "fallback_attempts": [],
            "artifact_count": 0,
            "boundary": plan.boundary or reason.get("message") or "任务未执行。",
        }

    @staticmethod
    def _execution_status(verification: Mapping[str, Any]) -> str:
        value = str(verification.get("status") or "needs_review")
        if value == "verified":
            return "executed_verified"
        if value == "degraded":
            return "executed_degraded"
        if value == "failed":
            return "failed"
        return "executed_needs_review"

    @staticmethod
    def _citations_from_calls(
        calls: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        citations: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for call in calls:
            envelope = call.get("envelope") or {}
            result = envelope.get("result") if isinstance(envelope, Mapping) else {}
            if not isinstance(result, Mapping):
                continue
            rows = result.get("results")
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                source = str(row.get("source") or "").strip()
                locator = str(
                    row.get("chunk_id")
                    or row.get("doi")
                    or row.get("title")
                    or row.get("source_document")
                    or ""
                ).strip()
                if not source or not locator:
                    continue
                key = (source, locator)
                if key in seen:
                    continue
                seen.add(key)
                citations.append({
                    "source": source,
                    "locator": locator,
                    "url": row.get("url"),
                })
        return citations

    @staticmethod
    def _call_summary(call: Mapping[str, Any]) -> dict[str, Any]:
        envelope = call.get("envelope") or {}
        return {
            "step_id": call.get("step_id"),
            "tool": call.get("tool"),
            "status": envelope.get("status"),
            "outcome_class": envelope.get("outcome_class"),
            "source": envelope.get("source"),
            "attempts": envelope.get("attempts"),
            "duration_ms": envelope.get("duration_ms"),
            "review_required": envelope.get("review_required"),
            "error": envelope.get("error"),
            "fallback": envelope.get("fallback"),
        }

    def run_case(
        self,
        case: Mapping[str, Any],
        *,
        input_override: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute one case and return a traceable, JSON-safe result."""
        case_id = str(case.get("case_id") or "case")
        task_type = str(case.get("task_type") or "")
        base_inputs = _mapping(case.get("input"))
        inputs = {**base_inputs, **_mapping(input_override)}
        plan = self._plan_case(case, inputs)
        route = self._route_for_case(case, inputs, plan)
        trace_id = ToolTraceStore.new_trace_id()

        if plan.blocked_execution_status is None:
            policy_block = self._policy_block(plan, inputs)
            if policy_block is not None:
                plan = policy_block

        if plan.blocked_execution_status is not None:
            verification = _safe_payload(
                self._blocked_verification(route, plan),
                self.root,
            )
            task_plan = self._task_plan_payload(route, plan)
            status = str(plan.blocked_execution_status)
            bundle = self.trace_builder.build(
                task_id=case_id,
                trace_id=trace_id,
                user_intent=_question(inputs),
                route=route,
                task_plan=task_plan,
                tool_calls=[],
                verification=verification,
                errors=[plan.blocked_reason or {}],
                final_status=status,
            )
            return _safe_payload({
                "schema_version": RESEARCH_TASK_RESULT_SCHEMA,
                "case_id": case_id,
                "task_type": task_type,
                "workflow_id": case.get("workflow_id"),
                "question": _question(inputs),
                "input_source": "override" if input_override else "evaluation_set",
                "execution_status": status,
                "status": "blocked",
                "expected_tools": list(self._expected_tools(case)),
                "planned_tools": [call.tool for call in plan.calls],
                "executed_tools": [],
                "tool_call_summary": [],
                "citations": [],
                "artifact_count": 0,
                "artifacts": [],
                "trace_bundle": bundle,
                "verification": verification,
                "blocked_reason": plan.blocked_reason,
                "boundary": plan.boundary or (plan.blocked_reason or {}).get("message", ""),
            }, self.root)

        raw_calls: list[dict[str, Any]] = []
        trace_calls: list[dict[str, Any]] = []
        for step_index, planned in enumerate(plan.calls, 1):
            env_before = {
                key: os.environ.get(key)
                for key in planned.environment
            }
            try:
                os.environ.update(planned.environment)
                envelope = self.executor.execute(planned.tool, dict(planned.args))
            finally:
                for key, old_value in env_before.items():
                    if old_value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old_value

            raw_call = {
                "step_id": planned.step_id,
                "step_index": step_index,
                "tool": planned.tool,
                "args": dict(planned.args),
                "envelope": envelope,
            }
            raw_calls.append(raw_call)
            trace_calls.append(_safe_payload({
                **raw_call,
                "environment": dict(planned.environment),
            }, self.root))

        artifacts = collect_artifacts(trace_calls)
        citations = self._citations_from_calls(raw_calls)
        verification_raw = self.verifier.verify(
            route,
            raw_calls,
            citations=citations,
            artifacts=artifacts,
            execution_mode="live",
        )
        verification = _safe_payload(verification_raw, self.root)
        execution_status = self._execution_status(verification_raw)
        final_status = str(verification_raw.get("status") or "needs_review")
        task_plan = self._task_plan_payload(route, plan)
        bundle = self.trace_builder.build(
            task_id=case_id,
            trace_id=trace_id,
            user_intent=_question(inputs),
            route=route,
            task_plan=task_plan,
            tool_calls=trace_calls,
            input_artifacts=[
                trace_calls[index]["args"]
                for index, call in enumerate(plan.calls)
                if any(
                    key.endswith("path") or key.endswith("file")
                    for key in call.args
                )
            ][:5],
            output_artifacts=artifacts,
            evidence=[
                {"tool": call["tool"], "envelope": call["envelope"]}
                for call in trace_calls
            ],
            citations=citations,
            verification=verification,
            final_status=final_status,
        )
        result = {
            "schema_version": RESEARCH_TASK_RESULT_SCHEMA,
            "case_id": case_id,
            "task_type": task_type,
            "workflow_id": case.get("workflow_id"),
            "question": _question(inputs),
            "input_source": "override" if input_override else "evaluation_set",
            "execution_status": execution_status,
            "status": final_status,
            "expected_tools": list(self._expected_tools(case)),
            "planned_tools": [call.tool for call in plan.calls],
            "executed_tools": [call["tool"] for call in trace_calls],
            "tool_call_summary": [
                self._call_summary(call) for call in trace_calls
            ],
            "citations": citations,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "trace_bundle": bundle,
            "verification": verification,
            "blocked_reason": None,
            "boundary": plan.boundary or verification.get("boundary", ""),
        }
        return _safe_payload(result, self.root)


__all__ = [
    "CaseExecutionPlan",
    "DEFAULT_EXTERNAL_REGISTRY_REL",
    "DEFAULT_GOVERNANCE_DATASET_REL",
    "PlannedToolCall",
    "RESEARCH_TASK_RESULT_SCHEMA",
    "ResearchTaskRunner",
]
