"""材料 Agent 编排层 —— ReAct 风格：规划 → 工具调用 → 带溯源作答。

设计对标 MatMind 的「CoT + RAG 融合」与「多智能体」：
- 规划器：LLM 输出 JSON 决策，选择工具与参数
- 执行器：确定性 MCP 工具（进程内调用，等价于 stdio MCP 调用）
- 验证器：检查答案中的每个数值是否来自工具结果（防幻觉）
"""
# ##20261210 qing.zhou [PROJECT-ONLY]
# 官方 MatCurvs 只做图表数字化；MaterialsAgent、确定性图片路由、证据回答和
# trace verifier 都是项目新增。
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .contracts import TaskContext
from .chart_analyzer import analyze_chart
from .display_formatting import display_unit, format_display_units
from .entity_grounding import (
    entity_grounding_for_evidence,
    extract_query_entities,
    focus_snippet,
)
from .errors import AgentError
from .execution.governance import ToolExecutionGovernor
from .execution.retry_policy import (
    classify_exception_retryable,
    decide_retry,
)
from .llm_provider import ChatProvider, build_chat_provider
from .orchestration import (
    OrchestrationRuntime,
    build_orchestration_runtime,
)
from .response_cache import ResponseCache
from .routing.direct_answer_policy import (
    DIRECT_ROUTE_ACRONYM_DEFINITION,
    DIRECT_ROUTE_CAPABILITY_BOUNDARY,
    DIRECT_ROUTE_GENERAL_KNOWLEDGE,
    DIRECT_ROUTE_LITERATURE,
    DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR,
    FRESHNESS_SYSTEM_APPENDIX,
    GENERAL_KNOWLEDGE_DIRECT_APPENDIX,
    GENERAL_KNOWLEDGE_SYSTEM_APPENDIX,
    MATERIAL_ACRONYM_DIRECT_APPENDIX,
    MATERIAL_ALIAS_EXPLANATION_APPENDIX,
    compact_entity_text as _compact_entity_text,
    current_request_text,
    is_direct_literature_question,
    is_material_acronym_definition,
    is_person_team_overview,
    literature_query_for,
    load_material_entity_priors as _load_material_entity_priors,
    match_material_entity_prior as _match_material_entity_prior,
    plan_direct_answer,
    requires_freshness_check,
    wants_knowledge_expansion,
)
from .spectrum_intent import (
    attachment_analysis_requested,
    has_illustrative_spectrum_cue,
    spectrum_template_families,
)
from .tool_contracts import (
    ToolCallPolicy,
    callable_input_schema,
    hash_tool_input,
    hash_tool_output,
)
from .trace_store import ToolTraceStore

ROOT = Path(__file__).resolve().parents[1]


def _load_config() -> dict[str, Any]:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


# ##20261217 qing.zhou [PROJECT-ONLY] [CONFIG]
# 同一套 Qwen 模型承担规划、检索归纳、图谱解释和通用问答。不同任务的容错
# 需求不同：工具规划与确定性证据解释应尽量稳定，通用知识问答可略高一些。
DEFAULT_TEMPERATURE_PROFILES: dict[str, float] = {
    "planner": 0.10,
    "pdf_answer": 0.10,
    "chart_answer": 0.10,
    "xrd_simulation": 0.05,
    "literature_answer": 0.15,
    "curve_calculation": 0.05,
    "image_knowledge": 0.20,
    "tool_explanation": 0.20,
    "general_knowledge": 0.35,
    "open_chat": 0.40,
}

_PDF_EVIDENCE_TOOLS = frozenset({
    "process_paper",
    "process_pdf_chart_workflow",
    "process_pdf_document_figures",
    "find_pdf_figures",
    "extract_pdf_document",
    "extract_pdf_document_docling",
    "extract_pdf_document_mineru",
    "extract_pdf_figure_curves",
    "extract_pdf_recipe",
    "search_pdf_document",
})

_IMAGE_EVIDENCE_TOOLS = frozenset({
    "detect_image_type",
    "analyze_image",
    "analyze_xrd_image",
    "extract_curves",
    "extract_curves_precision",
    "count_chart_curves",
    "count_chart_curves_consensus",
    "count_chart_curves_cv",
    "classify_chart_panel",
})

_STATIC_RESPONSE_TOOLS = frozenset({
    "search_literature",
    "resolve_material",
    "parse_composition",
    "validate_charge",
    "check_composition_feasibility",
    "match_xrd_phases",
})

_STATIC_OVERVIEW_INTENTS = (
    "概述", "梳理", "总结", "归纳", "分类", "常见体系", "主要体系",
    "组成部件", "主要组成", "研究方向", "研究热点", "设计方法",
    "典型材料", "常见材料", "有哪些体系", "有哪些方法",
)


def _resolve_temperature_profiles(agent_cfg: dict[str, Any]) -> dict[str, float]:
    """合并按场景 temperature；未配置整段 profiles 时返回空字典以兼容旧配置。"""
    raw = agent_cfg.get("temperature_profiles")
    if not isinstance(raw, dict):
        return {}
    resolved = dict(DEFAULT_TEMPERATURE_PROFILES)
    for stage, value in raw.items():
        if isinstance(value, bool):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        # llama.cpp/OpenAI 兼容接口常用范围为 0.0–2.0；越界配置不静默放大噪声。
        if 0.0 <= numeric <= 2.0:
            resolved[str(stage)] = numeric
    return resolved


def _truncate_text(value: str, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


_COMPACT_SKIP_SEQUENCE_KEYS = frozenset({
    "points", "curve_points", "pixels", "coordinates", "x_real_y_pixel",
    "reference_points", "samples", "embeddings", "image_b64", "base64",
    "data_url",
})
_COMPACT_FIELD_ALIASES = (
    ("band_gap", ("band_gap", "band gap", "bandgap", "带隙")),
    ("energy_above_hull", ("energy_above_hull", "e_hull", "凸包")),
    ("formation_energy", ("formation_energy", "形成能")),
    ("density", ("density", "密度")),
    ("volume", ("volume", "体积")),
    ("crystal_system", ("crystal_system", "晶系", "晶体体系")),
    ("space_group", ("space_group", "空间群")),
    ("molar_mass", ("molar_mass", "摩尔质量")),
    ("n_curves", ("n_curves", "曲线", "curve")),
    ("confidence", ("confidence", "置信")),
    ("coordinate_space", ("coordinate_space", "坐标空间")),
)


def _compact_structured_tool_result(
    result: Any,
    *,
    question: str = "",
    max_chars: int = 900,
) -> str:
    """Keep scalar tool evidence intact instead of truncating ``str(result)``.

    Large tool results often put the useful numeric fields inside nested
    dictionaries (for example ``profile.band_gap_eV``) after verbose metadata.
    A raw string prefix therefore loses the exact value while still spending
    most of the model context on irrelevant text.  This helper walks a bounded
    number of nodes, flattens scalar leaves with their field path, prioritises
    fields requested by the question, and only then applies the character cap.
    """
    if result is None:
        return "{}"
    if not isinstance(result, (dict, list)):
        return _truncate_text(str(result), max_chars)

    entries: list[tuple[str, Any, int]] = []
    visited = 0
    query_text = str(question or "").casefold()

    def walk(value: Any, path: str, depth: int) -> None:
        nonlocal visited
        if visited >= 220 or depth > 5:
            return
        visited += 1
        if isinstance(value, dict):
            # Visit high-value containers before verbose arrays and metadata.
            priority = {
                "profile": 0,
                "metrics": 0,
                "values": 0,
                "properties": 0,
                "summary": 0,
                "result": 0,
                "calibration": 1,
                "status": 1,
                "source": 1,
                "candidates": 2,
                "matrix": 2,
                "curves": 2,
                "rows": 2,
            }
            ordered = sorted(
                value.items(),
                key=lambda item: priority.get(str(item[0]).lower(), 3),
            )
            for key, child in ordered:
                key_text = str(key)
                child_path = f"{path}.{key_text}" if path else key_text
                walk(child, child_path, depth + 1)
            return
        if isinstance(value, list):
            if not value:
                return
            leaf_key = path.rsplit(".", 1)[-1].casefold()
            if leaf_key in _COMPACT_SKIP_SEQUENCE_KEYS:
                return
            if all(
                isinstance(item, (str, int, float, bool)) or item is None
                for item in value
            ):
                if len(value) <= 12:
                    entries.append((path, value, len(entries)))
                else:
                    entries.append((path, value[:12] + ["…"], len(entries)))
                return
            for index, child in enumerate(value[:3]):
                walk(child, f"{path}[{index}]", depth + 1)
            return
        if isinstance(value, str):
            if max_chars > 0 and len(value) > 240:
                value = _truncate_text(value, 240)
        entries.append((path, value, len(entries)))

    walk(result, "", 0)
    if not entries:
        return "{}"

    def relevance(item: tuple[str, Any, int]) -> tuple[int, int, int]:
        path, _, order = item
        lowered = path.casefold()
        leaf = lowered.rsplit(".", 1)[-1]
        score = 0
        if leaf in {
            "status", "source", "answer", "message", "error", "value",
        }:
            score += 35
        if "profile" in lowered or "metrics" in lowered:
            score += 20
        for canonical, aliases in _COMPACT_FIELD_ALIASES:
            if canonical in lowered and any(
                alias in query_text for alias in aliases
            ):
                score += 100
        for token in re.findall(r"[a-z][a-z0-9_]{2,}", lowered):
            if token in query_text:
                score += 15
        return (-score, order, len(path))

    compact: dict[str, Any] = {}
    for path, value, _ in sorted(entries, key=relevance):
        compact[path] = value
        encoded = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) > max_chars:
            compact.pop(path, None)
            break
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))


# ##20261210 qing.zhou [SIMPLIFY]
# 工具清单只从 deploy/mcp_registry.json 动态注入，避免这里维护第二份过期列表。
TOOL_DESCRIPTIONS = (
    "工具名、参数、timeout 和 Max Try 以运行时 MCP Registry 为准。"
    "只能调用 Registry 中存在的工具，不要编造工具名。"
    '只输出 JSON：{"thought":"简短推理","tool":"工具名或 finish",'
    '"args":{"参数名":"值"}}。'
)

PLAN_SYSTEM = (
    "你是材料科学助手。严格按以下步骤：\n"
    "1. 分析用户问题，判断是否需要工具。\n"
    "2. 需要工具则输出工具调用 JSON；不需要则直接 finish。\n"
    "3. 回答中任何具体数值都必须来自工具返回的 source 字段，禁止编造。\n\n"
    "【工具选择规则，必须遵守】\n"
    "- 问'是什么/为什么/有哪些/解释/区别/概念/作用/意义'等知识性问题 → 一律用 search_literature。\n"
    "- 只有明确问'摩尔质量/质量分数/元素组成/atomic fraction'且给出化学式 → 才用 parse_composition。\n"
    "- 只有明确问'带隙预测/属性预测'且给出化学式 → 才用 predict_property。\n"
    "- 明确问'化学式/组成是否合理、电荷是否中性、价态是否可行、chemical feasibility' → 用 check_composition_feasibility；它只是 SMACT 规则筛查，不等于热力学稳定或实验可合成。\n"
    "- 普通'某化学式是什么/摩尔质量/原子分数'问题不需要调用 check_composition_feasibility。\n"
    "- 问'摩尔质量/元素分数'且要权威计算 → 用 analyze_structure（pymatgen）。\n"
    "- 问'晶体结构/晶胞参数/ASE建模' → 用 build_crystal。\n"
    "- 问'XRD峰/衍射峰位' → 用 predict_xrd_peaks。\n"
    "- 只问 Materials Project 的 mp-id 是什么/含义/格式/怎么命名 → 直接 finish 解释概念，不调用数据库工具；只有给出具体化学式、材料名或真实 mp-数字（如 mp-149）并询问性质时才用 discover_materials。\n"
    "- 询问具体 mp-id 或化学式的带隙、energy above hull、形成能、密度、空间群或晶体体系 → 用 discover_materials（按 material_id 或 formula 查单材料档案）。\n"
    "- 按元素和性质范围筛选或排序材料 → 用 discover_materials；不要把筛选用 search_literature 代替。\n"
    "- 对比多个 mp-id 或多个化学式的性质 → 用 compare_materials；它只做确定性矩阵和性质范围，不编造主观总分。\n"
    "- 明确要求查询本地 Materials Project、JARVIS/JVASP、Starrydata2、跨库材料数据或本地数据服务时 → 分别使用 query_materials_data、query_jarvis_material、query_starrydata2_curves；不要改走在线 discover_materials、文献检索或通用模型。\n"
    "- 本地材料数据工具返回 blocked_by_access_policy 或 materials_data_access_blocked 时 → 直接说明共享 Registry 未授权，不得绕过门禁、不得假装查到数据。\n"
    "- 用户上传图片或给出图片路径要求分析 → 用 analyze_image（读取路径）。\n"
    "- 用户要求'提取曲线/导出曲线坐标/生成 curve xlsx/读谱图曲线' → 用 extract_curves。\n"
    "- 用户给出 PDF 并要求总结全文、概括研究内容、提取配方/工艺或有价值图表 → 优先用 process_paper。\n"
    "- 用户只要求某个指定 Figure 或页的曲线/峰值 → 用 process_pdf_chart_workflow；也可由系统确定性路由到 process_paper(mode='figure')。\n"
    "- 用户要求整篇 PDF 的全部或候选曲线，且未指定单图 → 用 process_paper(mode='figures')；旧接口 process_pdf_document_figures 仅作兼容。\n"
    "- 已有曲线 CSV/JSON 后要求 y@x、区间最大值、FWHM、峰、面积、峰比、Raman、EIS 或晶粒尺寸 → 用 analyze_curve_file；优先用 curve_label 精确选曲线。\n"
    "- 需要判断 panel 是否曲线图或材料数据 taxonomy → 用 classify_chart_panel。\n"
    "- 需要更强的 PDF 版面、图片框和阅读顺序 → 用 extract_pdf_document_docling。\n"
    "- 兼容旧调用时，process_pdf_document_figures 可处理整篇 PDF 的全部图；新任务优先 process_paper(mode='figures')。\n"
    "- 问'VASP/DFT计算' → 用 dft_interface，并明确说明本机不真算。\n"
    "- 问'XMD/分子动力学' → 用 md_interface，并明确说明本机不真算。\n"
    "- 拿不准时优先 search_literature，绝对不要凭记忆直接 finish。\n\n" + TOOL_DESCRIPTIONS
)

ANSWER_SYSTEM = (
    "你是材料科学助手。基于给定的工具证据回答用户问题，必须严格遵守：\n"
    "1. 每一条事实或数值后面都要标注来源，格式为 [来源: 工具名或文件名]。\n"
    "2. 只要工具证据中包含相关信息，就基于证据正面回答问题，不要说『文献不足』。\n"
    "3. 工具证据与问题完全无关或明确返回 not_trained 时才说明证据不足；"
    "若系统启用了通用知识回退，不要机械输出固定拒答话术，按回退规则回答。\n"
    "4. 工具证据里 status=degraded 表示替代链路或标定不完整。"
    "n_curves>0 只说明存在可用候选，不等于官方等价或物理量准确；"
    "可以说明提取到的曲线条数和坐标空间，但必须保留 caveat，"
    "不得把归一化/像素坐标写成真实物理数值。\n"
    "5. 用中文，简洁；单点事实通常不超过 200 字，宽泛体系/方法问题用分点回答，"
    "通常不超过 600 字。\n"
    "6. 宽泛的体系或方法问题先给分类框架，再给代表性例子；"
    "不要把某一篇论文或某一个子领域写成整个领域。\n"
    "7. 若实体校验返回 entity_not_in_local_corpus 或 partial_entity_match，"
    "不得把未命中的实体归因给语义相近片段；必须明确说明本地静态库未收录"
    "或证据不足，并保留 missing_entities；未命中部分可按系统附加的通用知识"
    "回退规则回答，并明确它不是本地文献证据。实体校验通过时也不能夸大样本范围。\n"
    "示例：二氧化硅由硅和氧组成。[来源: parse_composition]"
)

class MaterialsAgent:
    def __init__(self, client: ChatProvider | None = None) -> None:
        cfg = _load_config()
        self.client = client or build_chat_provider(cfg)
        self.max_iterations = cfg["agent"].get("max_iterations", 3)
        self.max_tries = cfg["agent"].get("max_tries", 3)
        self.retry_backoff_sec = cfg["agent"].get("retry_backoff_sec", 1)
        raw_retry_budget = cfg["agent"].get(
            "retry_total_budget_sec",
            120.0,
        )
        self.retry_total_budget_sec = (
            None
            if raw_retry_budget is None
            else max(0.0, float(raw_retry_budget))
        )
        self.temperature = cfg["agent"].get("temperature", 0.2)
        self.temperature_profiles = _resolve_temperature_profiles(
            cfg.get("agent") or {}
        )
        self.think = cfg["agent"].get("think", False)
        self.tools: dict[str, Callable[..., Any]] = {}
        self.tool_policies: dict[str, ToolCallPolicy] = {}
        self.tool_versions: dict[str, str] = {}
        self.tool_descriptions = ""
        self.trace: list[dict[str, Any]] = []
        self.current_trace_id: str | None = None
        self.current_context: TaskContext | None = None
        self._answer_delta_callback: Callable[[str], None] | None = None
        self.trace_store = ToolTraceStore()
        self._orchestration = build_orchestration_runtime()
        self._tool_governor = ToolExecutionGovernor()
        self._last_tool_execution_meta: dict[str, Any] | None = None
        self._last_llm_metadata: dict[str, Any] | None = None
        self._llm_call_sequence = 0
        self._pending_plan_steps: list[Any] = []
        self._plan_step_results: dict[str, dict[str, Any]] = {}
        self._active_plan_step_id: str | None = None
        self.last_plan: dict[str, Any] | None = None
        self.last_plan_validation: dict[str, Any] | None = None
        self._tool_step = 0
        self._progress_callback: Callable[[dict[str, Any]], None] | None = None
        self._progress_value = 0.0
        self._progress_lock = threading.Lock()
        cache_cfg = (cfg.get("agent") or {}).get("response_cache") or {}
        env_cache = os.environ.get(
            "MATERIAL_AGENT_RESPONSE_CACHE_ENABLED",
            "",
        ).strip().lower()
        self._response_cache_enabled = (
            env_cache in {"1", "true", "yes", "on"}
            if env_cache
            else bool(cache_cfg.get("enabled", False))
        )
        self._response_cache = ResponseCache(
            max_entries=int(cache_cfg.get("max_entries", 128)),
            ttl_seconds=float(cache_cfg.get("ttl_seconds", 600)),
        )

    def _orchestration_runtime(self) -> OrchestrationRuntime:
        runtime = getattr(self, "_orchestration", None)
        if runtime is None:
            runtime = build_orchestration_runtime()
            self._orchestration = runtime
        return runtime

    def _execution_governor(self) -> ToolExecutionGovernor:
        governor = getattr(self, "_tool_governor", None)
        if governor is None:
            governor = ToolExecutionGovernor()
            self._tool_governor = governor
        return governor

    def tool_execution_governance(self) -> dict[str, Any]:
        """Read-only snapshot of tool idempotency/retry execution counters."""
        return self._execution_governor().snapshot()

    def runtime_metrics(self, *, since_hours: float = 24.0) -> dict[str, Any]:
        """Unified operational metrics; never claims scientific verification."""
        from .runtime_metrics import build_runtime_metrics_snapshot

        return build_runtime_metrics_snapshot(
            getattr(self, "trace_store", None),
            response_cache=getattr(self, "_response_cache", None),
            tool_governance=self.tool_execution_governance(),
            since_hours=since_hours,
        )

    def _consume_model_call_metadata(self) -> dict[str, Any] | None:
        client = getattr(self, "client", None)
        consumer = getattr(client, "consume_last_call_metadata", None)
        if callable(consumer):
            try:
                metadata = consumer()
                return metadata if isinstance(metadata, dict) else None
            except Exception:
                return None
        return None

    def _record_llm_call(
        self,
        metadata: dict[str, Any] | None,
        *,
        attempt: int,
        status: str,
        error_type: str | None = None,
    ) -> None:
        """Append one LLM call to local trace and persist provider usage."""
        data = dict(metadata or {})
        metadata_available = bool(metadata)
        self._llm_call_sequence = int(
            getattr(self, "_llm_call_sequence", 0) or 0
        ) + 1
        trace_id = getattr(self, "current_trace_id", None)
        context = getattr(self, "current_context", None)
        user_id = str(getattr(context, "user_id", "") or "") or None
        invocation_id = f"llm_{self._llm_call_sequence}_{time.time_ns()}"
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        latency_value = data.get("latency_ms")
        latency_ms = (
            round(max(0.0, float(latency_value)), 3)
            if latency_value is not None
            else None
        )
        client = getattr(self, "client", None)
        provider = str(
            data.get("provider")
            or getattr(client, "provider_name", None)
            or "unknown"
        )
        record = {
            "schema_version": "materials-agent/llm-invocation/v1",
            "invocation_id": invocation_id,
            "trace_id": trace_id or invocation_id,
            "sequence": self._llm_call_sequence,
            "attempt": int(attempt),
            "user_id": user_id,
            "model_id": str(data.get("model") or getattr(client, "model", "") or ""),
            "provider": provider,
            "backend": str(data.get("backend") or getattr(client, "backend", "") or ""),
            "status": status,
            "latency_ms": latency_ms,
            "metadata_available": metadata_available,
            "stream": bool(data.get("stream")),
            "fallback_ratio": float(data.get("fallback_ratio") or 1.0),
            "usage": usage,
            "usage_source": str(
                data.get("usage_source")
                or "unavailable"
            ),
            "usage_estimated": False,
            "error_type": error_type or data.get("error_type"),
            "retry_decision": data.get("retry_decision"),
        }
        self._last_llm_metadata = record
        trace = getattr(self, "trace", None)
        if isinstance(trace, list):
            trace.append({
                "kind": "model_call",
                "trace_id": trace_id,
                "tool": None,
                "invocation_id": invocation_id,
                "attempt": int(attempt),
                "status": status,
                "model": record["model_id"],
                "backend": record["backend"],
                "latency_ms": record["latency_ms"],
                "usage": usage,
                "usage_source": record["usage_source"],
                "error_type": record["error_type"],
                "retry_decision": record["retry_decision"],
            })
        store = getattr(self, "trace_store", None)
        recorder = getattr(store, "record_llm_invocation", None)
        if callable(recorder):
            try:
                recorder(record)
            except Exception:
                pass

    def _reset_plan_state(self) -> None:
        self._pending_plan_steps = []
        self._plan_step_results = {}
        self._active_plan_step_id = None
        self.last_plan = None
        self.last_plan_validation = None

    def _blocked_plan_dependency(
        self,
        step: Any,
    ) -> tuple[str, str] | None:
        from .planning import iter_step_references

        dependencies: list[str] = []
        for dependency in (
            list(getattr(step, "depends_on", []))
            + list(iter_step_references(getattr(step, "args", {})))
        ):
            if dependency and dependency not in dependencies:
                dependencies.append(dependency)
        results = getattr(self, "_plan_step_results", {}) or {}
        for dependency in dependencies:
            envelope = results.get(dependency)
            if not isinstance(envelope, dict):
                return dependency, "未产生步骤结果"
            status = str(envelope.get("status") or "unknown").lower()
            if status not in {"ok", "degraded"}:
                return dependency, f"状态为 {status}"
        return None

    def _plan_input_schema_for_tool(self, name: str) -> dict[str, Any] | None:
        tool = getattr(self, "tools", {}).get(name)
        if tool is None:
            return None
        resolver = getattr(tool, "input_schema", None)
        if callable(resolver):
            schema = resolver()
            return dict(schema) if isinstance(schema, dict) else None
        return callable_input_schema(tool)

    def _emit_progress(
        self,
        stage: str,
        label: str,
        progress: float,
        **details: Any,
    ) -> None:
        """Publish user-facing progress; never expose model chain of thought."""
        callback = getattr(self, "_progress_callback", None)
        if callback is None:
            return
        with self._progress_lock:
            value = max(
                float(getattr(self, "_progress_value", 0.0)),
                max(0.0, min(1.0, float(progress))),
            )
            self._progress_value = value
            event = {
                "stage": str(stage),
                "label": str(label),
                "detail": str(label),
                "progress": round(value, 4),
            }
            if details:
                event.update(details)
            try:
                callback(event)
            except Exception:
                # Progress is an experience feature. It must never break a
                # calculation or change the tool/verification outcome.
                pass

    def register(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        policy: ToolCallPolicy | None = None,
        version: str = "1.0",
    ) -> None:
        self.tools[name] = fn
        self.tool_versions[name] = version
        if policy is not None:
            self.tool_policies[name] = policy

    def set_tool_descriptions(self, value: str) -> None:
        self.tool_descriptions = str(value or "")

    @staticmethod
    def _has_idempotency_key(kwargs: dict[str, Any]) -> bool:
        record = kwargs.get("record")
        return bool(
            kwargs.get("idempotency_key")
            or (
                isinstance(record, dict)
                and record.get("idempotency_key")
            )
        )

    def _record_tool_attempt(
        self,
        *,
        name: str,
        kwargs: dict[str, Any],
        attempt: int,
        max_attempts: int,
        started_at: str,
        result: dict[str, Any],
        retry_reason: str | None,
        execution_meta: dict[str, Any] | None = None,
    ) -> None:
        trace_id = getattr(self, "current_trace_id", None)
        context = getattr(self, "current_context", None)
        if trace_id is None or context is None:
            return
        error = result.get("error") or {}
        fallback = result.get("fallback") or {}
        stored_result = dict(result)
        if execution_meta:
            stored_result["execution_meta"] = dict(execution_meta)
        try:
            self.trace_store.record(
                trace_id=trace_id,
                user_id=context.user_id,
                session_id=context.session_id,
                task_id=context.task_id,
                step_id=self._tool_step,
                tool_name=name,
                tool_version=getattr(self, "tool_versions", {}).get(name, "1.0"),
                attempt=attempt,
                max_attempts=max_attempts,
                started_at=started_at,
                duration_ms=float(result.get("duration_ms") or 0.0),
                status=str(result.get("status") or "error"),
                outcome_class=str(result.get("outcome_class") or "internal_failure"),
                error_code=error.get("code"),
                error_class=error.get("error_class"),
                retryable=bool(error.get("retryable")),
                retry_reason=retry_reason,
                fallback_tool=fallback.get("tool"),
                fallback_reason=fallback.get("reason"),
                confidence=result.get("confidence"),
                review_required=bool(result.get("review_required")),
                input_hash=hash_tool_input(kwargs),
                output_hash=hash_tool_output(result),
                result=stored_result,
            )
        except Exception as exc:
            trace = getattr(self, "trace", [])
            trace.append({
                "kind": "trace_store_error",
                "tool": name,
                "error": f"{type(exc).__name__}: {exc}",
            })
        trace = getattr(self, "trace", [])
        trace.append({
            "kind": "tool_call",
            "trace_id": trace_id,
            "step": self._tool_step,
            "tool": name,
            "version": getattr(self, "tool_versions", {}).get(name, "1.0"),
            "attempt": attempt,
            "max_attempts": max_attempts,
            "duration_ms": result.get("duration_ms"),
            "status": result.get("status"),
            "outcome_class": result.get("outcome_class"),
            "error_code": error.get("code"),
            "retry_reason": retry_reason,
            "fallback_tool": fallback.get("tool"),
            "confidence": result.get("confidence"),
            "review_required": result.get("review_required"),
            "execution_meta": dict(execution_meta or {}),
        })

    def _call_tool(self, name: str, **kwargs: Any) -> dict[str, Any]:
        """Compatibility facade for the extracted ToolExecutor component."""
        self._tool_step = getattr(self, "_tool_step", 0) + 1
        client_timeout = getattr(getattr(self, "client", None), "timeout", 300)
        try:
            default_timeout = float(client_timeout)
        except (TypeError, ValueError):
            default_timeout = 300.0
        executor = self._orchestration_runtime().tool_executor(
            tools=getattr(self, "tools", {}),
            policies=getattr(self, "tool_policies", {}),
            versions=getattr(self, "tool_versions", {}),
            default_timeout_seconds=default_timeout,
            fallback_max_tries=int(getattr(self, "max_tries", 1) or 1),
            default_backoff_seconds=float(
                getattr(self, "retry_backoff_sec", 1.0) or 0.0
            ),
            observer=self._observe_tool_attempt,
            retry_sleep=lambda attempt, base: self._retry_sleep(
                attempt,
                base=base,
            ),
            max_total_retry_seconds=getattr(
                self,
                "retry_total_budget_sec",
                120.0,
            ),
        )
        executor.governor = self._execution_governor()
        execution = executor.execute_with_metadata(
            name,
            kwargs,
            trace_id=getattr(self, "current_trace_id", None),
        )
        result = execution.envelope
        self._last_tool_execution_meta = dict(execution.metadata)
        active_step_id = getattr(self, "_active_plan_step_id", None)
        if active_step_id:
            results = getattr(self, "_plan_step_results", None)
            if results is None:
                results = {}
                self._plan_step_results = results
            results[str(active_step_id)] = result
            self._active_plan_step_id = None
        return result

    def _observe_tool_attempt(self, event: Any) -> None:
        self._record_tool_attempt(
            name=event.tool_name,
            kwargs=event.kwargs,
            attempt=event.attempt,
            max_attempts=event.max_attempts,
            started_at=event.started_at,
            result=event.result,
            retry_reason=event.retry_reason,
            execution_meta=getattr(event, "execution_meta", None),
        )

    def _call_tool_with_file_progress(
        self,
        name: str,
        kwargs: dict[str, Any],
        *,
        progress_start: float,
        progress_end: float,
    ) -> dict[str, Any]:
        """Bridge a synchronous MCP tool's bounded stage file to SSE progress."""
        if name not in {"extract_curves", "process_paper"}:
            return self._call_tool(name, **kwargs)
        progress_root = ROOT / "data" / "runtime" / "tool-progress"
        progress_root.mkdir(parents=True, exist_ok=True)
        progress_path = progress_root / f"{self.current_trace_id}.json"
        progress_path.unlink(missing_ok=True)
        stopped = threading.Event()
        emitted_signatures: set[tuple[Any, ...]] = set()
        last_progress = float(progress_start)

        def consume() -> None:
            nonlocal last_progress
            try:
                payload = json.loads(
                    progress_path.read_text(encoding="utf-8")
                )
            except (FileNotFoundError, json.JSONDecodeError):
                return
            if not isinstance(payload, dict):
                return
            history = payload.get("stage_history")
            entries = (
                history
                if isinstance(history, list) and history
                else [payload]
            )
            for item in entries[-24:]:
                if not isinstance(item, dict):
                    continue
                try:
                    internal = max(
                        0.0,
                        min(1.0, float(item.get("progress") or 0.0)),
                    )
                except (TypeError, ValueError):
                    internal = 0.0
                extra: dict[str, Any] = {}
                for key in (
                    "figures_completed",
                    "figures_total",
                    "panels_completed",
                    "panels_total",
                ):
                    value = item.get(key)
                    if value not in {None, ""}:
                        extra[key] = value
                signature = (
                    item.get("stage"),
                    item.get("label") or item.get("detail"),
                    internal,
                    *extra.items(),
                )
                if signature in emitted_signatures:
                    continue
                emitted_signatures.add(signature)
                mapped = (
                    progress_start
                    + (progress_end - progress_start) * internal
                )
                mapped = max(last_progress, mapped)
                last_progress = mapped
                self._emit_progress(
                    str(
                        item.get("stage")
                        or (
                            "paper_processing"
                            if name == "process_paper"
                            else "curve_extraction"
                        )
                    ),
                    str(
                        item.get("label")
                        or item.get("detail")
                        or (
                            "正在处理论文"
                            if name == "process_paper"
                            else "正在提取曲线"
                        )
                    ),
                    mapped,
                    tool=name,
                    **extra,
                )

        def watch() -> None:
            while not stopped.is_set():
                consume()
                stopped.wait(0.1)

        worker = threading.Thread(
            target=watch,
            name=f"tool-progress-{self.current_trace_id}",
            daemon=True,
        )
        worker.start()
        try:
            return self._call_tool(
                name,
                **{**kwargs, "progress_file": str(progress_path)},
            )
        finally:
            stopped.set()
            worker.join(timeout=1.0)
            consume()
            progress_path.unlink(missing_ok=True)

    def _retry_sleep(self, attempt: int, *, base: float | None = None) -> None:
        delay = min(
            30.0,
            float(self.retry_backoff_sec if base is None else base)
            * (2 ** max(0, attempt - 1)),
        )
        time.sleep(delay + random.uniform(0.0, min(1.0, delay * 0.2)))

    def _chat_with_retry(self, messages, **kwargs: Any) -> str:
        last: Exception | None = None
        execution_started = time.monotonic()
        max_tries = max(1, int(getattr(self, "max_tries", 1) or 1))
        client_timeout = getattr(getattr(self, "client", None), "timeout", 300)
        try:
            timeout_seconds = max(1, int(float(client_timeout)))
        except (TypeError, ValueError):
            timeout_seconds = 300
        retry_policy = ToolCallPolicy(
            timeout_seconds=timeout_seconds,
            max_attempts=max_tries,
            retry_backoff_seconds=max(
                0.0,
                float(getattr(self, "retry_backoff_sec", 1.0) or 0.0),
            ),
            retryable_outcomes=frozenset({"model_failure"}),
            read_only=True,
            idempotent=True,
        )
        for attempt in range(1, max_tries + 1):
            delta_callback = getattr(self, "_answer_delta_callback", None)
            stream_method = getattr(self.client, "chat_stream", None)
            use_stream = bool(
                delta_callback
                and callable(stream_method)
                and not kwargs.get("json_mode")
            )
            emitted = False

            def report_delta(text: str) -> None:
                nonlocal emitted
                if not text:
                    return
                emitted = True
                delta_callback(text)

            try:
                if use_stream:
                    answer = stream_method(
                        messages,
                        on_delta=report_delta,
                        **kwargs,
                    )
                else:
                    answer = self.client.chat(messages, **kwargs)
                self._record_llm_call(
                    self._consume_model_call_metadata(),
                    attempt=attempt,
                    status="ok",
                )
                return answer
            except Exception as exc:
                last = exc
                metadata = self._consume_model_call_metadata()
                retryable, _ = classify_exception_retryable(exc)
                decision = decide_retry(
                    retry_policy,
                    {
                        "outcome_class": (
                            "model_failure" if retryable else "internal_failure"
                        ),
                        "error": {
                            "code": (
                                "model_unavailable"
                                if retryable
                                else type(exc).__name__
                            )
                        },
                    },
                    attempt=attempt,
                    max_attempts=max_tries,
                    elapsed_seconds=max(
                        0.0,
                        time.monotonic() - execution_started,
                    ),
                    max_total_retry_seconds=getattr(
                        self,
                        "retry_total_budget_sec",
                        None,
                    ),
                    max_backoff_seconds=30.0,
                )
                retry_decision = decision.to_dict()
                if emitted and retry_decision.get("should_retry"):
                    retry_decision["should_retry"] = False
                    retry_decision["terminal_reason"] = "stream_already_emitted"
                if metadata is None:
                    metadata = {}
                metadata["retry_decision"] = retry_decision
                # Once text is visible, retrying would duplicate or interleave
                # answers in the UI.  Surface the transport failure instead.
                if not retry_decision.get("should_retry"):
                    self._record_llm_call(
                        metadata,
                        attempt=attempt,
                        status="error",
                        error_type=type(exc).__name__,
                    )
                    if retryable:
                        text = f"{type(exc).__name__}: {exc}".lower()
                        timed_out = "timeout" in text or "timed out" in text
                        reason = (
                            "模型服务响应超时"
                            if timed_out
                            else "模型服务连接失败或暂不可用"
                        )
                        raise AgentError(
                            code="model_unavailable",
                            error_class="model_unavailable",
                            retryable=True,
                            detail=(
                                f"{reason}。请确认 llama-server/API 模型服务"
                                "已启动且端口可访问；如果只是分析图片或 PDF，"
                                "可直接使用 deterministic 模式。"
                            ),
                        ) from exc
                    raise
                self._record_llm_call(
                    metadata,
                    attempt=attempt,
                    status="error",
                    error_type=type(exc).__name__,
                )
                self._retry_sleep(attempt)
        raise last or RuntimeError("model call failed")

    def _plan(self, question: str, history: list[dict[str, Any]]) -> dict[str, Any]:
        pending = getattr(self, "_pending_plan_steps", None)
        if pending:
            from .planning import PlanStep, resolve_step_references

            blocked: list[str] = []
            while pending:
                next_step = pending.pop(0)
                if not isinstance(next_step, PlanStep):
                    next_step = PlanStep.model_validate(next_step)
                dependency_problem = self._blocked_plan_dependency(next_step)
                if dependency_problem is not None:
                    dependency, reason = dependency_problem
                    blocked.append(f"{next_step.step_id} 依赖 {dependency}（{reason}）")
                    continue
                resolved_args = resolve_step_references(
                    next_step.args,
                    getattr(self, "_plan_step_results", {}) or {},
                )
                step = next_step.model_copy(update={"args": resolved_args})
                thought = step.description
                if blocked and step.tool == "finish":
                    thought = "；".join(blocked[:3])
                self._active_plan_step_id = step.step_id or None
                return step.to_legacy_decision(thought=thought)
            self._active_plan_step_id = None
            return {
                "thought": (
                    "计划中的依赖步骤未成功，已停止执行依赖步骤："
                    + "；".join(blocked[:3])
                    if blocked
                    else "计划剩余步骤均无法执行"
                ),
                "tool": "finish",
                "args": {},
            }
        from .planning import resolve_step_references

        router = self._orchestration_runtime().planner_router(
            chat=self._chat_with_retry,
            system_prompt=PLAN_SYSTEM,
            tool_descriptions=str(getattr(self, "tool_descriptions", "") or ""),
            temperature=self._temperature_for("planner"),
            think=bool(getattr(self, "think", False)),
            tool_names=list(getattr(self, "tools", {}) or {}),
            policies=getattr(self, "tool_policies", {}),
            input_schemas=getattr(self, "tool_input_schemas", None),
            input_schema_resolver=self._plan_input_schema_for_tool,
        )
        route = router.route(question, history)
        self.last_plan = route.plan.to_dict()
        self.last_plan_validation = route.validation.to_dict()
        self._pending_plan_steps = (
            list(route.remaining_steps)
            if route.validation.valid and route.remaining_steps
            else []
        )
        first_step = route.plan.steps[0] if route.plan.steps else None
        if route.validation.valid and first_step is not None:
            resolved_args = resolve_step_references(
                first_step.args,
                getattr(self, "_plan_step_results", {}) or {},
            )
            self._active_plan_step_id = first_step.step_id or None
            return first_step.to_legacy_decision(
                thought=str(route.decision.get("thought") or first_step.description or "")
            ) | {"args": resolved_args}
        self._active_plan_step_id = None
        return route.decision

    def _temperature_for(self, stage: str) -> float:
        """返回指定阶段的 temperature；未启用 profiles 时回退旧全局值。"""
        profiles = getattr(self, "temperature_profiles", None)
        if isinstance(profiles, dict) and stage in profiles:
            return float(profiles[stage])
        return float(getattr(self, "temperature", 0.2))

    @staticmethod
    def _temperature_profile_for_answer(
        evidence: list[dict[str, Any]],
        *,
        general_knowledge_fallback: bool = False,
    ) -> str:
        """按当前证据类型选择回答阶段，而不是按用户输入关键词猜测。"""
        if general_knowledge_fallback:
            return "general_knowledge"
        tools = {
            str(item.get("tool"))
            for item in evidence
            if isinstance(item, dict) and item.get("tool")
        }
        if not tools:
            return "open_chat"
        if tools & _PDF_EVIDENCE_TOOLS:
            return "pdf_answer"
        if "predict_xrd_peaks" in tools:
            return "xrd_simulation"
        if "analyze_curve_file" in tools:
            return "curve_calculation"
        if tools <= {"search_literature"}:
            return "literature_answer"
        if tools & _IMAGE_EVIDENCE_TOOLS:
            return "chart_answer"
        return "tool_explanation"

    @staticmethod
    def _direct_overview_answer(
        question: str,
        evidence: list[dict[str, Any]],
    ) -> str | None:
        """Answer curated domain-overview questions directly from local evidence.

        Broad “体系、组成部件、研究方法、典型材料” questions are static taxonomy
        questions, not free-form generation tasks.  When the first-ranked local
        hit comes from the curated overview corpus, returning the matched
        question/answer sections preserves the exact evidence and avoids a slow
        14B rewrite that can add irrelevant details.
        """
        if MaterialsAgent._requires_freshness_check(question):
            return None
        request = MaterialsAgent._current_request_text(question)
        overview_intents = (
            "概述", "梳理", "总结", "归纳", "分类", "常见体系", "主要体系",
            "组成部件", "主要组成", "研究方向", "研究热点", "设计方法",
            "典型材料", "常见材料", "有哪些体系", "有哪些方法",
        )
        if not any(term in request.lower() for term in overview_intents):
            return None
        if not evidence or any(
            not isinstance(item, dict)
            or item.get("tool") != "search_literature"
            for item in evidence
        ):
            return None

        ranked: list[tuple[dict[str, Any], str]] = []
        for item in evidence:
            envelope = item.get("result") or {}
            payload = (
                envelope.get("result", envelope)
                if isinstance(envelope, dict)
                else {}
            )
            if not isinstance(payload, dict):
                continue
            for result in payload.get("results") or []:
                if not isinstance(result, dict):
                    continue
                source_name = Path(str(result.get("source") or "")).name
                ranked.append((result, source_name))
        if not ranked:
            return None

        first, first_source = ranked[0]
        if first_source != "materials-domain-overviews.md":
            return None
        first_text = str(first.get("text") or "")
        if not re.search(r"##\s*问[：:].*?\n+\s*答[：:]", first_text, re.S):
            return None

        selected = [(first, first_source)]
        try:
            top_score = float(first.get("score") or 0.0)
        except (TypeError, ValueError):
            top_score = 0.0
        for result, source_name in ranked[1:2]:
            if source_name != first_source:
                continue
            try:
                score = float(result.get("score") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            # Two adjacent overview sections are useful when both remain close
            # to the top reranker score (for example systems + research areas).
            if top_score <= 0 or score >= top_score * 0.70:
                selected.append((result, source_name))

        parts: list[str] = []
        for index, (result, _) in enumerate(selected):
            text = str(result.get("text") or "").strip()
            match = re.search(
                r"##\s*问[：:]\s*([^\n]+)\s*\n+\s*答[：:]\s*(.+)",
                text,
                flags=re.S,
            )
            if match:
                section_question = match.group(1).strip()
                section_answer = match.group(2).strip()
            else:
                section_question = ""
                section_answer = text
            if not section_answer:
                continue
            if index == 0:
                parts.append(section_answer)
            elif section_question:
                parts.append(
                    f"补充（{section_question.rstrip('？?')}）：\n{section_answer}"
                )
            else:
                parts.append(section_answer)
        if not parts:
            return None
        source_name = selected[0][1]
        return (
            "以下内容来自本地静态材料领域概览：\n\n"
            + "\n\n".join(parts) + "\n\n"
            + f"[来源: {source_name}]"
        )

    def _final_answer(
        self,
        question: str,
        evidence: list[dict[str, Any]],
        *,
        force_general_knowledge: bool = False,
    ) -> str:
        # ##20261214 qing.zhou [PROJECT-ONLY]
        # The running llama-server uses an 8192-token context. Keep a bounded
        # evidence budget, but allow overview chunks to include enough of their
        # taxonomy instead of cutting them at the first 180 characters.
        budget = 1800
        compact = []
        grounding = entity_grounding_for_evidence(evidence)
        literature_state, literature_grounding = (
            self._literature_evidence_state(evidence)
        )
        if isinstance(literature_grounding, dict) and literature_grounding:
            grounding = literature_grounding
        grounding_entities = (
            grounding.get("entities") or []
            if isinstance(grounding, dict)
            else []
        )
        missing_entities = [
            str(item)
            for item in (
                grounding.get("missing_entities") or []
                if isinstance(grounding, dict)
                else []
            )
            if item
        ]
        non_literature_evidence = any(
            isinstance(item, dict)
            and item.get("tool") not in {None, "search_literature"}
            for item in evidence
        )
        literature_only_empty = bool(
            evidence
            and literature_state == "empty"
            and not non_literature_evidence
        )
        general_knowledge_fallback = bool(
            force_general_knowledge
            or literature_state == "entity_missing"
            or literature_only_empty
            or (
                isinstance(grounding, dict)
                and grounding.get("action") == "entity_not_in_local_corpus"
            )
            or missing_entities
        )
        if not general_knowledge_fallback:
            direct_overview = self._direct_overview_answer(question, evidence)
            if direct_overview:
                return direct_overview
        for ev in evidence:
            if budget <= 0:
                break
            envelope = ev.get("result", {})
            result = (
                envelope.get("result", envelope)
                if isinstance(envelope, dict)
                else {}
            )
            texts = []
            for r in result.get("results", [])[:3]:
                if budget <= 0:
                    break
                source = str(r.get("source") or "?")
                source_name = Path(source).name or source
                overview = "materials-domain-overviews.md" in source
                text_limit = 900 if overview else 360
                text = (
                    str(r.get("text") or "")[:text_limit]
                    if overview
                    else focus_snippet(
                        str(r.get("text") or ""),
                        grounding_entities,
                        max_chars=text_limit,
                    )
                )
                meta_parts = []
                if r.get("title"):
                    meta_parts.append(f"题名={str(r['title'])[:100]}")
                authors = r.get("authors")
                if isinstance(authors, (list, tuple)) and authors:
                    meta_parts.append(
                        "作者=" + "、".join(str(item) for item in authors[:8])
                    )
                elif authors:
                    meta_parts.append(f"作者={str(authors)[:80]}")
                for label, key in (
                    ("年份", "year"),
                    ("期刊", "journal"),
                    ("DOI", "doi"),
                    ("章节", "section"),
                    ("页码", "page"),
                ):
                    if r.get(key):
                        meta_parts.append(f"{label}={str(r[key])[:80]}")
                keywords = r.get("keywords")
                if isinstance(keywords, (list, tuple)) and keywords:
                    meta_parts.append(
                        "关键词=" + "、".join(
                            str(item) for item in keywords[:8]
                        )
                    )
                abstract = r.get("abstract")
                if abstract:
                    meta_parts.append(
                        "摘要="
                        + re.sub(r"\s+", " ", str(abstract))[:260]
                    )
                source_document = r.get("source_document")
                if source_document:
                    meta_parts.append(
                        "来源文件=" + Path(str(source_document)).name[:100]
                    )
                descriptor = "；".join(meta_parts)
                prefix = f"[{source_name}]"
                snippet = (
                    f"{prefix} {descriptor + '；' if descriptor else ''}{text}"
                )[:budget]
                texts.append(snippet)
                budget -= len(snippet)
            if texts:
                evidence_value: Any = texts
                budget -= 40
            else:
                # Structured results often place the answer inside a nested
                # profile and place verbose metadata first.  Flattening scalar
                # leaves preserves exact numeric fields instead of cutting the
                # JSON string at an arbitrary character boundary.
                evidence_value = _compact_structured_tool_result(
                    result,
                    question=self._current_request_text(question),
                    max_chars=max(240, min(1200, budget - 40)),
                )
                budget -= len(evidence_value) + 40
            compact.append({
                "tool": ev.get("tool"),
                "evidence": evidence_value,
            })
        if (
            isinstance(grounding, dict)
            and grounding.get("action") not in {None, "no_named_entity"}
        ):
            compact.append({
                "tool": "entity_grounding",
                "evidence": json.dumps({
                    "action": grounding.get("action"),
                    "matched_entities": grounding.get("matched_entities") or [],
                    "missing_entities": grounding.get("missing_entities") or [],
                }, ensure_ascii=False)[:360],
            })
        freshness_requested = self._requires_freshness_check(question)
        system = ANSWER_SYSTEM
        if general_knowledge_fallback:
            system += GENERAL_KNOWLEDGE_SYSTEM_APPENDIX
        if freshness_requested:
            system += FRESHNESS_SYSTEM_APPENDIX
        request_text = self._current_request_text(question)
        freshness_note = (
            "\n\n时效约束：本次没有执行在线检索，不能确认最新状态。"
            if freshness_requested
            else ""
        )
        gap_note = ""
        if general_knowledge_fallback:
            if missing_entities:
                gap_note = (
                    "\n\n实体缺口：本地静态文献库未收录 "
                    + "、".join(missing_entities)
                    + "。请按通用知识回退规则回答，并明确它不是本地文献证据。"
                )
            else:
                gap_note = (
                    "\n\n证据缺口：本地静态文献库没有返回足够证据。"
                    "请按通用知识回退规则正面回答，但必须明确这不是本地文献证据。"
                )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"用户问题：{request_text}{freshness_note}{gap_note}\n\n"
                    f"工具证据：\n{json.dumps(compact, ensure_ascii=False)}"
                ),
            },
        ]
        broad_answer = any(
            term in request_text
            for term in (
                "体系", "方法", "分类", "有哪些", "主要",
                "课题组", "团队", "研究方向", "做什么",
            )
        )
        answer_profile = self._temperature_profile_for_answer(
            evidence,
            general_knowledge_fallback=general_knowledge_fallback,
        )
        answer = self._chat_with_retry(
            messages,
            temperature=self._temperature_for(answer_profile),
            think=self.think,
            # 256 tokens often ends multi-part Chinese explanations in the
            # middle of a sentence.  The cap does not slow concise answers
            # because generation still stops at EOS; it only prevents silent
            # truncation when an answer actually needs more room.
            max_tokens=512 if broad_answer else 384,
        )
        if general_knowledge_fallback:
            answer = self._sanitize_general_knowledge_answer(answer)
        return answer

    def _answer_general_knowledge_direct(self, question: str) -> str:
        """Answer a person/team/org overview directly with Qwen general knowledge.

        Such questions are not local-corpus retrieval tasks.  Skipping
        ``search_literature`` avoids semantic-neighbour misattribution and
        prevents a person/team from being fabricated as a local citation.
        """
        request_text = self._current_request_text(question)
        freshness_requested = self._requires_freshness_check(question)
        system = ANSWER_SYSTEM + GENERAL_KNOWLEDGE_DIRECT_APPENDIX
        if freshness_requested:
            system += FRESHNESS_SYSTEM_APPENDIX
        freshness_note = (
            "\n\n时效约束：本次没有执行在线检索，不能确认最新状态。"
            if freshness_requested
            else ""
        )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"用户问题：{request_text}{freshness_note}\n\n"
                    "路由说明：这是人物、课题组或机构介绍问题，系统已跳过本地"
                    "静态文献检索。请先直接给出材料科技语境下最可能匹配的实体、"
                    "机构及研究方向，再补充“若指其他机构同名学者需核验”的边界；"
                    "不得以“无法确认唯一身份”代替主回答，不得声称来自本地文献"
                    "或编造论文引用。"
                ),
            },
        ]
        try:
            answer = self._chat_with_retry(
                messages,
                temperature=self._temperature_for("general_knowledge"),
                think=self.think,
                max_tokens=384,
            )
        except Exception as exc:
            if isinstance(exc, AgentError):
                return (
                    "本地 Qwen3-14B 模型服务暂不可用，未能生成通用知识"
                    "回答；本次没有调用本地文献检索，也没有把相近资料"
                    "当作该实体证据。请稍后重试，或通过机构主页、基金"
                    "项目页和论文数据库核验。[来源: 模型服务]"
                )
            return (
                "本地 Qwen3-14B 暂时不可用，未能生成通用知识回答；"
                "本次没有调用本地文献检索，也没有伪造文献来源。"
                "请稍后重试，或通过机构主页、基金项目页和论文数据库核验。"
                f"（{type(exc).__name__}）[来源: 模型服务]"
            )
        answer = self._sanitize_general_knowledge_answer(str(answer or ""))
        answer = re.sub(
            r"\s*\[来源:\s*Qwen3-14B 通用知识\]",
            "",
            answer,
            flags=re.IGNORECASE,
        ).rstrip()
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 人物/课题组问题先给材料领域内最可能的实体，再说明同名核验边界。
        # 旧实现把“以下为通用知识，未经核验”强制放在第一句，模型随后更容易
        # 先输出“无法确认唯一身份”，造成本可回答的问题被过度保守地拒答。
        if not re.search(
            r"未经.{0,24}(?:本地文献|在线数据库|数据库).{0,12}核验",
            answer[-260:],
        ):
            answer += (
                "\n说明：以上为通用知识回答，未经本地文献或在线数据库核验；"
                "若指其他机构的同名学者，需进一步确认。"
            )
        answer += (
            "\n[来源: Qwen3-14B 通用知识]"
            "（未经本地文献或在线数据库核验）"
        )
        return answer

    def _answer_material_acronym_direct(self, question: str) -> str:
        """Answer an unknown material/technique abbreviation with general Qwen."""
        request_text = self._current_request_text(question)
        freshness_requested = self._requires_freshness_check(question)
        system = ANSWER_SYSTEM + MATERIAL_ACRONYM_DIRECT_APPENDIX
        if freshness_requested:
            system += FRESHNESS_SYSTEM_APPENDIX
        freshness_note = (
            "\n\n时效约束：本次没有执行在线检索，不能确认最新状态。"
            if freshness_requested
            else ""
        )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"用户问题：{request_text}{freshness_note}\n\n"
                    "路由说明：检测到全大写材料或表征缩写，系统未把它拆成化学式，"
                    "也未检索本地文献。请直接给出最可能含义和必要边界；"
                    "若有歧义，明确需要哪些上下文才能唯一确定。"
                ),
            },
        ]
        try:
            answer = self._chat_with_retry(
                messages,
                temperature=self._temperature_for("general_knowledge"),
                think=self.think,
                max_tokens=320,
            )
        except Exception as exc:
            return (
                "本地模型服务暂不可用，未能生成材料缩写通用解释；"
                "系统没有把该缩写拆成化学式，也没有用相近论文代替证据。"
                f"（{type(exc).__name__}）[来源: 模型服务]"
            )
        answer = self._sanitize_general_knowledge_answer(str(answer or ""))
        if "未经本地文献" not in answer:
            answer += "\n说明：以上为通用知识解释，未经本地文献或在线数据库核验。"
        return answer

    @staticmethod
    def _answer_material_entity_prior(
        question: str,
        entity: dict[str, Any] | None = None,
    ) -> str | None:
        """命中内置实体先验时直接作答，避免小模型凭姓名猜测机构或研究方向。"""
        entity = entity or _match_material_entity_prior(question)
        if not entity:
            return None
        answer = str(entity.get("answer") or "").strip()
        caveat = str(entity.get("caveat") or "").strip()
        if not answer:
            return None
        if caveat:
            answer += "\n" + caveat
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 内置实体先验只描述相对稳定的机构和研究方向，不能替代带日期过滤的
        # 在线检索。用户明确问“最新/最近/今年”时，必须同时给出时效边界，
        # 避免把静态介绍包装成近期成果。
        if MaterialsAgent._requires_freshness_check(question):
            answer += (
                "\n[时效边界] 以上是相对稳定的实体介绍，不代表该课题组的最新"
                "论文、项目或近期进展；本次未执行在线日期过滤检索，无法确认"
                "“最新”状态。"
            )
        return (
            answer
            + "\n[来源: 材料实体先验（内置整理，非在线检索）]"
        )

    @staticmethod
    def _sanitize_general_knowledge_answer(answer: str) -> str:
        """Never let a general-knowledge fallback masquerade as local evidence."""
        text = str(answer or "").strip()
        text = re.sub(
            r"\[来源:\s*(?:search_literature|本地文献)[^\]]*\]",
            "[来源: Qwen3-14B 通用知识]",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\[来源:\s*[^\]\n]+\.(?:md|pdf|txt)[^\]\n]*\]",
            "[来源: Qwen3-14B 通用知识]",
            text,
            flags=re.IGNORECASE,
        )
        if "[来源" not in text:
            text = text.rstrip() + "\n[来源: Qwen3-14B 通用知识]"
        return text

    def _verify(self, answer: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        """Compatibility facade for the extracted EvidenceVerifier."""
        return self._orchestration_runtime().verify(answer, evidence)

    @staticmethod
    def _detect_image_request(question: str) -> str | None:
        """确定性识别图片路径：不依赖 LLM 的工具选择（小模型常把'分析图片'当知识问答）。"""
        import re
        from pathlib import Path

        extension = r"(?:png|jpg|jpeg|webp|bmp|tif|tiff)"
        patterns = (
            rf"附件路径[:：]\s*([^\n\r\"']+?\.{extension})\b",
            rf"(/[^\n\r\"'，。]+?\.{extension})\b",
            rf"([A-Za-z]:\\[^\n\r\"']+?\.{extension})\b",
            rf"((?:\./)?[\w.\-/\\]+\.{extension})\b",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, question, re.I):
                candidate = match.group(1).strip().rstrip("，。,.")
                if Path(candidate).is_file():
                    return candidate
        return None

    @staticmethod
    def _requested_image_analysis(question: str) -> dict[str, str] | None:
        """Read an explicit image type from the current user request.

        The visual detector is useful for generic "分析这个图" requests, but it
        must not silently override a user saying "Rietveld", "XRD", "Raman" or
        "显微图".
        """
        text = MaterialsAgent._current_request_text(question).lower()
        rules = (
            (
                ("rietveld", "精修图", "结构精修"),
                {"family": "chart", "technique": "Rietveld"},
            ),
            (
                (
                    "显微图", "显微镜", "电镜图", "sem", "tem",
                    "micrograph", "microscope",
                ),
                {"family": "micrograph", "technique": "micrograph"},
            ),
            (
                ("xrd", "x射线衍射", "衍射谱", "衍射图"),
                {"family": "chart", "technique": "XRD"},
            ),
            (
                ("raman", "拉曼"),
                {"family": "chart", "technique": "Raman"},
            ),
            (
                ("xps", "光电子能谱"),
                {"family": "chart", "technique": "XPS"},
            ),
            # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
            # Studio 的 FTIR/UV-Vis 显式图型入口会把这些词放进当前请求。
            # 在通用“曲线/谱图”兜底之前识别，避免反射率/透过率图只按普通
            # 曲线路由，无法进入对应的光学峰谷语义。
            (
                ("ftir", "红外光谱", "红外吸收", "红外透射"),
                {"family": "chart", "technique": "FTIR"},
            ),
            (
                (
                    "uv-vis", "uv vis", "紫外可见", "紫外-可见",
                    "紫外吸收", "紫外光谱", "反射率", "反射光谱",
                    "透过率", "透射率", "transmittance", "reflectance",
                ),
                {"family": "chart", "technique": "UV-Vis"},
            ),
            (
                (
                    "曲线", "谱图", "折线图", "坐标", "curve",
                    "chart", "plot",
                ),
                {"family": "chart", "technique": "chart"},
            ),
        )
        for terms, requested in rules:
            if any(term in text for term in terms):
                return requested
        return None

    @staticmethod
    def _detected_image_family(image_type: str) -> str:
        return (
            "chart"
            if image_type in {"line_chart", "xrd_or_spectrum"}
            else "micrograph"
        )

    @staticmethod
    def _image_route_decision(
        requested: dict[str, str] | None,
        detected_type: str,
        detector_result: dict[str, Any],
    ) -> dict[str, Any]:
        """Resolve explicit user intent against the OpenCV image detector."""
        detected_family = MaterialsAgent._detected_image_family(detected_type)
        classification_conflict = bool(
            detector_result.get("classification_conflict")
        )
        second_opinion = detector_result.get("second_opinion_class")
        recommended_route = detector_result.get("recommended_route")
        route: dict[str, Any] = {
            "detected_type": detected_type,
            "detected_family": detected_family,
            "second_opinion_class": second_opinion,
            "classification_conflict": classification_conflict,
            "recommended_route": recommended_route,
            "requested_type": (
                requested.get("technique") if requested else None
            ),
            "requested_family": requested.get("family") if requested else None,
            "effective_family": detected_family,
            "effective_type": detected_type,
            "route": "detected_type",
            "needs_review": False,
        }
        if requested is None:
            if (
                classification_conflict
                and recommended_route in {"chart", "micrograph"}
                and recommended_route != detected_family
            ):
                route.update({
                    "effective_family": recommended_route,
                    "effective_type": (
                        "line_chart"
                        if recommended_route == "chart"
                        else "micrograph"
                    ),
                    "route": "classification_conflict_adopted",
                    "needs_review": True,
                    "reason": "primary_and_second_opinion_disagree",
                })
            return route

        requested_family = requested["family"]
        if requested_family == detected_family:
            if (
                classification_conflict
                and recommended_route in {"chart", "micrograph"}
                and recommended_route != detected_family
            ):
                requested_technique = str(
                    requested.get("technique") or ""
                )
                if (
                    requested_family == "chart"
                    and requested_technique in {"", "chart"}
                    and recommended_route == "micrograph"
                ):
                    route.update({
                        "effective_family": "micrograph",
                        "effective_type": "micrograph",
                        "route": "requested_type_corrected_by_second_opinion",
                        "needs_review": True,
                        "reason": (
                            "generic_chart_wording_conflicts_with_"
                            "micrograph_second_opinion"
                        ),
                    })
                    return route
                if (
                    requested_family == "micrograph"
                    and recommended_route == "chart"
                ):
                    route.update({
                        "effective_family": "chart",
                        "effective_type": "line_chart",
                        "route": "requested_type_corrected_by_second_opinion",
                        "needs_review": True,
                        "reason": (
                            "micrograph_wording_conflicts_with_"
                            "chart_second_opinion"
                        ),
                    })
                    return route
                if requested_technique not in {"", "chart"}:
                    route.update({
                        "route": "blocked_conflict",
                        "needs_review": True,
                        "reason": (
                            "explicit_technique_conflicts_with_second_opinion"
                        ),
                    })
                    return route
                route.update({
                    "effective_family": requested_family,
                    "effective_type": (
                        "line_chart"
                        if requested_family == "chart"
                        else "micrograph"
                    ),
                    "route": "explicit_intent_with_classification_conflict",
                    "needs_review": True,
                    "reason": "visual_classifier_disagreement",
                })
                return route
            route.update({
                "effective_family": requested_family,
                "effective_type": (
                    "line_chart"
                    if requested_family == "chart"
                    else "micrograph"
                ),
                "route": "explicit_intent",
            })
            return route

        frame = bool(detector_result.get("has_frame"))
        foreground = float(
            detector_result.get("foreground_ratio") or 0.0
        )
        col_cv = float(detector_result.get("col_cv") or 0.0)
        row_cv = float(detector_result.get("row_cv") or 0.0)
        uniform_texture = (
            0.0 < col_cv < 0.50
            and 0.0 < row_cv < 0.50
        )
        strong_micrograph = (
            detected_family == "micrograph"
            and foreground >= 0.45
            and (not frame or uniform_texture)
        )
        strong_chart = (
            detected_family == "chart"
            and (
                frame
                or detected_type == "line_chart"
            )
        )
        if requested_family == "chart" and strong_micrograph:
            if str(requested.get("technique") or "") in {"", "chart"}:
                route.update({
                    "effective_family": "micrograph",
                    "effective_type": "micrograph",
                    "route": "requested_type_corrected",
                    "needs_review": True,
                    "reason": (
                        "generic_chart_wording_overridden_by_strong_"
                        "micrograph_evidence"
                    ),
                })
                return route
            route.update({
                "route": "blocked_conflict",
                "needs_review": True,
                "reason": (
                    "explicit_technique_conflicts_with_visual_detector"
                ),
            })
            return route
        if requested_family == "micrograph" and strong_chart:
            route.update({
                "route": "blocked_conflict",
                "needs_review": True,
                "reason": (
                    "explicit_intent_conflicts_with_visual_detector"
                ),
            })
            return route

        # A weak visual classification may be a false negative. In that case
        # the explicit user intent wins and is recorded for later review.
        route.update({
            "effective_family": requested_family,
            "effective_type": (
                "line_chart"
                if requested_family == "chart"
                else "micrograph"
            ),
            "route": "explicit_intent_overrides_detector",
            "needs_review": True,
            "reason": "low_confidence_visual_detector",
        })
        return route

    @staticmethod
    def _detect_pdf_request(question: str) -> str | None:
        import re
        from pathlib import Path

        patterns = (
            r"(/[^\n\r\"']+?\.pdf)\b",
            r"((?:\./)?(?:data|papers|documents)/[^\n\r\"']+?\.pdf)\b",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, question, re.I):
                candidate = match.group(1).strip().strip("，,。")
                path = Path(candidate)
                if path.is_file():
                    return str(path)
        return None

    @staticmethod
    def _pdf_selection_args(question: str) -> dict[str, Any]:
        import re

        args: dict[str, Any] = {}
        figure = re.search(
            r"(?:Figure|Fig\.?|图)\s*([A-Za-z]?\d+[A-Za-z]?)",
            question,
            re.IGNORECASE,
        )
        page = re.search(r"(?:第\s*)?(\d+)\s*页|page\s*(\d+)", question, re.IGNORECASE)
        if figure:
            args["figure_label"] = figure.group(1)
        if page:
            args["page"] = int(page.group(1) or page.group(2))
        return args

    @staticmethod
    def _pdf_material_task(question: str) -> str | None:
        lowered = question.lower()
        if any(term in lowered for term in ("晶粒尺寸", "scherrer", "谢乐")):
            return "scherrer_size"
        if "eis" in lowered or "阻抗截距" in lowered:
            return "eis_intercept"
        if "峰比" in lowered or "峰强比" in lowered:
            return "peak_ratio"
        if "峰值" in lowered or "峰位" in lowered or "peak" in lowered:
            return "peaks"
        if "面积" in lowered or "积分" in lowered:
            return "summary"
        return None

    @staticmethod
    def _requested_pdf_family(question: str) -> str | None:
        """Extract an explicit chart family from the current PDF request.

        Generic “提取曲线/峰值” requests stay unconstrained. Only an explicit
        technique may filter the PDF figure set, so a request for XRD cannot
        silently return DOS, GCD or adsorption-energy curves as XRD.
        """

        text = MaterialsAgent._current_request_text(question).lower()
        rules = (
            ("XRD", ("xrd", "x射线衍射", "衍射谱", "衍射图", "rietveld")),
            ("Raman", ("raman", "拉曼")),
            ("XPS", ("xps", "光电子能谱")),
            ("EIS", ("eis", "阻抗谱", "impedance", "nyquist")),
            ("DOS", ("态密度", "density of states", "pdos")),
            ("GCD", ("gcd", "充放电曲线", "电压平台", "voltage profile")),
        )
        for family, terms in rules:
            if any(term in text for term in terms):
                return family
        return None

    @staticmethod
    def _paper_workflow_args(question: str) -> dict[str, Any]:
        """Choose the smallest useful paper-level workflow for the request.

        This router is deterministic on purpose.  The LLM planner should not
        decide whether a PDF is summarized, catalogued, curve-extracted or
        sent to ELN recipe extraction: that choice is cheap to infer from the
        request and expensive to get wrong.
        """

        text = MaterialsAgent._current_request_text(question).lower()
        selection = MaterialsAgent._pdf_selection_args(text)
        direct_curve_signal = any(
            term in text
            for term in (
                "曲线", "图表", "谱图", "峰值", "峰位", "xrd", "raman",
                "xps", "eis", "chart", "curve", "peak",
            )
        )
        figure_reference = bool(
            re.search(r"(?:figure|fig\.?|图)\s*[a-z]?\d+", text, re.IGNORECASE)
        ) or any(term in text for term in ("图表", "figure", "fig."))
        curve_action = any(
            term in text
            for term in ("提取", "分析", "读出", "数字化", "峰", "坐标", "数据")
        )
        curve_signal = direct_curve_signal or (figure_reference and curve_action)
        summary_signal = any(
            term in text
            for term in (
                "概述", "摘要", "讲了什么", "主要内容", "研究内容", "核心内容",
                "论文总结", "pdf总结", "总结这篇", "总结这个", "总结一下", "概括",
                "overview", "summarize", "summary",
            )
        )
        recipe_signal = any(
            term in text
            for term in (
                "配方", "前驱体", "合成步骤", "制备步骤", "工艺参数", "实验步骤",
                "合成方法", "制备方法", "recipe", "precursor", "synthesis",
            )
        )
        generic_paper_request = bool(
            ("分析" in text or "处理" in text or "自动" in text)
            and any(term in text for term in ("pdf", "论文", "全文", "paper"))
        )
        question_like = any(
            term in text for term in ("是谁", "哪个", "哪年", "多少", "为什么", "如何", "?", "？")
        )

        if recipe_signal:
            mode = "full" if (summary_signal or curve_signal) else "recipe"
        elif curve_signal:
            if selection:
                mode = "figure"
            elif summary_signal:
                mode = "full"
            else:
                mode = "figures"
        elif summary_signal:
            mode = "summary"
        elif generic_paper_request and not question_like:
            mode = "full"
        else:
            return {}

        args: dict[str, Any] = {"mode": mode}
        if mode == "figure":
            args.update(selection)
            material_task = MaterialsAgent._pdf_material_task(text)
            if material_task:
                args["material_task"] = material_task
        requested_family = MaterialsAgent._requested_pdf_family(text)
        if requested_family:
            args["requested_family"] = requested_family
        args["max_figures"] = 12
        if mode in {"figure", "figures", "full"}:
            args["max_workers"] = 2
            args["panel_workers"] = 2
            args["extract_recipe"] = mode == "full"
        elif mode == "recipe":
            args["extract_recipe"] = True
        else:
            args["extract_recipe"] = False
        return args

    @staticmethod
    def _current_request_text(question: str) -> str:
        """Compatibility wrapper for the centralized direct-answer policy."""
        return current_request_text(question)

    @staticmethod
    def _requires_freshness_check(question: str) -> bool:
        return requires_freshness_check(question)

    @staticmethod
    def _literature_query_for(question: str) -> str:
        return literature_query_for(question)

    @staticmethod
    def _wants_knowledge_expansion(question: str) -> bool:
        return wants_knowledge_expansion(question)

    @staticmethod
    def _should_use_general_knowledge_directly(question: str) -> bool:
        return is_person_team_overview(question)

    @staticmethod
    def _should_route_literature_directly(question: str) -> bool:
        return is_direct_literature_question(question)

    @staticmethod
    def _should_answer_acronym_definition_directly(question: str) -> bool:
        return is_material_acronym_definition(question)

    @staticmethod
    def _literature_evidence_state(
        evidence: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Classify local-literature evidence for a planner-free finish.

        `entity_missing` is a successful grounding conclusion, not a tool
        failure.  It must stop the loop before another planner pass can repeat
        the same search.
        """
        for item in evidence:
            if not isinstance(item, dict) or item.get("tool") != "search_literature":
                continue
            envelope = item.get("result") or {}
            payload = (
                envelope.get("result")
                if isinstance(envelope, dict)
                else {}
            )
            if not isinstance(payload, dict):
                continue
            grounding = (payload.get("meta") or {}).get("entity_grounding")
            grounding = grounding if isinstance(grounding, dict) else {}
            if grounding.get("action") == "entity_not_in_local_corpus":
                return "entity_missing", grounding
            if payload.get("results"):
                return "usable", grounding
            if grounding:
                return "empty", grounding
            return "empty", {}
        return "none", {}

    @staticmethod
    def _missing_entity_answer(
        grounding: dict[str, Any],
        evidence: list[dict[str, Any]] | None = None,
        *,
        model_error: Exception | None = None,
    ) -> str:
        """Transparent last-resort message when Qwen fallback is unavailable."""
        missing = "、".join(
            str(item)
            for item in (grounding.get("missing_entities") or [])
            if item
        )
        if missing:
            text = (
                f"本地静态文献库未检索到实体“{missing}”的直接证据；系统已过滤"
                "未包含该实体的语义近邻片段，不会把相近论文归因给它。"
                "[来源: search_literature] "
            )
        else:
            text = (
                "本地静态文献库未返回足够证据；系统不会用语义相近片段"
                "替代缺失的直接证据。[来源: search_literature] "
            )
        if model_error is not None:
            text += (
                "本地 Qwen3-14B 通用知识回退本次不可用（"
                f"{type(model_error).__name__}: {str(model_error)[:160]}）。"
                "请稍后重试，或使用在线文献检索/上传相关论文核验。"
            )
        else:
            text += (
                "请稍后重试本地 Qwen3-14B 通用知识回答，或使用在线文献检索、"
                "机构主页及论文数据库核验。"
            )
        reasons: list[str] = []
        for item in evidence or []:
            envelope = item.get("result") if isinstance(item, dict) else {}
            payload = envelope.get("result") if isinstance(envelope, dict) else {}
            if not isinstance(payload, dict):
                continue
            meta = payload.get("meta") or {}
            for reason in (
                payload.get("degradation_reasons")
                or meta.get("degradation_reasons")
                or []
            ):
                if reason not in reasons:
                    reasons.append(str(reason))
        if reasons:
            text += (
                " 本次语义检索处于降级路径（"
                + "、".join(reasons)
                + "）；实体缺失判断来自本地索引匹配。"
            )
        return text

    def _answer_missing_entity(
        self,
        question: str,
        evidence: list[dict[str, Any]],
        grounding: dict[str, Any],
    ) -> str:
        """Answer an uncatalogued entity with Qwen general knowledge."""
        try:
            return self._final_answer(
                question,
                evidence,
                force_general_knowledge=True,
            )
        except Exception as exc:
            # Model outage must be explicit, not disguised as a literature rule.
            return self._missing_entity_answer(
                grounding,
                evidence,
                model_error=exc,
            )

    def _answer_from_literature_or_evidence(
        self,
        question: str,
        evidence: list[dict[str, Any]],
    ) -> str:
        # ##20261219 qing.zhou [PROJECT-ONLY] [SOURCE-AUDIT]
        # 无工具证据时按通用知识回答，仍必须带 Qwen 通用知识来源。
        if not evidence:
            return self._final_answer(
                question,
                evidence,
                force_general_knowledge=True,
            )
        state, grounding = self._literature_evidence_state(evidence)
        non_literature = any(
            isinstance(item, dict)
            and item.get("tool") not in {None, "search_literature"}
            for item in evidence
        )
        if state == "entity_missing" or (
            state == "empty" and not non_literature
        ):
            return self._answer_missing_entity(question, evidence, grounding)
        return self._final_answer(question, evidence)

    @staticmethod
    def _image_retrieval_query(
        question: str,
        evidence: list[dict[str, Any]],
    ) -> str:
        """Build a retrieval query from structured image evidence."""
        cleaned_question = MaterialsAgent._strip_image_request_framing(
            question
        )
        terms = [
            cleaned_question
            or "材料图谱 曲线 峰位 物理意义 实验意义 误差来源"
        ]
        selected = evidence[0] if evidence else {}
        envelope = selected.get("result") or {}
        result = (
            envelope.get("result", envelope)
            if isinstance(envelope, dict)
            else {}
        )
        semantics = result.get("semantic_context") or {}
        technique = str(semantics.get("technique") or "").strip()
        if technique:
            terms.append(technique)
        labels = [
            str(value)
            for value in semantics.get("labels") or []
            if value
        ]
        if labels:
            terms.extend(labels[:6])
        if result.get("rietveld_refinement"):
            terms.extend((
                "Rietveld refinement",
                "simulated experimental difference curve",
                "Bragg reflections",
                "Rwp",
            ))
        return " ".join(dict.fromkeys(term for term in terms if term))

    @staticmethod
    def _strip_image_request_framing(question: str) -> str:
        """Remove UI instructions while retaining the scientific ask."""
        text = MaterialsAgent._pdf_search_query(question)
        text = re.sub(
            r"(?:结合|根据|基于|利用|参考)?(?:本地)?知识库",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"(?:请|麻烦|帮我|帮忙)?(?:解释|说明|分析)(?:一下)?",
            " ",
            text,
        )
        text = re.sub(
            r"上传(?:的)?(?:图谱|图|图片|谱图)?",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"(?:这个|这张|该|此|上述|刚才的)(?:图谱|图|图片|谱图)?",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"(^|\s)的", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip(" ，。；、,;")
        return text

    @staticmethod
    def _conversation_turns_from_prompt(
        question: str,
    ) -> list[tuple[str, str]]:
        """Parse the history block prepended by the worker for chat turns."""
        marker = "当前问题："
        if marker not in question:
            return []
        history = question.rsplit(marker, 1)[0]
        matches = list(
            re.finditer(r"(?m)^(user|assistant):\s*", history)
        )
        turns: list[tuple[str, str]] = []
        for index, match in enumerate(matches):
            end = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(history)
            )
            content = history[match.end():end].strip()
            if content:
                turns.append((match.group(1), content))
        return turns

    @staticmethod
    def _previous_image_analysis_context(question: str) -> str:
        """Return the immediately preceding assistant image analysis, if any.

        Chat follow-ups such as "结合知识库解释上传图谱..." may intentionally
        omit the attachment.  The previous assistant answer already contains
        the deterministic P0/P1/P2 result and is the authoritative context for
        that follow-up; re-running OCR/curve extraction on the same image is
        both slower and less reliable than inheriting this structured result.
        """
        turns = MaterialsAgent._conversation_turns_from_prompt(question)
        if not turns or turns[-1][0] != "assistant":
            return ""
        content = turns[-1][1].strip()
        lowered = content.lower()
        image_markers = (
            "## 图谱结论",
            "解析路线：",
            "[来源: extract_curves]",
            "rietveld_semantic_hybrid",
            "extract_curves",
        )
        if any(
            marker in content or marker in lowered
            for marker in image_markers
        ):
            return content
        return ""

    @staticmethod
    def _is_inherited_image_followup(question: str) -> bool:
        """Whether the current turn asks to explain the previous plot."""
        if not MaterialsAgent._previous_image_analysis_context(question):
            return False
        text = MaterialsAgent._current_request_text(question).lower()
        if not MaterialsAgent._wants_knowledge_expansion(text):
            return False
        reference_terms = (
            "上传图谱", "上传的图谱", "上传图", "这个图", "这张图",
            "该图", "此图", "这幅图", "上述图", "刚才的图", "上一张",
            "图中", "图上", "差谱", "曲线", "谱图", "峰位", "峰形",
            "反射峰", "坐标轴", "子图",
        )
        return any(term in text for term in reference_terms)

    @staticmethod
    def _inherited_image_retrieval_query(
        question: str,
        previous_analysis: str,
    ) -> str:
        """Build a topic query from inherited image evidence and user intent."""
        request = MaterialsAgent._current_request_text(question)
        lowered = previous_analysis.lower()
        parts: list[str] = []
        if "rietveld" in lowered or (
            "xrd" in lowered
            and any(term in previous_analysis for term in ("Sim", "Exp", "差谱"))
        ):
            parts.extend((
                "XRD Rietveld 精修",
                "模拟谱 Sim 实验谱 Exp 差谱 Difference",
                "Bragg 反射 峰位",
                "Rwp",
                "物理意义 实验意义 误差来源",
            ))
        elif "xps" in lowered:
            parts.extend((
                "XPS 结合能 高分辨谱 化学态 荷电校正 分峰拟合",
                "物理意义 实验意义 误差来源",
            ))
        elif "raman" in lowered:
            parts.extend((
                "Raman 拉曼光谱 峰位 峰强 位移 应力 晶格振动",
                "物理意义 实验意义 误差来源",
            ))
        elif "xrd" in lowered:
            parts.extend((
                "XRD 衍射峰 2theta 晶面间距 布拉格定律 物相鉴定",
                "物理意义 实验意义 误差来源",
            ))
        else:
            parts.append(previous_analysis[:220])

        cleaned = re.sub(
            r"结合知识库|知识库|上传(?:的)?图谱?|这个图|这张图|该图|"
            r"这幅图|图中|图上|差谱|物理意义|实验意义|误差来源|"
            r"可能|请|解释|说明|一下",
            " ",
            request,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"[\s，。！？；：、,.!?;:]+", " ", cleaned).strip()
        cleaned = re.sub(r"(?:^|[\s])(?:的|和|与|及|并)(?=$|[\s])", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) >= 2:
            parts.append(cleaned[:120])
        return " ".join(dict.fromkeys(part for part in parts if part))

    def _knowledge_expanded_image_answer(
        self,
        question: str,
        deterministic_answer: str,
        retrieval: dict[str, Any],
        *,
        deterministic_source: str = "确定性图谱工具",
        deterministic_label: str = "确定性图谱结果",
    ) -> str:
        """Expand deterministic image evidence with retrieved local knowledge."""
        results = list(retrieval.get("results") or [])[:3]
        excerpts = []
        seen_sources: set[str] = set()
        for item in results:
            source = Path(str(item.get("source") or "literature")).name
            if source in seen_sources:
                continue
            seen_sources.add(source)
            excerpts.append(
                f"[{source}] {str(item.get('text') or '')[:240]}"
            )
            if len(excerpts) >= 3:
                break
        messages = [
            {
                "role": "system",
                "content": (
                    "你是材料科学解释助手。"
                    f"{deterministic_label}是不可改写的事实来源；"
                    "本地文献只用于补充一般原理和实验解释。"
                    "必须引用上一轮图谱中的具体对象（如 Sim/Exp/Difference、"
                    "差谱残差位置、坐标空间和当前能力边界），不要只输出泛化教材段落。"
                    "不得编造物相、晶格参数、Rwp 或前轮结果中没有的数值。"
                    "输出中文，350字以内，必须保留四个段落标题：数据结论；"
                    "物理意义；实验意义；误差来源与边界。误差来源至少讨论图像"
                    "数字化/曲线追踪、峰重叠或遮挡、坐标标定与 y 轴无数值刻度、"
                    "缺少原始精修输出。像素域的视觉差谱 RMS 只能作为图像相似度"
                    "检查指标，不得说成 Rwp、GOF、真实拟合优度或定量相含量；"
                    "由视觉残差推测的未建模物相、晶格畸变或应力只能写成候选解释。"
                    "若证据不足，明确写出还需补充的数据。"
                    f"确定性结果中的数值后标 [来源: {deterministic_source}]，"
                    "一般原理后标 [来源: 本地文献]；本地文献摘录为空时，"
                    "一般原理改写为 [来源: 本地模型通用知识]，不得虚构文献来源。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"用户问题：{MaterialsAgent._current_request_text(question)}\n"
                    f"{deterministic_label}：{deterministic_answer[:1400]}\n"
                    f"本地文献摘录：{' '.join(excerpts)[:720]}"
                ),
            },
        ]
        answer = self._chat_with_retry(
            messages,
            temperature=self._temperature_for("image_knowledge"),
            think=self.think,
        )
        answer = str(answer or "").strip()
        if answer and answer[-1] not in "。！？!?；;":
            sentence_end = max(
                answer.rfind("。"),
                answer.rfind("！"),
                answer.rfind("？"),
            )
            if sentence_end >= 0:
                answer = answer[: sentence_end + 1]
        return MaterialsAgent._ensure_image_explanation_sections(
            answer,
            deterministic_source=deterministic_source,
        )

    @staticmethod
    def _ensure_image_explanation_sections(
        answer: str,
        *,
        deterministic_source: str,
    ) -> str:
        """Keep the four requested sections stable across model outputs."""
        text = str(answer or "").strip()
        for title in ("数据结论", "物理意义", "实验意义"):
            text = re.sub(
                rf"(?:\*\*)?{title}(?:\*\*)?\s*[:：]?\s*",
                f"**{title}**\n",
                text,
            )
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        error_note = (
            "主要误差来源包括图像数字化与曲线追踪、峰重叠或遮挡、"
            "坐标轴标定及 y 轴无数值刻度，以及缺少原始谱图或精修输出；"
            "像素域视觉差谱 RMS 仅表示图像相似度，不能替代 Rwp/GOF、"
            "定量物相或化学态比例。"
            f"[来源: {deterministic_source}]"
        )
        section_title = "**误差来源与边界**"
        section_index = text.find("误差来源与边界")
        if section_index >= 0:
            heading_end = text.find("\n", section_index)
            if heading_end < 0:
                text = f"{text}\n{error_note}"
            else:
                section_body = text[heading_end + 1:]
                if not any(
                    token in section_body
                    for token in (
                        "追踪", "重叠", "遮挡", "标定", "无数值刻度",
                        "原始谱", "精修输出",
                    )
                ):
                    text = (
                        f"{text[:heading_end + 1]}{error_note}\n"
                        f"{section_body.lstrip()}"
                    )
            return text

        boundary_pattern = re.compile(
            r"(?:^|\n|\s{2,})\*{0,2}(?:证据边界|能力边界)\*{0,2}"
            r"\s*[:：]?\s*"
        )
        boundary = boundary_pattern.search(text)
        if boundary:
            prefix = text[:boundary.start()].rstrip()
            existing = text[boundary.end():].strip()
            suffix = f" {existing}" if existing else ""
            return f"{prefix}\n\n{section_title}\n{error_note}{suffix}".strip()

        return f"{text}\n\n{section_title}\n{error_note}".strip()

    @staticmethod
    def _pdf_search_query(question: str) -> str:
        """Remove paths and generic instructions from PDF retrieval text."""
        import re

        text = MaterialsAgent._current_request_text(question)
        text = re.sub(
            r"附件路径[:：][^\n\r]*",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"(?:[A-Za-z]:\\|/)[^\s\"']+?\.pdf\b",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"(?:简要|简单)?(?:地)?(?:总结|概述|概括)(?:一下)?",
            " ",
            text,
        )
        text = re.sub(
            r"(?:这个|该|这份|上传的|当前)\s*pdf",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"(?:验证|检查|判断)(?:一下)?(?:结果)?(?:的)?合理性",
            " ",
            text,
        )
        text = re.sub(r"\bpdf\b", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"[，。；、,;]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text or text in {"提取", "分析", "曲线", "提取曲线"}:
            return "figure curve chart"
        return text

    # ##20261216 qing.zhou [SMACT] [PROJECT-ONLY]
    # 只有用户明确问组成/价态/电荷中性，或常规价态检查已发现异常时，
    # 才把化学式送入 SMACT，避免普通“这是什么材料”问题引入额外延迟。
    @staticmethod
    def _composition_feasibility_requested(question: str) -> bool:
        text = MaterialsAgent._current_request_text(question).lower()
        return any(term in text for term in (
            "电荷中性", "电荷平衡", "电荷是否", "价态是否", "价态合理",
            "价态可行", "化学可行性", "化学合理性", "组成是否合理",
            "组成合理", "组成是否可行", "化学式是否合理",
            "化学式是否可行", "配方是否合理",
            "charge neutrality", "charge neutral", "charge balance",
            "oxidation state", "valence", "chemical feasibility",
            "chemically feasible", "composition feasible",
        ))

    @staticmethod
    def _formula_from_question(question: str) -> str | None:
        """Extract a likely chemical formula from a simple composition question."""
        import re
        from functools import lru_cache

        from pymatgen.core import Element
        from mcp_servers.structure import (
            is_ambiguous_uppercase_acronym,
            normalize_formula as normalize_structure_formula,
        )

        @lru_cache(maxsize=128)
        def partition_symbols(value: str) -> tuple[str, ...] | None:
            if not value:
                return ()
            candidates = []
            for width in (2, 1):
                if len(value) < width:
                    continue
                symbol = value[:width].capitalize()
                try:
                    Element(symbol)
                except ValueError:
                    continue
                rest = partition_symbols(value[width:])
                if rest is not None:
                    candidates.append((symbol, *rest))
            return min(candidates, key=len) if candidates else None

        def normalize_formula(token: str) -> str | None:
            output = []
            for letters, count in re.findall(
                r"([A-Za-z]+)(\d+(?:\.\d+)?)?",
                token,
            ):
                symbols = partition_symbols(letters)
                if symbols is None:
                    return None
                output.extend(symbols[:-1])
                output.append(
                    f"{symbols[-1]}{count}"
                    if count else symbols[-1]
                )
            return "".join(output)

        request = MaterialsAgent._current_request_text(question)
        # ##20261219 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # `mp-id`/`mp-ids` 是 Materials Project 的编号字段概念，不是化学式。
        # 连字符后的 `id` 可被元素分区拆成 I+D，因此必须在公式提取前排除。
        from .materials_project_route import is_mp_id_concept_question

        if is_mp_id_concept_question(request):
            return None
        if not (
            re.search(
                r"是什么材料|什么物质|是什么|什么是|是啥|"
                r"摩尔质量|化学式|组成|分子量|介绍一下",
                request,
            )
            or MaterialsAgent._composition_feasibility_requested(request)
        ):
            return None
        for token in re.findall(
            r"(?<![A-Za-z])(?:[A-Za-z]{1,2}(?:\d+(?:\.\d+)?)?){2,}(?![A-Za-z])",
            request,
        ):
            if sum(char.isalpha() for char in token) < 2:
                continue
            if token.lower() in {"pdf", "xrd", "raman", "xps"}:
                continue
            if token.lower() in {
                "id", "ids", "mp", "material", "materials", "project",
            }:
                continue
            if is_ambiguous_uppercase_acronym(token):
                # Bare all-caps strings are commonly material abbreviations
                # (YAG, YSZ, LLZO).  Known aliases use the controlled alias
                # route; unknown aliases must not be partitioned into elements.
                continue
            # 优先复用结构服务的正规化器，避免全小写分区把 LiFePO4
            # 误拆成 LiFePo4（Po=钋）。
            normalized = normalize_structure_formula(token) or normalize_formula(token)
            if normalized:
                return normalized
        return None

    @staticmethod
    def _xrd_formula_from_question(question: str) -> str | None:
        """Extract a formula for an explicit text XRD request."""
        from .xrd_prediction_route import extract_xrd_formula

        return extract_xrd_formula(question)

    @staticmethod
    def _xrd_phase_from_question(question: str) -> str | None:
        text = MaterialsAgent._current_request_text(question).lower()
        phase_aliases = (
            (
                ("alpha-quartz", "α-quartz", "α-石英", "石英"),
                "alpha-quartz",
            ),
            (
                ("alpha-cristobalite", "α-cristobalite", "方石英"),
                "alpha-cristobalite",
            ),
            (("tridymite", "鳞石英"), "tridymite"),
            (
                ("amorphous", "非晶", "无定形", "玻璃态"),
                "amorphous-silica",
            ),
            (("rock-salt", "岩盐"), "rock-salt"),
            (("diamond", "金刚石"), "diamond"),
        )
        for aliases, canonical in phase_aliases:
            if any(alias in text for alias in aliases):
                return canonical
        return None

    @staticmethod
    def _xrd_source_from_question(question: str) -> tuple[str, str | None]:
        from .xrd_prediction_route import extract_xrd_source

        return extract_xrd_source(question)

    @staticmethod
    def _xrd_prediction_answer(
        evidence_item: dict[str, Any],
        *,
        question: str = "",
        material_selection: dict[str, Any] | None = None,
    ) -> str:
        envelope = evidence_item.get("result") or {}
        data = envelope.get("result") or {}
        args = evidence_item.get("args") or {}
        provenance = data.get("provenance") or {}
        source_name = str(
            provenance.get("source")
            or args.get("source")
            or envelope.get("source")
            or ""
        )
        is_materials_project = "materials_project" in source_name.casefold()
        if envelope.get("status") == "error":
            error = envelope.get("error") or {}
            detail = (
                error.get("detail")
                or error.get("message")
                or error.get("code")
                if isinstance(error, dict)
                else error
            )
            return (
                f"XRD 计算未完成：{detail or '工具执行失败'}。"
                "本次未生成峰位"
                + ("，也未回退到本地 CIF" if is_materials_project else "")
                + "。[来源: predict_xrd_peaks]"
            )
        formula = data.get("canonical_formula") or "该化学式"
        resolution = data.get("resolution")
        if resolution == "phase_selection_required":
            candidates = data.get("candidate_phases") or []
            names = "、".join(
                item.get("phase") or item.get("id", "unknown")
                for item in candidates
                if item.get("available") is True
            ) or "当前支持的已知晶型"
            return (
                f"不能仅凭 {formula} 输出唯一的 XRD 峰位，因为同一化学式存在多种晶型。"
                f"当前可计算的晶型包括 {names}；例如 α-石英请明确写 "
                "\"SiO2 alpha-quartz XRD\"。"
                "无定形 SiO2 通常只产生宽散射晕，没有可信的尖锐 Bragg 峰。"
                "为避免把错误默认晶胞用于衍射计算，本次未生成峰位。"
                "[来源: predict_xrd_peaks]"
            )
        if resolution in {
            "phase_not_supported",
            "unknown_phase",
            "unsupported_phase_library",
            "invalid_formula",
        }:
            message = str(
                data.get("message")
                or "当前物相库没有该材料的已验证晶胞，不能从化学式单独预测 XRD。"
            )
            if message and message[-1] not in "。.!！?？":
                message += "。"
            supported = data.get("supported_formulas") or []
            suffix = (
                "当前已验证体系：" + "、".join(supported) + "。"
                if supported
                else ""
            )
            if resolution == "invalid_formula":
                lines = [
                    f"{message}化学式无法规范化，因此不能进入晶胞或衍射计算。",
                ]
            else:
                lines = [
                    f"{message}{suffix}",
                    "该化学式本身已解析；缺失的是当前已验证晶胞。本次未按常见材料名猜测晶型，"
                    "也未隐式联网查询 Materials Project。继续计算需提供已验证 CIF/明确晶型，"
                    "或明确 mp-id 与 Materials Project 数据源。",
                ]
            lowered = str(question or "").casefold()
            if any(token in lowered for token in ("实验谱", "对比", "实测谱", "experimental")):
                lines.append(
                    "当前输入未包含实验谱文件或观测峰表，因此也无法执行实测谱对比。"
                )
            lines.append("未生成替代性峰位。[来源: predict_xrd_peaks]")
            return "\n".join(lines)
        peaks = data.get("peaks") or []
        if resolution and resolution != "ok" and not peaks:
            message = str(data.get("message") or f"工具返回状态 {resolution}")
            if message[-1] not in "。.!！?？":
                message += "。"
            lines = [f"XRD 计算未完成：{message}"]
            if is_materials_project:
                lines.append(
                    "本次未生成峰位，也未回退到本地 CIF；请检查 Materials Project 配置、"
                    "material_id、化学式和网络状态后重试。"
                )
            lowered = str(question or "").casefold()
            if any(token in lowered for token in ("实验谱", "对比", "实测谱", "experimental")):
                lines.append("当前输入未包含实验谱文件或观测峰表，无法执行实测谱对比。")
            lines.append("未生成替代性峰位。[来源: predict_xrd_peaks]")
            return "\n".join(lines)
        if not peaks:
            return (
                "物相计算没有产生可用衍射峰。"
                "[来源: predict_xrd_peaks]"
            )
        strongest = sorted(
            peaks,
            key=lambda item: float(item.get("intensity") or 0.0),
            reverse=True,
        )[:10]
        strongest.sort(key=lambda item: float(item.get("two_theta") or 0.0))
        parameters = data.get("structure_parameters") or {}
        lattice = parameters.get("lattice") or {}
        range_end = data.get("range_2theta_degree", [10, 80])[1]
        if is_materials_project:
            material_id = (
                provenance.get("requested_material_id")
                or provenance.get("source_id")
                or data.get("phase")
                or "未知条目"
            )
            lines = [
                f"按 Materials Project 结构快照 {material_id} 计算 {formula} 的理想 Cu Kα XRD"
                f"（{parameters.get('space_group') or '空间群未识别'}，"
                f"10–{range_end:g}°），主要衍射峰为："
            ]
        else:
            lines = [
                f"按明确的 {data.get('phase')} 晶型计算"
                f"（{parameters.get('space_group') or '空间群未识别'}，"
                f"Cu Kα，10–{range_end:g}°），"
                f"{formula} 的主要衍射峰为："
            ]
        if isinstance(material_selection, dict):
            selected_id = material_selection.get("material_id")
            total = material_selection.get("candidate_count")
            rule = material_selection.get("selection_rule")
            hull = material_selection.get("energy_above_hull_eV_per_atom")
            selection_parts = ["选择依据：Materials Project 精确化学式查询"]
            if isinstance(total, (int, float)):
                selection_parts.append(f"共返回 {int(total)} 个条目")
            if rule:
                selection_parts.append(str(rule).rstrip("。；; "))
            if selected_id:
                selection_parts.append(f"本次使用 {selected_id}")
            if isinstance(hull, (int, float)):
                selection_parts.append(f"e_hull={float(hull):.8g} eV/atom")
            lines.insert(1, "，".join(selection_parts) + "。")
        if lattice:
            lines.insert(
                2 if isinstance(material_selection, dict) else 1,
                "晶胞参数："
                f"a={lattice.get('a')} Å，b={lattice.get('b')} Å，"
                f"c={lattice.get('c')} Å，"
                f"V={parameters.get('volume_A3')} Å³，"
                f"密度={parameters.get('density_g_cm3')} g/cm³。",
            )
        lines.extend(
            f"- 2θ={float(item.get('two_theta')):.2f}°，"
            f"相对强度 {float(item.get('intensity')):.1f}"
            for item in strongest
        )
        if envelope.get("caveat"):
            lines.append(f"限制：{envelope['caveat']}。")
        lines.append("[来源: predict_xrd_peaks]")
        return "\n".join(lines)

    @staticmethod
    def _common_charge_total(parsed: dict[str, Any]) -> float | None:
        charges = {
            "Li": 1, "Na": 1, "K": 1, "Mg": 2, "Ca": 2, "Al": 3,
            "O": -2, "S": -2, "F": -1, "Cl": -1,
        }
        counts = parsed.get("atom_counts") or {}
        if not counts or not all(element in charges for element in counts):
            return None
        return sum(
            float(count) * charges[element]
            for element, count in counts.items()
        )

    @staticmethod
    def _composition_feasibility_answer_line(
        evidence: list[dict[str, Any]],
    ) -> str | None:
        item = next(
            (
                entry for entry in evidence
                if entry.get("tool") == "check_composition_feasibility"
            ),
            None,
        )
        if item is None:
            return None
        envelope = item.get("result") or {}
        if not isinstance(envelope, dict):
            envelope = {}
        data = envelope.get("result")
        if not isinstance(data, dict):
            data = envelope if "feasible" in envelope else {}
        status = str(envelope.get("status") or data.get("status") or "")
        screen_result = str(data.get("screen_result") or "")
        if status == "degraded" or screen_result == "smact_unavailable":
            return (
                "SMACT 化学可行性规则筛查未完成（SMACT 不可用或执行失败），"
                "不能据此判断组成是否合理。"
                "[来源: check_composition_feasibility]"
            )
        if status == "error" or data.get("status") == "error":
            error = envelope.get("error")
            if isinstance(error, dict):
                detail = str(error.get("code") or error.get("detail") or "")
            else:
                detail = str(error or data.get("error") or "")
            reason = f"（{detail}）" if detail else ""
            return (
                f"SMACT 化学可行性规则筛查未完成{reason}。"
                "[来源: check_composition_feasibility]"
            )
        feasible = data.get("feasible")
        if feasible is True:
            candidates = data.get("candidate_oxidation_states") or []
            preferred = next(
                (
                    candidate for candidate in candidates
                    if isinstance(candidate, dict)
                    and candidate.get("oxidation_states_source") == "pymatgen_sp"
                ),
                candidates[0] if candidates else None,
            )
            example = ""
            if isinstance(preferred, dict):
                states = preferred.get("oxidation_states") or {}
                if states:
                    formatted = []
                    for element, value in states.items():
                        try:
                            formatted.append(f"{element} {int(value):+d}")
                        except (TypeError, ValueError):
                            formatted.append(f"{element} {value}")
                    source = str(
                        preferred.get("oxidation_states_source") or "未标注来源"
                    )
                    example = (
                        f"；首选候选（{source}）为 " + "、".join(formatted)
                    )

            counts = data.get("solution_counts") or {}
            total = counts.get("primary")
            returned = data.get("returned_candidate_count")
            if not isinstance(returned, int):
                returned = len(candidates)
            count_note = ""
            if isinstance(total, int) and total > 0:
                if 0 < returned < total:
                    count_note = f"；完整候选数 {total}，本次返回前 {returned} 个"
                else:
                    count_note = f"；共 {total} 个候选"

            if screen_result == "pass_with_low_trust_oxidation_states_only":
                quality_note = "；仅在低可信 Wikipedia 氧化态集合下通过，必须复核"
            elif screen_result == "pass_with_broad_oxidation_states_only":
                quality_note = "；仅在较宽氧化态集合下通过，建议复核"
            elif data.get("oxidation_states_set_quality") == "low_trust":
                quality_note = "；当前使用低可信 Wikipedia 氧化态集合，必须复核"
            else:
                quality_note = ""
            return (
                "SMACT 规则筛查通过：存在满足电荷中性和电负性约束的价态组合"
                f"{example}{count_note}{quality_note}；这只说明化学计量上可能，"
                "不代表热力学稳定或实验可合成。"
                "[来源: check_composition_feasibility]"
            )
        if feasible is False:
            return (
                "SMACT 规则筛查未找到满足电荷中性和电负性约束的常见价态组合；"
                "请核对化学式或价态假设，但这不等于材料一定不存在。"
                "[来源: check_composition_feasibility]"
            )
        candidates = data.get("candidate_oxidation_states") or []
        if screen_result == "depends_on_oxidation_states_set" and candidates:
            first = candidates[0] if isinstance(candidates[0], dict) else {}
            fallback_source = str(
                first.get("oxidation_states_source") or "宽氧化态"
            )
            counts = data.get("solution_counts") or {}
            total = counts.get("broad_icsd24")
            returned = data.get("returned_candidate_count")
            if not isinstance(returned, int):
                returned = len(candidates)
            if isinstance(total, int) and 0 < returned < total:
                count_note = f"（完整候选数 {total}，本次返回前 {returned} 个）"
            elif isinstance(total, int) and total > 0:
                count_note = f"（共 {total} 个候选）"
            else:
                count_note = ""
            return (
                f"SMACT 规则筛查：仅在 {fallback_source} 宽氧化态集合回退下"
                f"找到候选{count_note}，未在保守 pymatgen_sp 集合中通过；"
                "建议复核。这只说明宽集合下存在化学计量可能，"
                "不代表热力学稳定或实验可合成。"
                "[来源: check_composition_feasibility]"
            )
        screen_notes = {
            "mixed_valence_required": "常规单整数价态组合未通过，混合价态下可能满足，需要进一步检查价态",
            "not_applicable_alloy_or_intermetallic": "金属/合金体系不适用离子价态电荷中性规则筛查",
            "not_applicable_single_element": "单质组成不适用该离子价态规则筛查",
            "inconclusive_too_many_elements": "元素数超出规则筛查范围，未下可行性结论",
            "inconclusive_non_integer_ratio": "小数比例无法安全转换为整数计量比，未下可行性结论",
            "depends_on_oxidation_states_set": "结论取决于所选氧化态集合，当前证据不足",
        }
        note = screen_notes.get(
            screen_result,
            "当前规则筛查不足以给出确定结论",
        )
        return (
            f"SMACT 规则筛查：{note}。"
            "[来源: check_composition_feasibility]"
        )

    def _formula_evidence_answer(
        self,
        formula: str,
        evidence: list[dict[str, Any]],
    ) -> str:
        parsed = {}
        literature = []
        for item in evidence:
            envelope = item.get("result") or {}
            data = envelope.get("result") or {}
            if item.get("tool") == "parse_composition":
                parsed = data
            elif item.get("tool") == "search_literature":
                literature = data.get("results") or []
        if not parsed:
            return (
                f"未能解析化学式 {formula}。[来源: parse_composition]"
            )
        lines = [
            f"{formula} 的组成：摩尔质量 {parsed.get('molar_mass_g_mol')} g/mol；"
            f"原子分数 "
            + "、".join(
                f"{element} {fraction:.4g}"
                for element, fraction in (
                    parsed.get("atom_fractions") or {}
                ).items()
            )
            + "。[来源: parse_composition]"
        ]
        exact_hits = [
            item for item in literature
            if formula.lower().replace(" ", "")
            in str(item.get("text") or "").lower().replace(" ", "")
        ]
        if exact_hits:
            snippet = str(exact_hits[0].get("text") or "")[:500]
            lines.append(
                f"本地文献包含相关记录：{snippet} "
                "[来源: search_literature]"
            )
        else:
            lines.append(
                f"本地文献库未检索到 {formula} 的精确材料记录；"
                "下面的判断只基于组成和常见价态。"
            )
        total_charge = self._common_charge_total(parsed)
        if total_charge is not None and abs(total_charge) > 1e-9:
            charge_note = (
                f"按常见离子价态计算，总电荷为 "
                f"{total_charge:+.0f}，不是常规电荷中性化学计量。"
                "请核对化学式写法。"
            )
            if set(parsed.get("atom_counts") or {}) <= {"Li", "O"}:
                charge_note += "常见的锂氧化物包括 Li2O、Li2O2 等。"
            lines.append(charge_note)
        feasibility_line = self._composition_feasibility_answer_line(evidence)
        if feasibility_line:
            lines.append(feasibility_line)
        return "\n".join(lines)

    @staticmethod
    def _resolved_material_answer(
        resolver: dict[str, Any],
        evidence: list[dict[str, Any]] | None = None,
    ) -> str:
        composition = resolver.get("composition") or {}
        formula = resolver.get("canonical_formula") or resolver.get("query")
        names = resolver.get("common_names") or []
        fraction_parts: list[str] = []
        atom_fractions = composition.get("atom_fractions") or {}
        if atom_fractions:
            fraction_parts.append(
                "原子分数 "
                + "、".join(
                    f"{element} {fraction:.4g}"
                    for element, fraction in atom_fractions.items()
                )
            )
        mass_fractions = composition.get("mass_fractions") or {}
        if mass_fractions:
            fraction_parts.append(
                "质量分数 "
                + "、".join(
                    f"{element} {fraction:.4g}"
                    for element, fraction in mass_fractions.items()
                )
            )
        fraction_summary = (
            "；" + "；".join(fraction_parts) if fraction_parts else ""
        )
        lines = [
            f"材料解析：{formula}"
            + (f"（{' / '.join(names)}）" if names else "")
            + f"；摩尔质量 {composition.get('molar_mass_g_mol')} g/mol"
            + fraction_summary
            + "。[来源: resolve_material]"
        ]
        charge = resolver.get("charge_check") or {}
        if charge:
            if charge.get("charge_neutral"):
                lines.append(
                    "按常见离子价态估算，组成电荷中性。"
                    "[来源: resolve_material]"
                )
            else:
                lines.append(
                    f"按常见离子价态估算，总电荷为 "
                    f"{charge.get('total_charge'):+.0f}，"
                    "不是常规中性化学计量，请核对化学式。"
                    "[来源: resolve_material]"
                )
        candidates = resolver.get("phase_candidates") or []
        if candidates:
            lines.append(
                f"本地已验证物相候选 {len(candidates)} 条；最相关："
                f"{candidates[0].get('title')}。"
            )
            lines.append(
                str(candidates[0].get("snippet") or "")[:500]
                + " [来源: resolve_material]"
            )
        else:
            lines.append(
                "本地已验证物相库未找到该化学式的 CIF 记录；"
                "以上组成信息不等同于物相鉴定。"
            )
            literature_candidates = resolver.get("literature_candidates") or []
            if literature_candidates:
                lines.append(
                    f"本地文献索引另有 {len(literature_candidates)} 条名称命中，"
                    "仅作为检索线索，未计为精确物相候选。"
                )
        feasibility_line = MaterialsAgent._composition_feasibility_answer_line(
            evidence or []
        )
        if feasibility_line:
            lines.append(feasibility_line)
        return "\n".join(lines)

    @staticmethod
    def _material_alias_route_mode(
        question: str,
        answer_mode: str,
    ) -> str | None:
        """Choose deterministic facts or model explanation for a material alias.

        Exact composition questions remain deterministic.  Open definitions
        such as "YAG材料是什么" use the model answer stage with sanitized
        structured facts.  Explicit spectroscopy, database, PDF and local
        literature tasks retain their dedicated routes.
        """
        text = MaterialsAgent._current_request_text(question).lower()
        dedicated_task_terms = (
            "xrd", "x射线", "衍射", "raman", "拉曼", "xps", "图谱", "谱图",
            "曲线", "峰位", "峰形", "带隙", "筛选", "发现", "对比", "比较",
            "预测", "晶胞参数", "空间群", "mp-", "materials project", "pdf",
            "附件", "本地文献", "文献库", "原文", "出处", "引用", "检索",
            "论文",
        )
        if any(term in text for term in dedicated_task_terms):
            return None
        exact_fact_terms = (
            "摩尔质量", "分子量", "化学式", "元素组成", "原子分数",
            "质量分数", "电荷", "分子式",
        )
        if answer_mode == "deterministic" or any(
            term in text for term in exact_fact_terms
        ):
            return "deterministic"
        return "general"

    def _answer_material_alias_with_model(
        self,
        question: str,
        resolved: dict[str, Any],
        evidence: list[dict[str, Any]],
    ) -> str:
        """Use Qwen on sanitized resolver facts, with a deterministic fallback.

        Raw BM25 literature snippets are deliberately excluded from this model
        context.  They are retrieval clues, not verified identity or phase
        evidence, and must not leak back into an alias definition.
        """
        safe_resolved = {
            key: resolved.get(key)
            for key in (
                "status",
                "query",
                "matched_alias",
                "canonical_formula",
                "common_names",
                "composition",
                "charge_check",
                "phase_candidates",
                "resolution",
                "confidence",
                "limitations",
                "source",
            )
        }
        safe_resolved["literature_candidate_count"] = len(
            resolved.get("literature_candidates") or []
        )
        model_evidence = [{
            "tool": "resolve_material",
            "args": {"query": resolved.get("query")},
            "result": safe_resolved,
        }]
        request_text = self._current_request_text(question)
        freshness_requested = self._requires_freshness_check(question)
        system = ANSWER_SYSTEM + MATERIAL_ALIAS_EXPLANATION_APPENDIX
        if freshness_requested:
            system += FRESHNESS_SYSTEM_APPENDIX
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"用户问题：{request_text}\n\n"
                    "受控别名工具结果：\n"
                    + json.dumps(model_evidence, ensure_ascii=False)
                ),
            },
        ]
        try:
            answer = self._chat_with_retry(
                messages,
                temperature=self._temperature_for("general_knowledge"),
                think=self.think,
                max_tokens=320,
            )
        except Exception:
            fallback = self._resolved_material_answer(resolved, evidence)
            return (
                fallback
                + "\n本地模型服务暂不可用，当前仅返回受控别名和确定组成信息；"
                "未把文献检索片段当作材料身份或物相结论。"
                + "[来源: 模型服务]"
            )
        answer = str(answer or "").strip()
        if "未经本地文献" not in answer:
            answer += (
                "\n说明：除明确标注 [来源: resolve_material] 的结构化事实外，"
                "其余为通用知识解释，未经本地文献核验。"
            )
        if "[来源: Qwen3-14B 通用知识]" not in answer:
            answer += "\n[来源: Qwen3-14B 通用知识]"
        return answer

    def _translate_paper_brief(self, paper: dict[str, Any]) -> dict[str, Any]:
        """Translate only a compact, source-grounded paper brief with local Qwen.

        This step is optional and is never called in deterministic mode.  It
        receives bounded excerpts, not the full PDF, and is instructed to add
        no facts outside the supplied evidence.
        """

        brief = paper.get("paper_brief")
        client = getattr(self, "client", None)
        if not isinstance(brief, dict) or client is None or not hasattr(client, "chat"):
            return {}
        metadata = paper.get("metadata") or {}
        summary = paper.get("summary") or {}
        source_payload = {
            "title": str(metadata.get("title") or ""),
            "abstract": str(summary.get("abstract") or "")[:1600],
            "key_conclusions": [
                str(item)[:360]
                for item in (summary.get("key_points") or [])[:4]
                if str(item).strip()
            ],
            "structured_facts": {
                "formulas": (brief.get("materials") or {}).get("formulas") or [],
                "elements": [
                    item.get("symbol")
                    for item in ((brief.get("materials") or {}).get("elements") or [])
                    if isinstance(item, dict) and item.get("symbol")
                ][:12],
                "conditions": [
                    f"{item.get('label_zh')}: {item.get('value')} {item.get('unit')}".strip()
                    for item in (brief.get("experimental_conditions") or [])[:10]
                    if isinstance(item, dict)
                ],
            },
        }
        if not source_payload["title"] and not source_payload["abstract"] and not source_payload["key_conclusions"]:
            return {}
        try:
            if hasattr(client, "is_ready") and not client.is_ready():
                return {}
            raw = self._chat_with_retry(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是材料科学论文的双语编辑。只使用输入的英文原文和确定性事实，"
                            "不得补充输入中没有的材料、数字、机理或结论。"
                            "请输出严格 JSON：{\"title_zh\":\"\", \"abstract_zh\":\"\", "
                            "\"key_conclusions_zh\":[\"\"]}。"
                            "abstract_zh 压缩为 120–220 字；key_conclusions_zh 与 "
                            "key_conclusions 一一对应，每条不超过 80 字。不要输出 Markdown。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(source_payload, ensure_ascii=False),
                    },
                ],
                temperature=0.1,
                think=getattr(self, "think", False),
                max_tokens=560,
            )
        except Exception:
            return {}
        raw = str(raw or "").strip()
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            start, end = raw.find("{"), raw.rfind("}")
            if start < 0 or end <= start:
                return {}
            try:
                data = json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                return {}
        if not isinstance(data, dict):
            return {}
        conclusions = data.get("key_conclusions_zh")
        return {
            "title_zh": str(data.get("title_zh") or "").strip()[:180],
            "abstract_zh": str(data.get("abstract_zh") or "").strip()[:460],
            "key_conclusions_zh": [
                str(item).strip()[:180]
                for item in conclusions[:4]
                if str(item).strip()
            ] if isinstance(conclusions, list) else [],
        }

    def _pdf_evidence_answer(
        self,
        evidence: list[dict[str, Any]],
        *,
        answer_mode: str = "deterministic",
    ) -> str:
        paper_envelope = next(
            (
                item.get("result", {})
                for item in evidence
                if item.get("tool") == "process_paper"
            ),
            None,
        )
        if isinstance(paper_envelope, dict):
            paper = paper_envelope.get("result")
            if not isinstance(paper, dict):
                paper = paper_envelope
            envelope_status = str(paper_envelope.get("status") or paper.get("status") or "")
            if envelope_status == "error" or paper.get("status") == "error":
                detail = (
                    paper_envelope.get("detail")
                    or paper.get("detail")
                    or paper_envelope.get("caveat")
                )
                error_code = (
                    paper_envelope.get("error")
                    or paper.get("error")
                )
                if isinstance(detail, dict):
                    detail = (
                        detail.get("detail")
                        or detail.get("message")
                        or detail.get("code")
                    )
                if isinstance(error_code, dict):
                    error_code = (
                        error_code.get("detail")
                        or error_code.get("code")
                    )
                stage = paper_envelope.get("stage") or paper.get("stage")
                error_value = str(detail or error_code or "未知错误")
                if detail and error_code and str(error_code) not in error_value:
                    error_value = f"{error_code}：{error_value}"
                if stage and str(stage) not in error_value:
                    error_value = f"{stage} 阶段：{error_value}"
                return (
                    f"论文级工作流失败：{_truncate_text(error_value, 500)}。"
                    "[来源: process_paper]"
                )

            metadata = paper.get("metadata") or {}
            summary = paper.get("summary") or {}
            reliability = paper.get("reliability") or {}
            figures = paper.get("figures") or []
            catalog = paper.get("figure_catalog") or []
            recipe = paper.get("recipe")
            brief = paper.get("paper_brief") if isinstance(paper.get("paper_brief"), dict) else {}

            # ##20261220 qing.zhou [PROJECT-ONLY] [BILINGUAL-BRIEF]
            # Deterministic mode stays rule-only.  Auto/knowledge mode may use
            # one bounded local-Qwen call to turn the structured brief into
            # fluent Chinese while preserving the English source sentences.
            if brief and answer_mode != "deterministic":
                translation = self._translate_paper_brief(paper)
                if translation:
                    from .paper_brief import apply_translation

                    apply_translation(
                        paper,
                        translation,
                        model=str(getattr(getattr(self, "client", None), "model", "") or ""),
                    )
                    try:
                        from .paper_processor import refresh_paper_outputs

                        json_file = paper_envelope.get("paper_json_file")
                        if json_file:
                            refresh_paper_outputs(
                                paper,
                                json_file,
                                paper_envelope.get("paper_markdown_file"),
                            )
                    except Exception:
                        # Artifact refresh is best effort; the answer still uses
                        # the translated in-memory brief.
                        pass

            lines: list[str] = []
            title = metadata.get("title") or paper.get("paper_id") or "未命名论文"
            pages = metadata.get("pages")
            page_note = f"，{pages} 页" if pages else ""
            brief_title = brief.get("title") if isinstance(brief.get("title"), dict) else {}
            brief_abstract = brief.get("abstract") if isinstance(brief.get("abstract"), dict) else {}
            title_zh = str(brief_title.get("zh") or "").strip()
            abstract_zh = str(brief_abstract.get("zh") or "").strip()
            abstract_en = str(
                brief_abstract.get("en")
                or summary.get("abstract")
                or ""
            ).strip()
            lines.extend([
                "## 论文概览",
                f"- 论文：{title}{page_note}；状态 {paper.get('status')}。",
            ])
            if title_zh:
                lines.append(f"- 中文标题：{title_zh}")

            key_points = [str(item) for item in (summary.get("key_points") or []) if item]
            brief_conclusions = [
                item
                for item in (brief.get("key_conclusions") or [])
                if isinstance(item, dict) and item.get("en")
            ]
            if not brief_conclusions:
                brief_conclusions = [
                    {"en": _truncate_text(item, 260), "zh": ""}
                    for item in key_points[:4]
                ]

            if abstract_zh or abstract_en:
                lines.extend(["", "## 一句话结论"])
                if abstract_zh:
                    lines.append(f"- 中文：{_truncate_text(abstract_zh, 520)}")
                if abstract_en:
                    lines.append(f"- English：{_truncate_text(abstract_en, 420)}")

            if brief_conclusions:
                lines.extend(["", "## 关键结论（中英对照）"])
                for index, item in enumerate(brief_conclusions[:4], 1):
                    lines.append(f"### 结论 {index}")
                    if item.get("zh"):
                        lines.append(f"- 中文：{_truncate_text(str(item['zh']), 220)}")
                    if item.get("en"):
                        lines.append(f"- English：{_truncate_text(str(item['en']), 260)}")

            materials = brief.get("materials") if isinstance(brief.get("materials"), dict) else {}
            formulas = materials.get("formulas") or []
            elements = materials.get("elements") or []
            material_types = materials.get("types") or []
            if formulas or elements or material_types:
                lines.extend(["", "## 材料与元素"])
                if formulas:
                    lines.append(
                        "- 化学式：" + "、".join(str(item) for item in formulas[:12])
                    )
                if elements:
                    lines.append(
                        "- 元素："
                        + "、".join(
                            f"{item.get('symbol')}（{item.get('name_zh') or item.get('name_en')}）"
                            for item in elements[:14]
                            if isinstance(item, dict)
                        )
                    )
                if material_types:
                    lines.append(
                        "- 材料类型："
                        + "、".join(
                            f"{item.get('name_zh')}（{item.get('name_en')}）"
                            for item in material_types[:8]
                            if isinstance(item, dict)
                        )
                    )

            conditions = [
                item
                for item in (brief.get("experimental_conditions") or [])
                if isinstance(item, dict)
            ]
            if conditions:
                lines.extend(["", "## 实验条件与量化信息"])
                for item in conditions[:10]:
                    value = f"{item.get('value') or ''} {item.get('unit') or ''}".strip()
                    page_part = f"（第 {item.get('page')} 页）" if item.get("page") else ""
                    evidence_text = _truncate_text(str(item.get("evidence") or ""), 120)
                    suffix = f"；原文：{evidence_text}" if evidence_text else ""
                    lines.append(
                        f"- {item.get('label_zh') or item.get('category')}："
                        f"{value}{page_part}{suffix}"
                    )

            techniques = [
                item
                for item in (brief.get("techniques") or [])
                if isinstance(item, dict)
            ]
            if techniques:
                lines.extend([
                    "",
                    "## 方法与表征",
                    "- " + "、".join(
                        f"{item.get('name')}（{item.get('name_zh')}）"
                        for item in techniques[:10]
                    ),
                ])

            curve_total = sum(int(item.get("n_curves") or 0) for item in figures)
            spaces = sorted({
                str(space)
                for figure in figures
                for space in (figure.get("coordinate_spaces") or [])
                if space
            })
            if figures:
                lines.extend(["", "## 图表与曲线"])
                lines.append(
                    f"图表：定位 {len(catalog)} 个 Figure，完成 {len(figures)} 个曲线图分析，"
                    f"共 {curve_total} 条曲线；坐标 {', '.join(spaces) or '未知'}。"
                )
                for figure in figures[:8]:
                    figure_spaces = ", ".join(figure.get("coordinate_spaces") or []) or "未知"
                    lines.append(
                        f"- Figure {figure.get('label')}（第{figure.get('page')}页，"
                        f"{figure.get('chart_family') or 'Generic'}）："
                        f"{figure.get('n_curves', 0)} 条曲线，坐标 {figure_spaces}，"
                        f"状态 {figure.get('status')}。"
                    )
            elif catalog:
                lines.extend(["", "## 图表与曲线"])
                lines.append(
                    f"图表：已建立 {len(catalog)} 个 Figure 目录；当前模式未执行曲线提取。"
                )
            else:
                lines.extend(["", "## 图表与曲线"])
                lines.append("图表：未定位到带图注的 Figure。")

            if isinstance(recipe, dict):
                lines.append(
                    "配方草稿："
                    f"目标化学式 {recipe.get('target_formula') or '未确认'}，"
                    f"{len(recipe.get('precursors') or [])} 个前驱体、"
                    f"{len(recipe.get('steps') or [])} 个工艺步骤；需要人工审核。"
                )
            usable = "、".join(reliability.get("usable_for") or []) or "—"
            not_usable = "、".join(reliability.get("not_usable_for") or []) or "—"
            lines.extend([
                "",
                "## 可靠性与限制",
                f"- 可用于：{usable}；不可用于：{not_usable}。",
            ])
            if paper_envelope.get("caveat"):
                lines.append(f"- 限制：{paper_envelope['caveat']}")
            lines.append("- 已生成论文卡片、Markdown 摘要和统一 ZIP 包。")
            lines.append("[来源: process_paper]")
            return "\n".join(lines)

        batch_envelope = next(
            (
                item.get("result", {})
                for item in evidence
                if item.get("tool") == "process_pdf_document_figures"
            ),
            None,
        )
        if isinstance(batch_envelope, dict):
            batch = batch_envelope.get("result", batch_envelope)
            figures = batch.get("figures") or []
            document = batch.get("document_summary") or {}
            requested_family = batch.get("requested_family")
            lines = []
            if document.get("title"):
                author = (
                    f"，作者 {document.get('author')}"
                    if document.get("author")
                    else ""
                )
                lines.append(
                    f"文档：{document.get('title')}{author}，"
                    f"共 {document.get('pages', '?')} 页。"
                )
            if (
                batch.get("selection_status") in {
                    "no_matching_figure",
                    "no_matching_panel_after_extraction",
                }
                or (requested_family and not figures)
            ):
                lines.append(
                    f"未在文档中发现明确的 {requested_family} 曲线图，"
                    "本次没有把其他类型曲线误当作 "
                    f"{requested_family} 提取。"
                )
                available = batch.get("available_figures") or []
                if available:
                    lines.append(
                        f"PDF 中已定位的曲线图（均非 {requested_family}）："
                        + "；".join(
                            f"Figure {item.get('figure_label')}"
                            f"（第{item.get('page')}页，"
                            + " / ".join(item.get("chart_families") or [])
                            + "）"
                            for item in available[:12]
                        )
                        + "。"
                    )
                else:
                    lines.append("整篇扫描也未发现带图注的曲线 Figure。")
                if batch.get("manifest_file"):
                    lines.append(f"清单：{batch['manifest_file']}")
                lines.append("[来源: process_pdf_document_figures]")
                return "\n".join(lines)
            lines.append(
                "整篇 PDF 批量扫描完成，提取 "
                f"{len(figures)} 个带图注 Figure"
                + (
                    f"（已按请求图型 {requested_family} 过滤）"
                    if requested_family else ""
                )
                + "。"
            )
            for figure in figures[:20]:
                panels = figure.get("panels") or []
                curve_total = sum(
                    int(panel.get("n_curves") or 0)
                    for panel in panels
                )
                families = figure.get("chart_families") or []
                if not families and figure.get("chart_family"):
                    families = [figure.get("chart_family")]
                spaces = sorted({
                    str(space)
                    for panel in panels
                    for space in (panel.get("coordinate_spaces") or [])
                    if space
                })
                calibrated = sum(
                    1 for panel in panels
                    if panel.get("axis_calibrated")
                )
                expected_panels = figure.get("expected_panel_count")
                panel_note = f"{len(panels)} 个 panel"
                if expected_panels and int(expected_panels) != len(panels):
                    panel_note += f"（图注标注 {expected_panels} 个，需复核切分）"
                lines.append(
                    f"- Figure {figure.get('figure_label') or figure.get('label')}"
                    f"（第{figure.get('page')}页"
                    + (f"，{' / '.join(families)}" if families else "")
                    + f"）：{panel_note}，"
                    f"{curve_total} 条曲线；坐标 "
                    f"{', '.join(spaces) or '未知'}；"
                    f"坐标轴标定 {calibrated}/{len(panels)}；"
                    f"状态 {figure.get('status')}。"
                )
            skipped = batch.get("skipped_figures") or []
            if skipped:
                lines.append(
                    "已跳过 "
                    f"{len(skipped)} 个与 {requested_family or '请求图型'} "
                    "不匹配的 Figure。"
                )
            if batch.get("manifest_file"):
                lines.append(f"清单：{batch['manifest_file']}")
            if batch.get("status") != "ok":
                calibrated_panels = [
                    panel
                    for figure in figures
                    for panel in (figure.get("panels") or [])
                    if panel.get("axis_calibrated")
                ]
                if calibrated_panels:
                    lines.append(
                        "可靠性：部分 panel 已完成坐标轴标定；未标定的 panel "
                        "只能看曲线形状和相对趋势，不能做真实物理量计算。"
                    )
                else:
                    lines.append(
                        "可靠性：真实坐标标定不完整；当前只适合查看曲线形状、"
                        "相对趋势和面板类型，不能用于物理量计算。"
                    )
            lines.append("[来源: process_pdf_document_figures]")
            return "\n".join(lines)

        envelope = next(
            (
                item.get("result", {})
                for item in evidence
                if item.get("tool") == "process_pdf_chart_workflow"
            ),
            {},
        )
        workflow = (
            envelope.get("result", envelope)
            if isinstance(envelope, dict)
            else {}
        )
        envelope_status = (
            envelope.get("status")
            if isinstance(envelope, dict)
            else None
        )
        selection_status = workflow.get("selection_status")
        if selection_status in {
            "no_matching_figure",
            "no_matching_panel_after_extraction",
        }:
            requested = workflow.get("requested_family") or "请求图型"
            lines = []
            document = workflow.get("document_summary") or {}
            if document.get("title"):
                lines.append(
                    f"文档：{document.get('title')}，"
                    f"共 {document.get('pages', '?')} 页。"
                )
            rejected = workflow.get("rejected_figure") or {}
            if rejected:
                rejected_families = rejected.get("chart_families") or [
                    rejected.get("chart_family") or "未确认"
                ]
                lines.append(
                    f"Figure {rejected.get('label')}（第{rejected.get('page')}页）"
                    f"的图型为 {' / '.join(rejected_families)}，不是 {requested}；"
                    "本次没有误执行该图。"
                )
            else:
                lines.append(
                    f"未在文档中发现明确的 {requested} 曲线图，"
                    f"本次没有把其他类型曲线误当作 {requested} 提取。"
                )
            available = [
                figure
                for figure in (workflow.get("available_figures") or [])
                if int(figure.get("line_panels") or 0) > 0
                and not (
                    rejected
                    and str(figure.get("label") or figure.get("figure_label") or "")
                    == str(rejected.get("label") or rejected.get("figure_label") or "")
                    and figure.get("page") == rejected.get("page")
                )
            ]
            if available:
                lines.append(
                    f"PDF 中已定位的其他曲线图（均非 {requested}）："
                    + "；".join(
                        f"Figure {figure.get('label') or figure.get('figure_label')}"
                        f"（第{figure.get('page')}页，"
                        + " / ".join(figure.get("chart_families") or [])
                        + "）"
                        for figure in available[:12]
                    )
                    + "。"
                )
            lines.append("可改为明确询问对应图型或 Figure 号后提取。")
            lines.append("[来源: process_pdf_chart_workflow]")
            return "\n".join(lines)
        if (
            envelope_status == "needs_selection"
            or workflow.get("status") == "needs_selection"
            or workflow.get("stage") == "figure_selection"
        ):
            figures = [
                figure
                for figure in workflow.get("available_figures", [])
                if int(figure.get("line_panels") or 0) > 0
            ]
            labels = ", ".join(
                f"Figure {figure['label']}（第{figure['page']}页，"
                f"{figure.get('line_panels')} 个候选曲线 panel）"
                for figure in figures[:8]
            )
            return (
                "已扫描整篇 PDF，但当前请求没有指定图号。"
                "结构图和示意图已自动排除。"
                f"可提取的候选：{labels or '未发现明确曲线图'}。"
                "建议直接问“提取 Figure 3 的曲线”。"
                "[来源: process_pdf_chart_workflow]"
            )
        if envelope_status == "error" or workflow.get("status") == "error":
            detail = (
                workflow.get("detail")
                or workflow.get("message")
                or workflow.get("error")
                or workflow.get("stage")
                or "未知错误"
            )
            return (
                f"PDF 图表工作流失败：{_truncate_text(str(detail), 500)}。"
                "[来源: process_pdf_chart_workflow]"
            )
        selected = workflow.get("selected_figure", {})
        extraction = workflow.get("extraction", {})
        panels = extraction.get("panels", [])
        document = workflow.get("document_summary") or {}
        lines = []
        if document.get("title"):
            author = (
                f"，作者 {document.get('author')}"
                if document.get("author")
                else ""
            )
            lines.append(
                f"文档：{document.get('title')}{author}，"
                f"共 {document.get('pages', '?')} 页。"
            )
        if workflow.get("auto_selected"):
            lines.append(
                f"自动选图：第 {selected.get('page')} 页 Figure "
                f"{selected.get('label')}（得分 "
                f"{workflow.get('selection_score', '-')}）。"
            )
        else:
            lines.append(
                f"已定位第 {selected.get('page')} 页 Figure "
                f"{selected.get('label')}。"
            )
        lines.append(f"图注：{selected.get('caption', '')[:240]}")
        coordinate_notes = []
        for panel in panels[:8]:
            panel_info = panel.get("panel", {})
            spaces = sorted(
                {
                    curve.get("coordinate_space")
                    or ("real" if curve.get("real_points") else "pixel")
                    for curve in panel.get("curves", [])
                }
            )
            calibration = panel.get("calibration") or {}
            calibration_confidence = calibration.get(
                "calibration_confidence"
            )
            lines.append(
                f"{panel_info.get('panel_id')}: {panel.get('source')}，"
                f"{panel.get('n_curves')} 条曲线，状态 {panel.get('status')}。"
            )
            panel_chart = panel.get("chart_analysis") or {}
            family = panel_chart.get("chart_family")
            if family:
                lines.append(
                    f"图型分析：{family}；"
                    f"series={', '.join(panel_chart.get('series') or [])}"
                )
            x_diag = calibration.get("diagnostics", {}).get("x", {})
            y_diag = calibration.get("diagnostics", {}).get("y", {})
            if not calibration.get("fully_calibrated", False):
                coordinate_notes.append(
                    "坐标轴数字刻度未完整识别"
                    f"（x={x_diag.get('post_filter_tick_count', 0)} tick，"
                    f"y={y_diag.get('post_filter_tick_count', 0)} tick）"
                )
            else:
                coordinate_notes.append(
                    f"坐标空间 {','.join(spaces)}，"
                    f"标定质量分（非概率） {calibration_confidence}"
                )
        if coordinate_notes:
            unique_notes = list(dict.fromkeys(coordinate_notes))
            lines.append("可靠性：" + "；".join(unique_notes) + "。")
            if any(
                "未完整识别" in note for note in unique_notes
            ):
                lines.append(
                    "当前只能查看曲线形状和相对趋势，不能用于真实电压、容量或其他物理计算。"
                )
        analyses = workflow.get("analyses", [])
        for item in analyses[:8]:
            result = item.get("analysis", {}).get("result", {})
            if result.get("error"):
                lines.append(f"{item.get('panel_id')} 计算失败：{result['error']}")
            elif "signed_area_trapezoid" in result:
                lines.append(
                    f"{item.get('panel_id')} series={item.get('series_index')} "
                    f"面积={result.get('signed_area_trapezoid')}，"
                    f"x={result.get('x_min')}~{result.get('x_max')}，"
                    f"y={result.get('y_min')}~{result.get('y_max')}"
                )
            elif result.get("peaks"):
                lines.append(
                    f"{item.get('panel_id')} 检测到 {len(result['peaks'])} 个候选峰"
                )
        if workflow.get("review_required"):
            lines.append("部分曲线需人工复核，review_queue 已写入 artifact。")
        alternatives = [
            item for item in workflow.get("figure_ranking", [])
            if item.get("label") != selected.get("label")
        ]
        if workflow.get("auto_selected") and alternatives:
            lines.append(
                "其他候选："
                + "；".join(
                    f"Figure {item.get('label')}（第{item.get('page')}页，"
                    f"{item.get('line_panels')} panels）"
                    for item in alternatives[:4]
                )
            )
        if workflow.get("overlay_files"):
            lines.append(
                f"已保存 {len(workflow.get('panel_image_files', []))} 张 panel "
                f"原图和 {len(workflow.get('overlay_files', []))} 张曲线 overlay。"
            )
        if workflow.get("bundle_file"):
            lines.append("Figure、panel、overlay、CSV/XLSX/JSON 已打包为 ZIP artifact。")
        lines.append("[来源: process_pdf_chart_workflow]")
        return "\n".join(lines)

    @staticmethod
    def _plausible_annotation_labels(
        semantics: dict[str, Any],
        calibration: dict[str, Any],
    ) -> list[str]:
        """Keep only numeric annotations inside the calibrated x-axis range."""
        import re

        tick_range = calibration.get("x_tick_range") or []
        if len(tick_range) != 2 or not all(
            value is not None for value in tick_range
        ):
            return []
        lower = min(float(tick_range[0]), float(tick_range[1]))
        upper = max(float(tick_range[0]), float(tick_range[1]))
        span = max(1e-9, upper - lower)
        tolerance = max(span * 0.015, 1e-6)
        x_mapping = calibration.get("x") or {}
        tick_values = []
        for tick in x_mapping.get("ticks") or []:
            try:
                tick_values.append(float(tick.get("value")))
            except (TypeError, ValueError):
                continue
        plausible = []
        for raw in semantics.get("annotation_labels") or []:
            text = str(raw).strip()
            if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
                continue
            value = float(text)
            if not (lower - tolerance <= value <= upper + tolerance):
                continue
            if any(abs(value - tick) <= tolerance for tick in tick_values):
                continue
            plausible.append(text)
        return plausible

    @staticmethod
    def _x_axis_description(
        calibration: dict[str, Any],
        unit: str,
    ) -> str:
        """Describe OCR ticks separately from plot-frame extrapolation."""
        ticks = [
            item for item in (
                (calibration.get("x") or {}).get("ticks") or []
            )
            if item.get("pixel") is not None
            and item.get("value") is not None
        ]
        tick_range = calibration.get("x_tick_range") or []
        extent_range = calibration.get("x_extent_range") or []
        extent_values: list[float] = []
        if len(extent_range) == 2:
            try:
                extent_values = sorted([
                    float(extent_range[0]),
                    float(extent_range[1]),
                ])
            except (TypeError, ValueError):
                extent_values = []
        suffix = f" {unit}".rstrip() if unit else ""
        if len(ticks) >= 2:
            ticks.sort(key=lambda item: float(item["pixel"]))
            left = float(ticks[0]["value"])
            right = float(ticks[-1]["value"])
            direction = "（从左到右递减）" if left > right else ""
            low, high = sorted([left, right])
            parts = [
                f"OCR 可读刻度 {low:g}–{high:g}{suffix}{direction}".rstrip()
            ]
            if extent_values:
                extent_span = max(1e-9, high - low)
                differs = (
                    abs(extent_values[0] - low) > max(1e-6, extent_span * 0.01)
                    or abs(extent_values[1] - high) > max(1e-6, extent_span * 0.01)
                )
                if differs:
                    parts.append(
                        "按等间距刻度外推到绘图区边界约 "
                        f"{extent_values[0]:g}–{extent_values[1]:g}{suffix}"
                    )
            return "；".join(parts) + "。"
        if len(tick_range) == 2 and all(
            value is not None for value in tick_range
        ):
            low, high = sorted([
                float(tick_range[0]),
                float(tick_range[1]),
            ])
            text = f"OCR 可读刻度 {low:g}–{high:g}{suffix}"
            if extent_values:
                text += (
                    f"；绘图区范围约 {extent_values[0]:g}–"
                    f"{extent_values[1]:g}{suffix}"
                )
            return text + "。"
        return ""

    @staticmethod
    def _format_measurement_number(value: Any) -> str:
        """Format a scientific coordinate without collapsing nearby values."""
        number = float(value)
        if abs(number) >= 1000.0:
            text = f"{number:.1f}"
            return text[:-2] if text.endswith(".0") else text
        if abs(number) >= 100.0:
            text = f"{number:.2f}"
            return text.rstrip("0").rstrip(".")
        if abs(number) >= 1.0:
            text = f"{number:.3f}"
            return text.rstrip("0").rstrip(".")
        return f"{number:.4g}"

    @staticmethod
    def _figure_kind_title(
        semantics: dict[str, Any],
        chart_family: str,
    ) -> str:
        """Human-readable title without the old duplicated “谱图 谱图”."""
        technique = str(semantics.get("technique") or "").strip()
        orbital = str(semantics.get("orbital") or "").strip()
        figure_kind = str(semantics.get("figure_kind") or "").strip()
        family = str(chart_family or technique or "").strip()
        if figure_kind == "xps_survey":
            return "XPS 全谱（survey）"
        if figure_kind == "xps_depth_profile":
            return "XPS 深度剖析图"
        if figure_kind == "xps_deconvolution":
            return f"XPS {orbital or ''} 分峰/拟合图".replace("  ", " ").strip()
        if figure_kind == "xps_spectrum" or family == "XPS":
            label = f"XPS {orbital}".strip()
            return f"{label} 高分辨谱"
        if figure_kind == "xrd_rocking_curve":
            return "XRD 摇摆曲线"
        if figure_kind == "xrd_pattern" or family == "XRD":
            return "XRD 谱图"
        if figure_kind == "xafs_rspace":
            return "XAFS R 空间谱"
        if figure_kind == "xafs_spectrum" or family == "XAFS":
            return "XAFS 吸收谱"
        if figure_kind == "eis_spectrum" or family == "EIS":
            return "EIS 阻抗谱"
        if figure_kind == "raman_spectrum" or family == "Raman":
            return "Raman 光谱"
        if figure_kind == "ftir_transmittance":
            return "FTIR 透射谱（吸收带向下）"
        if figure_kind == "ftir_absorbance" or family == "FTIR":
            return "FTIR 红外吸收谱"
        if figure_kind == "uv_vis_transmittance":
            return "UV-Vis/NIR 透过率谱（吸收带向下）"
        if figure_kind == "uv_vis_reflectance":
            return "UV-Vis/NIR 反射率谱（反射峰与反射谷）"
        if figure_kind == "uv_vis_spectrum" or family == "UV-Vis":
            return "UV-Vis/NIR 光学谱"
        if figure_kind == "energy_curve" or family == "EnergyProfile":
            return "能量曲线图"
        if technique in {"Generic", "通用", "材料谱图"}:
            return "图型未确认的谱图"
        if technique:
            if technique.endswith(("谱图", "光谱", "图谱", "图")):
                return technique
            return f"{technique} 谱图"
        if family in {"Generic", "通用"}:
            return "图型未确认的图"
        if family:
            return f"{family} 图"
        return "材料谱图"

    @staticmethod
    def _xps_peak_narrative(
        series_item: dict[str, Any],
        orbital: str,
        unit: str,
    ) -> list[str]:
        """Describe spin-orbit doublets without claiming fitted oxidation states."""
        import re

        peaks = sorted(
            series_item.get("peaks") or [],
            key=lambda peak: float(
                peak.get("binding_energy_eV")
                or peak.get("peak_position")
                or 0.0
            ),
        )
        if not peaks:
            return []
        values = [
            float(
                peak.get("binding_energy_eV")
                or peak.get("peak_position")
                or 0.0
            )
            for peak in peaks
        ]
        match = re.match(
            r"^(?P<element>[A-Z][a-z]?)\s*"
            r"(?P<principal>\d)(?P<shell>[spdf])$",
            orbital.strip(),
            re.IGNORECASE,
        )
        if (
            len(values) == 2
            and match
            and match.group("shell").lower() in {"p", "d", "f"}
        ):
            element = match.group("element")
            principal = match.group("principal")
            shell = match.group("shell").lower()
            low_subshell, high_subshell = {
                "p": ("3/2", "1/2"),
                "d": ("5/2", "3/2"),
                "f": ("7/2", "5/2"),
            }[shell]
            low_label = f"{element} {principal}{shell}{low_subshell}"
            high_label = f"{element} {principal}{shell}{high_subshell}"
            splitting = values[1] - values[0]
            lines = [
                f"{series_item.get('series')} 检测到两峰："
                f"{values[0]:.3f} {unit}（{low_label}）和 "
                f"{values[1]:.3f} {unit}（{high_label}）；"
                f"峰间距约 {splitting:.2f} eV。"
            ]
            if (
                element.casefold() == "sn"
                and 7.6 <= splitting <= 9.0
                and 486.0 <= values[0] <= 487.8
            ):
                lines.append(
                    "峰位和间距与 Sn 3d 自旋轨道双峰相容，低结合能峰落在 "
                    "Sn(IV)/SnO₂ 类氧化物的常见参考区间；这只是候选归属，"
                    "仍需 C 1s 荷电校正、峰形拟合和标准样品确认。"
                )
            elif (
                element.casefold() == "ti"
                and shell == "p"
                and 4.5 <= splitting <= 6.8
                and 454.0 <= values[0] <= 461.0
            ):
                lines.append(
                    "峰位和间距与 Ti 2p 自旋轨道双峰相容；这是基于可见峰位的"
                    "候选归属，不能仅凭该图判定 Ti 价态，仍需荷电校正与分峰拟合。"
                )
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 常见 p 轨道分裂从 Si 2p 的约 0.6 eV 延伸至 Zn 2p 的约
            # 23 eV；不能继续用 8.5 eV 上限否定 Mn/Fe 等 2p 双峰。
            elif shell == "p" and 0.2 <= splitting <= 26.0:
                lines.append(
                    "两峰间距符合 p 轨道自旋轨道分裂的常见范围；化学态归属仍需"
                    "结合元素标准峰位、荷电校正和峰形拟合确认。"
                )
            return lines
        return [
            f"{series_item.get('series')} 检测到 {len(values)} 个峰："
            + "、".join(f"{value:.3f} {unit}" for value in values)
            + "。"
        ]

    @staticmethod
    def _extraction_quality_lines(
        result: dict[str, Any],
        semantics: dict[str, Any],
        chart_analysis: dict[str, Any],
        envelope: dict[str, Any],
        valid_peak_series: list[dict[str, Any]],
    ) -> list[str]:
        """Return transparent heuristic quality and degradation explanations."""
        calibration = result.get("calibration") or {}
        quality_scores = (
            (chart_analysis.get("features") or {}).get("quality_scores")
            or {}
        )
        confidence_parts: list[str] = []
        x_confidence = quality_scores.get("x_axis_calibration")
        if x_confidence is None:
            x_confidence = (calibration.get("x_quality") or {}).get("confidence")
        if x_confidence is not None:
            confidence_parts.append(f"x 轴标定 {float(x_confidence):.2f}")
        curve_score = quality_scores.get("curve_tracking")
        if curve_score is None:
            curve_confidences = [
                float(item["confidence"])
                for item in result.get("curves", [])
                if item.get("confidence") is not None
            ]
            curve_score = (
                sum(curve_confidences) / len(curve_confidences)
                if curve_confidences else None
            )
        if curve_score is not None:
            confidence_parts.append(f"曲线追踪 {float(curve_score):.2f}")
        label_confidence = semantics.get("series_label_confidence")
        if label_confidence is not None:
            confidence_parts.append(f"标签绑定 {float(label_confidence):.2f}")
        peak_score = quality_scores.get("peak_detection")
        if peak_score is None:
            peak_confidences = [
                float(peak["detection_confidence"])
                for series in valid_peak_series
                for peak in series.get("peaks", [])
                if peak.get("detection_confidence") is not None
            ]
            peak_score = (
                sum(peak_confidences) / len(peak_confidences)
                if peak_confidences else None
            )
        if peak_score is not None:
            confidence_parts.append(f"峰检测 {float(peak_score):.2f}")

        lines: list[str] = []
        readiness = (
            result.get("research_readiness")
            or chart_analysis.get("research_readiness")
            or {}
        )
        if isinstance(readiness, dict) and readiness.get("label"):
            readiness_line = f"科研可用性：{readiness['label']}。"
            if readiness.get("summary"):
                readiness_line += str(readiness["summary"])
            lines.append(readiness_line)
            actions = [
                str(item)
                for item in (readiness.get("next_actions") or [])
                if str(item).strip()
            ]
            if actions:
                lines.append("建议下一步：" + "；".join(actions[:2]) + "。")
        if confidence_parts:
            overall_confidence = result.get("overall_confidence")
            if overall_confidence is None:
                overall_confidence = envelope.get("confidence")
            if overall_confidence is not None:
                lines.append(
                    "规则质量分（非概率）："
                    f"{float(overall_confidence):.3f}"
                    "（主要汇总坐标标定、曲线完整度与标签绑定，"
                    "不含峰归属准确率）。"
                )
            lines.append(
                "规则自检分（启发式，不是准确率或统计概率）："
                + "，".join(confidence_parts)
                + "；仅用于判断是否需要人工复核。"
            )

        degradation_reasons = list(
            result.get("degradation_reasons") or []
        )
        if (
            str(envelope.get("status") or "") == "degraded"
            or degradation_reasons
        ):
            reason_labels = {
                "matcurvs_lite_fallback": "主链路不可用，改用轻量 CV 引擎",
                "legend_binding_unconfirmed": "图例/样品名未可靠绑定",
                "incomplete_axis_calibration": "坐标轴标定不完整",
                "x_axis_calibration_failed": "x 轴刻度未可靠标定",
                "curve_completeness_failed": "曲线点列不完整或覆盖不足",
                "curve_count_unconfirmed": "曲线条数未得到确认",
                "axis_semantic_conflict": "坐标轴语义与图型识别冲突",
                "opencv_pixel_fallback": "曲线引擎失败，已降级为 OpenCV 像素域峰位",
                "pixel_coordinates_only": "当前只有像素坐标",
                "normalized_coordinates_only": "当前只有归一化坐标",
                "coordinate_calibration_missing": "缺少坐标标定信息",
                "axis_calibration_unavailable": "坐标轴标定不可用",
                "xps_spin_orbit_order_conflict": "XPS 自旋–轨道标注顺序与物理先验冲突",
                "xps_background_label_misbinding": "XPS 背景/基线被误绑为样品名或轨道名",
                "eis_spectral_peaks_disabled": "EIS 不适用普通光谱寻峰",
            }
            descriptions = list(dict.fromkeys(
                reason_labels.get(str(reason), str(reason))
                for reason in degradation_reasons
                if str(reason).strip()
            ))
            details = "、".join(descriptions)
            lines.append(
                "结果状态：degraded"
                + (f"（{details}）" if details else "")
                + "。"
            )
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 单项物理冲突不能只藏在 JSON 的 status 里；在聊天回答中直接展示
        # warnings，用户才能知道“哪些标签保留原样、为什么需要复核”。
        for warning in result.get("warnings") or []:
            if isinstance(warning, dict):
                text = (
                    warning.get("message")
                    or warning.get("detail")
                    or warning.get("code")
                )
            else:
                text = warning
            text = str(text or "").strip()
            if text and not any(text in line for line in lines):
                lines.append(f"注意：{text}")
        return lines

    @staticmethod
    def _structure_image_answer(answer: str) -> str:
        """Add stable reading sections to a deterministic chart answer.

        ##20261220 qing.zhou [PROJECT-ONLY] [STRUCTURED-UI]
        Chart tools already produce auditable scientific statements, but the
        old string was a flat list and the Studio could not distinguish
        conclusions, materials, peaks, calibration, warnings and downloads.
        This formatter only groups existing lines; it never adds a scientific
        claim or changes a measured value.
        """

        text = str(answer or "").strip()
        if not text or re.search(r"(?m)^#{1,4}\s+", text):
            return text

        sections: dict[str, list[str]] = {
            "图谱结论": [],
            "材料与图例": [],
            "曲线与峰位": [],
            "指标与计算": [],
            "方法与证据": [],
            "坐标与标定": [],
            "可靠性与限制": [],
            "数据与下载": [],
        }
        source_lines: list[str] = []

        def classify(line: str) -> str:
            value = line.strip()
            if value.startswith("[来源"):
                return "__source__"
            if re.match(
                r"^(?:已生成|已保存|完整点集|逐峰结果|模拟/实验/差谱轨迹|"
                r"离散 marker|已写入|.*(?:artifact|overlay))",
                value,
                re.I,
            ):
                return "数据与下载"
            if re.match(
                r"^(?:限制|可靠性|可靠性分数|规则质量分|规则质量分（非概率）|"
                r"坐标标定|提取质量|能力边界|定量边界|证据边界|坐标边界|"
                r"已禁用|标为|当前只能|当前仅报告|未生成|不能用于|"
                r"全谱用于)",
                value,
            ):
                return "可靠性与限制"
            if re.match(
                r"^(?:坐标|x 轴|y 轴|x_real|pixel|当前只有像素|"
                r"图中可读的数值标注|图中晶面指数标注)",
                value,
            ):
                return "坐标与标定"
            if re.match(
                r"^(?:提取来源|解析路线|实现组件|x 轴标定|方法与证据)",
                value,
            ):
                return "方法与证据"
            if re.match(
                r"^(?:材料/谱图信息|材料信息|图例|曲线角色|"
                r"样品/曲线名绑定|图中参考谱|图中可读元素/轨道标注)",
                value,
            ):
                return "材料与图例"
            if re.match(r"^(?:问题计算|指标|相对几何|峰间距|ID/IG)", value):
                return "指标与计算"
            if re.match(
                r"^(?:结论|MatCurvs 检测到|MatCurvs 检出|显微图检测到|"
                r"从 XRD 图像检测|图型细分|这是一张|未执行|"
                r"(?:extract_curves|analyze_image|analyze_xrd_image|"
                r"image_deterministic_router)\s+执行失败)",
                value,
            ):
                return "图谱结论"
            if re.search(
                r"(?:检测到\s*\d+\s*个(?:候选)?峰|主峰|肩峰|次峰|候选峰|"
                r"全谱未检出|全谱候选峰|其他未归属局部峰|"
                r"未匹配到自动候选峰|D峰|G峰|D带|G带|"
                r"曲线\s*\d+|curve_?\d+)",
                value,
            ):
                return "曲线与峰位"
            return "曲线与峰位"

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            target = classify(line)
            if target == "__source__":
                source_lines.append(line)
            else:
                sections[target].append(line)

        lines: list[str] = []
        for heading, values in sections.items():
            if not values:
                continue
            lines.extend([f"## {heading}", *values, ""])
        if source_lines:
            lines.extend(source_lines)
        return "\n".join(lines).strip()

    def _image_evidence_answer(self, evidence: list[dict[str, Any]]) -> str:
        """Return a structured answer for a deterministic image route."""

        answer = format_display_units(
            self._image_evidence_answer_flat(evidence)
        )
        tool = str((evidence[0] if evidence else {}).get("tool") or "")
        if tool in _IMAGE_EVIDENCE_TOOLS:
            return self._structure_image_answer(answer)
        return answer

    def _image_evidence_answer_flat(self, evidence: list[dict[str, Any]]) -> str:
        """Answer directly from a successful deterministic image route."""
        selected = evidence[0] if evidence else {}
        tool = str(selected.get("tool") or "")
        envelope = selected.get("result", {})
        result = (
            envelope.get("result", envelope)
            if isinstance(envelope, dict)
            else {}
        )
        if tool and isinstance(envelope, dict) and (
            envelope.get("status") == "error"
            or (isinstance(result, dict) and result.get("error"))
        ):
            error_value = (
                result.get("error")
                if isinstance(result, dict)
                else None
            )
            if isinstance(error_value, dict):
                detail = (
                    error_value.get("detail")
                    or error_value.get("message")
                    or error_value.get("code")
                )
            else:
                detail = error_value
            if not detail and isinstance(envelope.get("error"), dict):
                detail = (
                    envelope["error"].get("detail")
                    or envelope["error"].get("code")
                )
            detail_text = str(detail or "未知错误").strip()[:300]
            return (
                f"{tool} 执行失败：{detail_text}。"
                "未生成曲线、峰位或坐标，也没有把该图改当显微图处理。"
                f"[来源: {tool}]"
            )
        if tool == "image_deterministic_router":
            requested = result.get("requested_type") or "用户指定类型"
            detected = result.get("detected_type") or "unknown"
            return (
                f"未执行 {requested} 曲线分析：图像视觉检测结果为 "
                f"{detected}，与问题中的图型声明冲突。"
                "为避免编造峰位、坐标或精修指标，已停止图谱工具路由。"
                "请确认图片是否上传错误；若图片确有 Sim/Exp/Difference "
                "和坐标轴，请重新上传完整图，或明确选择图型后重试。"
                "[来源: detect_image_type]"
            )
        if tool == "extract_curves":
            rietveld = result.get("rietveld_refinement") or {}
            if rietveld:
                calibration = result.get("calibration") or {}
                engine = (
                    rietveld.get("engine")
                    or result.get("engine")
                    or envelope.get("source")
                    or "rietveld_semantic_hybrid"
                )
                method = rietveld.get("method") or result.get("method")
                lines = [
                    "结论：这是 XRD Rietveld 精修型图，包含模拟谱、实验谱、"
                    "差谱和布拉格反射刻度。"
                ]
                route = f"解析路线：{engine}"
                if method:
                    route += f"；方法：{method}"
                lines.append(route + "。")
                components = (
                    rietveld.get("method_components")
                    or result.get("method_components")
                    or []
                )
                if components:
                    lines.append(
                        "实现组件："
                        + " → ".join(str(item) for item in components)
                        + "。"
                    )
                x_method = rietveld.get("x_calibration_method")
                x_confidence = rietveld.get("x_calibration_confidence")
                if x_method:
                    x_detail = f"x 轴标定：{x_method}"
                    if x_confidence is not None:
                        try:
                            x_detail += f"（质量分 {float(x_confidence):.3f}）"
                        except (TypeError, ValueError):
                            pass
                    lines.append(x_detail + "。")
                role_bindings = rietveld.get("curve_role_bindings") or []
                if role_bindings:
                    role_texts = []
                    for item in role_bindings:
                        role = item.get("series") or item.get("role")
                        if not role:
                            continue
                        details = []
                        ocr_value = item.get("ocr_confidence")
                        if ocr_value is not None:
                            try:
                                details.append(
                                    f"OCR {float(ocr_value):.2f}"
                                )
                            except (TypeError, ValueError):
                                pass
                        legend_color = (
                            item.get("legend_color")
                            or item.get("color_class")
                        )
                        if legend_color:
                            details.append(f"图例色 {legend_color}")
                        if item.get("color_match") is True:
                            details.append("颜色组命中")
                        else:
                            details.append("按图例顺序绑定")
                        role_texts.append(
                            str(role)
                            + (f"（{'，'.join(details)}）" if details else "")
                        )
                    if role_texts:
                        lines.append(
                            "曲线角色由 OCR 图例绑定：" + "、".join(role_texts) + "。"
                        )
                reflections = rietveld.get("bragg_reflection_markers")
                if reflections is None:
                    reflections = rietveld.get("observed_reflections") or []
                calibrated_reflections = [
                    item for item in reflections
                    if item.get("two_theta_degree") is not None
                ]
                if calibrated_reflections:
                    lines.append(
                        "Bragg 反射刻度（2θ）："
                        + "、".join(
                            f"{item.get('two_theta_degree'):.2f}°"
                            for item in calibrated_reflections
                        )
                        + "。"
                    )
                    distances = [
                        item for item in calibrated_reflections
                        if item.get("d_spacing_angstrom") is not None
                    ]
                    if distances:
                        wavelength_source = str(
                            rietveld.get("wavelength_source") or ""
                        )
                        wavelength = rietveld.get(
                            "wavelength_assumption_angstrom"
                        )
                        prefix = (
                            "对应 d 间距（按假设 Cu Kα λ=1.5406 Å，"
                            "Bragg 公式估算）"
                            if wavelength_source
                            == "default_Cu_Kalpha_assumption"
                            else (
                                f"对应 d 间距（按 λ={wavelength} Å，"
                                "Bragg 公式估算）"
                            )
                        )
                        lines.append(
                            prefix
                            + "："
                            + "、".join(
                                f"{float(item['d_spacing_angstrom']):.3f} Å"
                                for item in distances
                            )
                            + "。"
                        )
                    else:
                        lines.append(
                            "d 间距未计算（"
                            + str(
                                rietveld.get("d_spacing_status")
                                or "需要可靠的 2θ 标定"
                            )
                            + "）。"
                        )
                elif reflections:
                    lines.append(
                        f"检测到 {len(reflections)} 个对齐的 Bragg 反射刻度，"
                        "但 x 轴未可靠标定，只保留像素横坐标，"
                        "未换算 2θ 或 d 间距。"
                    )
                else:
                    lines.append("未检测到足够稳定的 Bragg 反射刻度行。")
                peak_series = result.get("peak_analysis") or []
                difference_positions: list[float] = [
                    round(float(item.get("two_theta_degree")), 2)
                    for item in (
                        rietveld.get("difference_residual_peaks") or []
                    )
                    if item.get("two_theta_degree") is not None
                ]
                for item in peak_series:
                    peaks = item.get("peaks") or []
                    if not peaks:
                        continue
                    positions = sorted(
                        {
                            round(
                                float(
                                    peak.get("peak_position")
                                    or peak.get("binding_energy_eV")
                                    or peak.get("raman_shift_cm1")
                                    or 0
                                ),
                                2,
                            )
                            for peak in peaks
                            if (
                                peak.get("peak_position")
                                or peak.get("binding_energy_eV")
                                or peak.get("raman_shift_cm1")
                            ) is not None
                        }
                    )
                    if positions:
                        lines.append(
                            f"{item.get('series')} 的主要峰/残差位置："
                            + "、".join(f"{value:.2f}°" for value in positions)
                            + "。"
                        )
                        if str(item.get("series")).lower() in {
                            "difference",
                            "residual",
                        }:
                            difference_positions = sorted(
                                set(difference_positions + positions)
                            )
                residual = (
                    rietveld.get("visual_residual")
                    or rietveld.get("fit_residual")
                    or {}
                )
                if residual.get("normalized_rms") is not None:
                    residual_method = str(
                        residual.get("method")
                        or "pixel-domain visual difference"
                    )
                    lines.append(
                        "实验谱与模拟谱在像素域做视觉差谱，归一化 RMS 为 "
                        f"{float(residual['normalized_rms']):.3f}"
                        f"（{residual_method}）；图中没有数值强度或精修输出，"
                        "不能把该值当作 Rwp。"
                    )
                if difference_positions:
                    lines.append(
                        "拟合总体接近，但差谱在 "
                        + "、".join(
                            f"{value:.2f}°" for value in difference_positions
                        )
                        + " 附近出现残差，相关峰形和峰位应优先复核。"
                    )
                else:
                    lines.append(
                        "模拟谱与实验谱总体接近；图中未给出可直接量化的 "
                        "Rwp，仍需结合完整精修输出或原始强度数据复核。"
                    )
                tick_range = calibration.get("x_tick_range") or []
                if len(tick_range) == 2:
                    intensity_note = (
                        "y 轴已完成数值标定"
                        if calibration.get("y_axis_calibrated")
                        else "y 轴无数值刻度，保留相对强度/像素 y"
                    )
                    lines.append(
                        f"x 轴为 {tick_range[0]:g}～{tick_range[1]:g}°；"
                        f"{intensity_note}。"
                    )
                coordinate_status = rietveld.get("coordinate_status")
                x_confidence = rietveld.get("x_calibration_confidence")
                coordinate_parts = []
                if result.get("coordinate_space"):
                    coordinate_parts.append(
                        f"坐标空间 {result.get('coordinate_space')}"
                    )
                if coordinate_status:
                    coordinate_parts.append(str(coordinate_status))
                if x_confidence is not None:
                    coordinate_parts.append(
                        f"x 轴标定质量分（非概率） {float(x_confidence):.3f}"
                    )
                if coordinate_parts:
                    lines.append("；".join(coordinate_parts) + "。")
                lines.append(
                    "能力边界：Rwp/GOF 与相含量需要原始精修输出，不能从渲染图计算；"
                    "d 间距是反射刻度的 Bragg 近似值，当前图没有物相信息时也不能"
                    "仅凭峰位唯一确定物相。"
                )
                if result.get("extraction_file"):
                    lines.append(
                        "模拟/实验/差谱轨迹、反射位置及逐点 CSV/XLSX "
                        "已写入 artifact。"
                    )
                lines.append("[来源: extract_curves]")
                return "\n".join(lines)
            calibration = result.get("calibration") or {}
            space = calibration.get("coordinate_space") or "pixel"
            confidence = calibration.get("calibration_confidence")
            semantics = result.get("semantic_context") or {}
            source_label = (
                result.get("engine")
                or envelope.get("source")
                or "matcurvs"
            )
            route = f"提取来源：{source_label}"
            if result.get("fallback_used") and result.get("fallback_tool"):
                route += f"（降级引擎：{result.get('fallback_tool')}）"
            if result.get("method"):
                route += f"；方法：{result.get('method')}"
            lines = [
                f"MatCurvs 检测到 {result.get('n_curves', 0)} 条曲线。",
                f"{route}；坐标空间：{space}。",
            ]
            if semantics.get("available"):
                technique = semantics.get("technique")
                orbital = semantics.get("orbital")
                labels = semantics.get("labels") or []
                if technique or orbital:
                    lines.append(
                        "材料/谱图信息："
                        f"{technique or '图表'} {orbital or ''}".strip()
                        + (
                            f"；图例/标注：{', '.join(labels[:6])}"
                            if labels else ""
                        )
                        + "。"
                    )
            peak_analysis = result.get("peak_analysis") or []
            chart_analysis = result.get("chart_analysis") or {}
            question_plan = chart_analysis.get("question_plan") or {}
            valid_peak_series = (
                []
                if chart_analysis.get("chart_family") == "EIS"
                else [
                    item for item in peak_analysis
                    if isinstance(item, dict) and item.get("peaks")
                ]
            )
            if valid_peak_series:
                compact_lines = []
                chart_family = str(
                    chart_analysis.get("chart_family") or ""
                )
                reference_series = []
                reference_labels = [
                    str(label)
                    for label in (
                        semantics.get("labels") or []
                    )
                    + (
                        semantics.get("series_labels") or []
                    )
                    if chart_family == "XRD"
                    and any(
                        token in str(label).lower()
                        for token in (
                            "jcpds", "icdd", "icsd",
                            "pdf#", "reference", "参考",
                        )
                    )
                ]
                if semantics.get("available") or chart_family:
                    title_label = self._figure_kind_title(
                        semantics,
                        chart_family,
                    )
                    if title_label:
                        compact_lines.append(f"结论：这是一张 {title_label}。")
                if semantics.get("technique") == "XPS":
                    xps_roles = list(
                        (
                            result.get("characterization_checks") or {}
                        ).get("xps_roles") or []
                    )
                    figure_kind = str(semantics.get("figure_kind") or "")
                    if xps_roles:
                        role_counts: dict[str, int] = {}
                        for role in xps_roles:
                            key = str(role.get("role") or "")
                            if key:
                                role_counts[key] = role_counts.get(key, 0) + 1
                        role_names = {
                            "measured_envelope": "实验/实测谱",
                            "sample_spectrum": "样品谱",
                            "fitted_envelope": "拟合总包络",
                            "fitted_component": "拟合组分",
                            "background": "背景/基线",
                            "unresolved": "待确认曲线",
                        }
                        role_order = (
                            "sample_spectrum",
                            "measured_envelope",
                            "fitted_envelope",
                            "fitted_component",
                            "background",
                            "unresolved",
                        )
                        role_summary = "、".join(
                            f"{role_names.get(role_key, role_key)} {role_counts[role_key]} 条"
                            for role_key in role_order
                            if role_key in role_counts
                        )
                        if figure_kind == "xps_deconvolution":
                            peak_targets = []
                            if role_counts.get("measured_envelope"):
                                peak_targets.append("实测谱")
                            if role_counts.get("fitted_component"):
                                peak_targets.append("可见拟合组分")
                            if not peak_targets:
                                peak_targets.append("可见谱线")
                            missing_envelope_note = ""
                            if (
                                not role_counts.get("measured_envelope")
                                or not role_counts.get("fitted_envelope")
                            ):
                                missing_envelope_note = (
                                    "；若图中另有实验原始点或拟合总包络，本轮未单独"
                                    "抽出时不会计入曲线角色或普通寻峰"
                                )
                            compact_lines.append(
                                f"曲线角色：{role_summary}{missing_envelope_note}。"
                                "化学态图例仅作为拟合组分"
                                "提示，不把不同化学态当成独立样品；峰分析针对"
                                + "与".join(peak_targets)
                                + "的候选峰，背景/基线与拟合总包络不参与普通寻峰。"
                            )
                        else:
                            compact_lines.append(
                                f"曲线角色：{role_summary}；峰分析仅针对样品谱，"
                                "背景/基线不参与寻峰和样品名绑定。"
                            )
                    orbital = str(semantics.get("orbital") or "XPS")
                    unit = str(semantics.get("axis_unit") or "eV")
                    if figure_kind == "xps_deconvolution":
                        has_edge_candidate = False
                        for item in valid_peak_series:
                            role = str(item.get("series") or "")
                            if "基线" in role:
                                continue
                            formatted_peaks = []
                            for peak in sorted(
                                item.get("peaks") or [],
                                key=lambda value: float(
                                    value.get("binding_energy_eV")
                                    or value.get("peak_position")
                                    or 0.0
                                ),
                            ):
                                value = float(
                                    peak.get("binding_energy_eV")
                                    or peak.get("peak_position")
                                    or 0.0
                                )
                                text = f"{value:.3f} eV"
                                if peak.get("visibility_limited"):
                                    has_edge_candidate = True
                                    text += "（可见边缘候选，峰顶侧被遮挡）"
                                formatted_peaks.append(text)
                            if not formatted_peaks:
                                continue
                            compact_lines.append(
                                f"{role or '拟合曲线'}：候选峰 "
                                + "、".join(formatted_peaks)
                                + "。"
                            )
                        if has_edge_candidate:
                            compact_lines.append(
                                "标为“可见边缘候选”的拟合组分只追踪到峰顶附近，"
                                "另一侧被总包络或其他曲线遮挡，不能视为完整峰形。"
                            )
                        chemical_annotations = [
                            str(value)
                            for value in semantics.get("labels") or []
                            if str(value).upper() in {"C-O", "C=O", "O-H"}
                            or "TEGO" in str(value).upper()
                        ]
                        if chemical_annotations:
                            compact_lines.append(
                                "图中化学标注："
                                + "、".join(chemical_annotations[:6])
                                + "；本轮只给出轨迹角色和候选峰位，未把箭头标注强行绑定到"
                                "某条颜色曲线。"
                            )
                        compact_lines.append(
                            "分峰/拟合图仅报告可见轨迹及候选峰位；缺少原始背景、峰形与"
                            "面积参数时，不计算组分比例、氧化态比例或 3:2 双峰面积比。"
                        )
                    elif figure_kind == "xps_survey":
                        survey_labels = [
                            str(value)
                            for value in (
                                semantics.get("orbital_labels")
                                or semantics.get("labels")
                                or []
                            )
                            if re.search(r"\d[spdf]", str(value), re.I)
                        ]
                        survey_labels = list(dict.fromkeys(survey_labels))
                        matched_survey_labels: set[str] = set()
                        for item in valid_peak_series:
                            formatted_peaks: list[str] = []
                            unassigned_peaks: list[str] = []
                            for peak in sorted(
                                item.get("peaks") or [],
                                key=lambda value: float(
                                    value.get("binding_energy_eV")
                                    or value.get("peak_position")
                                    or 0.0
                                ),
                            ):
                                position = float(
                                    peak.get("binding_energy_eV")
                                    or peak.get("peak_position")
                                    or 0.0
                                )
                                candidates = [
                                    str(label)
                                    for label in peak.get("orbital_candidates") or []
                                    if str(label)
                                ]
                                matched_survey_labels.update(candidates)
                                if len(candidates) == 1:
                                    assignment = f"（{candidates[0]} 候选）"
                                elif candidates:
                                    assignment = (
                                        "（" + "/".join(candidates)
                                        + " 邻近候选，需窄扫区分）"
                                    )
                                else:
                                    assignment = ""
                                formatted = f"{position:.3f} eV{assignment}"
                                if candidates:
                                    formatted_peaks.append(formatted)
                                else:
                                    unassigned_peaks.append(formatted)
                            if formatted_peaks:
                                compact_lines.append(
                                    "全谱候选峰："
                                    + "、".join(formatted_peaks)
                                    + "。"
                                )
                            elif unassigned_peaks:
                                compact_lines.append(
                                    "未找到与图中轨道标注匹配的全谱候选峰。"
                                )
                            else:
                                compact_lines.append("全谱未检出可用候选峰。")
                            if unassigned_peaks:
                                compact_lines.append(
                                    "其他未归属局部峰（需复核，可能为弱峰、"
                                    "背景阶跃或边缘伪峰）："
                                    + "、".join(unassigned_peaks)
                                    + "。"
                                )
                        if survey_labels:
                            compact_lines.append(
                                "图中可读元素/轨道标注："
                                + "、".join(survey_labels)
                                + "。"
                            )
                            unmatched_labels = [
                                label for label in survey_labels
                                if label not in matched_survey_labels
                            ]
                            if unmatched_labels:
                                compact_lines.append(
                                    "未匹配到自动候选峰："
                                    + "、".join(unmatched_labels)
                                    + "（可能受弱峰、重叠峰或标注偏移影响）。"
                                )
                        compact_lines.append(
                            "全谱用于元素初筛和峰位定位；候选归属按 OCR 标注与"
                            "结合能窗口匹配，不能据此判断氧化态、自旋双峰面积比"
                            "或元素定量比例，确认需结合窄扫、灵敏度和荷电校正。"
                        )
                    else:
                        for item in valid_peak_series:
                            compact_lines.extend(
                                self._xps_peak_narrative(
                                    item,
                                    orbital,
                                    unit,
                                )
                            )
                        orbital_match = re.match(
                            r"^[A-Z][a-z]?\s*\d([spdf])$",
                            orbital.strip(),
                            re.IGNORECASE,
                        )
                        resolved_doublet = bool(
                            orbital_match
                            and orbital_match.group(1).lower() == "d"
                            and any(
                                len(item.get("peaks") or []) == 2
                                for item in valid_peak_series
                            )
                        )
                        compact_lines.append(
                            "这里的相对强度是曲线归一化后的峰高，不是积分峰面积；"
                            "氧化态或组分比例仍需扣除背景并做分峰拟合"
                            + (
                                "；解析出的 d 轨道双峰面积比可再与 3:2 理论值比较。"
                                if resolved_doublet
                                else "。"
                            )
                        )
                elif chart_family == "FTIR":
                    wavenumber_unit = display_unit("cm^-1")
                    for item in valid_peak_series:
                        peaks = sorted(
                            item.get("peaks") or [],
                            key=lambda peak: float(
                                peak.get("peak_position") or 0.0
                            ),
                        )
                        compact_lines.append(
                            f"{item.get('series')}：检测到 {len(peaks)} 个吸收带"
                            "（透射谷）："
                            + "、".join(
                                f"{float(peak.get('peak_position') or 0):.3f} "
                                f"{wavenumber_unit}"
                                for peak in peaks
                            )
                            + "。"
                        )
                    compact_lines.append(
                        "吸收带位置由透射谱基线扣除后的谷位提取；FTIR 不套用 "
                        "Raman D/G 或 XPS 自旋双峰规则。"
                    )
                elif chart_family == "XRD":
                    unit = str(
                        semantics.get("axis_unit") or "degree"
                    )
                    for item in valid_peak_series:
                        series_name = str(
                            item.get("series") or ""
                        )
                        if any(
                            token in series_name.lower()
                            for token in (
                                "jcpds", "icdd", "icsd",
                                "pdf#", "reference", "参考",
                            )
                        ):
                            reference_series.append(series_name)
                            continue
                        peaks = sorted(
                            item.get("peaks") or [],
                            key=lambda peak: float(
                                peak.get("peak_position") or 0.0
                            ),
                        )
                        peak_texts = []
                        for peak in peaks:
                            position = float(
                                peak.get("peak_position")
                                or peak.get("binding_energy_eV")
                                or 0.0
                            )
                            spacing = peak.get("d_spacing_angstrom")
                            value = (
                                f"{position:.3f}°"
                                if unit == "degree"
                                else f"{position:.3f} {unit}".rstrip()
                            )
                            if spacing is not None:
                                value += f"（d≈{float(spacing):.4f} Å）"
                            peak_texts.append(value)
                        compact_lines.append(
                            f"{series_name}：检测到 {len(peaks)} 个候选峰，"
                            + "、".join(peak_texts)
                            + "。"
                        )
                else:
                    figure_kind = str(semantics.get("figure_kind") or "")
                    is_transmittance_optical = figure_kind in {
                        "ftir_transmittance",
                        "uv_vis_transmittance",
                    }
                    is_reflectance_optical = (
                        figure_kind == "uv_vis_reflectance"
                    )
                    for item in valid_peak_series:
                        series_name = str(
                            item.get("series") or ""
                        )
                        if (
                            chart_family == "XRD"
                            and any(
                                token in series_name.lower()
                                for token in (
                                    "jcpds", "icdd", "icsd",
                                    "pdf#", "reference", "参考",
                                )
                            )
                        ):
                            reference_series.append(series_name)
                            continue
                        peaks = sorted(
                            item.get("peaks", []),
                            key=lambda peak: peak.get("relative_intensity", 0),
                            reverse=True,
                        )
                        unit = display_unit(
                            semantics.get("axis_unit") or ""
                        )
                        if is_reflectance_optical:
                            # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
                            # 反射率图的极大与极小都有物理意义，不能把二者
                            # 混在一起只叫“主峰”。分别列出并按相对强度排序。
                            maxima = sorted(
                                [
                                    peak for peak in peaks
                                    if peak.get("feature_direction") == "up"
                                    or peak.get("peak_kind") == "reflectance_maximum"
                                ],
                                key=lambda peak: float(
                                    peak.get("relative_intensity") or 0.0
                                ),
                                reverse=True,
                            )
                            minima = sorted(
                                [
                                    peak for peak in peaks
                                    if peak.get("feature_direction") == "down"
                                    or peak.get("peak_kind") == "reflectance_minimum"
                                ],
                                key=lambda peak: float(
                                    peak.get("relative_intensity") or 0.0
                                ),
                                reverse=True,
                            )
                            parts = []
                            if maxima:
                                parts.append(
                                    "反射极大 "
                                    + "、".join(
                                        f"{float(peak.get('peak_position') or 0):.3f} {unit}".rstrip()
                                        for peak in maxima[:5]
                                    )
                                )
                            if minima:
                                parts.append(
                                    "反射极小 "
                                    + "、".join(
                                        f"{float(peak.get('peak_position') or 0):.3f} {unit}".rstrip()
                                        for peak in minima[:5]
                                    )
                                )
                            compact_lines.append(
                                f"{item.get('series')}："
                                + (
                                    "；".join(parts)
                                    if parts
                                    else "未检出明确的反射极大/极小"
                                )
                                + "。"
                            )
                            continue
                        main = peaks[0]
                        shoulders = peaks[1:]
                        unit = str(
                            display_unit(main.get("peak_unit"))
                            or unit
                            or ""
                        )
                        main_position = (
                            main.get("peak_position")
                            or main.get("binding_energy_eV")
                            or main.get("raman_shift_cm1")
                        )
                        d_spacing_by_position = {
                            round(
                                float(
                                    peak.get("peak_position")
                                    or 0.0
                                ),
                                5,
                            ): peak.get("d_spacing_angstrom")
                            for peak in peaks
                            if peak.get("d_spacing_angstrom") is not None
                        }
                        main_text = f"{main_position} {unit}".rstrip()
                        main_d = d_spacing_by_position.get(
                            round(float(main_position or 0.0), 5)
                        )
                        if main_d is not None:
                            main_text += f"（d≈{float(main_d):.4f} Å）"
                        main_label = (
                            "主吸收带（透过谷）"
                            if is_transmittance_optical
                            else "主峰"
                        )
                        text = (
                            f"{item.get('series')}：{main_label} {main_text}"
                        )
                        if shoulders:
                            shoulder_texts: list[str] = []
                            for peak in shoulders[:5]:
                                position = (
                                    peak.get("peak_position")
                                    or peak.get("binding_energy_eV")
                                    or peak.get("raman_shift_cm1")
                                )
                                value = str(position)
                                spacing = peak.get("d_spacing_angstrom")
                                if spacing is not None:
                                    value += (
                                        f"（d≈{float(spacing):.4f} Å）"
                                    )
                                shoulder_texts.append(value)
                            shoulder_label = (
                                "次吸收带（透过谷）"
                                if is_transmittance_optical
                                else "肩峰/次峰"
                            )
                            shoulder_unit = f" {unit}".rstrip() if unit else ""
                            text += (
                                f"；{shoulder_label} "
                                + "、".join(shoulder_texts)
                                + shoulder_unit
                            )
                        compact_lines.append(text + "。")
                reference_names = list(dict.fromkeys(
                    reference_series + reference_labels
                ))
                if reference_names:
                    compact_lines.append(
                        "图中参考谱："
                        + "、".join(reference_names[:3])
                        + "。参考卡片用于物相/峰位对照，不是待测样品曲线；"
                        "其竖线和参考强度不参与样品比较，具体卡片须用 "
                        "JCPDS/ICDD、COD 或明确标准数据核验。"
                    )
                if chart_analysis.get("chart_family") == "Raman":
                    wavenumber_unit = display_unit("cm^-1")
                    raman_metrics = (
                        chart_analysis.get("features", {}).get("raman", [])
                    )
                    for metric in raman_metrics:
                        ratio = metric.get("id_ig_relative")
                        d_name = (
                            "D带最大"
                            if metric.get("d_source") == "band_maximum"
                            else "D峰"
                        )
                        g_name = (
                            "G带最大"
                            if metric.get("g_source") == "band_maximum"
                            else "G峰"
                        )
                        d_peak = metric.get("d_peak_cm1") or "未检出"
                        g_peak = metric.get("g_peak_cm1") or "未检出"
                        if d_peak != "未检出":
                            d_peak = f"{d_peak} {wavenumber_unit}"
                        if g_peak != "未检出":
                            g_peak = f"{g_peak} {wavenumber_unit}"
                        compact_lines.append(
                            f"{metric.get('series')}："
                            f"{d_name} {d_peak}，"
                            f"{g_name} {g_peak}"
                            + (
                                f"，ID/IG≈{ratio}"
                                if ratio is not None else ""
                            )
                            + "。"
                        )
                series_bindings = semantics.get("series_bindings") or []
                if (
                    series_bindings
                    and semantics.get("figure_kind") != "xps_deconvolution"
                ):
                    # 分峰图中每个拟合组分的角色与化学态提示已直接写在上方
                    # 逐峰行里；这里不再重复展示 curve_N 绑定，避免文本冗长。
                    compact_lines.append(
                        "样品/曲线名绑定："
                        + "；".join(
                            f"curve_{item.get('curve_index')}={item.get('series')}"
                            f"（{float(item.get('binding_confidence') or 0):.2f}）"
                            for item in series_bindings
                        )
                        + "。"
                    )
                compact_lines.extend(
                    self._extraction_quality_lines(
                        result,
                        semantics,
                        chart_analysis,
                        envelope,
                        valid_peak_series,
                    )
                )
                tick_range = calibration.get("x_tick_range") or []
                unit = semantics.get("axis_unit") or ""
                axis_description = self._x_axis_description(
                    calibration,
                    unit,
                )
                if axis_description:
                    compact_lines.append(axis_description)
                miller_labels = semantics.get("miller_labels") or []
                if chart_family == "XRD" and miller_labels:
                    compact_lines.append(
                        "图中晶面指数标注："
                        + "、".join(str(value) for value in miller_labels[:8])
                        + "；它们是 Miller 指数，不是 2θ 数值。"
                    )
                annotations = self._plausible_annotation_labels(
                    semantics,
                    calibration,
                )
                if annotations:
                    compact_lines.append(
                        "图中可读的数值标注："
                        + "、".join(annotations[:6])
                        + "。"
                    )
                current_figure_kind = str(semantics.get("figure_kind") or "")
                relative_value_label = (
                    "相对带深"
                    if current_figure_kind in {
                        "ftir_transmittance",
                        "uv_vis_transmittance",
                    }
                    else "相对反射峰/谷强度"
                    if current_figure_kind == "uv_vis_reflectance"
                    else "相对强度"
                )
                normalization_subject = (
                    "反射率极大/极小位置用于描述光学响应特征"
                    if current_figure_kind == "uv_vis_reflectance"
                    else "吸收带位置按透过谱谷位提取"
                    if current_figure_kind == "uv_vis_transmittance"
                    else "归一化值仅作曲线内部比较"
                )
                if calibration.get("y_axis_calibrated"):
                    y_tick_range = calibration.get("y_tick_range") or []
                    if len(y_tick_range) == 2:
                        y_low, y_high = sorted(
                            float(value) for value in y_tick_range
                        )
                        y_direction = str(
                            calibration.get("y_direction") or ""
                        )
                        direction_text = (
                            "从上到下递减"
                            if y_direction == "decreasing"
                            else "从上到下递增"
                            if y_direction == "increasing"
                            else "方向已按刻度拟合恢复"
                        )
                        compact_lines.append(
                            "y 轴可读刻度 "
                            + self._format_measurement_number(y_low)
                            + "–"
                            + self._format_measurement_number(y_high)
                            + f"（{direction_text}）；已恢复 y_real，{normalization_subject}，"
                            f"表中{relative_value_label}仍按单条曲线 0～1 归一化，"
                            "不把图内刻度误当成绝对物理量。"
                        )
                    else:
                        compact_lines.append(
                            f"y 轴已完成数值标定；{normalization_subject}，"
                            f"表中{relative_value_label}仍按单条曲线 0～1 "
                            "归一化，不替代原始物理量。"
                        )
                else:
                    compact_lines.append(
                        f"{normalization_subject}；{relative_value_label}按每条曲线"
                        "自身 0～1 归一化；y 轴无数字刻度，因此不报告绝对数值，"
                        "也不跨曲线直接比较特征高度。"
                    )
                if result.get("extraction_file"):
                    point_space = (
                        "x_real/y_real"
                        if space == "real"
                        else "x_real/y_pixel"
                        if space == "x_real_y_pixel"
                        else "pixel"
                    )
                    compact_lines.append(
                        f"逐峰结果和完整 {point_space} 点集已写入 JSON/CSV/XLSX artifact。"
                    )
                if result.get("overlay_file"):
                    compact_lines.append(
                        "已生成曲线追踪与候选峰 overlay 图，可在下方图像 artifact 查看。"
                    )
                for answer in question_plan.get("answers", []):
                    if (
                        answer.get("task") == "peaks"
                        and valid_peak_series
                    ):
                        # Peak positions are already listed above for every
                        # spectral curve; avoid a second raw question-plan dump.
                        continue
                    value = answer.get("value")
                    if value is None:
                        continue
                    if isinstance(value, list):
                        value = "、".join(str(item) for item in value)
                    relative = answer.get("relative_intensity")
                    compact_lines.append(
                        f"问题计算 {answer.get('task')} · {answer.get('series')}："
                        f"{value} {answer.get('unit') or ''}".rstrip()
                        + (
                            f"；relative_intensity={relative:.4f}"
                            if relative is not None else ""
                        )
                    )
                compact_lines.append("[来源: extract_curves]")
                return "\n".join(compact_lines)
            family = chart_analysis.get("chart_family")
            if family in {
                "EIS",
                "CV",
                "GCD",
                "Cycling",
                "UV-Vis",
                "EnergyProfile",
            }:
                lines = [
                    f"结论：这是一张 {self._figure_kind_title(semantics, str(family))}。"
                ]
                unit = str(semantics.get("axis_unit") or "")
                eis_result = (
                    result.get("eis_analysis") or {}
                    if family == "EIS"
                    else {}
                )
                eis_plot_type = str(
                    eis_result.get("plot_type") or "generic_eis"
                )
                if family == "EIS" and eis_plot_type == "warburg_linear":
                    unit = "rad^0.5 S^-0.5"
                axis_description = self._x_axis_description(calibration, unit)
                if axis_description:
                    lines.append(axis_description)
                if family == "EIS":
                    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
                    # EIS 采用 Nyquist 几何/等效电路语义。这里不把通用寻峰结果
                    # 说成主峰，也不在未标定 y 轴时编造真实 Rs/Rct。
                    eis_curves = list(eis_result.get("curves") or [])
                    eis_axis_titles = list(
                        eis_result.get("axis_titles") or []
                    )
                    eis_x_label = (
                        str(eis_axis_titles[0])
                        if eis_axis_titles
                        else "x 轴"
                    )
                    eis_y_label = (
                        str(eis_axis_titles[1])
                        if len(eis_axis_titles) > 1
                        else "y 轴"
                    )
                    eis_marker_only = bool(
                        eis_result.get("trace_geometry") == "marker_only"
                        or result.get("trace_geometry") == "marker_only"
                        or (
                            eis_curves
                            and all(
                                item.get("trace_kind") == "marker_only"
                                for item in eis_curves
                            )
                        )
                    )
                    if eis_curves:
                        lines.append(
                            (
                                f"MatCurvs 检出 {len(eis_curves)} 组离散 marker："
                                if eis_marker_only
                                else f"MatCurvs 检出 {len(eis_curves)} 条实测轨迹："
                            )
                            + "、".join(
                                str(item.get("series") or "未命名曲线")
                                for item in eis_curves[:6]
                            )
                            + "。"
                        )
                    if eis_plot_type == "warburg_linear":
                        lines.append(
                            f"图型细分：{eis_y_label} 对 {eis_x_label} 的 "
                            "Warburg 线性图，不是 Nyquist 半圆图。"
                        )
                    x_real = bool(eis_result.get("x_axis_real"))
                    y_real = bool(eis_result.get("y_axis_real"))
                    if x_real and not y_real:
                        if eis_marker_only:
                            lines.append(
                                f"坐标边界：x 轴（{eis_x_label}）已恢复真实坐标；"
                                f"y 轴（{eis_y_label}）仍为像素坐标。"
                                "当前只恢复各颜色 marker 的中心点，不将这些稀疏点强连成连续轨迹。"
                            )
                        else:
                            lines.append(
                                f"坐标边界：x 轴（{eis_x_label}）已恢复真实坐标；"
                                f"y 轴（{eis_y_label}）仍为像素坐标，"
                                "因此只能做曲线间的相对几何比较。"
                            )
                    elif not x_real:
                        lines.append(
                            f"坐标边界：x 轴（{eis_x_label}）尚未完成真实标定，"
                            "当前仅能描述像素域曲线形状。"
                        )
                    format_number = self._format_measurement_number
                    if not eis_marker_only:
                        for comparison in (
                            (chart_analysis.get("features") or {}).get(
                                "eis_geometry_comparisons"
                            )
                            or eis_result.get("geometry_comparisons")
                            or []
                        ):
                            mid = comparison.get("mid_band_x_range") or []
                            lower = comparison.get("lower_in_mid_band")
                            steeper = comparison.get("steeper_low_frequency_tail")
                            crossings = comparison.get("approx_crossings_x") or []
                            details: list[str] = []
                            if lower and len(mid) == 2:
                                details.append(
                                    f"{lower} 在约 {format_number(mid[0])}–"
                                    f"{format_number(mid[1])} Ω 的中段整体更低"
                                )
                            if steeper:
                                details.append(f"低频段 {steeper} 的斜率更陡")
                            if crossings:
                                details.append(
                                    "两条曲线约在 Z′≈"
                                    + "、".join(
                                        f"{format_number(value)} Ω"
                                        for value in crossings[:3]
                                    )
                                    + " 处交叉"
                                )
                            if details:
                                if eis_plot_type == "warburg_linear":
                                    lines.append(
                                        "相对几何："
                                        + "；".join(details)
                                        + "。这可用于比较两条曲线的 Warburg 扩散趋势，"
                                        "但未做线性拟合且缺少温度/电极面积等参数，"
                                        "不能直接报告 D_Li⁺。"
                                    )
                                else:
                                    lines.append(
                                        "相对几何："
                                        + "；".join(details)
                                        + "。这通常提示中高频界面弧和低频响应存在差异，"
                                        "但未做等效电路拟合，不能写成已测得的 Rct、Rs 或 Warburg 参数。"
                                    )
                    limits = list(
                        eis_result.get("quantitative_limits")
                        or (chart_analysis.get("features") or {}).get(
                            "eis_quantitative_limits"
                        )
                        or []
                    )
                    if limits:
                        lines.append("定量边界：" + "；".join(limits) + "。")
                    lines.append(
                        "已禁用普通光谱寻峰和连续曲线交点分析，不输出 EIS 的“主峰/次峰”"
                        + ("或曲线交叉点。" if eis_marker_only else "。")
                    )
                    lines.extend(
                        self._extraction_quality_lines(
                            result,
                            semantics,
                            chart_analysis,
                            envelope,
                            valid_peak_series,
                        )
                    )
                    if result.get("extraction_file"):
                        lines.append(
                            (
                                "离散 marker 中心点集已写入 JSON/CSV/XLSX artifact。"
                                if eis_marker_only
                                else "完整点集和 EIS 几何摘要已写入 JSON/CSV/XLSX artifact。"
                            )
                        )
                    if result.get("overlay_file"):
                        lines.append("已生成曲线追踪 overlay，可在下方图像 artifact 查看。")
                    if envelope.get("caveat"):
                        lines.append(f"限制：{envelope['caveat']}。")
                    lines.append("[来源: extract_curves]")
                    return "\n".join(lines)
                profile_metrics = result.get("profile_analysis") or []
                if family == "EnergyProfile" and profile_metrics:
                    format_number = self._format_measurement_number
                    trend_labels = {
                        "increasing": "上升",
                        "decreasing": "下降",
                        "flat": "平稳",
                    }
                    for metric in profile_metrics:
                        x_range = metric.get("x_range") or []
                        x_text = (
                            f"{format_number(x_range[0])}–{format_number(x_range[1])}"
                            if len(x_range) == 2 else "—"
                        )
                        peak_x = metric.get("x_at_highest_intensity")
                        low_x = metric.get("x_at_lowest_intensity")
                        trend = str(metric.get("trend") or "unknown")
                        coverage = metric.get("x_coverage_ratio")
                        coverage_text = ""
                        if coverage is not None:
                            coverage_text = f"，可见x覆盖≈{float(coverage):.1%}"
                            if float(coverage) < 0.75:
                                coverage_text += "（仅保留可见片段，遮挡区未外推）"
                        lines.append(
                            f"{metric.get('series')}：x={x_text} {unit}".rstrip()
                            + (
                                f"，最高强度位置 {format_number(peak_x)}"
                                if peak_x is not None else ""
                            )
                            + (
                                f"，最低强度位置 {format_number(low_x)}"
                                if low_x is not None else ""
                            )
                            + f"，趋势={trend_labels.get(trend, trend)}"
                            + coverage_text
                            + f"，点数={metric.get('point_count') or 0}。"
                        )
                    lines.append(
                        "能量曲线按轮廓/极值/趋势分析；不把最大值强行解释为化学“主峰”。"
                    )
                else:
                    for metric in (
                        chart_analysis.get("features", {}).get("curve_metrics", [])
                        + chart_analysis.get("features", {}).get("eis", [])
                    ):
                        lines.append(
                            f"{metric.get('series')}："
                            + "，".join(
                                f"{key}={value}"
                                for key, value in metric.items()
                                if key not in {"series"}
                            )
                            + "。"
                        )
                lines.extend(
                    self._extraction_quality_lines(
                        result,
                        semantics,
                        chart_analysis,
                        envelope,
                        valid_peak_series,
                    )
                )
                for answer in question_plan.get("answers", []):
                    relative = answer.get("relative_intensity")
                    lines.append(
                        f"问题计算 {answer.get('task')} · {answer.get('series')}："
                        f"{answer.get('value')} {answer.get('unit') or ''}".rstrip()
                        + (
                            f"；relative_intensity={relative:.4f}"
                            if relative is not None else ""
                        )
                    )
                if result.get("extraction_file"):
                    lines.append(
                        "完整点集和摘要已写入 JSON/CSV/XLSX artifact。"
                    )
                if envelope.get("caveat"):
                    lines.append(f"限制：{envelope['caveat']}。")
                lines.append("[来源: extract_curves]")
                return "\n".join(lines)
            if confidence is not None:
                lines.append(f"坐标标定质量分（非概率）：{confidence}。")
            tick_range = calibration.get("x_tick_range") or []
            if len(tick_range) == 2 and all(
                value is not None for value in tick_range
            ):
                lines.append(
                    f"x 轴可读刻度范围：{tick_range[0]:.4g}~{tick_range[1]:.4g}；"
                    "曲线延伸到图框边界时可能略超出刻度标注范围。"
                )
            if space == "x_real_y_pixel":
                lines.append("x 轴已恢复真实物理坐标，y 轴仍是像素坐标。")
            elif space == "real":
                lines.append("x/y 轴均已完成真实坐标标定。")
            else:
                lines.append("当前只有像素坐标，不能直接报告真实物理单位。")
            for index, curve in enumerate(result.get("curves", [])[:6], 1):
                stats = curve.get("stats") or {}
                x_min = stats.get("x_min")
                x_max = stats.get("x_max")
                y_min = stats.get("y_min")
                y_max = stats.get("y_max")
                if x_min is not None and x_max is not None:
                    x_text = f"x={x_min:.4g}~{x_max:.4g}"
                    y_text = (
                        f"y_pixel={y_min:.1f}~{y_max:.1f}"
                        if y_min is not None
                        else ""
                    )
                    lines.append(
                        f"曲线 {curve.get('label') or index}：{x_text}"
                        + (f"，{y_text}" if y_text else "")
                        + f"，点数 {stats.get('n', 0)}。"
                    )
            if result.get("extraction_file"):
                lines.append(
                    "已生成 extraction.json、逐曲线 CSV 和 XLSX；"
                    "可在下方 artifact 列表下载。"
                )
            if envelope.get("caveat"):
                lines.append(f"限制：{envelope['caveat']}。")
            lines.append("[来源: extract_curves]")
            return "\n".join(lines)
        if tool == "analyze_image":
            is_particles = "particle_count" in result
            if is_particles:
                lines = [
                    f"显微图检测到 {result.get('particle_count', 0)} 个颗粒，"
                    f"平均面积 {result.get('mean_area_px', 0)} px；"
                    f"尺寸 {result.get('image_size_px')}。",
                ]
            else:
                lines = [
                    f"显微图检测到 {result.get('edge_contours', 0)} 条边缘轮廓，"
                    f"平均周长 {result.get('mean_perimeter_px', 0)} 像素，"
                    f"尺寸 {result.get('image_size_px')}。",
                ]
            scale_text = result.get("scale_bar_text")
            if result.get("physical_size_available"):
                lines.append(
                    f"比例尺：{scale_text}（{result.get('scale_bar_pixels')} px；"
                    f"{result.get('pixels_per_um')} px/μm），已标定。"
                )
                if result.get("mean_perimeter_um") is not None:
                    lines.append(
                        f"平均周长约 {result.get('mean_perimeter_um')} μm。"
                    )
                if result.get("mean_particle_size_um") is not None:
                    lines.append(
                        f"平均等效粒径约 {result.get('mean_particle_size_um')} μm。"
                    )
            else:
                lines.append(
                    "比例尺：未检测到可靠比例尺（uncalibrated）；"
                    "当前仅报告像素域指标，不报告真实 μm 尺寸。"
                )
            if result.get("image_route_notice"):
                lines.insert(0, str(result["image_route_notice"]))
            if envelope.get("caveat"):
                lines.append(f"限制：{envelope['caveat']}。")
            lines.append("[来源: analyze_image]")
            return "\n".join(lines)
        if tool == "analyze_xrd_image":
            peaks = result.get("peaks") or []
            lines = [
                f"从 XRD 图像检测到 {len(peaks)} 个候选峰；"
                "峰位是像素横坐标，需坐标轴 OCR 后才能换算为 2θ。"
            ]
            lines.append("[来源: analyze_xrd_image]")
            return "\n".join(lines)
        return self._final_answer(evidence[0].get("args", {}).get("question", ""), evidence)

    @staticmethod
    def _spectrum_template_families(text: str) -> list[str]:
        """Return requested illustrative spectrum families, if any.

        This path is deliberately limited to presentation requests such as
        "输出典型 XPS/XRD/EELS 图".  Real data analysis and CIF-based XRD
        prediction are routed before it and never receive synthetic spectra.
        """
        return spectrum_template_families(text)

    @staticmethod
    def _spectrum_template_is_illustrative(text: str) -> bool:
        return has_illustrative_spectrum_cue(text)

    @staticmethod
    def _attachment_analysis_requested(
        text: str,
        *,
        has_attachment: bool,
    ) -> bool:
        return attachment_analysis_requested(
            text,
            has_attachment=has_attachment,
        )

    def _render_spectrum_templates(self, families: list[str]) -> list[str]:
        """Render clearly labelled illustrative XPS/XRD/EELS PNG templates."""
        from agent.spectrum_templates import render_spectrum_templates

        if self.current_context is None:
            raise RuntimeError("spectrum template rendering requires task context")
        output_root = (
            ROOT
            / str(_load_config().get("paths", {}).get("outputs_dir", "data/outputs"))
            / self.current_context.user_id
            / self.current_context.task_id
            / "spectrum_templates"
        )
        return render_spectrum_templates(families, output_root)

    def _append_spectrum_templates(
        self,
        result: dict[str, Any],
        families: list[str],
    ) -> dict[str, Any]:
        """Attach requested illustrative templates to an analysis result."""
        if not families:
            return result
        figure_files = self._render_spectrum_templates(families)
        family_names = "、".join(family.upper() for family in families)
        combined = dict(result)
        combined["answer"] = (
            str(result.get("answer") or "").rstrip()
            + f"\n\n另已生成 {family_names} 示意谱图模板，可在下方产物卡片打开。"
            "模板均标注为非实测数据，不替代对上传附件的定量分析结果。\n"
            "[来源: spectrum_template_generator]"
        ).strip()
        existing_figures = list(result.get("figure_files") or [])
        combined["figure_files"] = [*existing_figures, *figure_files]
        combined["spectrum_templates"] = {
            "families": list(families),
            "figure_files": figure_files,
            "illustrative_only": True,
        }
        evidence = list(result.get("evidence") or [])
        evidence.append({
            "tool": "spectrum_template_generator",
            "args": {"families": list(families)},
            "result": {
                "status": "ok",
                "illustrative_only": True,
                "figure_files": figure_files,
            },
        })
        combined["evidence"] = evidence
        trace = list(result.get("trace") or [])
        trace.append({
            "step": 2,
            "thought": "请求同时包含附件分析和典型谱图模板生成，分别保留两类证据",
            "tool": "spectrum_template_generator",
            "args": {"families": list(families)},
        })
        combined["trace"] = trace
        combined["verification"] = self._verify(
            combined["answer"],
            evidence,
        )
        return combined

    def _response_cache_key(
        self,
        question: str,
        answer_mode: str,
    ) -> str | None:
        """Return a content key only for context-free static candidates."""
        if not self._response_cache_enabled:
            return None
        text = str(question or "").strip()
        if not text or any(
            marker in text
            for marker in ("附件路径：", "会话历史（", "当前问题：")
        ):
            return None
        if answer_mode != "deterministic" and not any(
            intent in text.lower() for intent in _STATIC_OVERVIEW_INTENTS
        ):
            return None

        source_parts: list[str] = []
        for relative in (
            "config.json",
            "data/index.json",
            "data/literature/materials-domain-overviews.md",
            "agent/resources/literature/materials-domain-overviews.md",
        ):
            path = ROOT / relative
            try:
                stat = path.stat()
                source_parts.append(
                    f"{relative}:{stat.st_size}:{stat.st_mtime_ns}"
                )
            except OSError:
                source_parts.append(f"{relative}:missing")
        normalized = re.sub(r"\s+", " ", text).strip().casefold()
        raw = "\n".join([
            "response-cache-v1",
            answer_mode,
            normalized,
            *source_parts,
        ])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _cacheable_static_result(result: dict[str, Any], answer_mode: str) -> bool:
        answer = str(result.get("answer") or "")
        if not answer or "Qwen3-14B 通用知识" in answer:
            return False
        is_curated_overview = "以下内容来自本地静态材料领域概览：" in answer
        if answer_mode != "deterministic" and not is_curated_overview:
            return False
        evidence = result.get("evidence") or []
        if not isinstance(evidence, list) or not evidence:
            return False
        for item in evidence:
            if not isinstance(item, dict):
                return False
            tool = str(item.get("tool") or "")
            if tool not in _STATIC_RESPONSE_TOOLS:
                return False
            envelope = item.get("result")
            envelope = envelope if isinstance(envelope, dict) else {}
            inner = envelope.get("result")
            inner = inner if isinstance(inner, dict) else {}
            status = str(
                envelope.get("status")
                or inner.get("status")
                or "ok"
            ).lower()
            if status in {"error", "failed", "degraded", "partial", "needs_review"}:
                return False
            if envelope.get("fallback") or envelope.get("fallback_used"):
                return False
        return True

    def run(
        self,
        question: str,
        *,
        context: TaskContext | None = None,
        answer_mode: str = "auto",
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        answer_delta_callback: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Run one request with optional static response caching.

        The wrapper only caches context-free answers derived from local static
        tools.  Live Materials Project calls, attachments, conversation history
        and model-generalized answers always bypass the cache.
        """
        self._reset_plan_state()
        self._answer_delta_callback = answer_delta_callback
        cache_key = self._response_cache_key(question, answer_mode)
        if cache_key:
            cached, cache_metadata = self._response_cache.get_with_metadata(
                cache_key
            )
            if cached is not None:
                self.trace = list(cached.get("trace") or [])
                self.current_trace_id = self.trace_store.new_trace_id()
                self.current_context = context
                cached["trace_id"] = self.current_trace_id
                cached["question"] = question
                cached["answer_mode"] = answer_mode
                cached["answer"] = format_display_units(cached.get("answer"))
                cached["cache"] = {
                    **cache_metadata,
                }
                return cached

        compute_started = time.monotonic()
        result = self._run_uncached(
            question,
            context=context,
            answer_mode=answer_mode,
            progress_callback=progress_callback,
        )
        if isinstance(result, dict) and "answer" in result:
            # Keep raw tool payloads/evidence untouched while ensuring every
            # user-visible answer uses consistent scientific unit typography.
            result["answer"] = format_display_units(result.get("answer"))
        compute_duration_ms = (time.monotonic() - compute_started) * 1000.0
        if (
            cache_key
            and self._cacheable_static_result(result, answer_mode)
        ):
            model_calls = 0
            measured_usage = []
            trace = result.get("trace") if isinstance(result, dict) else None
            if isinstance(trace, list):
                for entry in trace:
                    if not isinstance(entry, dict) or entry.get("kind") != "model_call":
                        continue
                    model_calls += 1
                    usage = entry.get("usage")
                    if isinstance(usage, dict):
                        measured_usage.append(usage)
            usage_summary: dict[str, Any] | None = None
            def valid_token(value: Any) -> bool:
                return (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value >= 0
                )

            if (
                model_calls
                and len(measured_usage) == model_calls
                and all(
                    item.get("estimated") is False
                    and valid_token(item.get("input_tokens"))
                    and valid_token(item.get("output_tokens"))
                    for item in measured_usage
                )
            ):
                input_total = sum(
                    int(item["input_tokens"])
                    for item in measured_usage
                )
                output_total = sum(
                    int(item["output_tokens"])
                    for item in measured_usage
                )
                total_total = sum(
                    int(item["total_tokens"])
                    if valid_token(item.get("total_tokens"))
                    else int(item["input_tokens"]) + int(item["output_tokens"])
                    for item in measured_usage
                )
                usage_summary = {
                    "input_tokens": input_total,
                    "output_tokens": output_total,
                    "total_tokens": total_total,
                    "estimated": False,
                    "source": "provider_reported_on_compute",
                }
            self._response_cache.set(
                cache_key,
                result,
                compute_duration_ms=compute_duration_ms,
                model_calls=model_calls,
                usage=usage_summary,
            )
        return result

    def _run_uncached(
        self,
        question: str,
        *,
        context: TaskContext | None = None,
        answer_mode: str = "auto",
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        # ##20261211 qing.zhou [HARD-PATH] [OFFICIAL-DIFF]
        # 图片/PDF 先走确定性路由，避免小模型把工具输入误当知识问答；只有
        # 确定性路径失败后才进入有界 JSON ReAct。
        self.trace = []
        self._tool_step = 0
        self._progress_callback = progress_callback
        self._progress_value = 0.0
        self.current_trace_id = self.trace_store.new_trace_id()
        self._emit_progress("accepted", "已接收请求，开始分析", 0.06)
        answer_mode = (
            answer_mode
            if answer_mode in {"auto", "deterministic", "knowledge"}
            else "auto"
        )
        self.current_context = context or TaskContext(
            user_id="local-user",
            session_id="local-session",
            task_id=self.current_trace_id,
        )
        evidence: list[dict[str, Any]] = []

        # 图片确定性路由：检测到图片路径 → 先识别类型 → 再调对应材料工具。
        # 链路：上传图片 → detect_image_type → (曲线提取 → extract_curves | XRD谱 → analyze_xrd_image | 显微图 → analyze_image)
        # 不依赖 4B 的工具选择稳定性，保证"图片是工具输入"可靠闭环。
        image_path = self._detect_image_request(question)
        pdf_path = self._detect_pdf_request(question)
        request_text = self._current_request_text(question)
        direct_answer_decision = plan_direct_answer(
            request_text,
            has_attachment=bool(image_path or pdf_path),
            literature_available="search_literature" in self.tools,
        )
        pdf_direct = False
        image_direct = False
        image_routing: dict[str, Any] | None = None
        image_route_conflict = False
        xrd_plan = None
        if not image_path and not pdf_path:
            from .xrd_prediction_route import plan_xrd_prediction_request

            xrd_plan = plan_xrd_prediction_request(request_text)
        if xrd_plan and "predict_xrd_peaks" in self.tools:
            xrd_formula = xrd_plan.get("formula")
            xrd_source = str(xrd_plan.get("source") or "local")
            xrd_material_id = xrd_plan.get("material_id")
            xrd_phase = self._xrd_phase_from_question(request_text)
            material_selection: dict[str, Any] | None = None

            # A formula-only Materials Project request needs one exact,
            # deterministic entry selection before structure lookup.  An
            # explicit mp-id is already sufficient; only resolve its formula
            # when the user did not provide one.
            if xrd_source == "materials_project" and (
                not xrd_material_id or not xrd_formula
            ):
                if "discover_materials" not in self.tools:
                    if not xrd_formula:
                        answer = (
                            "Materials Project XRD 计算未执行：当前只有 mp-id，"
                            "但 discover_materials 工具不可用，无法解析化学式；"
                            "本次未生成峰位，也未回退到本地 CIF。"
                            "[来源: predict_xrd_peaks]"
                        )
                        self.trace.append({
                            "step": 1,
                            "thought": "显式 Materials Project XRD 缺少化学式解析能力，明确终止",
                            "tool": "finish",
                            "args": {
                                "source": xrd_source,
                                "material_id": xrd_material_id,
                            },
                        })
                        return {
                            "trace_id": self.current_trace_id,
                            "question": question,
                            "answer_mode": answer_mode,
                            "answer": answer,
                            "evidence": evidence,
                            "trace": self.trace,
                            "verification": self._verify(answer, evidence),
                        }
                else:
                    discover_args: dict[str, Any] = (
                        {"material_id": xrd_material_id}
                        if xrd_material_id
                        else {"formula": xrd_formula, "limit": 10}
                    )
                    discover_result = self._call_tool(
                        "discover_materials",
                        **discover_args,
                    )
                    evidence.append({
                        "tool": "discover_materials",
                        "args": discover_args,
                        "result": discover_result,
                    })
                    discover_data = discover_result.get("result") or {}
                    profile = (
                        discover_data.get("profile")
                        if isinstance(discover_data, dict)
                        else None
                    )
                    if discover_result.get("status") == "error" or not isinstance(profile, dict):
                        from .materials_project_route import (
                            format_materials_project_answer,
                        )

                        answer = format_materials_project_answer(
                            "discover_materials",
                            discover_result,
                        )
                        answer += (
                            "\nMaterials Project XRD 计算未执行：本次未生成峰位，"
                            "也未回退到本地 CIF。[来源: predict_xrd_peaks]"
                        )
                        self.trace.append({
                            "step": 1,
                            "thought": "显式 Materials Project XRD 的条目选择失败，明确终止且不回退本地",
                            "tool": "discover_materials",
                            "args": discover_args,
                        })
                        return {
                            "trace_id": self.current_trace_id,
                            "question": question,
                            "answer_mode": answer_mode,
                            "answer": answer,
                            "evidence": evidence,
                            "trace": self.trace,
                            "verification": self._verify(answer, evidence),
                        }
                    explicit_material_id = bool(xrd_material_id)
                    resolved_material_id = str(profile.get("material_id") or "").strip()
                    resolved_formula = str(profile.get("formula") or "").strip()
                    if not xrd_material_id:
                        xrd_material_id = resolved_material_id or None
                    if not xrd_formula:
                        xrd_formula = resolved_formula or None
                    if not explicit_material_id and xrd_material_id:
                        material_selection = {
                            "material_id": xrd_material_id,
                            "candidate_count": discover_data.get("total_doc"),
                            "selection_rule": discover_data.get("selection_rule"),
                            "energy_above_hull_eV_per_atom": profile.get(
                                "energy_above_hull_eV_per_atom"
                            ),
                        }

            if not xrd_formula:
                answer = (
                    "Materials Project XRD 计算未执行：未能解析材料化学式；"
                    "本次未生成峰位，也未回退到本地 CIF。"
                    "[来源: predict_xrd_peaks]"
                )
                self.trace.append({
                    "step": 1,
                    "thought": "XRD 确定性链路缺少可用化学式，明确终止",
                    "tool": "finish",
                    "args": {
                        "source": xrd_source,
                        "material_id": xrd_material_id,
                    },
                })
                return {
                    "trace_id": self.current_trace_id,
                    "question": question,
                    "answer_mode": answer_mode,
                    "answer": answer,
                    "evidence": evidence,
                    "trace": self.trace,
                    "verification": self._verify(answer, evidence),
                }

            xrd_args: dict[str, Any] = {
                "formula": xrd_formula,
                "max_two_theta": 80,
                "source": xrd_source,
            }
            if xrd_phase:
                xrd_args["phase"] = xrd_phase
            if xrd_material_id:
                xrd_args["material_id"] = xrd_material_id
            xrd_result = self._call_tool(
                "predict_xrd_peaks",
                **xrd_args,
            )
            evidence.append({
                "tool": "predict_xrd_peaks",
                "args": xrd_args,
                "result": xrd_result,
            })
            answer = self._xrd_prediction_answer(
                evidence[-1],
                question=request_text,
                material_selection=material_selection,
            )
            self.trace.append({
                "step": 1,
                "thought": (
                    "识别为确定性 XRD 物相计算；显式 Materials Project 请求"
                    "先按精确化学式或 mp-id 解析结构，禁止跨材料通用晶胞和静默回退"
                ),
                "tool": "finish",
                "args": {
                    "formula": xrd_formula,
                    "phase": xrd_phase,
                    "source": xrd_source,
                    "material_id": xrd_material_id,
                },
            })
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "verification": self._verify(answer, evidence),
            }

        requested_template_families = self._spectrum_template_families(request_text)
        has_attachment = bool(image_path or pdf_path)
        template_is_illustrative = self._spectrum_template_is_illustrative(
            request_text
        )
        attachment_analysis = self._attachment_analysis_requested(
            request_text,
            has_attachment=has_attachment,
        )
        # With an attachment, only an explicitly illustrative request may use
        # the template path.  Explicit measured-data analysis keeps ownership,
        # and a mixed request produces both outputs with separate provenance.
        template_families = (
            requested_template_families
            if requested_template_families
            and (not has_attachment or template_is_illustrative)
            else []
        )
        template_only = bool(template_families) and not attachment_analysis
        mixed_template_families = (
            template_families
            if has_attachment and attachment_analysis
            else []
        )
        if template_only:
            self._emit_progress(
                "spectrum_templates",
                "正在生成示意谱图模板",
                0.32,
            )
            figure_files = self._render_spectrum_templates(template_families)
            family_names = "、".join(family.upper() for family in template_families)
            answer = (
                f"已生成 {family_names} 示意谱图模板，可在下方产物卡片直接打开或下载。\n\n"
                "适用：展示常见坐标轴、连续峰形和界面排版。\n"
                "边界：所有图片均为清晰标注的示意模板，不是实测数据，也不对应特定样品或物相；"
                "不能用于物相鉴定、标准卡片匹配、价态判断或定量分析。\n"
                "分析真实谱图时，请上传图片或 PDF；计算指定晶型的衍射峰时，请给出化学式和晶型。\n\n"
                "[来源: spectrum_template_generator]"
            )
            evidence.append({
                "tool": "spectrum_template_generator",
                "args": {"families": template_families},
                "result": {
                    "status": "ok",
                    "illustrative_only": True,
                    "figure_files": figure_files,
                },
            })
            self.trace.append({
                "step": 1,
                "thought": "请求为典型 XPS/XRD/EELS 示意图展示，生成带非实测标注的模板图",
                "tool": "spectrum_template_generator",
                "args": {"families": template_families},
            })
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "outcome_class": "success",
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "illustrative_only": True,
                "figure_files": figure_files,
                "verification": self._verify(answer, evidence),
            }
        # ##20261218 qing.zhou [PROJECT-ONLY] [API-INTEGRATION]
        # Materials Project queries are deterministic database lookups. Route
        # them before generic formula parsing so mp-1020122 is never captured
        # by parse_composition or semantic literature neighbours.
        if not image_path and not pdf_path:
            from .materials_data_route import (
                format_materials_data_answer,
                plan_materials_data_request,
            )

            data_plan = plan_materials_data_request(request_text)
            if data_plan and data_plan.get("tool") in self.tools:
                data_tool = str(data_plan["tool"])
                data_args = dict(data_plan.get("args") or {})
                self._emit_progress(
                    "materials_data",
                    "正在查询本地已审计材料数据",
                    0.24,
                )
                data_result = self._call_tool(data_tool, **data_args)
                evidence.append({
                    "tool": data_tool,
                    "args": data_args,
                    "result": data_result,
                })
                answer = format_materials_data_answer(data_tool, data_result)
                self.trace.append({
                    "step": 1,
                    "thought": (
                        "识别为明确指定数据源的本地材料查询；"
                        "经 Tool Registry、共享 ToolExecutor 和 fail-closed 数据服务执行"
                    ),
                    "tool": data_tool,
                    "args": data_args,
                })
                self._emit_progress(
                    "materials_data_done",
                    "本地材料数据查询完成，正在整理结果",
                    0.92,
                )
                return {
                    "trace_id": self.current_trace_id,
                    "question": question,
                    "answer_mode": answer_mode,
                    "answer": answer,
                    "evidence": evidence,
                    "trace": self.trace,
                    "verification": self._verify(answer, evidence),
                }

            from .materials_project_route import (
                format_materials_project_answer,
                materials_project_concept_answer,
                plan_materials_project_request,
            )

            # ##20261219 qing.zhou [PROJECT-ONLY] [ROUTING-GUARD]
            # mp-id 概念题必须确定性作答，不能进入公式解析或数据库空查询。
            concept_answer = materials_project_concept_answer(request_text)
            if concept_answer:
                self.trace.append({
                    "step": 1,
                    "thought": "识别为 Materials Project mp-id 概念题，直接解释含义，不调用数据库工具",
                    "tool": "finish",
                    "args": {},
                })
                return {
                    "trace_id": self.current_trace_id,
                    "question": question,
                    "answer_mode": answer_mode,
                    "answer": concept_answer,
                    "evidence": evidence,
                    "trace": self.trace,
                    "verification": self._verify(concept_answer, evidence),
                }

            mp_plan = plan_materials_project_request(request_text)
            if mp_plan and mp_plan.get("tool") in self.tools:
                mp_tool = str(mp_plan["tool"])
                mp_args = dict(mp_plan.get("args") or {})
                self._emit_progress(
                    "materials_project",
                    "正在查询 Materials Project",
                    0.24,
                )
                mp_result = self._call_tool(mp_tool, **mp_args)
                evidence.append({
                    "tool": mp_tool,
                    "args": mp_args,
                    "result": mp_result,
                })
                answer = format_materials_project_answer(
                    mp_tool,
                    mp_result,
                    comparison_annotations=mp_plan.get(
                        "comparison_annotations"
                    ),
                )
                self.trace.append({
                    "step": 1,
                    "thought": "识别为 Materials Project 底层能力的确定性查询/筛选/对比任务",
                    "tool": mp_tool,
                    "args": mp_args,
                })
                self._emit_progress(
                    "materials_project_done",
                    "Materials Project 查询完成，正在整理结果",
                    0.92,
                )
                return {
                    "trace_id": self.current_trace_id,
                    "question": question,
                    "answer_mode": answer_mode,
                    "answer": answer,
                    "evidence": evidence,
                    "trace": self.trace,
                    "verification": self._verify(answer, evidence),
                }

            from .xrd_phase_match import (
                format_local_xrd_match_answer,
                plan_local_xrd_match_request,
            )

            xrd_match_plan = plan_local_xrd_match_request(request_text)
            if (
                xrd_match_plan
                and xrd_match_plan.get("tool") in self.tools
            ):
                xrd_args = dict(xrd_match_plan.get("args") or {})
                self._emit_progress(
                    "xrd_phase_screening",
                    "正在用观测峰位筛查本地已验证 CIF 物相",
                    0.24,
                )
                xrd_result = self._call_tool(
                    "match_xrd_phases",
                    **xrd_args,
                )
                evidence.append({
                    "tool": "match_xrd_phases",
                    "args": xrd_args,
                    "result": xrd_result,
                })
                answer = format_local_xrd_match_answer(xrd_result)
                self.trace.append({
                    "step": 1,
                    "thought": "识别为显式实测 XRD 峰位的本地 CIF 候选物相筛查，确定性执行 match_xrd_phases",
                    "tool": "match_xrd_phases",
                    "args": xrd_args,
                })
                return {
                    "trace_id": self.current_trace_id,
                    "question": question,
                    "answer_mode": answer_mode,
                    "answer": answer,
                    "evidence": evidence,
                    "trace": self.trace,
                    "verification": self._verify(answer, evidence),
                }

        material_alias_match = None
        material_alias_mode = None
        if not image_path and not pdf_path:
            from mcp_servers.structure import find_material_alias

            material_alias_match = find_material_alias(request_text)
            material_alias_mode = self._material_alias_route_mode(
                request_text,
                answer_mode,
            )
        if (
            material_alias_match
            and material_alias_mode
            and "resolve_material" in self.tools
        ):
            matched_alias, _ = material_alias_match
            resolved = self._call_tool(
                "resolve_material",
                query=matched_alias,
                max_candidates=5,
            )
            evidence.append({
                "tool": "resolve_material",
                "args": {
                    "query": matched_alias,
                    "max_candidates": 5,
                },
                "result": resolved,
            })
            resolved_data = resolved.get("result") or {}
            charge_check = resolved_data.get("charge_check") or {}
            if "check_composition_feasibility" in self.tools and (
                self._composition_feasibility_requested(request_text)
                or charge_check.get("charge_neutral") is False
            ):
                canonical_formula = str(
                    resolved_data.get("canonical_formula") or ""
                )
                feasibility_args = {
                    "formula": canonical_formula,
                    "oxidation_states_set": "icsd24",
                    "max_solutions": 8,
                }
                evidence.append({
                    "tool": "check_composition_feasibility",
                    "args": feasibility_args,
                    "result": self._call_tool(
                        "check_composition_feasibility",
                        **feasibility_args,
                    ),
                })
            if material_alias_mode == "deterministic":
                answer = self._resolved_material_answer(
                    resolved_data,
                    evidence,
                )
                thought = (
                    "受控材料别名命中，按确定性组成信息回答；"
                    "未将文献片段冒充精确物相"
                )
            else:
                self._emit_progress(
                    "answer_formatting",
                    "已解析材料缩写，正在调用通用模型解释",
                    0.45,
                )
                answer = self._answer_material_alias_with_model(
                    question,
                    resolved_data,
                    evidence,
                )
                thought = (
                    "受控材料别名命中；仅向通用模型提供规范化组成和"
                    "已验证物相，解释性内容由模型组织"
                )
            self.trace.append({
                "step": 1,
                "thought": thought,
                "tool": "finish",
                "args": {"alias": matched_alias},
            })
            freshness = (
                {
                    "requested": True,
                    "verified": False,
                    "reason": "general_knowledge_without_online_search",
                    "online_search_available": False,
                }
                if self._requires_freshness_check(question)
                else None
            )
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "freshness": freshness,
                "verification": self._verify(answer, evidence),
            }

        formula = self._formula_from_question(request_text)
        if formula and "resolve_material" in self.tools:
            resolved = self._call_tool(
                "resolve_material",
                query=formula,
                max_candidates=5,
            )
            evidence.append({
                "tool": "resolve_material",
                "args": {
                    "query": formula,
                    "max_candidates": 5,
                },
                "result": resolved,
            })
            resolved_data = resolved.get("result") or {}
            charge_check = resolved_data.get("charge_check") or {}
            feasibility_checked = False
            # ##20261216 qing.zhou [SMACT] [PROJECT-ONLY]
            # 普通材料身份问题保持快速；只有明确问等价态/电荷，或常规价态
            # 检查已发现非中性时，才追加 SMACT 规则筛查。
            if "check_composition_feasibility" in self.tools and (
                self._composition_feasibility_requested(request_text)
                or charge_check.get("charge_neutral") is False
            ):
                feasibility_args = {
                    "formula": formula,
                    "oxidation_states_set": "icsd24",
                    "max_solutions": 8,
                }
                evidence.append({
                    "tool": "check_composition_feasibility",
                    "args": feasibility_args,
                    "result": self._call_tool(
                        "check_composition_feasibility",
                        **feasibility_args,
                    ),
                })
                feasibility_checked = True
            answer = self._resolved_material_answer(
                resolved_data,
                evidence,
            )
            self.trace.append({
                "step": 1,
                "thought": "材料实体优先走 MaterialResolver",
                "tool": "finish",
                "args": {
                    "formula": formula,
                    "composition_feasibility_checked": feasibility_checked,
                },
            })
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "verification": self._verify(answer, evidence),
            }
        if formula and "parse_composition" in self.tools:
            parsed_envelope = self._call_tool(
                "parse_composition",
                formula=formula,
            )
            evidence.append({
                "tool": "parse_composition",
                "args": {"formula": formula},
                "result": parsed_envelope,
            })
            parsed_data = parsed_envelope.get("result") or {}
            common_charge = self._common_charge_total(parsed_data)
            if "check_composition_feasibility" in self.tools and (
                self._composition_feasibility_requested(request_text)
                or (
                    common_charge is not None
                    and abs(common_charge) > 1e-9
                )
            ):
                feasibility_args = {
                    "formula": formula,
                    "oxidation_states_set": "icsd24",
                    "max_solutions": 8,
                }
                evidence.append({
                    "tool": "check_composition_feasibility",
                    "args": feasibility_args,
                    "result": self._call_tool(
                        "check_composition_feasibility",
                        **feasibility_args,
                    ),
                })
            if "search_literature" in self.tools:
                evidence.append({
                    "tool": "search_literature",
                    "args": {"query": formula, "top_k": 3},
                    "result": self._call_tool(
                        "search_literature",
                        query=formula,
                        top_k=3,
                    ),
                })
            answer = self._formula_evidence_answer(formula, evidence)
            self.trace.append({
                "step": 1,
                "thought": "化学式问题先做确定性组成解析和一次精确文献检索",
                "tool": "finish",
                "args": {"formula": formula},
            })
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "verification": self._verify(answer, evidence),
            }
        if direct_answer_decision.route == DIRECT_ROUTE_ACRONYM_DEFINITION:
            self._emit_progress(
                "answer_formatting",
                "识别为材料或表征缩写，正在调用通用模型解释",
                0.35,
            )
            answer = self._answer_material_acronym_direct(question)
            self.trace.append({
                "step": 1,
                "thought": (
                    "全大写缩写定义题不拆成化学式，也不以相近文献代替证据；"
                    "按通用知识直接解释"
                ),
                "tool": "finish",
                "args": {},
            })
            freshness = (
                {
                    "requested": True,
                    "verified": False,
                    "reason": "general_knowledge_without_online_search",
                    "online_search_available": False,
                }
                if self._requires_freshness_check(question)
                else None
            )
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "freshness": freshness,
                "verification": self._verify(answer, evidence),
            }
        if direct_answer_decision.route == DIRECT_ROUTE_CAPABILITY_BOUNDARY:
            answer = direct_answer_decision.capability_answer or (
                "当前公开入口不支持该操作，请以系统能力清单为准。"
            )
            self.trace.append({
                "step": 1,
                "thought": "命中系统能力边界直答，不调用结构模型或文献检索",
                "tool": "finish",
                "args": {},
            })
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "verification": self._verify(answer, evidence),
            }
        if pdf_path and (
            "process_paper" in self.tools
            or "process_pdf_chart_workflow" in self.tools
        ):
            self._emit_progress(
                "pdf_routing",
                "已接收 PDF，正在定位图表任务",
                0.10,
            )
            paper_args = (
                self._paper_workflow_args(request_text)
                if "process_paper" in self.tools
                else {}
            )
            if paper_args:
                paper_kwargs = {"pdf_path": pdf_path, **paper_args}
                paper_result = self._call_tool_with_file_progress(
                    "process_paper",
                    paper_kwargs,
                    progress_start=0.10,
                    progress_end=0.90,
                )
                evidence.append({
                    "tool": "process_paper",
                    "args": paper_kwargs,
                    "result": paper_result,
                })
                self.trace.append({
                    "step": 0,
                    "thought": (
                        "识别到论文级 PDF 任务，按确定性模式 "
                        f"{paper_args.get('mode')} 解析摘要、图表、曲线和配方"
                    ),
                    "tool": "process_paper",
                    "args": paper_kwargs,
                })
                self._emit_progress(
                    "paper_workflow_finished",
                    "论文解析与结构化提取完成，正在整理摘要和下载包",
                    0.92,
                )
                pdf_direct = True
            curve_request = any(
                key in request_text.lower()
                for key in (
                    "曲线", "图表", "提取", "峰值", "xrd", "raman", "eis",
                    "figure", "fig.", "chart", "curve",
                )
            )
            selection_args = self._pdf_selection_args(request_text)
            batch_pdf_request = any(
                key in request_text.lower()
                for key in (
                    "整篇",
                    "全部图",
                    "所有图",
                    "全部 figure",
                    "所有 figure",
                    "批量分析",
                    "all figures",
                )
            )
            # ##20261214 qing.zhou [PROJECT-ONLY]
            # “提取 PDF 中的曲线”没有指定 Figure/页时，语义上是全篇候选图
            # 批处理，不能静默只处理自动排名第一的一张图。
            broad_curve_signal = any(
                key in request_text.lower()
                for key in (
                    "曲线", "图表", "峰值", "xrd", "raman", "eis",
                    "figure", "fig.", "chart", "curve",
                )
            )
            broad_curve_request = bool(
                broad_curve_signal and not selection_args
            )
            if (
                (batch_pdf_request or broad_curve_request)
                and not pdf_direct
                and "process_pdf_document_figures" in self.tools
            ):
                requested_family = self._requested_pdf_family(request_text)
                batch_kwargs = {
                    "pdf_path": pdf_path,
                    "max_figures": 12,
                    "max_workers": 2,
                    "panel_workers": 2,
                }
                if requested_family:
                    batch_kwargs["requested_family"] = requested_family
                batch_result = self._call_tool(
                    "process_pdf_document_figures",
                    **batch_kwargs,
                )
                evidence.append({
                    "tool": "process_pdf_document_figures",
                    "args": batch_kwargs,
                    "result": batch_result,
                })
                self.trace.append({
                    "step": 0,
                    "thought": "识别到整篇 PDF 批量 Figure 分析",
                    "tool": "process_pdf_document_figures",
                    "args": batch_kwargs,
                })
                self._emit_progress(
                    "pdf_figures_finished",
                    "PDF 批量图表处理完成，正在整理摘要",
                    0.84,
                )
                pdf_direct = True
            if curve_request and not pdf_direct:
                search_query = self._pdf_search_query(request_text)
                requested_family = self._requested_pdf_family(request_text)
                kwargs = {
                    "pdf_path": pdf_path,
                    "query": search_query or request_text,
                    **selection_args,
                }
                if requested_family:
                    kwargs["requested_family"] = requested_family
                material_task = self._pdf_material_task(request_text)
                if material_task:
                    kwargs["material_task"] = material_task
                    kwargs["series_index"] = -1
                pdf_result = self._call_tool("process_pdf_chart_workflow", **kwargs)
                evidence.append(
                    {
                        "tool": "process_pdf_chart_workflow",
                        "args": kwargs,
                        "result": pdf_result,
                    }
                )
                self.trace.append(
                    {
                        "step": 0,
                        "thought": "识别到 PDF 图表任务，走页码检索→图注→面板→曲线工作流",
                        "tool": "process_pdf_chart_workflow",
                        "args": kwargs,
                    }
                )
                self._emit_progress(
                    "pdf_chart_finished",
                    "PDF 图表与曲线提取完成，正在整理结果",
                    0.84,
                )
                pdf_direct = True
        if image_path:
            try:
                self._emit_progress(
                    "image_detection",
                    "正在识别图片类型",
                    0.10,
                )
                kind = "micrograph"
                detector_result: dict[str, Any] = {}
                if "detect_image_type" in self.tools:
                    det = self._call_tool("detect_image_type", image_path=image_path)
                    detector_result = det.get("result") or {}
                    kind = detector_result.get("type", "micrograph")
                    self.trace.append({
                        "step": 0, "thought": f"识别图片类型：{kind}",
                        "tool": "detect_image_type", "args": {"image_path": image_path},
                    })
                requested_analysis = self._requested_image_analysis(request_text)
                image_routing = self._image_route_decision(
                    requested_analysis,
                    kind,
                    detector_result,
                )
                self.trace.append({
                    "step": 0,
                    "thought": (
                        f"图片路由：detected={image_routing['detected_type']}，"
                        f"requested={image_routing['requested_type']}，"
                        f"decision={image_routing['route']}"
                    ),
                    "tool": "image_deterministic_router",
                    "args": image_routing,
                })
                self._emit_progress(
                    "image_routed",
                    f"已识别为 {kind}，正在选择材料分析工具",
                    0.14,
                    detected_type=image_routing.get("detected_type"),
                    effective_family=image_routing.get("effective_family"),
                )
                if image_routing["route"] == "blocked_conflict":
                    evidence.append({
                        "tool": "image_deterministic_router",
                        "args": {"image_path": image_path},
                        "result": {
                            "status": "needs_review",
                            **image_routing,
                            "detector": detector_result,
                        },
                    })
                    image_route_conflict = True
                    image_direct = True

                # 用户显式图型优先；无显式提示时沿用 OpenCV 检测结果。
                curve_request = any(
                    k in request_text.lower()
                    for k in (
                        "曲线", "坐标", "导出", "提取", "curve",
                        "xlsx", "extract",
                    )
                )
                peak_request = any(
                    k in request_text.lower()
                    for k in ("峰位", "峰值", "衍射峰", "xrd")
                )
                tool_name, kwargs = None, {}
                if not image_route_conflict:
                    effective_family = image_routing["effective_family"]
                    requested_technique = requested_analysis.get("technique") if requested_analysis else None
                    if effective_family == "chart":
                        if (
                            requested_technique == "Rietveld"
                            or kind == "line_chart"
                            or curve_request
                        ) and "extract_curves" in self.tools:
                            tool_name, kwargs = "extract_curves", {"image_path": image_path}
                        elif (
                            peak_request
                            and "analyze_xrd_image" in self.tools
                        ):
                            tool_name, kwargs = "analyze_xrd_image", {"image_path": image_path}
                        elif "extract_curves" in self.tools:
                            tool_name, kwargs = "extract_curves", {"image_path": image_path}
                    elif "analyze_image" in self.tools:
                        tool_name, kwargs = "analyze_image", {
                            "image_path": image_path,
                            "mode": "grain",
                        }
                if tool_name:
                    progress_label = (
                        "正在提取曲线、标定坐标轴并检测峰位"
                        if tool_name == "extract_curves"
                        else (
                            "正在分析图谱"
                            if tool_name == "analyze_xrd_image"
                            else "正在分析显微图"
                        )
                    )
                    self._emit_progress(
                        "tool_running",
                        progress_label,
                        0.18,
                        tool=tool_name,
                    )
                    img_result = self._call_tool_with_file_progress(
                        tool_name,
                        kwargs,
                        progress_start=0.18,
                        progress_end=0.81,
                    )
                    image_result_body = img_result.get("result")
                    image_result_failed = bool(
                        img_result.get("status") == "error"
                        or not isinstance(image_result_body, dict)
                        or "error" in image_result_body
                    )
                    if not image_result_failed:
                        chart_data = img_result.get("result")
                        if (
                            isinstance(chart_data, dict)
                            and image_routing
                            and image_routing.get("route")
                            == "requested_type_corrected"
                        ):
                            chart_data["image_route_notice"] = (
                                "请求文字提到图谱/曲线，但视觉检测确认"
                                "为显微图；已按显微图分析，不输出曲线和峰位。"
                            )
                        extracted_count = (
                            chart_data.get("n_curves")
                            if isinstance(chart_data, dict)
                            else None
                        )
                        self._emit_progress(
                            "curve_extracted",
                            (
                                f"已提取 {extracted_count} 条曲线，"
                                "正在分析峰位和可靠性"
                            ),
                            0.82,
                            tool=tool_name,
                            curve_count=extracted_count,
                        )
                        if isinstance(chart_data, dict):
                            chart_analysis = analyze_chart(
                                chart_data,
                                request_text,
                            )
                            chart_data["chart_analysis"] = chart_analysis
                            chart_data["research_readiness"] = (
                                chart_analysis.get("research_readiness")
                            )
                            family = chart_analysis.get("chart_family")
                            semantics = chart_data.get("semantic_context")
                            if (
                                family in {"XPS", "XRD", "Raman"}
                                and isinstance(semantics, dict)
                                and not semantics.get("technique")
                            ):
                                semantics["technique"] = family
                                semantics["axis_unit"] = {
                                    "XPS": "eV",
                                    "XRD": "degree",
                                    "Raman": "cm^-1",
                                }[family]
                                semantics["technique_source"] = (
                                    "layout_fallback"
                                )
                            self._emit_progress(
                                "analysis_finished",
                                "曲线、峰位和可靠性分析完成，正在生成结果与下载文件",
                                0.92,
                                tool=tool_name,
                                technique=family,
                            )
                        evidence.append({
                            "tool": tool_name, "args": kwargs, "result": img_result,
                            "attempts": img_result.get("attempts"),
                        })
                        self.trace.append({
                            "step": 0,
                            "thought": (
                                f"图片类型 {kind}，路由 "
                                f"{image_routing['effective_type']} → "
                                f"调用 {tool_name}（status="
                                f"{img_result.get('status', 'ok')}）"
                            ),
                            "tool": tool_name, "args": kwargs,
                        })
                    else:
                        # ##20261216 qing.zhou [HARD-PATH]
                        # The image was already classified and routed to one
                        # deterministic material tool. A tool failure must stop
                        # here: falling through to the generic planner made a
                        # small LLM call analyze_image on XPS spectra (fake
                        # "scale bar missing") and analyze_curve_file on a JPG.
                        evidence.append({
                            "tool": tool_name,
                            "args": kwargs,
                            "result": img_result,
                            "attempts": img_result.get("attempts"),
                        })
                        self.trace.append({
                            "step": 0,
                            "thought": (
                                f"图片确定性路由已调用 {tool_name}，但工具返回"
                                "错误；停止继续猜测其他图像工具，直接返回失败证据"
                            ),
                            "tool": tool_name,
                            "args": kwargs,
                        })
                    # A routed image request is now owned by the deterministic
                    # image path whether the tool succeeded or failed.
                    image_direct = True
            except Exception as exc:
                evidence.append({
                    "tool": "image_deterministic_router",
                    "args": {"image_path": image_path},
                    "result": {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "error_class": "internal",
                        "retryable": False,
                    },
                })
                self.trace.append({
                    "step": 0,
                    "thought": "图片确定性路由失败，已记录异常证据",
                    "tool": "image_deterministic_router",
                    "args": {"image_path": image_path},
                })

        if image_direct:
            self._emit_progress(
                "answer_formatting",
                "正在生成结果摘要和下载链接",
                0.95,
            )
            answer = self._image_evidence_answer(evidence)
            knowledge_requested = (
                True
                if answer_mode == "knowledge"
                else False
                if answer_mode == "deterministic"
                else self._wants_knowledge_expansion(request_text)
            )
            if image_route_conflict:
                knowledge_requested = False
            knowledge_expansion = {
                "requested": knowledge_requested,
                "mode": answer_mode,
                "used": False,
            }
            if image_route_conflict:
                knowledge_expansion["skipped_reason"] = "image_type_conflict"
            if (
                knowledge_expansion["requested"]
                and "search_literature" in self.tools
            ):
                retrieval_query = self._image_retrieval_query(
                    request_text,
                    evidence,
                )
                knowledge_expansion["query"] = retrieval_query
                try:
                    retrieval = self._call_tool(
                        "search_literature",
                        query=retrieval_query,
                        top_k=3,
                    )
                    evidence.append({
                        "tool": "search_literature",
                        "args": {
                            "query": retrieval_query,
                            "top_k": 3,
                        },
                        "result": retrieval,
                    })
                    self.trace.append({
                        "step": 1,
                        "thought": "用户要求知识扩展，检索本地材料知识库",
                        "tool": "search_literature",
                        "args": {
                            "query": retrieval_query,
                            "top_k": 3,
                        },
                    })
                    retrieval_result = retrieval.get("result") or {}
                    if retrieval_result.get("results"):
                        expanded = self._knowledge_expanded_image_answer(
                            request_text,
                            answer,
                            retrieval_result,
                        )
                        verification = self._verify(expanded, evidence)
                        if verification["passed"]:
                            answer = expanded
                            knowledge_expansion["used"] = True
                            knowledge_expansion["sources"] = [
                                str(item.get("source"))
                                for item in retrieval_result["results"][:3]
                                if item.get("source")
                            ]
                        else:
                            knowledge_expansion["rejected_unsupported_numbers"] = (
                                verification["unsupported_numbers"]
                            )
                except Exception as exc:
                    knowledge_expansion["error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )[:500]
            self.trace.append(
                {
                    "step": 1,
                    "thought": (
                        "图片类型冲突已转人工确认，未生成曲线数值"
                        if image_route_conflict
                        else (
                            "确定性图片工具执行失败，直接返回可追溯错误，"
                            "不再交给通用规划器改选图像工具"
                            if any(
                                isinstance(item.get("result"), dict)
                                and item["result"].get("status") == "error"
                                for item in evidence
                            )
                            else "确定性图片工具已产生有效证据，直接生成可溯源答案"
                        )
                    ),
                    "tool": "finish",
                    "args": {},
                }
            )
            direct_result = {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "image_routing": image_routing,
                "knowledge_expansion": knowledge_expansion,
                "verification": self._verify(answer, evidence),
            }
            return self._append_spectrum_templates(
                direct_result,
                mixed_template_families,
            )

        if pdf_direct:
            self._emit_progress(
                "answer_formatting",
                "正在生成 PDF 分析摘要",
                0.95,
            )
            answer = self._pdf_evidence_answer(evidence, answer_mode=answer_mode)
            self.trace.append(
                {
                    "step": 1,
                    "thought": "PDF 工作流已产生结构化证据，直接生成可溯源答案",
                    "tool": "finish",
                    "args": {},
                }
            )
            direct_result = {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "verification": self._verify(answer, evidence),
            }
            return self._append_spectrum_templates(
                direct_result,
                mixed_template_families,
            )

        # A knowledge follow-up can legitimately omit the attachment because
        # the immediately preceding assistant turn already contains the
        # deterministic image result.  Inherit that structured result instead
        # of treating "上传图谱" as a generic literature question and losing
        # the Sim/Exp/Difference, peak and reliability context.
        inherited_image_context = (
            self._previous_image_analysis_context(question)
            if not image_path and not pdf_path
            else ""
        )
        if (
            inherited_image_context
            and self._is_inherited_image_followup(question)
        ):
            self._emit_progress(
                "knowledge_expansion",
                "正在复用上一轮图谱结果并定向检索本地知识库",
                0.34,
            )
            retrieval_query = self._inherited_image_retrieval_query(
                question,
                inherited_image_context,
            )
            retrieval: dict[str, Any] | None = None
            retrieval_payload: dict[str, Any] = {}
            if "search_literature" in self.tools:
                retrieval = self._call_tool(
                    "search_literature",
                    query=retrieval_query,
                    top_k=3,
                )
                raw_payload = retrieval.get("result")
                retrieval_payload = (
                    raw_payload if isinstance(raw_payload, dict) else {}
                )
                evidence.append({
                    "tool": "search_literature",
                    "args": {
                        "query": retrieval_query,
                        "top_k": 3,
                    },
                    "result": retrieval,
                })
                self.trace.append({
                    "step": 1,
                    "thought": (
                        "检测到围绕上一轮图谱分析的续问，复用上一轮确定性"
                        "图谱结果并定向检索本地知识库，不重复读取原图"
                    ),
                    "tool": "search_literature",
                    "args": {
                        "query": retrieval_query,
                        "top_k": 3,
                    },
                })
                self._emit_progress(
                    "answer_formatting",
                    "已获得本地知识库证据，正在生成图谱解释",
                    0.78,
                )
            else:
                self.trace.append({
                    "step": 1,
                    "thought": (
                        "检测到围绕上一轮图谱分析的续问，复用上一轮确定性"
                        "图谱结果；本地文献工具不可用，直接基于已有证据解释"
                    ),
                    "tool": "finish",
                    "args": {},
                })
                self._emit_progress(
                    "answer_formatting",
                    "正在基于上一轮图谱结果生成解释",
                    0.78,
                )
            answer = self._knowledge_expanded_image_answer(
                question,
                inherited_image_context,
                retrieval_payload,
                deterministic_source="上一轮图谱分析",
                deterministic_label="上一轮图谱结果",
            )
            retrieval_results = list(
                retrieval_payload.get("results") or []
            )
            knowledge_expansion = {
                "requested": True,
                "mode": answer_mode,
                "used": bool(retrieval_results),
                "query": retrieval_query,
                "sources": list(dict.fromkeys(
                    str(item.get("source"))
                    for item in retrieval_results[:3]
                    if item.get("source")
                )),
                "context_inherited": True,
            }
            context_source = {
                "tool": "previous_image_analysis",
                "args": {"inherited_from": "conversation"},
                "result": {
                    "status": "ok",
                    "result": {
                        "status": "inherited",
                        "analysis": inherited_image_context[:3000],
                    },
                    "confidence": None,
                    "review_required": False,
                },
            }
            self.trace.append({
                "step": 2,
                "thought": (
                    "已把上一轮图谱数据作为事实来源，并把本地文献作为一般"
                    "原理解释；未重跑曲线追踪，也未编造物相或 Rwp"
                ),
                "tool": "finish",
                "args": {"context_inherited": True},
            })
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "knowledge_expansion": knowledge_expansion,
                "context_inheritance": {
                    "used": True,
                    "source": "previous_image_analysis",
                    "chars": len(inherited_image_context),
                    "retrieval_query": retrieval_query,
                },
                "verification": self._verify(
                    answer,
                    [*evidence, context_source],
                ),
            }

        # ##20261215 qing.zhou [PROJECT-ONLY]
        # Person/team/organization overview questions are not local-corpus
        # retrieval tasks.  Route directly to Qwen general knowledge so the
        # static materials index cannot attribute unrelated papers to a person
        # or group and no fake local citation is produced.
        if direct_answer_decision.route in {
            DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR,
            DIRECT_ROUTE_GENERAL_KNOWLEDGE,
        }:
            # Match only the current request.  The full prompt also contains
            # governed conversation history; scanning that history can bind a
            # new question to an entity mentioned in an earlier turn.
            prior_answer = (
                self._answer_material_entity_prior(
                    request_text,
                    direct_answer_decision.entity_prior,
                )
                if direct_answer_decision.route
                == DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR
                else None
            )
            if prior_answer is not None:
                self._emit_progress(
                    "answer_formatting",
                    "已匹配内置材料实体先验",
                    0.35,
                )
                answer = prior_answer
                thought = (
                    "精确命中内置材料实体先验，直接返回已整理答案，"
                    "并保留同名实体核验边界"
                )
            else:
                self._emit_progress(
                    "answer_formatting",
                    "正在调用本地 Qwen3-14B 回答人物/课题组问题",
                    0.35,
                )
                answer = self._answer_general_knowledge_direct(question)
                thought = (
                    "人物/课题组/机构介绍问题未命中内置实体先验，"
                    "跳过本地文献检索并调用 Qwen3-14B 通用知识"
                )
            self.trace.append({
                "step": 1,
                "thought": thought,
                "tool": "finish",
                "args": {},
            })
            freshness = (
                {
                    "requested": True,
                    "verified": False,
                    "reason": "general_knowledge_without_online_search",
                    "online_search_available": False,
                }
                if self._requires_freshness_check(question)
                else None
            )
            return {
                "trace_id": self.current_trace_id,
                "question": question,
                "answer_mode": answer_mode,
                "answer": answer,
                "evidence": evidence,
                "trace": self.trace,
                "freshness": freshness,
                "verification": self._verify(answer, evidence),
            }

        # ##20261214 qing.zhou [PROJECT-ONLY]
        # The planner rule for knowledge questions is deterministic. Running a
        # 14B JSON planning pass only to select search_literature adds latency
        # without improving tool choice, so call it once and let the valid
        # literature-evidence fast path produce the final answer.
        if direct_answer_decision.route == DIRECT_ROUTE_LITERATURE:
            self._emit_progress(
                "literature_search",
                "正在检索本地材料文献",
                0.22,
            )
            direct_args = {
                "query": (
                    direct_answer_decision.literature_query
                    or self._literature_query_for(request_text)
                ),
                "top_k": 3,
            }
            direct_result = self._call_tool(
                "search_literature",
                **direct_args,
            )
            evidence.append({
                "tool": "search_literature",
                "args": direct_args,
                "result": direct_result,
            })
            self.trace.append({
                "step": 1,
                "thought": "规则识别为文本知识问题，直接检索本地文献",
                "tool": "search_literature",
                "args": direct_args,
            })
            self._emit_progress(
                "literature_found",
                "本地文献检索完成，正在整理证据",
                0.68,
            )

        seen_tool_calls: set[str] = set()
        for i in range(self.max_iterations):
            # ##20261214 qing.zhou [PROJECT-ONLY]
            # A successful literature call already contains the evidence needed
            # for a knowledge answer. Do not spend another 14B planning pass just
            # to have the model select the same tool and be skipped afterwards.
            literature_state, literature_grounding = (
                self._literature_evidence_state(evidence)
            )
            literature_only = bool(evidence) and all(
                isinstance(item, dict)
                and item.get("tool") == "search_literature"
                for item in evidence
            )
            if literature_state == "entity_missing" or (
                literature_state == "empty" and literature_only
            ):
                self.trace.append({
                    "step": i + 1,
                    "thought": (
                        "本地静态库未返回可用证据，改由本地 Qwen3-14B 基于"
                        "通用知识回答；禁止伪造本地文献来源，不再调用规划器"
                    ),
                    "tool": "finish",
                    "args": {},
                })
                self._emit_progress(
                    "answer_formatting",
                    "本地文献未命中，正在调用本地模型补充通用知识",
                    0.92,
                )
                answer = self._answer_missing_entity(
                    question,
                    evidence,
                    literature_grounding,
                )
                break
            if literature_state == "usable":
                self.trace.append({
                    "step": i + 1,
                    "thought": (
                        "已有可用的本地文献证据，直接作答，"
                        "不再重复规划同一检索"
                    ),
                    "tool": "finish",
                    "args": {},
                })
                self._emit_progress(
                    "answer_formatting",
                    "正在根据工具证据生成回答",
                    0.92,
                )
                answer = self._final_answer(question, evidence)
                break

            self._emit_progress(
                "planning",
                "正在理解问题并选择材料工具",
                0.24,
            )
            decision = self._plan(question, evidence)
            thought = decision.get("thought", "")
            tool = decision.get("tool", "finish")
            args = decision.get("args", {})

            # ##20261219 qing.zhou [PROJECT-ONLY] [ROUTING-GUARD]
            # `mp-id` 是字段概念，不是查询条件。小模型有时会把概念词误当成
            # material_id 传给 discover_materials；在调用边界再次拦截，避免
            # 产生“未找到 mp-id 条目”这种答非所问的数据库错误。
            if tool in {"discover_materials", "compare_materials"}:
                from .materials_project_route import (
                    is_mp_id_concept_question,
                    plan_materials_project_request,
                )

                mp_plan = plan_materials_project_request(request_text)
                if mp_plan and mp_plan.get("tool") == tool:
                    args = dict(mp_plan.get("args") or {})
                elif is_mp_id_concept_question(request_text):
                    thought = (
                        "当前是在询问 mp-id 的概念或格式，不调用 Materials "
                        "Project 数据库；直接解释含义并提示可查询的具体编号格式"
                    )
                    tool = "finish"
                    args = {}

            if (
                tool == "search_literature"
                and any(
                    item.get("tool") == "search_literature"
                    for item in evidence
                )
            ):
                self.trace.append({
                    "step": i + 1,
                    "thought": "本地文献已检索，直接基于现有证据作答",
                    "tool": "finish",
                    "args": {},
                })
                answer = self._answer_from_literature_or_evidence(
                    question,
                    evidence,
                )
                break
            trace_written = False
            call_key = (
                str(tool)
                + ":"
                + json.dumps(args, ensure_ascii=False, sort_keys=True)
            )
            if call_key in seen_tool_calls:
                self.trace.append({
                    "step": i + 1,
                    "thought": "相同工具和参数已调用，跳过重复",
                    "tool": "skip",
                    "args": {},
                })
                # 不再让同一模型决策空转到 max_iterations；直接进入
                # finish 分支，基于现有证据作答，必要时自动补一次文献检索。
                tool = "finish"
                args = {}
                trace_written = True
            else:
                seen_tool_calls.add(call_key)

            # 去重：图片类工具若在确定性路由阶段已产出证据，跳过 LLM 的重复调用。
            # （4B 常把"分析图片"反复交给图片工具，造成轨迹冗余、答案不变）
            image_tools = {
                "analyze_image", "analyze_xrd_image", "detect_image_type",
                "extract_curves", "process_pdf_chart_workflow",
                "process_pdf_document_figures", "process_paper",
                "extract_pdf_figure_curves", "find_pdf_figures",
            }
            if tool in image_tools and any(e.get("tool") == tool for e in evidence):
                self.trace.append({"step": i + 1, "thought": "图片工具已调用，跳过重复", "tool": "skip", "args": {}})
                tool = "finish"
                args = {}
                trace_written = True
            if not trace_written:
                self.trace.append({"step": i + 1, "thought": thought, "tool": tool, "args": args})

            if tool == "finish" or tool not in self.tools:
                # 兜底：知识性问题若没做过文献检索就 finish，先自动补一次检索。
                # 避免 1.5B 小模型误选 parse_composition 或空手作答导致"文献不足"。
                has_lit = any(e.get("tool") == "search_literature" for e in evidence)
                if not has_lit and "search_literature" in self.tools:
                    try:
                        auto = self._call_tool("search_literature", query=question, top_k=3)
                        if auto.get("result", {}).get("results"):
                            evidence.append({"tool": "search_literature", "args": {"query": question}, "result": auto})
                            self.trace.append({"step": i + 1, "thought": "未做文献检索，系统自动补充", "tool": "search_literature", "args": {"query": question}})
                    except Exception as exc:
                        evidence.append({
                            "tool": "search_literature",
                            "args": {"query": question, "top_k": 3},
                            "result": {
                                "status": "error",
                                "error": f"{type(exc).__name__}: {exc}",
                                "error_class": "internal",
                                "retryable": False,
                            },
                        })
                        self.trace.append({
                            "step": i + 1,
                            "thought": "自动文献检索失败，已记录异常",
                            "tool": "search_literature",
                            "args": {"query": question, "top_k": 3},
                        })
                # 始终基于证据重新作答，确保 answer 经过 ANSWER_SYSTEM 的溯源约束
                # （规划器在 finish.args.answer 里写的草稿不直接采用）
                self._emit_progress(
                    "answer_formatting",
                    "正在根据工具证据生成回答",
                    0.92,
                )
                answer = self._answer_from_literature_or_evidence(
                    question,
                    evidence,
                )
                break

            self._emit_progress(
                "tool_running",
                f"正在调用 {tool}",
                0.42,
                tool=tool,
            )
            result = self._call_tool_with_file_progress(
                tool,
                args,
                progress_start=0.42,
                progress_end=0.72,
            )
            evidence.append({
                "tool": tool, "args": args, "result": result,
                "attempts": result.get("attempts") if isinstance(result, dict) else None,
            })
            self._emit_progress(
                "tool_finished",
                f"{tool} 已完成，正在检查结果",
                0.72,
                tool=tool,
            )
        else:
            self._emit_progress(
                "answer_formatting",
                "工具步骤达到上限，正在整理已有证据",
                0.92,
            )
            answer = self._final_answer(question, evidence)

        # 兜底溯源：小模型偶尔忽略格式要求，用工具名补标，保证输出可审计。
        # 实体缺口走的是 Qwen 通用知识，不能补成 search_literature。
        final_literature_state, _ = self._literature_evidence_state(evidence)
        if final_literature_state == "entity_missing" and "[来源" not in answer:
            answer = answer.rstrip() + "\n[来源: Qwen3-14B 通用知识]"
        elif evidence and "[来源" not in answer:
            srcs = []
            for ev in evidence:
                envelope = ev.get("result", {})
                result = (
                    envelope.get("result", envelope)
                    if isinstance(envelope, dict)
                    else {}
                )
                s = result.get("results", [{}])
                label = s[0].get("source") if s and isinstance(s[0], dict) else ev.get("tool")
                if label and label not in srcs:
                    srcs.append(str(label))
            if srcs:
                answer = answer.rstrip() + "\n[来源: " + ", ".join(srcs[:3]) + "]"
        verification = self._verify(answer, evidence)
        freshness = (
            {
                "requested": True,
                "verified": False,
                "reason": "local_static_corpus_only",
                "online_search_available": False,
            }
            if self._requires_freshness_check(question)
            else None
        )
        return {
            "trace_id": self.current_trace_id,
            "question": question,
            "answer_mode": answer_mode,
            "answer": answer,
            "evidence": evidence,
            "trace": self.trace,
            "freshness": freshness,
            "verification": verification,
        }
