"""Central deterministic routing for direct-answer paths.

The Agent keeps model invocation, trace construction and evidence verification
in ``agent.core``.  This module owns the policy that decides whether a request
should bypass the planner and, when it does, which direct-answer lane it uses.
Keeping these rules together prevents precedence drift between acronym,
person/team, entity-prior and local-literature fast paths.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..entity_grounding import extract_query_entities


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DIRECT_ROUTE_NONE = "none"
DIRECT_ROUTE_ACRONYM_DEFINITION = "acronym_definition_direct"
DIRECT_ROUTE_CAPABILITY_BOUNDARY = "capability_boundary_direct"
DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR = "material_entity_prior"
DIRECT_ROUTE_GENERAL_KNOWLEDGE = "general_knowledge_direct"
DIRECT_ROUTE_LITERATURE = "literature_direct"

DIRECT_ANSWER_ROUTES = frozenset({
    DIRECT_ROUTE_ACRONYM_DEFINITION,
    DIRECT_ROUTE_CAPABILITY_BOUNDARY,
    DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR,
    DIRECT_ROUTE_GENERAL_KNOWLEDGE,
    DIRECT_ROUTE_LITERATURE,
})


FRESHNESS_SYSTEM_APPENDIX = (
    "\n\n【时效边界，必须遵守】\n"
    "当前证据只来自本地静态知识库，未连接在线论文、预印本或数据库。"
    "用户问“最新、近期、今年”时，禁止宣称本地片段就是最新进展。"
    "回答先明确指出无法完成实时时效核验，再归纳本地资料覆盖的稳定框架、"
    "方法和体系，最后说明需要在线日期过滤数据库才能确认最新状态。"
)

GENERAL_KNOWLEDGE_SYSTEM_APPENDIX = (
    "\n\n【本地证据缺口与通用知识回退，必须遵守】\n"
    "1. 实体校验表明本地静态文献库未收录查询实体。不要只回复固定拒答话术；"
    "允许使用你自身的通用知识正面回答，但开头必须明确说明："
    "“本地文献库未检索到该实体的直接证据，以下为通用知识回答，未经本地文献核验”。\n"
    "2. 通用知识内容句末标注 [来源: Qwen3-14B 通用知识]；"
    "禁止标注 [来源: search_literature]、本地文件名或任何伪造引文。\n"
    "3. 不得把语义相近但未包含该实体的论文或片段归因给该实体。\n"
    "4. 对个人近况、精确头衔、年份、论文归属等没有把握的信息，使用审慎措辞，"
    "并建议通过机构主页、论文数据库或在线文献核验；严禁编造。\n"
)

GENERAL_KNOWLEDGE_DIRECT_APPENDIX = (
    "\n\n【人物/课题组通用知识直答，必须遵守】\n"
    "1. 本次没有调用本地文献库，也没有执行在线文献检索。只有在确有合理领域"
    "候选时，正文第一句先回答材料科技语境下最可能匹配的实体、机构或研究方向；"
    "不要把“无法确认唯一身份”当作开场拒答，也不要把陌生姓名强行匹配到无关"
    "材料方向。通用知识边界统一放在正文末尾或来源标注中说明。\n"
    "2. 中文姓名可能对应多位同名研究者。回答完最可能的材料领域实体后，"
    "必须补充一句核验边界，例如“若指其他机构的同名学者，需再按机构主页或"
    "论文数据库确认”。禁止臆测具体院系、导师、任职年份、论文归属、项目编号"
    "和近况；这些信息没有把握就明确说未核验。\n"
    "3. 如果确实找不到任何合理的领域候选，必须明确说信息不足，并建议通过"
    "机构主页、基金项目页或论文数据库确认，不得编造候选或仅凭姓名猜测方向。\n"
    "4. 通用知识内容统一以 [来源: Qwen3-14B 通用知识] 收尾，并说明未经"
    "本地文献或在线数据库核验；禁止标注 [来源: search_literature]、本地文件名"
    "或伪造论文引用。\n"
)

MATERIAL_ACRONYM_DIRECT_APPENDIX = (
    "\n\n【材料缩写/术语定义直答，必须遵守】\n"
    "1. 本次未检索本地文献或在线数据库。先直接回答该缩写最可能的材料或表征含义、"
    "英文全称和典型适用范围；存在多种含义时并列常见义项并说明需结合上下文。\n"
    "2. 不得把名称相近的论文片段归因给该缩写，也不得编造文献、作者或具体样品结论。\n"
    "3. 仅作通用知识说明；若用户提供具体化学式、晶型、掺杂比例或附件，再按对应工具处理。\n"
    "4. 通用知识内容以 [来源: Qwen3-14B 通用知识] 收尾，并注明未经本地文献核验。\n"
)

MATERIAL_ALIAS_EXPLANATION_APPENDIX = (
    "\n\n【受控材料别名解释，必须遵守】\n"
    "1. 缩写、全称、规范化学式、组成和已验证物相只能引用输入中的 resolve_material 结构化结果，"
    "相应句子标 [来源: resolve_material]。\n"
    "2. 典型用途、常见晶型语境、掺杂体系等扩展解释属于通用知识，必须改标 "
    "[来源: Qwen3-14B 通用知识]，并说明未经本地文献核验。\n"
    "3. 不得引用或猜测本地论文片段，不得把名称相近论文归因给该材料。\n"
    "4. 回答简洁，先给定义和化学式，再给少量典型应用或边界；不输出未要求的参数和文献。\n"
)

CAPABILITY_BOUNDARY_ANSWERS = {
    "cif_structure_property_prediction": (
        "当前系统不支持从上传的 CIF 直接预测形成能、体积、力或应力。"
        "原因是公开调用链路尚未接入 CIF 输入的结构性质模型，并不是 "
        "Materials Project 许可限制：当前在线属性模型只有 11 维成分级 "
        "BandGap RandomForest，不读取晶体结构；MLIP/MACE 权重及结构性质"
        "服务契约也尚未完成准入。当前可用的受控能力是经审核 CIF 库的"
        "结构解析与 XRD 参考谱，以及独立的成分级 BandGap 预测。"
        "[来源: 系统能力边界]"
    ),
    "cif_to_poscar": (
        "当前公开 Agent/Studio 入口不支持将上传的 CIF 文件转换为 POSCAR。"
        "后端虽然有结构解析库，但尚未接入公开转换路由；`dft_interface` "
        "只生成计算任务参数模板，不执行 CIF→POSCAR 文件转换。"
        "[来源: 系统能力边界]"
    ),
}


@dataclass(frozen=True)
class DirectAnswerDecision:
    """One deterministic direct-answer routing decision."""

    route: str
    reason: str
    request_text: str
    freshness_requested: bool
    literature_query: str | None = None
    entity_prior: dict[str, Any] | None = None
    capability_answer: str | None = None

    @property
    def skips_planner(self) -> bool:
        return self.route in DIRECT_ANSWER_ROUTES


def current_request_text(question: str) -> str:
    """Exclude prepended conversation history from deterministic parsing."""
    return str(question or "").rsplit("当前问题：", 1)[-1].strip()


def requires_freshness_check(question: str) -> bool:
    text = current_request_text(question).lower()
    return any(
        term in text
        for term in (
            "最新", "最近", "近期", "今年", "近三年", "当前进展",
            "最新进展", "前沿进展", "latest", "recent progress",
            "state of the art", "cutting edge",
        )
    )


def literature_query_for(question: str) -> str:
    """Remove unsupported freshness claims before static-corpus search."""
    text = current_request_text(question)
    text = re.sub(
        r"(?:最新|最近|近期|今年|近三年|目前|当前进展|前沿进展|"
        r"latest|recent|current|state[- ]of[- ]the[- ]art|"
        r"cutting[- ]edge)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text or current_request_text(question)


def wants_knowledge_expansion(question: str) -> bool:
    """Expand image results only when the user explicitly asks for context."""
    lowered = current_request_text(question).lower()
    return any(
        token in lowered
        for token in (
            "解释原理", "原理", "为什么", "可能原因", "实验意义",
            "说明什么", "怎么看", "结合知识库", "知识库", "扩展",
            "文献解释", "机理解释", "物理意义",
        )
    )


_ENTITY_PRIORS_CACHE: tuple[str, float, list[dict[str, Any]]] | None = None


def load_material_entity_priors() -> list[dict[str, Any]]:
    """Read the bundled material-entity prior table and refresh on file change."""
    global _ENTITY_PRIORS_CACHE
    runtime_path = PROJECT_ROOT / "data/literature/materials-entity-priors.json"
    bundled_path = (
        PROJECT_ROOT / "agent/resources/literature/materials-entity-priors.json"
    )
    path = runtime_path if runtime_path.is_file() else bundled_path
    try:
        mtime = path.stat().st_mtime
        cache_key = (str(path), mtime)
        if _ENTITY_PRIORS_CACHE and _ENTITY_PRIORS_CACHE[:2] == cache_key:
            return list(_ENTITY_PRIORS_CACHE[2])
        payload = json.loads(path.read_text(encoding="utf-8"))
        entities = [
            item for item in (payload.get("entities") or [])
            if isinstance(item, dict)
        ]
        _ENTITY_PRIORS_CACHE = (str(path), mtime, entities)
        return list(entities)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def compact_entity_text(value: Any) -> str:
    """Remove whitespace and common punctuation before exact alias matching."""
    return re.sub(
        r"[\s,，。.;；:：()（）\[\]【】\"'“”‘’]+",
        "",
        str(value or "").casefold(),
    )


def match_material_entity_prior(question: str) -> dict[str, Any] | None:
    """Match the longest exact alias without semantic-neighbour guessing."""
    text = compact_entity_text(question)
    if not text:
        return None
    best: tuple[int, dict[str, Any]] | None = None
    for entity in load_material_entity_priors():
        aliases = list(entity.get("aliases") or [])
        canonical = entity.get("canonical_name")
        if canonical:
            aliases.append(canonical)
        for alias in aliases:
            normalized = compact_entity_text(alias)
            if not normalized or normalized not in text:
                continue
            if best is None or len(normalized) > best[0]:
                best = (len(normalized), entity)
    return best[1] if best else None


def is_material_acronym_definition(question: str) -> bool:
    """Route bare all-caps material/technique definitions to general Qwen."""
    request = current_request_text(question)
    text = request.lower()
    if any(term in text for term in (
        "本地", "文献库", "检索", "查找", "搜索", "论文", "原文",
        "出处", "引用", "pdf", "附件", "证据",
    )):
        return False
    if any(term in text for term in (
        "分析", "提取", "计算", "预测", "筛选", "查询", "对比", "比较",
        "峰位", "曲线", "图谱", "谱图", "转化率", "带宽", "晶胞参数",
    )):
        return False
    if not any(term in text for term in (
        "是什么", "什么是", "是啥", "介绍", "全称", "缩写", "含义",
        "代表什么", "指什么", "用途", "作用",
    )):
        return False
    return bool(re.search(
        r"(?<![A-Za-z0-9])[A-Z]{3,}(?![A-Za-z0-9])",
        request,
    ))


def is_person_team_overview(question: str) -> bool:
    """Detect person/team/organization overview questions.

    The local corpus is a static materials snapshot, not a directory of
    researchers or groups.  Such overview questions go directly to general
    Qwen, while explicit literature/file requests still use local retrieval.
    """
    text = current_request_text(question).lower()
    if not text:
        return False
    entities = extract_query_entities(text)
    if not any(
        entity.kind in {"person", "team", "organization"}
        for entity in entities
    ):
        return False
    explicit_local_evidence_terms = (
        "本地", "文献库", "检索", "查找", "搜索", "上传", "论文",
        "原文", "出处", "引用", "pdf", "附件", "证据", "基金", "专利",
    )
    if any(term in text for term in explicit_local_evidence_terms):
        return False
    technical_action_terms = (
        "提取", "曲线", "峰位", "衍射", "xrd", "raman", "xps",
        "rietveld", "摩尔质量", "晶胞", "计算", "预测", "配位数",
        "公式", "代码", "接口",
    )
    if any(term in text for term in technical_action_terms):
        return False
    overview_terms = (
        "是谁", "做什么", "研究方向", "研究什么", "主要研究", "介绍",
        "背景", "领域", "从事", "干什么", "课题组", "研究组", "团队",
        "研究所", "研究院", "大学", "学院", "实验室",
    )
    return any(term in text for term in overview_terms)


def capability_boundary_kind(question: str) -> str | None:
    """Recognize explicit questions about the current public capability set."""
    text = current_request_text(question).lower()
    mentions_cif = (
        bool(re.search(r"(?<![a-z0-9])cif(?![a-z0-9])", text))
        or "晶体结构文件" in text
    )
    if not mentions_cif:
        return None
    if "poscar" in text and any(
        term in text for term in ("转换", "转成", "转为", "导出", "convert", "export")
    ):
        return "cif_to_poscar"
    if any(
        term in text
        for term in (
            "形成能", "体积", "力", "应力", "结构性质", "structure property",
            "structure-property", "mace", "mlip",
        )
    ) and any(
        term in text
        for term in ("预测", "模型", "支持", "能否", "可不可以", "为什么")
    ):
        return "cif_structure_property_prediction"
    return None


def is_direct_literature_question(question: str) -> bool:
    """Route obvious text knowledge questions without a planner LLM call."""
    if is_material_acronym_definition(question):
        return False
    if is_person_team_overview(question):
        return False
    text = current_request_text(question).lower()
    knowledge_terms = (
        "是什么", "什么是", "为什么", "有哪些", "解释",
        "区别", "概念", "作用", "意义", "原理", "机制",
        "总结", "概述", "梳理", "归纳", "分类", "比较", "做什么",
        "常见体系", "主要体系", "组成部件", "设计方法", "典型材料",
        "研究方向", "研究热点",
        "研究什么", "课题组", "研究组", "团队", "谁",
        "作者", "发表",
    )
    structured_terms = (
        "摩尔质量", "晶胞", "空间群", "峰位", "衍射峰", "峰强",
        "峰比", "fwhm", "算", "计算", "预测", "提取", "导出",
        "生成", "曲线", "面积", "带隙", "密度", "配位数",
    )
    return (
        any(term in text for term in knowledge_terms)
        and not any(term in text for term in structured_terms)
    )


def plan_direct_answer(
    question: str,
    *,
    has_attachment: bool = False,
    literature_available: bool = True,
) -> DirectAnswerDecision:
    """Resolve direct-answer precedence in one place.

    Precedence is intentionally fixed and matches the historical Agent path:
    attachment routes win, then acronym definitions, person/team overviews
    (entity-prior hit before general model), and finally local literature.
    """
    request_text = current_request_text(question)
    freshness_requested = requires_freshness_check(request_text)
    if has_attachment:
        return DirectAnswerDecision(
            route=DIRECT_ROUTE_NONE,
            reason="attachment_route_takes_precedence",
            request_text=request_text,
            freshness_requested=freshness_requested,
        )
    if is_material_acronym_definition(request_text):
        return DirectAnswerDecision(
            route=DIRECT_ROUTE_ACRONYM_DEFINITION,
            reason="all_caps_material_or_technique_definition",
            request_text=request_text,
            freshness_requested=freshness_requested,
        )
    capability_kind = capability_boundary_kind(request_text)
    if capability_kind is not None:
        return DirectAnswerDecision(
            route=DIRECT_ROUTE_CAPABILITY_BOUNDARY,
            reason=f"explicit_{capability_kind}_capability_boundary",
            request_text=request_text,
            freshness_requested=freshness_requested,
            capability_answer=CAPABILITY_BOUNDARY_ANSWERS[capability_kind],
        )
    if is_person_team_overview(request_text):
        prior = match_material_entity_prior(request_text)
        if prior is not None:
            return DirectAnswerDecision(
                route=DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR,
                reason="exact_material_entity_prior_match",
                request_text=request_text,
                freshness_requested=freshness_requested,
                entity_prior=prior,
            )
        return DirectAnswerDecision(
            route=DIRECT_ROUTE_GENERAL_KNOWLEDGE,
            reason="person_team_or_organization_overview",
            request_text=request_text,
            freshness_requested=freshness_requested,
        )
    if literature_available and is_direct_literature_question(request_text):
        return DirectAnswerDecision(
            route=DIRECT_ROUTE_LITERATURE,
            reason="obvious_text_knowledge_question",
            request_text=request_text,
            freshness_requested=freshness_requested,
            literature_query=literature_query_for(request_text),
        )
    return DirectAnswerDecision(
        route=DIRECT_ROUTE_NONE,
        reason="no_direct_answer_rule_matched",
        request_text=request_text,
        freshness_requested=freshness_requested,
    )


__all__ = [
    "DIRECT_ANSWER_ROUTES",
    "DIRECT_ROUTE_ACRONYM_DEFINITION",
    "DIRECT_ROUTE_CAPABILITY_BOUNDARY",
    "DIRECT_ROUTE_GENERAL_KNOWLEDGE",
    "DIRECT_ROUTE_LITERATURE",
    "DIRECT_ROUTE_MATERIAL_ENTITY_PRIOR",
    "DIRECT_ROUTE_NONE",
    "DirectAnswerDecision",
    "CAPABILITY_BOUNDARY_ANSWERS",
    "FRESHNESS_SYSTEM_APPENDIX",
    "GENERAL_KNOWLEDGE_DIRECT_APPENDIX",
    "GENERAL_KNOWLEDGE_SYSTEM_APPENDIX",
    "MATERIAL_ACRONYM_DIRECT_APPENDIX",
    "MATERIAL_ALIAS_EXPLANATION_APPENDIX",
    "compact_entity_text",
    "current_request_text",
    "capability_boundary_kind",
    "is_direct_literature_question",
    "is_material_acronym_definition",
    "is_person_team_overview",
    "literature_query_for",
    "load_material_entity_priors",
    "match_material_entity_prior",
    "plan_direct_answer",
    "requires_freshness_check",
    "wants_knowledge_expansion",
]
