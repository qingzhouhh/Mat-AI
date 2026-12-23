from __future__ import annotations

import re
from pathlib import Path
from unittest import mock

from agent.core import MaterialsAgent
from agent.contracts import TaskContext


def test_knowledge_expansion_is_on_demand() -> None:
    assert MaterialsAgent._wants_knowledge_expansion("分析一下这个图") is False
    assert MaterialsAgent._wants_knowledge_expansion(
        "结合知识库解释差谱和 Rwp 的物理意义"
    ) is True


def test_image_retrieval_query_uses_deterministic_rietveld_evidence() -> None:
    evidence = [{
        "tool": "extract_curves",
        "result": {
            "result": {
                "semantic_context": {
                    "technique": "XRD",
                    "labels": ["Sim", "Exp", "Difference"],
                },
                "rietveld_refinement": {
                    "observed_reflections": [],
                },
            },
        },
    }]
    query = MaterialsAgent._image_retrieval_query(
        "结合知识库解释这个图",
        evidence,
    )
    assert "XRD" in query
    assert "Sim" in query
    assert "Rietveld refinement" in query
    assert "Rwp" in query
    assert "结合知识库" not in query


def test_image_retrieval_query_strips_followup_ui_framing() -> None:
    query = MaterialsAgent._image_retrieval_query(
        "结合知识库解释上传图谱的物理意义、实验意义和可能误差来源。",
        [{
            "tool": "extract_curves",
            "result": {"result": {"semantic_context": {"technique": "XRD"}}},
        }],
    )
    assert "结合知识库" not in query
    assert "上传图谱" not in query
    assert "物理意义" in query
    assert "误差来源" in query


def test_expanded_answer_prompt_keeps_deterministic_results_as_fact_source() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    agent.temperature = 0.2
    agent.think = False
    captured = {}

    def fake_chat(messages, **kwargs):
        captured["messages"] = messages
        return "数据结论：差谱存在局部残差。[来源: 确定性图谱工具]"

    with mock.patch.object(agent, "_chat_with_retry", side_effect=fake_chat):
        answer = agent._knowledge_expanded_image_answer(
            "解释为什么差谱会有峰",
            "反射位置 43.09°；差谱峰 38.48°。",
            {
                "results": [{
                    "source": "/tmp/xrd.md",
                    "text": "Rietveld 差谱可显示局部结构失配。",
                }]
            },
        )
    prompt = captured["messages"][1]["content"]
    assert "反射位置 43.09°" in prompt
    assert "Rietveld 差谱" in prompt
    assert "确定性图谱结果" in prompt
    assert answer.startswith("**数据结论**")
    assert "**误差来源与边界**" in answer
    assert "曲线追踪" in answer


def test_expanded_answer_replaces_loose_boundary_with_structured_errors() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    agent.temperature = 0.2
    agent.think = False
    with mock.patch.object(
        agent,
        "_chat_with_retry",
        return_value=(
            "**数据结论**  \n图谱包含 Sim、Exp、Difference。\n\n"
            "**物理意义**  \n差谱反映峰位残差。\n\n"
            "**实验意义**  \n可用于复核结构和拟合。\n"
            "证据边界：图中没有原始精修输出。"
        ),
    ):
        answer = agent._knowledge_expanded_image_answer(
            "解释误差来源",
            "Sim/Exp/Difference",
            {"results": []},
        )
    assert "**数据结论**" in answer
    assert "**物理意义**" in answer
    assert "**实验意义**" in answer
    assert "**误差来源与边界**" in answer
    assert "证据边界：" not in answer
    assert "图像数字化与曲线追踪" in answer
    assert "不能替代 Rwp/GOF" in answer


class _TraceStore:
    def new_trace_id(self) -> str:
        return "trace_image_followup"

    def record(self, **kwargs) -> None:
        return None


class _AnswerOnlyClient:
    backend = "test"
    model = "test"
    timeout = 10

    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = []
        self.answer_calls = 0

    def chat(self, messages, **kwargs):
        assert not kwargs.get("json_mode")
        self.answer_calls += 1
        self.messages = messages
        return (
            "数据结论：上一轮 Rietveld 图包含 Sim、Exp、Difference，差谱存在局部残差；"
            "图中没有精修输出，不能把像素差谱当作 Rwp。"
        )


def test_followup_inherits_previous_rietveld_analysis_and_uses_topic_query() -> None:
    previous = (
        "## 图谱结论\n"
        "结论：这是 XRD Rietveld 精修型图，包含模拟谱 Sim、实验谱 Exp、"
        "差谱 Difference 和布拉格反射刻度。\n"
        "差谱残差位置：10.47°、13.88°；视觉差谱 RMS 为 0.052，"
        "但图中没有精修输出，不能当作 Rwp。\n"
        "[来源: extract_curves]"
    )
    prompt = (
        "会话历史（仅用于理解指代，不要重复回答历史问题）：\n"
        "user: 分析上传的图谱，提取曲线、峰值和可靠性。\n"
        f"assistant: {previous}\n\n"
        "当前问题：结合知识库解释上传图谱的物理意义、实验意义和可能误差来源。"
    )
    client = _AnswerOnlyClient()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    searches: list[tuple[str, int]] = []

    def search_literature(query: str, top_k: int = 3):
        searches.append((query, top_k))
        return {
            "results": [{
                "source": "/tmp/xrd-rietveld.md",
                "text": "Rietveld 差谱用于定位峰形和峰位残差，Rwp 需要精修输出。",
                "score": 0.9,
            }],
            "meta": {"retrieval_mode": "hybrid_full"},
        }

    agent.register("search_literature", search_literature)
    result = agent.run(
        prompt,
        answer_mode="auto",
        context=TaskContext("test", "test", "test"),
    )

    assert client.answer_calls == 1
    assert len(searches) == 1
    assert "Rietveld" in searches[0][0]
    assert "Difference" in searches[0][0]
    assert "Rwp" in searches[0][0]
    assert "结合知识库解释上传图谱" not in searches[0][0]

    model_prompt = client.messages[1]["content"]
    assert "上一轮图谱结果" in model_prompt
    assert "Sim" in model_prompt
    assert "Exp" in model_prompt
    assert "Rietveld 差谱" in model_prompt
    assert result["context_inheritance"]["used"] is True
    assert result["knowledge_expansion"]["used"] is True
    assert result["evidence"][0]["tool"] == "search_literature"
    assert result["verification"]["passed"] is True


def test_previous_image_context_requires_an_actual_image_analysis() -> None:
    question = (
        "会话历史（仅用于理解指代，不要重复回答历史问题）：\n"
        "user: XRD 是什么\n"
        "assistant: XRD 是 X 射线衍射。\n\n"
        "当前问题：结合知识库解释 X 射线衍射的物理意义。"
    )
    assert MaterialsAgent._previous_image_analysis_context(question) == ""
    assert MaterialsAgent._is_inherited_image_followup(question) is False


def test_chat_and_studio_reuse_previous_attachment_only_for_explicit_references() -> None:
    root = Path(__file__).resolve().parents[2]
    chat = (root / "web" / "chat.html").read_text(encoding="utf-8")
    studio = (root / "web" / "studio.html").read_text(encoding="utf-8")

    assert "lastChatUpload" in studio
    assert "shouldReuseChatAttachment" in studio
    assert "canInheritPreviousPlotAnalysis" in studio
    assert "attachmentPath = canInheritPreviousPlotAnalysis()" in studio

    explicit_references = (
        "分析这张图",
        "结合刚才的 XRD 谱图",
        "读取图中曲线和峰位",
        "解析附件里的数据",
        "概述这篇 PDF",
        "结合知识库解释上传图谱的物理意义",
    )
    independent_requests = (
        "输出典型的 XRD、XPS、EELS 图",
        "画一张典型 XRD 示意图",
        "XRD 是什么",
        "分析 XRD 和 XPS 的区别",
        "给我一份 XRD 曲线图模板",
        "概述常见固体电解质体系",
    )

    for page in (chat, studio):
        match = re.search(
            r"const CHAT_ATTACHMENT_REFERENCE_RE = /(.+)/i;",
            page,
        )
        assert match is not None
        pattern = re.compile(match.group(1), re.IGNORECASE)
        for message in explicit_references:
            assert pattern.search(message), message
        for message in independent_requests:
            assert not pattern.search(message), message
