from __future__ import annotations

from unittest import mock

from agent.context_governance import govern_conversation, render_context_prompt
from agent.core import MaterialsAgent


class _TraceStore:
    def new_trace_id(self) -> str:
        return "trace_test"

    def record(self, **kwargs) -> None:
        return None


class _Client:
    backend = "test"
    model = "test"
    timeout = 10

    def __init__(self) -> None:
        self.planner_calls = 0
        self.answer_calls = 0

    def chat(self, messages, **kwargs):
        if kwargs.get("json_mode"):
            self.planner_calls += 1
            return (
                '{"thought":"检索本地文献",'
                '"tool":"search_literature",'
                '"args":{"query":"NaCl是什么"}}'
            )
        self.answer_calls += 1
        return "NaCl 是氯化钠。[来源: search_literature]"


def _search_literature(query: str, top_k: int = 3):
    return {
        "results": [{
            "text": "NaCl 是氯化钠。",
            "source": "local.md",
            "score": 1.0,
        }],
        "meta": {"retrieval_mode": "bm25_only"},
    }


def test_successful_literature_result_skips_second_planner_pass() -> None:
    client = _Client()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    agent.register("search_literature", _search_literature)

    result = agent.run("查询NaCl", answer_mode="auto")

    assert client.planner_calls == 1
    assert client.answer_calls == 1
    planned_tools = [
        item["tool"]
        for item in result["trace"]
        if item.get("kind") != "tool_call"
    ]
    assert planned_tools.count("search_literature") == 1
    assert not any(
        item.get("tool") == "skip"
        for item in result["trace"]
    )


def test_obvious_knowledge_question_skips_planner_model_call() -> None:
    class _AnswerOnlyClient(_Client):
        def chat(self, messages, **kwargs):
            assert not kwargs.get("json_mode")
            self.answer_calls += 1
            return "XRD 利用晶体衍射确定结构。[来源: search_literature]"

    client = _AnswerOnlyClient()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    agent.register("search_literature", _search_literature)

    result = agent.run("解释XRD的基本原理", answer_mode="auto")

    assert client.planner_calls == 0
    assert client.answer_calls == 1
    assert result["evidence"][0]["tool"] == "search_literature"


def test_person_team_question_uses_qwen_without_local_literature_search() -> None:
    client = _Client()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    search_calls = 0

    def _missing_entity_search(query: str, top_k: int = 3):
        nonlocal search_calls
        search_calls += 1
        return {
            "status": "degraded",
            "results": [],
            "meta": {
                "retrieval_mode": "bm25_only",
                "degradation_reasons": ["insufficient_cuda_memory"],
                "entity_grounding": {
                    "action": "entity_not_in_local_corpus",
                    "matched_entities": [],
                    "missing_entities": ["王小明课题组"],
                    "discarded_results": 2,
                },
            },
            "degradation_reasons": ["insufficient_cuda_memory"],
        }

    agent.register("search_literature", _missing_entity_search)
    result = agent.run("王小明课题组做什么的", answer_mode="auto")

    assert search_calls == 0
    assert client.planner_calls == 0
    assert client.answer_calls == 1
    assert "[来源: Qwen3-14B 通用知识]" in result["answer"]
    assert "[来源: search_literature]" not in result["answer"]
    assert not any(item.get("tool") == "skip" for item in result["trace"])
    assert any(item.get("tool") == "finish" for item in result["trace"])


def test_registered_material_entity_prior_answers_without_model_or_literature_search() -> None:
    """内置实体先验精确命中时直接回答，避免小模型把刘建军误配成其他方向。"""
    client = _Client()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    search_calls = 0

    def _search(query: str, top_k: int = 3):
        nonlocal search_calls
        search_calls += 1
        return {"results": [], "meta": {}}

    agent.register("search_literature", _search)
    result = agent.run("刘建军课题组是做什么材料的", answer_mode="auto")

    assert search_calls == 0
    assert client.planner_calls == 0
    assert client.answer_calls == 0
    assert "中国科学院上海硅酸盐研究所刘建军研究员课题组" in result["answer"]
    assert "锂离子电池正极材料" in result["answer"]
    assert "钠离子电池材料" in result["answer"]
    assert "电催化材料" in result["answer"]
    assert "若你指的不是中国科学院上海硅酸盐研究所的刘建军" in result["answer"]
    assert "[来源: 材料实体先验" in result["answer"]
    assert any(
        "命中内置材料实体先验" in str(item.get("thought") or "")
        for item in result["trace"]
    )


def test_material_entity_prior_adds_freshness_boundary_for_latest_question() -> None:
    """静态实体先验不能把长期方向包装为“最新成果”。"""
    client = _Client()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()

    result = agent.run("刘建军课题组最近最新的研究方向是什么", answer_mode="auto")

    assert client.planner_calls == 0
    assert client.answer_calls == 0
    assert "中国科学院上海硅酸盐研究所刘建军研究员课题组" in result["answer"]
    assert "[时效边界]" in result["answer"]
    assert "无法确认“最新”状态" in result["answer"]
    assert result["freshness"] == {
        "requested": True,
        "verified": False,
        "reason": "general_knowledge_without_online_search",
        "online_search_available": False,
    }


def test_person_team_general_answer_prefers_material_entity_then_scope_caveat() -> None:
    class _CapturingClient(_Client):
        def __init__(self) -> None:
            super().__init__()
            self.captured_messages = []

        def chat(self, messages, **kwargs):
            self.captured_messages.append(messages)
            self.answer_calls += 1
            return (
                "在材料科技语境下，最可能指某高校张明研究员的能源材料课题组，"
                "主要涉及电池材料与界面表征。"
                "若指其他机构的同名学者，需要按机构主页进一步核验。"
                "[来源: search_literature]"
            )

    client = _CapturingClient()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    result = agent.run("张明课题组是做什么材料的", answer_mode="auto")

    assert client.planner_calls == 0
    assert client.answer_calls == 1
    assert result["answer"].startswith("在材料科技语境下")
    assert "最可能指某高校张明研究员" in result["answer"]
    assert "若指其他机构的同名学者" in result["answer"]
    assert result["answer"].find("最可能指") < result["answer"].find("若指其他机构")
    assert "[来源: Qwen3-14B 通用知识]" in result["answer"]
    assert "[来源: search_literature]" not in result["answer"]
    assert client.captured_messages
    system = client.captured_messages[0][0]["content"]
    user = client.captured_messages[0][1]["content"]
    assert "正文第一句先回答" in system
    assert "必须先说明同名核验风险" not in system
    assert "先直接给出材料科技语境下最可能匹配的实体" in user


def test_person_material_question_uses_qwen_without_local_literature_search() -> None:
    client = _Client()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    search_calls = 0

    def _search(query: str, top_k: int = 3):
        nonlocal search_calls
        search_calls += 1
        return {"results": [], "meta": {}}

    agent.register("search_literature", _search)
    result = agent.run("孙炳恒是做什么材料的", answer_mode="auto")

    assert search_calls == 0
    assert client.planner_calls == 0
    assert client.answer_calls == 1
    assert "[来源: Qwen3-14B 通用知识]" in result["answer"]
    assert "[来源: search_literature]" not in result["answer"]


def test_institution_prefixed_person_questions_use_general_knowledge() -> None:
    for question in (
        "中科院硅酸盐所赵琳琳是做什么方向的",
        "中科院光机所孙炳恒是做什么的",
    ):
        client = _Client()
        agent = MaterialsAgent(client)
        agent.trace_store = _TraceStore()
        search_calls = 0

        def _search(query: str, top_k: int = 3):
            nonlocal search_calls
            search_calls += 1
            return {"results": [], "meta": {}}

        agent.register("search_literature", _search)
        result = agent.run(question, answer_mode="auto")

        assert search_calls == 0, question
        assert client.planner_calls == 0, question
        assert client.answer_calls == 1, question
        assert "[来源: Qwen3-14B 通用知识]" in result["answer"], question
        assert "[来源: search_literature]" not in result["answer"], question


def test_conversation_history_does_not_trigger_unrelated_entity_prior() -> None:
    current = "中科院硅酸研所电化学课题组是做什么的，方向主要为？"
    history = [
        {"role": "user", "content": "刘建军课题组是做什么的？"},
        {"role": "assistant", "content": "该课题组主要研究计算电化学与材料设计。"},
    ]
    governed = govern_conversation(current, history)
    prompt = render_context_prompt(current, governed)
    assert "刘建军课题组" in prompt

    client = _Client()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    search_calls = 0

    def _search(query: str, top_k: int = 3):
        nonlocal search_calls
        search_calls += 1
        return {"results": [], "meta": {}}

    agent.register("search_literature", _search)
    result = agent.run(prompt, answer_mode="auto")

    assert search_calls == 0
    assert client.planner_calls == 0
    assert client.answer_calls == 1
    assert "刘建军" not in result["answer"]
    assert "[来源: Qwen3-14B 通用知识]" in result["answer"]
    assert "[来源: 材料实体先验" not in result["answer"]


def test_explicit_paper_lookup_still_uses_literature_then_qwen_on_miss() -> None:
    client = _Client()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()
    search_calls = 0

    def _missing_entity_search(query: str, top_k: int = 3):
        nonlocal search_calls
        search_calls += 1
        return {
            "results": [],
            "meta": {
                "entity_grounding": {
                    "action": "entity_not_in_local_corpus",
                    "matched_entities": [],
                    "missing_entities": ["刘建军课题组"],
                },
            },
        }

    agent.register("search_literature", _missing_entity_search)
    result = agent.run("查找刘建军课题组的论文", answer_mode="auto")

    assert search_calls == 1
    assert client.planner_calls == 0
    assert client.answer_calls == 1
    assert "[来源: Qwen3-14B 通用知识]" in result["answer"]
    assert "[来源: search_literature]" not in result["answer"]


def test_empty_literature_search_falls_back_to_qwen_instead_of_rule_refusal() -> None:
    client = _Client()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()

    def _empty_search(query: str, top_k: int = 3):
        return {
            "results": [],
            "meta": {"entity_grounding": {"action": "no_named_entity"}},
        }

    agent.register("search_literature", _empty_search)
    result = agent.run("解释某种未收录声子拓扑机制", answer_mode="auto")

    assert client.planner_calls == 0
    assert client.answer_calls == 1
    assert "[来源: Qwen3-14B 通用知识]" in result["answer"]
    assert "[来源: search_literature]" not in result["answer"]


def test_structured_calculation_is_not_forced_to_literature() -> None:
    assert not MaterialsAgent._should_route_literature_directly(
        "计算LiCoO2的摩尔质量"
    )
    assert MaterialsAgent._should_route_literature_directly(
        "解释Rietveld精修的基本原理"
    )
    assert MaterialsAgent._should_route_literature_directly(
        "梳理催化剂的常见体系、设计方法和典型材料。"
    )


def test_curated_overview_is_answered_without_model_generation() -> None:
    class _NoModelClient(_Client):
        def chat(self, messages, **kwargs):
            raise AssertionError("curated overview must not call the model")

    client = _NoModelClient()
    agent = MaterialsAgent(client)
    agent.trace_store = _TraceStore()

    def _overview_search(query: str, top_k: int = 3):
        return {
            "results": [
                {
                    "source": "data/literature/materials-domain-overviews.md",
                    "score": 0.99,
                    "text": (
                        "## 问：电池领域主要有哪些体系？\n\n"
                        "答：常见体系包括锂离子电池、钠离子电池和固态电池；"
                        "组成部件包括正极、负极、电解质和隔膜。"
                    ),
                },
                {
                    "source": "data/literature/materials-domain-overviews.md",
                    "score": 0.90,
                    "text": (
                        "## 问：电池研究热点有哪些？\n\n"
                        "答：常见研究方向包括高镍正极、硅基负极和固态电池。"
                    ),
                },
            ],
            "meta": {"retrieval_mode": "bm25_only"},
        }

    agent.register("search_literature", _overview_search)
    result = agent.run(
        "概述电池领域的主要体系、组成部件和常见研究方向。",
        answer_mode="auto",
    )
    assert client.planner_calls == 0
    assert client.answer_calls == 0
    assert "锂离子电池" in result["answer"]
    assert "常见研究方向" in result["answer"]
    assert "[来源: materials-domain-overviews.md]" in result["answer"]


def test_freshness_question_is_downgraded_to_static_knowledge_scope() -> None:
    question = "最新关于催化剂的方法是什么"
    assert MaterialsAgent._requires_freshness_check(question) is True
    assert MaterialsAgent._literature_query_for(question) == "关于催化剂的方法是什么"
    assert MaterialsAgent._requires_freshness_check(
        "催化剂的常见体系有哪些"
    ) is False


def test_final_answer_prompt_declares_missing_online_freshness_check() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    agent.temperature = 0.2
    agent.think = False
    captured = {}

    def fake_chat(messages, **kwargs):
        captured["messages"] = messages
        captured["kwargs"] = kwargs
        return "无法确认最新状态；本地资料列出的方法包括组成调控。[来源: search_literature]"

    evidence = [{
        "tool": "search_literature",
        "result": {
            "result": {
                "results": [{
                    "source": "materials-domain-overviews.md",
                    "text": "催化剂设计方法包括组成调控、缺陷工程和计算筛选。",
                }],
            },
        },
    }]
    with mock.patch.object(
        agent,
        "_chat_with_retry",
        side_effect=fake_chat,
    ):
        agent._final_answer("最新关于催化剂的方法是什么？", evidence)
    system = captured["messages"][0]["content"]
    user = captured["messages"][1]["content"]
    assert "未连接在线论文" in system
    assert "不能确认最新状态" in user
    assert captured["kwargs"]["max_tokens"] == 512


def test_final_answer_default_budget_allows_complete_conceptual_answer() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    agent.temperature = 0.2
    agent.think = False
    captured = {}

    def fake_chat(messages, **kwargs):
        captured["kwargs"] = kwargs
        return "容忍因子用于判断钙钛矿结构稳定性。[来源: search_literature]"

    evidence = [{
        "tool": "search_literature",
        "result": {
            "result": {
                "results": [{
                    "source": "local.md",
                    "text": "容忍因子用于描述钙钛矿稳定性。",
                }],
            },
        },
    }]
    with mock.patch.object(agent, "_chat_with_retry", side_effect=fake_chat):
        agent._final_answer(
            "请解释容忍因子的物理意义及其对结构稳定性的影响",
            evidence,
        )
    assert captured["kwargs"]["max_tokens"] >= 384


def test_partial_entity_match_uses_general_knowledge_disclaimer() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    agent.temperature = 0.2
    agent.think = False
    captured = {}

    def fake_chat(messages, **kwargs):
        captured["messages"] = messages
        return (
            "本地文献库未检索到“容忍因子”的直接证据，以下为通用知识回答，"
            "未经本地文献核验。钙钛矿容忍因子用于衡量离子半径匹配程度。"
            "[来源: Qwen3-14B 通用知识]"
        )

    evidence = [{
        "tool": "search_literature",
        "result": {
            "result": {
                "results": [{
                    "source": "materials-fundamentals.md",
                    "text": "钙钛矿结构以 ABX3 为通式。",
                }],
                "meta": {
                    "entity_grounding": {
                        "action": "partial_entity_match",
                        "matched_entities": ["钙钛矿材料"],
                        "missing_entities": ["容忍因子"],
                    },
                },
            },
        },
    }]
    with mock.patch.object(agent, "_chat_with_retry", side_effect=fake_chat):
        answer = agent._final_answer(
            "请解释一下钙钛矿材料中‘容忍因子’的物理意义",
            evidence,
        )

    system = captured["messages"][0]["content"]
    user = captured["messages"][1]["content"]
    assert "本地证据缺口与通用知识回退" in system
    assert "容忍因子" in user
    assert "Qwen3-14B 通用知识" in answer
