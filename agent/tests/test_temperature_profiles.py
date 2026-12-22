from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.core import (
    DEFAULT_TEMPERATURE_PROFILES,
    MaterialsAgent,
    _resolve_temperature_profiles,
)


class _CapturingClient:
    backend = "test"
    model = "test"
    timeout = 10

    def __init__(self) -> None:
        self.temperatures: list[float] = []

    def chat(self, messages, **kwargs):
        self.temperatures.append(float(kwargs["temperature"]))
        if kwargs.get("json_mode"):
            return "{}"
        return "这是测试回答。"


def _make_agent(
    monkeypatch: pytest.MonkeyPatch,
    *,
    agent_cfg: dict | None = None,
) -> tuple[MaterialsAgent, _CapturingClient]:
    cfg = {
        "ollama": {},
        "agent": agent_cfg or {
            "temperature": 0.2,
            "temperature_profiles": dict(DEFAULT_TEMPERATURE_PROFILES),
            "max_tries": 1,
        },
    }
    monkeypatch.setattr("agent.core._load_config", lambda: cfg)
    client = _CapturingClient()
    return MaterialsAgent(client), client


def test_repository_config_contains_scenario_profiles() -> None:
    config = json.loads(
        (Path(__file__).resolve().parents[2] / "config.json").read_text(
            encoding="utf-8"
        )
    )
    profiles = config["agent"]["temperature_profiles"]
    assert set(DEFAULT_TEMPERATURE_PROFILES) <= set(profiles)
    assert profiles["planner"] < profiles["general_knowledge"]
    assert profiles["general_knowledge"] <= profiles["open_chat"]


def test_temperature_profile_merge_and_validation() -> None:
    resolved = _resolve_temperature_profiles({
        "temperature_profiles": {
            "planner": 0.0,
            "curve_calculation": 0.03,
            "open_chat": 3.0,
            "bad": "not-a-number",
            "general_knowledge": True,
        }
    })
    assert resolved["planner"] == 0.0
    assert resolved["curve_calculation"] == 0.03
    # 越界、布尔和非数值项应被忽略，继续使用默认配置。
    assert resolved["open_chat"] == DEFAULT_TEMPERATURE_PROFILES["open_chat"]
    assert resolved["general_knowledge"] == DEFAULT_TEMPERATURE_PROFILES[
        "general_knowledge"
    ]
    assert "bad" not in resolved
    assert _resolve_temperature_profiles({"temperature": 0.2}) == {}


def test_legacy_global_temperature_is_used_without_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = _make_agent(
        monkeypatch,
        agent_cfg={"temperature": 0.27, "max_tries": 1},
    )
    agent._plan("XRD峰位预测", [])
    assert client.temperatures == [0.27]


@pytest.mark.parametrize(
    ("evidence", "general_fallback", "expected_profile"),
    [
        ([{"tool": "search_literature"}], False, "literature_answer"),
        ([{"tool": "process_paper"}], False, "pdf_answer"),
        ([{"tool": "predict_xrd_peaks"}], False, "xrd_simulation"),
        ([{"tool": "analyze_curve_file"}], False, "curve_calculation"),
        ([{"tool": "extract_curves"}], False, "chart_answer"),
        ([{"tool": "build_crystal"}], False, "tool_explanation"),
        ([], False, "open_chat"),
        ([{"tool": "search_literature"}], True, "general_knowledge"),
    ],
)
def test_answer_profile_is_selected_from_evidence(
    evidence: list[dict],
    general_fallback: bool,
    expected_profile: str,
) -> None:
    assert MaterialsAgent._temperature_profile_for_answer(
        evidence,
        general_knowledge_fallback=general_fallback,
    ) == expected_profile


def test_actual_model_calls_use_stage_specific_temperatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = _make_agent(monkeypatch)

    agent._plan("分析XRD", [])
    agent._answer_general_knowledge_direct("最近催化剂有哪些体系")
    agent._knowledge_expanded_image_answer(
        "解释XRD原理",
        "XRD 峰位为 22.3°。",
        {"results": []},
    )
    literature_evidence = [{
        "tool": "search_literature",
        "result": {
            "result": {
                "results": [{"text": "XRD 利用布拉格衍射。", "source": "x.md"}],
                "meta": {},
            }
        },
    }]
    agent._final_answer("解释XRD", literature_evidence)

    assert client.temperatures == [0.1, 0.35, 0.2, 0.15]


def test_final_answer_uses_grounded_profile_for_curve_calculation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, client = _make_agent(monkeypatch)
    evidence = [{
        "tool": "analyze_curve_file",
        "result": {"result": {"value": 12.5, "source": "curve.csv"}},
    }]
    agent._final_answer("解释这个曲线结果", evidence)
    assert client.temperatures == [0.05]
