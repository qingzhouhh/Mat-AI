from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from agent.workflows.research_tasks import ResearchTaskRunner
from agent.workflows.task_acceptance import run_research_task_acceptance


ROOT = Path(__file__).resolve().parents[2]
EVALUATION_SET = ROOT / "configs/evaluation/research_tasks.v1.json"


def _cases() -> dict[str, dict[str, Any]]:
    payload = json.loads(EVALUATION_SET.read_text(encoding="utf-8"))
    return {case["case_id"]: case for case in payload["cases"]}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stage11_missing_input_is_blocked_without_fake_execution(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def extract_curves(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"status": "ok", "result": {"curves": [1]}, "source": "test"}

    runner = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path,
        tools={"extract_curves": extract_curves},
    )
    result = runner.run_case(_cases()["curve_01"])

    assert calls == []
    assert result["execution_status"] == "blocked_requires_input"
    assert result["status"] == "blocked"
    assert result["executed_tools"] == []
    assert result["blocked_reason"]["code"] == "missing_image_path"
    assert result["verification"]["status"] == "blocked"
    assert result["trace_bundle"]["task_plan"]["blocked_execution_status"] == (
        "blocked_requires_input"
    )


def test_stage11_real_local_structure_and_xrd_emit_complete_trace(
    tmp_path: Path,
) -> None:
    from mcp_servers.materials_calc import analyze_structure, predict_xrd_peaks
    from mcp_servers.structure import parse_composition

    runner = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path,
        tools={
            "parse_composition": parse_composition,
            "analyze_structure": analyze_structure,
            "predict_xrd_peaks": predict_xrd_peaks,
        },
    )
    cases = _cases()
    structure = runner.run_case(cases["structure_01"])
    xrd = runner.run_case(cases["xrd_01"])

    assert structure["execution_status"] == "executed_verified"
    assert structure["executed_tools"] == ["parse_composition", "analyze_structure"]
    assert xrd["execution_status"] == "executed_verified"
    assert xrd["executed_tools"] == ["predict_xrd_peaks"]
    for result in (structure, xrd):
        bundle = result["trace_bundle"]
        assert bundle["task_plan"]["steps"]
        assert bundle["tool_calls"]
        assert bundle["verification"]["status"] == "verified"
        assert result["verification"]["issues"] == []


def test_stage11_verifier_treats_empty_tool_result_as_needs_review(
    tmp_path: Path,
) -> None:
    def empty_search(**_: Any) -> dict[str, Any]:
        return {
            "status": "ok",
            "source": "test_search",
            "result": {"results": []},
        }

    runner = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path,
        tools={"search_literature": empty_search},
    )
    result = runner.run_case(_cases()["literature_01"])

    assert result["execution_status"] == "executed_needs_review"
    assert result["verification"]["status"] == "needs_review"
    assert result["verification"]["no_match_count"] == 1
    assert any(
        issue["code"] == "tool_returned_no_match"
        for issue in result["verification"]["issues"]
    )


def test_stage11_degraded_and_fallback_are_preserved(tmp_path: Path) -> None:
    def degraded_xrd(**_: Any) -> dict[str, Any]:
        return {
            "status": "degraded",
            "source": "fallback_engine",
            "fallback_used": True,
            "fallback_tool": "fallback_xrd",
            "fallback_reason": "test degradation",
            "result": {"peaks": [{"two_theta": 28.4}]},
        }

    runner = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path,
        tools={"predict_xrd_peaks": degraded_xrd},
    )
    result = runner.run_case(_cases()["xrd_01"])

    assert result["execution_status"] == "executed_degraded"
    assert result["verification"]["status"] == "degraded"
    assert result["verification"]["degraded_count"] == 1
    assert result["trace_bundle"]["fallback_attempts"]


def test_stage11_local_search_citations_are_locatable(tmp_path: Path) -> None:
    def search(**_: Any) -> dict[str, Any]:
        return {
            "status": "ok",
            "source": "test_index",
            "result": {
                "results": [{
                    "source": "local-doc.md",
                    "chunk_id": "chunk-1",
                    "text": "Rietveld evaluation evidence",
                    "score": 0.9,
                }],
            },
        }

    runner = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path,
        tools={"search_literature": search},
    )
    result = runner.run_case(_cases()["literature_01"])

    assert result["execution_status"] == "executed_verified"
    assert result["citations"] == [{
        "source": "local-doc.md",
        "locator": "chunk-1",
        "url": None,
    }]
    assert result["trace_bundle"]["citations"] == result["citations"]


def test_stage11_materials_project_network_is_blocked_by_default(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def discover_materials(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"status": "ok", "result": {"materials": []}, "source": "test"}

    monkeypatch.delenv("MATERIALS_PROJECT_API_KEY", raising=False)
    offline = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path / "offline",
        tools={"discover_materials": discover_materials},
    ).run_case(_cases()["property_01"])
    no_key = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path / "no-key",
        tools={"discover_materials": discover_materials},
        include_online=True,
    ).run_case(_cases()["property_01"])

    assert calls == []
    assert offline["execution_status"] == "blocked_requires_live_dataset"
    assert offline["blocked_reason"]["code"] == "network_access_disabled"
    assert no_key["execution_status"] == "blocked_requires_live_dataset"
    assert no_key["blocked_reason"]["code"] == "materials_project_api_not_configured"


def test_stage11_eln_write_requires_explicit_confirmation(tmp_path: Path) -> None:
    calls: list[str] = []

    def validate_recipe_record(**_: Any) -> dict[str, Any]:
        calls.append("validate_recipe_record")
        return {"status": "ok", "result": {"valid": True}, "source": "test"}

    def record_experiment(**_: Any) -> dict[str, Any]:
        calls.append("record_experiment")
        return {"status": "ok", "result": {"experiment_id": "exp-test"}, "source": "test"}

    case = {
        "case_id": "eln_confirmation_test",
        "task_type": "eln",
        "expected_tools": ["validate_recipe_record", "record_experiment"],
        "input": {
            "question": "写入隔离测试记录",
            "requested_operation": "record_experiment",
            "record": {"formula": "NaCl", "process": [{"step": "mix"}]},
        },
    }
    tools = {
        "validate_recipe_record": validate_recipe_record,
        "record_experiment": record_experiment,
    }
    blocked = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path / "blocked",
        tools=tools,
    ).run_case(case)
    executed = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path / "executed",
        tools=tools,
        allow_confirmed_writes=True,
    ).run_case(case, input_override={"confirmed": True})

    assert blocked["execution_status"] == "blocked_requires_confirmation"
    assert executed["execution_status"] == "executed_verified"
    assert calls == ["validate_recipe_record", "record_experiment"]
    assert executed["trace_bundle"]["task_plan"]["steps"][-1]["tool"] == (
        "record_experiment"
    )


def test_stage11_runner_uses_generic_fields_not_case_id(tmp_path: Path) -> None:
    calls: list[str] = []

    def parse_composition(formula: str, **_: Any) -> dict[str, Any]:
        calls.append(formula)
        return {
            "status": "ok",
            "source": "test_parser",
            "result": {"formula": formula},
        }

    runner = ResearchTaskRunner(
        ROOT,
        output_dir=tmp_path,
        tools={"parse_composition": parse_composition},
    )
    base = {
        "task_type": "material_structure",
        "expected_tools": ["parse_composition"],
        "input": {"question": "解析 Si", "formula": "Si"},
    }
    first = runner.run_case({**base, "case_id": "generic-case-a"})
    second = runner.run_case({**base, "case_id": "unrelated-name-b"})

    assert first["execution_status"] == second["execution_status"] == "executed_verified"
    assert first["executed_tools"] == second["executed_tools"] == ["parse_composition"]
    assert calls == ["Si", "Si"]


class _FakeAcceptanceRunner:
    def run_case(
        self,
        case: dict[str, Any],
        *,
        input_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        case_id = str(case["case_id"])
        statuses = {
            "curve_01": "blocked_requires_input",
            "literature_03": "blocked_requires_live_dataset",
            "xrd_02": "executed_needs_review",
        }
        execution_status = statuses.get(case_id, "executed_verified")
        if execution_status.startswith("blocked_"):
            verifier_status = "blocked"
            blocked_reason = {"code": "fixture_boundary", "message": "fixture blocked"}
            final_status = "blocked"
        elif execution_status == "executed_needs_review":
            verifier_status = "needs_review"
            blocked_reason = None
            final_status = "needs_review"
        else:
            verifier_status = "verified"
            blocked_reason = None
            final_status = "verified"
        verification = {"status": verifier_status, "issues": []}
        trace_bundle = {
            "schema_version": "mat-ai/trace-bundle/v1",
            "task_id": case_id,
            "trace_id": f"trace-{case_id}",
            "user_intent": case.get("input", {}).get("question", ""),
            "task_plan": {"steps": []},
            "tool_calls": [],
            "model_calls": [],
            "input_artifacts": [],
            "output_artifacts": [],
            "evidence": [],
            "citations": [],
            "verification": verification,
            "errors": [],
            "fallback_attempts": [],
            "final_status": final_status,
        }
        return {
            "case_id": case_id,
            "task_type": case["task_type"],
            "workflow_id": case.get("workflow_id"),
            "question": case.get("input", {}).get("question", ""),
            "input_source": "override" if input_override else "evaluation_set",
            "execution_status": execution_status,
            "status": final_status,
            "expected_tools": case.get("expected_tools") or [],
            "planned_tools": [],
            "executed_tools": [],
            "tool_call_summary": [],
            "citations": [],
            "artifact_count": 0,
            "artifacts": [],
            "trace_bundle": trace_bundle,
            "verification": verification,
            "blocked_reason": blocked_reason,
            "boundary": "fixture boundary",
        }


def test_stage11_acceptance_report_counts_boundaries_and_preserves_inputs(
    tmp_path: Path,
) -> None:
    evaluation_before = _sha256(EVALUATION_SET)
    existing_report = ROOT / "data/reports/stage11/stage11_acceptance.json"
    existing_report_before = _sha256(existing_report)

    report = run_research_task_acceptance(
        ROOT,
        output_dir=tmp_path,
        runner=_FakeAcceptanceRunner(),
    )

    assert report["status"] == "partially_executed_with_boundaries"
    assert report["ok"] is True
    assert report["release_ready"] is False
    assert report["research_tasks_modified"] is False
    summary = report["summary"]
    assert summary["case_count"] == 30
    assert summary["verified_case_count"] == 27
    assert summary["needs_review_case_count"] == 1
    assert summary["blocked_case_count"] == 2
    assert summary["executed_case_count"] == 28
    assert summary["failed_case_count"] == 0
    assert summary["trace_complete_case_count"] == 30
    assert report["evaluation_set"]["sha256_before"] == evaluation_before
    assert report["evaluation_set"]["sha256_after"] == evaluation_before
    assert _sha256(EVALUATION_SET) == evaluation_before
    assert _sha256(existing_report) == existing_report_before
    assert (tmp_path / "stage11_research_task_execution.json").is_file()
    assert (tmp_path / "stage11_research_task_execution.md").is_file()


def test_stage11_acceptance_requires_verified_only_when_all_cases_pass(
    tmp_path: Path,
) -> None:
    class AllVerifiedRunner(_FakeAcceptanceRunner):
        def run_case(
            self,
            case: dict[str, Any],
            *,
            input_override: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            result = super().run_case(case, input_override=input_override)
            result["execution_status"] = "executed_verified"
            result["status"] = "verified"
            result["verification"] = {"status": "verified", "issues": []}
            result["trace_bundle"]["verification"] = result["verification"]
            result["trace_bundle"]["final_status"] = "verified"
            result["blocked_reason"] = None
            return result

    report = run_research_task_acceptance(
        ROOT,
        output_dir=tmp_path,
        runner=AllVerifiedRunner(),
    )

    assert report["status"] == "verified"
    assert report["summary"]["verified_case_count"] == 30
    assert report["release_ready"] is False
