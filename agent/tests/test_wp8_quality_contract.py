from __future__ import annotations

from agent.quality_contract import (
    assess_tool_quality,
    combine_quality_assessments,
)
from agent.quality_contract_v2 import (
    assess_tool_quality as assess_tool_quality_v2,
)
from agent.tool_contracts import normalize_tool_result
from agent.workflows.verifier import AgentTaskVerifier
from agent.workflows.verifier_v2 import AgentTaskVerifierV2
from agent.workflows.contracts import TaskRoute


def test_quality_contract_maps_all_tool_outcomes_and_actions() -> None:
    verified = assess_tool_quality(normalize_tool_result(
        "search_literature",
        {"status": "ok", "result": {"results": [{"source": "a.md"}]}, "source": "a.md"},
    ))
    degraded = assess_tool_quality(normalize_tool_result(
        "extract_curves",
        {"status": "degraded", "result": {"curves": [{"curve_id": "curve_1"}]}, "caveat": "legend binding unconfirmed"},
    ))
    review = assess_tool_quality(normalize_tool_result(
        "search_literature",
        {"status": "needs_review", "result": {"results": []}, "caveat": "ambiguous entity"},
    ))
    retry = assess_tool_quality(normalize_tool_result(
        "extract_curves",
        {"status": "error", "error_code": "model_timeout", "error_class": "timeout", "retryable": True},
    ), attempts=0, max_attempts=2)
    failed = assess_tool_quality(normalize_tool_result(
        "extract_curves",
        {"status": "error", "error_code": "invalid_input", "error_class": "input_invalid", "retryable": False},
    ))

    assert (verified.status, verified.next_action, verified.answer_allowed) == ("verified", "continue", True)
    assert (degraded.status, degraded.next_action, degraded.presentation_mode) == ("degraded", "degrade", "caveated")
    assert (review.status, review.next_action, review.review_required) == ("needs_review", "needs_review", True)
    assert (retry.status, retry.next_action, retry.retryable) == ("failed", "retry", True)
    assert (failed.status, failed.next_action, failed.answer_allowed) == ("failed", "fail", False)
    assert degraded.warnings
    assert verified.boundary


def test_quality_contract_preserves_explicit_evidence_sufficiency() -> None:
    cases = [
        ("sufficient", "verified"),
        ("partial", "degraded"),
        ("insufficient", "needs_review"),
        ("conflicting", "needs_review"),
        ("out_of_corpus", "needs_review"),
        ("metadata_mismatch", "needs_review"),
        ("low_confidence", "needs_review"),
    ]
    for sufficiency, expected_status in cases:
        payload = normalize_tool_result(
            "search_literature",
            {
                "status": "ok",
                "result": {
                    "results": [{"source": "a.md"}],
                    "evidence_sufficiency": sufficiency,
                },
                "source": "a.md",
            },
        )
        assessment = assess_tool_quality_v2(payload)
        assert assessment.status == expected_status
        assert assessment.evidence_sufficiency == sufficiency
        assert assessment.review_required is (expected_status in {"needs_review", "failed"})


def test_cross_tool_quality_never_downgrades_earlier_uncertainty() -> None:
    good = assess_tool_quality({"status": "ok", "result": {"results": [{"x": 1}]}, "source": "a"})
    uncertain = assess_tool_quality({
        "status": "degraded",
        "result": {"curves": [{"curve_id": 1}]},
        "caveat": "axis unconfirmed",
    })
    failed = assess_tool_quality({
        "status": "error",
        "error": {"code": "timeout", "detail": "tool timed out", "retryable": False},
    })

    degraded_chain = combine_quality_assessments([good, uncertain, good])
    failed_chain = combine_quality_assessments([good, failed, good])

    assert degraded_chain.status == "degraded"
    assert degraded_chain.next_action == "degrade"
    assert degraded_chain.review_required is False
    assert "axis unconfirmed" in degraded_chain.warnings
    assert failed_chain.status == "failed"
    assert failed_chain.answer_allowed is False
    assert failed_chain.next_action == "fail"


def test_agent_verifier_exposes_conservative_quality_contract() -> None:
    verifier = AgentTaskVerifier()
    route = TaskRoute(
        task_type="quality-test",
        workflow_id="test",
        required_tools=("echo",),
        required_inputs=(),
        execution_plan=(),
        verification_requirements=(),
        expected_artifacts=(),
    )
    verified = verifier.verify(
        route,
        [{
            "tool": "echo",
            "args": {},
            "result": normalize_tool_result(
                "echo",
                {"status": "ok", "result": {"value": "ok"}, "source": "fixture"},
            ).model_dump(),
        }],
        answer="ok",
        citations=[{"source": "fixture", "locator": "line:1"}],
        execution_mode="live",
    )
    degraded = verifier.verify(
        route,
        [{
            "tool": "echo",
            "args": {},
            "result": normalize_tool_result(
                "echo",
                {
                    "status": "degraded",
                    "result": {"value": "ok"},
                    "source": "fixture",
                    "caveat": "fallback",
                },
            ).model_dump(),
        }],
        answer="ok (fallback)",
        citations=[{"source": "fixture", "locator": "line:1"}],
        execution_mode="live",
    )

    assert verified["quality_contract"]["status"] == "verified"
    assert verified["quality_contract"]["answer_allowed"] is True
    assert degraded["quality_contract"]["status"] == "degraded"
    assert degraded["quality_contract"]["review_required"] is True
    assert degraded["quality_contract"]["presentation_mode"] == "caveated"


def test_agent_verifier_propagates_out_of_corpus_sufficiency() -> None:
    verifier = AgentTaskVerifierV2()
    route = TaskRoute(
        task_type="quality-test",
        workflow_id="test",
        required_tools=("search_literature",),
        required_inputs=(),
        execution_plan=(),
        verification_requirements=(),
        expected_artifacts=(),
    )
    envelope = normalize_tool_result(
        "search_literature",
        {
            "status": "needs_review",
            "result": {
                "results": [],
                "evidence_sufficiency": "out_of_corpus",
            },
            "source": "literature-index",
        },
    ).model_dump()
    verified = verifier.verify(
        route,
        [{
            "tool": "search_literature",
            "args": {"query": "out-of-corpus query"},
            "result": envelope,
        }],
        answer="",
        citations=[],
        execution_mode="live",
    )
    assert verified["status"] == "needs_review"
    assert verified["evidence_sufficiency"] == "out_of_corpus"
    assert verified["quality_contract"]["evidence_sufficiency"] == "out_of_corpus"
    assert verified["quality_contract"]["answer_allowed"] is False


def test_v2_verifier_keeps_partial_evidence_conditional() -> None:
    verifier = AgentTaskVerifierV2()
    route = TaskRoute(
        task_type="quality-test",
        workflow_id="test",
        required_tools=("search_literature",),
        required_inputs=(),
        execution_plan=(),
        verification_requirements=(),
        expected_artifacts=(),
    )
    envelope = normalize_tool_result(
        "search_literature",
        {
            "status": "ok",
            "result": {
                "results": [{"source": "fixture"}],
                "evidence_sufficiency": "partial",
            },
            "source": "fixture",
        },
    ).model_dump()
    verified = verifier.verify(
        route,
        [{
            "tool": "search_literature",
            "args": {"query": "partial evidence query"},
            "result": envelope,
        }],
        answer="条件性回答",
        citations=[{"source": "fixture", "locator": "line:1"}],
        execution_mode="live",
    )
    assert verified["status"] == "degraded"
    assert verified["passed"] is True
    assert verified["evidence_sufficiency"] == "partial"
    assert verified["quality_contract"]["status"] == "degraded"
    assert verified["quality_contract"]["evidence_sufficiency"] == "partial"
    assert verified["quality_contract"]["answer_allowed"] is True
