"""Candidate selection, evidence arbitration, and report construction."""

from matcurvs_patch.arbitration.candidate_arbitrator import (
    ArbitrationPolicy,
    ArbitrationResult,
    empty_evidence_fusion_report,
    score_evidence_candidate,
    select_evidence_candidates,
    should_replace_baseline_with_fusion,
)

__all__ = [
    "ArbitrationPolicy",
    "ArbitrationResult",
    "empty_evidence_fusion_report",
    "score_evidence_candidate",
    "select_evidence_candidates",
    "should_replace_baseline_with_fusion",
]
