"""Pseudo-label candidates, arbitration, review, and versioning."""

from matcurvs_patch.pseudolabels.arbitration import arbitrate_candidates
from matcurvs_patch.pseudolabels.calibration import calibrate_policy
from matcurvs_patch.pseudolabels.candidates import load_candidates, normalize_candidates
from matcurvs_patch.pseudolabels.contracts import (
    CANDIDATE_SCHEMA,
    DECISION_SCHEMA,
    POLICY_SCHEMA,
    PseudoLabelError,
)
from matcurvs_patch.pseudolabels.policy import (
    PseudoLabelPolicy,
    load_policy,
    parse_policy,
    write_policy,
)
from matcurvs_patch.pseudolabels.workflow import (
    apply_review_decisions,
    build_pseudo_label_version,
    load_holdout_protection,
    record_review_decisions,
    rollback_pseudo_label_version,
    validate_pseudo_label_version,
)

__all__ = [
    "CANDIDATE_SCHEMA",
    "DECISION_SCHEMA",
    "POLICY_SCHEMA",
    "PseudoLabelError",
    "PseudoLabelPolicy",
    "apply_review_decisions",
    "arbitrate_candidates",
    "build_pseudo_label_version",
    "calibrate_policy",
    "load_candidates",
    "load_holdout_protection",
    "load_policy",
    "normalize_candidates",
    "parse_policy",
    "record_review_decisions",
    "rollback_pseudo_label_version",
    "validate_pseudo_label_version",
    "write_policy",
]
