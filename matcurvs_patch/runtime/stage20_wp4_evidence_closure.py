"""Stage 20 WP4.3 evidence verification and WP3 handoff."""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.runtime.stage20_stage8_gate_closure import (
    run_stage20_wp3_audit,
)
from matcurvs_patch.runtime.stage20_wp4_rollback import (
    DEFAULT_OUTPUT_DIR_REL,
    VERIFICATION_NAME,
    _canonical_digest,
    _read_json,
    _safe_project_relative,
    _sha256_file,
    run_stage20_wp4_audit,
)


EVIDENCE_CLOSURE_SCHEMA = "mat-ai/stage20-wp4-evidence-closure/v1"
DEFAULT_WP3_OUTPUT_REL = Path(
    "docs/release/stage20/wp4_rollback/wp3_stage8_gate_closure"
)


class Stage20WP4EvidenceClosureError(RuntimeError):
    """Raised when WP4.3 evidence closure cannot be produced safely."""


def validate_wp4_verification_digest(report: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the immutable digest written by WP4 evidence validation."""
    declared = str(report.get("verification_digest") or "")
    core = dict(report)
    core.pop("verification_digest", None)
    actual = _canonical_digest(core)
    return {
        "present": bool(declared),
        "matches": bool(declared and declared == actual),
        "declared": declared or None,
        "actual": actual,
    }


def run_stage20_wp4_evidence_closure(
    project_root: str | Path,
    *,
    execution_report: str | Path,
    isolation_manifest: str | Path,
    current_release_manifest: str | Path | None = None,
    previous_stable_manifest: str | Path | None = None,
    output_dir: str | Path | None = None,
    run_wp3: bool = False,
    wp3_output_dir: str | Path | None = None,
    independent_holdout_manifest: str | Path | None = None,
    independent_holdout_report: str | Path | None = None,
) -> dict[str, Any]:
    """Validate raw WP4 evidence and optionally hand the result to WP3."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP4EvidenceClosureError("project_root_missing")
    if output_dir is None:
        destination = root / DEFAULT_OUTPUT_DIR_REL / "evidence_closure"
    else:
        raw_destination = Path(output_dir).expanduser()
        destination = (
            raw_destination.resolve()
            if raw_destination.is_absolute()
            else (root / raw_destination).resolve()
        )
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise Stage20WP4EvidenceClosureError("output_outside_project_root") from exc

    audit = run_stage20_wp4_audit(
        root,
        output_dir=destination,
        overwrite=False,
        current_release_manifest=current_release_manifest,
        previous_stable_manifest=previous_stable_manifest,
        isolation_manifest=isolation_manifest,
        execution_report=execution_report,
    )
    verified = bool(audit.get("actual_rollback_verified") is True)
    verification_path = destination / VERIFICATION_NAME
    verification_check: dict[str, Any] = {
        "path": None,
        "exists": verification_path.is_file(),
        "sha256": None,
        "digest": None,
        "valid": False,
    }
    wp3_report: dict[str, Any] | None = None
    blockers = list(audit.get("blocking_findings") or [])
    if verified and verification_path.is_file():
        verification_payload, error = _read_json(verification_path)
        digest = (
            validate_wp4_verification_digest(verification_payload)
            if isinstance(verification_payload, Mapping)
            else {"present": False, "matches": False}
        )
        verification_check.update(
            {
                "path": _safe_project_relative(root, verification_path),
                "sha256": _sha256_file(verification_path),
                "digest": digest,
                "valid": bool(
                    isinstance(verification_payload, Mapping)
                    and digest.get("matches")
                    and verification_payload.get("actual_rollback_verified") is True
                    and verification_payload.get("fixture_only") is False
                ),
                "load_error": error,
            }
        )
        if not verification_check["valid"]:
            verified = False
            blockers.append("verification_digest_invalid")

    if verified and run_wp3:
        if wp3_output_dir is None:
            wp3_destination = root / DEFAULT_WP3_OUTPUT_REL
        else:
            raw_wp3_destination = Path(wp3_output_dir).expanduser()
            wp3_destination = (
                raw_wp3_destination.resolve()
                if raw_wp3_destination.is_absolute()
                else (root / raw_wp3_destination).resolve()
            )
        try:
            wp3_destination.relative_to(root)
        except ValueError as exc:
            raise Stage20WP4EvidenceClosureError("wp3_output_outside_project_root") from exc
        report_rel = _safe_project_relative(root, verification_path)
        if report_rel is None:
            raise Stage20WP4EvidenceClosureError("verification_report_outside_project_root")
        wp3_report = run_stage20_wp3_audit(
            root,
            output_dir=wp3_destination,
            overwrite=False,
            independent_holdout_manifest=independent_holdout_manifest,
            independent_holdout_report=independent_holdout_report,
            wp4_rollback_report=report_rel,
        )

    return {
        "schema_version": EVIDENCE_CLOSURE_SCHEMA,
        "status": (
            "wp4_evidence_verified"
            if verified and not wp3_report
            else "wp4_evidence_verified_and_wp3_audited"
            if verified and wp3_report
            else "wp4_evidence_blocked"
        ),
        "ok": True,
        "wp4_verified": verified,
        "release_ready": False,
        "production_state_modified": False,
        "verification": verification_check,
        "wp4_audit_outputs": audit.get("outputs"),
        "wp3_audited": wp3_report is not None,
        "wp3_status": wp3_report.get("status") if wp3_report else None,
        "wp3_release_ready": wp3_report.get("release_ready") if wp3_report else None,
        "wp3_outputs": wp3_report.get("outputs") if wp3_report else None,
        "blockers": list(dict.fromkeys(blockers)),
    }


__all__ = [
    "DEFAULT_WP3_OUTPUT_REL",
    "EVIDENCE_CLOSURE_SCHEMA",
    "Stage20WP4EvidenceClosureError",
    "run_stage20_wp4_evidence_closure",
    "validate_wp4_verification_digest",
]
