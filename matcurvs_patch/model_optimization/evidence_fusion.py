"""Governance gates for Evidence Fusion candidate datasets and evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import sha256_file
from matcurvs_patch.evidence_ranker import (
    EVIDENCE_FEATURE_NAMES,
    EVIDENCE_FEATURE_VERSION,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.dataset import load_governed_dataset


GOVERNED_CANDIDATE_GOVERNANCE_KEYS = (
    "dataset_id",
    "dataset_version",
    "dataset_digest",
    "sample_manifest_sha256",
    "holdout_lock_digest",
    "candidate_generator_version",
)
EVIDENCE_CANDIDATE_GENERATOR_VERSION = "evidence-candidate-collector-v2"
REPORTED_SPLITS = ("train", "val", "holdout")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _panel_aliases(item: Mapping[str, Any]) -> set[str]:
    aliases: set[str] = set()
    for key in ("sample_id", "source_id", "base_id", "image_id"):
        value = str(item.get(key) or "").strip()
        if value:
            aliases.add(value)
            if value.startswith("matcurvs_l1__"):
                aliases.add(value.removeprefix("matcurvs_l1__"))
    image_path = str(item.get("image_path") or "").strip()
    if image_path:
        aliases.add(Path(image_path).stem)
    return aliases


def _row_aliases(row: Mapping[str, Any]) -> set[str]:
    return _panel_aliases(row)


def _finite_feature_vector(features: Mapping[str, Any]) -> bool:
    for name in EVIDENCE_FEATURE_NAMES:
        if name not in features:
            return False
        try:
            value = float(features[name])
        except (TypeError, ValueError):
            return False
        if not math.isfinite(value):
            return False
    return True


def audit_evidence_candidate_payload(
    payload: Mapping[str, Any],
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    exclusions: Sequence[Mapping[str, Any]],
    expected_governance: Mapping[str, str],
    candidate_dataset_sha256: str | None = None,
) -> dict[str, Any]:
    """Audit candidate data without trusting its claimed split or labels.

    Split membership always comes from the governed dataset view. A legacy
    payload can be profiled for migration, but it is not eligible for model
    training or Holdout evaluation unless its identities, hashes and coverage
    are explicitly bound to the governed release.
    """

    blocking: set[str] = set()
    included_lookup: dict[str, tuple[str, Mapping[str, Any]]] = {}
    expected_by_split: dict[str, int] = {}
    expected_sample_ids_by_split: dict[str, set[str]] = defaultdict(set)
    for split in REPORTED_SPLITS:
        rows = list(rows_by_split.get(split) or [])
        expected_by_split[split] = len(rows)
        for row in rows:
            sample_id = str(row.get("sample_id") or "").strip()
            if sample_id:
                expected_sample_ids_by_split[split].add(sample_id)
            for alias in _row_aliases(row):
                included_lookup[alias] = (split, row)

    excluded_lookup: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for item in exclusions:
        split = str(item.get("split") or "")
        for alias in _panel_aliases(item):
            excluded_lookup[alias] = (split, item)

    panels = payload.get("panels")
    if not isinstance(panels, list):
        blocking.add("candidate_panel_list_invalid")
        panels = []
    if not isinstance(payload.get("schema_version"), str) or not payload.get(
        "schema_version"
    ):
        blocking.add("candidate_schema_version_missing")
    if payload.get("feature_version") != EVIDENCE_FEATURE_VERSION:
        blocking.add("candidate_feature_version_mismatch")

    governance = payload.get("governance")
    governance = governance if isinstance(governance, Mapping) else {}
    binding: dict[str, Any] = {}
    for key in GOVERNED_CANDIDATE_GOVERNANCE_KEYS:
        expected = str(expected_governance.get(key) or "")
        actual = str(governance.get(key) or "")
        binding[key] = {
            "expected": expected or None,
            "actual": actual or None,
            "matched": bool(expected and actual and expected == actual),
        }
        if not binding[key]["matched"]:
            blocking.add("candidate_governance_binding_missing_or_mismatch")

    explicit_omissions: dict[str, set[str]] = defaultdict(set)
    unknown_explicit_omissions = 0
    omission_items = governance.get("excluded_samples")
    if omission_items is None:
        omission_items = payload.get("excluded_samples")
    if isinstance(omission_items, list):
        for item in omission_items:
            if not isinstance(item, Mapping):
                blocking.add("candidate_exclusion_record_invalid")
                continue
            split = str(item.get("split") or "")
            sample_id = str(item.get("sample_id") or "")
            reason = str(item.get("reason") or "").strip()
            if split not in REPORTED_SPLITS or not sample_id or not reason:
                blocking.add("candidate_exclusion_record_invalid")
                continue
            if sample_id not in expected_sample_ids_by_split.get(split, set()):
                unknown_explicit_omissions += 1
                blocking.add("candidate_explicit_omission_unknown_sample")
                continue
            explicit_omissions[split].add(sample_id)

    matched_panels: Counter[str] = Counter()
    candidate_counts: Counter[str] = Counter()
    multi_candidate_panels: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    excluded_panels: Counter[str] = Counter()
    seen_aliases: set[str] = set()
    duplicate_panels = 0
    unmatched_panels = 0
    identity_missing_or_mismatch = 0
    hash_missing_or_mismatch = 0
    feature_contract_missing = 0
    split_claim_mismatch = 0
    selected_items: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []

    for panel in panels:
        if not isinstance(panel, Mapping):
            unmatched_panels += 1
            continue
        aliases = _panel_aliases(panel)
        matched_alias: str | None = None
        for alias in sorted(aliases):
            if alias in included_lookup or alias in excluded_lookup:
                matched_alias = alias
                break
        if matched_alias in included_lookup:
            if matched_alias in seen_aliases:
                duplicate_panels += 1
                continue
            seen_aliases.add(matched_alias)
            split, row = included_lookup[matched_alias]
            matched_panels[split] += 1
            candidates = panel.get("candidates")
            candidates = candidates if isinstance(candidates, list) else []
            candidate_counts[split] += len(candidates)
            status = str(panel.get("status") or "missing")
            status_counts[status] += 1
            if status == "ok" and len(candidates) >= 2:
                multi_candidate_panels[split] += 1

            governed_sample_id = str(row.get("sample_id") or "")
            if str(panel.get("sample_id") or "") != governed_sample_id:
                identity_missing_or_mismatch += 1
            claimed_split = str(panel.get("split") or "")
            if claimed_split and claimed_split != split:
                split_claim_mismatch += 1
            if not _panel_hash_is_bound(panel, row):
                hash_missing_or_mismatch += 1
            for candidate in candidates:
                features = candidate.get("features") if isinstance(candidate, Mapping) else None
                if not isinstance(features, Mapping) or not _finite_feature_vector(features):
                    feature_contract_missing += 1
            selected_items.append((split, panel, row))
        elif matched_alias in excluded_lookup:
            split, _ = excluded_lookup[matched_alias]
            excluded_panels[split] += 1
        else:
            unmatched_panels += 1

    if duplicate_panels:
        blocking.add("duplicate_candidate_panels")
    if unmatched_panels:
        blocking.add("unmatched_candidate_panels")
    if identity_missing_or_mismatch:
        blocking.add("candidate_sample_id_missing_or_mismatch")
    if split_claim_mismatch:
        blocking.add("candidate_split_claim_mismatch")
    if hash_missing_or_mismatch:
        blocking.add("candidate_panel_hash_binding_missing_or_mismatch")
    if feature_contract_missing:
        blocking.add("candidate_feature_contract_invalid")

    paper_splits: defaultdict[str, set[str]] = defaultdict(set)
    for split, _panel, row in selected_items:
        paper_id = str(row.get("paper_id") or "")
        if paper_id:
            paper_splits[paper_id].add(split)
    cross_split_papers = {
        paper_id: sorted(splits)
        for paper_id, splits in paper_splits.items()
        if len(splits) > 1
    }
    if cross_split_papers:
        blocking.add("cross_split_paper_leakage")

    coverage_by_split: dict[str, dict[str, int]] = {}
    for split in REPORTED_SPLITS:
        expected = expected_by_split.get(split, 0)
        matched = int(matched_panels.get(split, 0))
        omitted = len(explicit_omissions.get(split, set()))
        unaccounted = max(0, expected - matched - omitted)
        coverage_by_split[split] = {
            "expected_panels": int(expected),
            "matched_panels": matched,
            "explicitly_omitted_panels": int(omitted),
            "unaccounted_panels": int(unaccounted),
            "candidate_count": int(candidate_counts.get(split, 0)),
            "multi_candidate_panels": int(multi_candidate_panels.get(split, 0)),
        }
        if unaccounted:
            blocking.add("governed_panels_unaccounted")

    if matched_panels.get("train", 0) == 0 or matched_panels.get("val", 0) == 0:
        blocking.add("training_split_candidates_missing")
    if matched_panels.get("holdout", 0) == 0:
        blocking.add("holdout_candidates_missing")

    blocking_sorted = sorted(blocking)
    return {
        "schema_version": "mat-ai/evidence-fusion-governance-audit/v1",
        "candidate_dataset_sha256": candidate_dataset_sha256,
        "candidate_schema_version": payload.get("schema_version"),
        "feature_version": payload.get("feature_version"),
        "expected_feature_version": EVIDENCE_FEATURE_VERSION,
        "governance_binding": binding,
        "coverage_by_split": coverage_by_split,
        "source_panel_count": len(panels),
        "matched_panel_count": int(sum(matched_panels.values())),
        "usage_excluded_panel_count": int(sum(excluded_panels.values())),
        "unmatched_panel_count": int(unmatched_panels),
        "duplicate_panel_count": int(duplicate_panels),
        "status_counts": dict(sorted(status_counts.items())),
        "panel_identity_errors": int(identity_missing_or_mismatch),
        "panel_split_claim_mismatches": int(split_claim_mismatch),
        "panel_hash_errors": int(hash_missing_or_mismatch),
        "explicit_omission_unknown_sample_count": int(unknown_explicit_omissions),
        "candidate_feature_contract_errors": int(feature_contract_missing),
        "cross_split_paper_count": len(cross_split_papers),
        "blocking_findings": blocking_sorted,
        "eligible_for_training": not blocking_sorted,
        "eligible_for_holdout_evaluation": not blocking_sorted,
        "decision": "eligible_for_next_stage" if not blocking_sorted else "retain_baseline",
    }


def _panel_hash_is_bound(panel: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    """Return whether one candidate panel is explicitly bound to governed hashes."""
    image_sha256 = str(panel.get("image_sha256") or "")
    annotation_sha256 = str(panel.get("normalized_annotation_sha256") or "")
    return bool(
        image_sha256
        and annotation_sha256
        and image_sha256 == str(row.get("image_sha256") or "")
        and annotation_sha256 == str(row.get("normalized_annotation_sha256") or "")
    )


def audit_governed_evidence_candidates(
    dataset_dir: str | Path,
    candidates_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load the governed release and audit one candidate dataset artifact."""
    view = load_governed_dataset(
        dataset_dir,
        "evidence_fusion",
        splits=REPORTED_SPLITS,
    )
    candidate_path = Path(candidates_path)
    if not candidate_path.is_file():
        raise ModelOptimizationError(
            "evidence_candidate_dataset_missing",
            f"candidate dataset does not exist: {candidate_path}",
        )
    payload = json.loads(candidate_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ModelOptimizationError(
            "evidence_candidate_dataset_invalid",
            "candidate dataset root must be a JSON object",
        )
    audit = audit_evidence_candidate_payload(
        payload,
        {split: view.records(split) for split in REPORTED_SPLITS},
        exclusions=view.exclusions,
        expected_governance={
            "dataset_id": view.dataset_id,
            "dataset_version": view.dataset_version,
            "dataset_digest": view.dataset_digest,
            "sample_manifest_sha256": view.sample_manifest_sha256,
            "holdout_lock_digest": view.holdout_lock_digest,
            "candidate_generator_version": EVIDENCE_CANDIDATE_GENERATOR_VERSION,
        },
        candidate_dataset_sha256=sha256_file(candidate_path),
    )
    audit["candidate_dataset_path"] = str(candidate_path.resolve())
    return audit, payload, view.snapshot()


def build_evidence_fusion_availability_report(
    *,
    audit: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    command: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a protocol-valid report while refusing to invent holdout metrics."""
    split_counts = snapshot.get("included_sample_counts_by_split") or {}
    curve_counts = snapshot.get("included_curve_counts_by_split") or {}
    group_counts = snapshot.get("included_group_counts_by_split") or {}
    if not audit.get("eligible_for_holdout_evaluation"):
        findings = ", ".join(audit.get("blocking_findings") or [])
        reason = (
            "Evidence Fusion candidate data is not governance-bound for independent "
            "Holdout evaluation; production keeps the deterministic evidence rules. "
            f"Blocking findings: {findings}"
        )
        task: dict[str, Any] = {
            "status": "not_available",
            "reason": reason,
        }
    else:
        task = {
            "status": "not_evaluated",
            "reason": (
                "Candidate data passed governance binding; metric evaluation must be "
                "run by the governed ranker evaluator before promotion."
            ),
        }
    return {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": (
            "evidence-fusion-availability-"
            f"{snapshot.get('dataset_id')}-{snapshot.get('dataset_version')}-"
            f"holdout-{snapshot.get('sample_manifest_sha256', '')[:12]}"
        ),
        "dataset": {
            "id": str(snapshot.get("dataset_id") or ""),
            "version": str(snapshot.get("dataset_version") or ""),
            "split": "holdout",
            "locked": True,
            "tuning_allowed": False,
            "manifest_sha256": str(snapshot.get("sample_manifest_sha256") or ""),
            "dataset_digest": str(snapshot.get("dataset_digest") or ""),
            "usage_snapshot_digest": str(snapshot.get("snapshot_digest") or ""),
            "counts": {
                "panels": int(split_counts.get("holdout") or 0),
                "papers": int(group_counts.get("holdout") or 0),
                "curves": int(curve_counts.get("holdout") or 0),
            },
        },
        "settings": {
            "mode": "auto_k",
            "coordinate_space": "pixel",
            "scale": "native",
            "cache": "isolated",
            "seeds": [int(seed)],
            "code_commit": "working-tree",
        },
        "tasks": {
            "evidence_fusion": task,
        },
        "performance": {
            "gpu_integrity": "not_checked",
            "latency_ms": {
                "cold_p50": None,
                "cold_p95": None,
                "warm_p50": None,
                "warm_p95": None,
            },
            "latency_note": "No ranker inference was promoted or timed.",
        },
        "availability": {
            "eligible_for_training": bool(audit.get("eligible_for_training")),
            "eligible_for_holdout_evaluation": bool(
                audit.get("eligible_for_holdout_evaluation")
            ),
            "promotion_decision": str(audit.get("decision") or "retain_baseline"),
            "production_fallback": "deterministic_evidence_rules",
        },
        "provenance": {
            "command": command,
            "generated_at": utc_now_iso(),
            "candidate_dataset_audit": dict(audit),
        },
    }
