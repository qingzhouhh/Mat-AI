"""Versioned pseudo-label build, review, validation, and rollback workflow."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
import tempfile
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    iter_jsonl,
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.pseudolabels.arbitration import arbitrate_candidates
from matcurvs_patch.pseudolabels.candidates import (
    candidate_id_from_row,
    load_candidates,
)
from matcurvs_patch.pseudolabels.contracts import (
    ALLOWED_DECISION_STATUS,
    ALLOWED_GRADES,
    ALLOWED_REVIEW_DECISIONS,
    CANDIDATE_SCHEMA,
    DECISION_SCHEMA,
    EFFECTIVE_DECISION_SCHEMA,
    PSEUDO_WORKFLOW_VERSION,
    REGISTRY_SCHEMA,
    REVIEW_EVENT_SCHEMA,
    TRAINING_EXPORT_SCHEMA,
    VERSION_MANIFEST_SCHEMA,
    VALIDATION_REPORT_SCHEMA,
    PseudoLabelError,
    created_at_or_now,
    normalize_split,
    normalize_task,
    validate_version_id,
)
from matcurvs_patch.pseudolabels.policy import (
    PseudoLabelPolicy,
    parse_policy,
    write_policy,
)


ARTIFACT_FILES = {
    "policy": "policy.json",
    "holdout_snapshot": "holdout_lock_snapshot.json",
    "candidate_manifest": "candidate_manifest.jsonl",
    "decision_manifest": "decision_manifest.jsonl",
    "summary": "summary.json",
    "queue_auto_accepted": "queues/auto_accepted.jsonl",
    "queue_review": "queues/review_queue.jsonl",
    "queue_rejected": "queues/rejected.jsonl",
    "queue_abstained": "queues/abstained.jsonl",
}
DERIVED_FILES = {
    "review_audit": "review_decisions.jsonl",
    "effective_manifest": "effective_manifest.jsonl",
    "training_export": "training_export.jsonl",
    "review_summary": "review_summary.json",
}
REGISTRY_FILENAME = "registry.json"


def _holdout_rows_from_payload(payload: Any) -> tuple[set[str], set[str]]:
    samples: set[str] = set()
    groups: set[str] = set()
    rows: list[Any]
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, Mapping):
        locked_samples = payload.get("locked_sample_ids")
        locked_groups = payload.get("locked_group_ids")
        if isinstance(locked_samples, list) or isinstance(locked_groups, list):
            samples.update(str(item) for item in (locked_samples or []) if str(item))
            groups.update(str(item) for item in (locked_groups or []) if str(item))
        split_samples = payload.get("sample_ids_by_split")
        split_groups = payload.get("group_ids_by_split")
        if isinstance(split_samples, Mapping) and isinstance(split_samples.get("holdout"), list):
            samples.update(str(item) for item in split_samples["holdout"] if str(item))
        if isinstance(split_groups, Mapping) and isinstance(split_groups.get("holdout"), list):
            groups.update(str(item) for item in split_groups["holdout"] if str(item))
        if "sample_id" in payload or "split" in payload:
            rows = [payload]
        else:
            rows = []
    else:
        rows = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if normalize_split(row.get("split")) != "holdout":
            continue
        for key in ("sample_id", "image_id", "base_id"):
            if row.get(key):
                samples.add(str(row[key]))
        for key in ("group_id", "paper_id", "base_id"):
            if row.get(key):
                groups.add(str(row[key]))
    return samples, groups


def load_holdout_protection(
    paths: Sequence[str | Path],
) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    samples: set[str] = set()
    groups: set[str] = set()
    sources: list[dict[str, Any]] = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"holdout protection source not found: {path}")
        file_sha256 = sha256_file(path)
        if path.suffix.lower() == ".jsonl":
            rows = list(iter_jsonl(path))
            sample_ids, group_ids = _holdout_rows_from_payload(rows)
        else:
            payload = read_json(path)
            if isinstance(payload, Mapping) and payload.get("lock_digest") is not None:
                lock_core = {
                    key: value
                    for key, value in payload.items()
                    if key != "lock_digest"
                }
                if payload.get("lock_digest") != stable_sha256(lock_core):
                    raise PseudoLabelError(
                        "holdout_lock_digest_mismatch",
                        f"holdout lock digest differs from contents: {path}",
                    )
            sample_ids, group_ids = _holdout_rows_from_payload(payload)
        samples.update(sample_ids)
        groups.update(group_ids)
        sources.append({
            "path": str(path),
            "sha256": file_sha256,
            "sample_ids": len(sample_ids),
            "group_ids": len(group_ids),
        })
    return samples, groups, sources


def _registry_path(root: Path) -> Path:
    return root / REGISTRY_FILENAME


def _load_registry(root: Path) -> dict[str, Any]:
    path = _registry_path(root)
    if not path.is_file():
        return {
            "schema_version": REGISTRY_SCHEMA,
            "workflow_version": PSEUDO_WORKFLOW_VERSION,
            "active_version": None,
            "versions": [],
            "history": [],
        }
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise PseudoLabelError("registry_invalid", "registry.json must be an object")
    if payload.get("schema_version") != REGISTRY_SCHEMA:
        raise PseudoLabelError(
            "registry_schema_mismatch",
            f"registry schema must be {REGISTRY_SCHEMA}",
        )
    return dict(payload)


def _write_registry(root: Path, registry: Mapping[str, Any]) -> None:
    write_json(_registry_path(root), dict(registry))


def _next_version_id(root: Path, registry: Mapping[str, Any]) -> str:
    existing = {
        str(item.get("version_id") or "")
        for item in registry.get("versions") or []
        if isinstance(item, Mapping)
    }
    versions_dir = root / "versions"
    if versions_dir.is_dir():
        existing.update(path.name for path in versions_dir.iterdir() if path.is_dir())
    number = 1
    while f"pseudo_v{number:04d}" in existing:
        number += 1
    return f"pseudo_v{number:04d}"


def _version_dir(root: Path, version_id: str) -> Path:
    return root / "versions" / validate_version_id(version_id)


def _queue_index(decision: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "decision_id": decision["decision_id"],
        "sample_id": decision["sample_id"],
        "paper_id": decision.get("paper_id"),
        "group_id": decision.get("group_id"),
        "task": decision["task"],
        "grade": decision["grade"],
        "status": decision["status"],
        "selected_candidate_id": decision.get("selected_candidate_id"),
        "proposed_candidate_id": decision.get("proposed_candidate_id"),
        "decision_score": decision.get("decision_score"),
        "reasons": list(decision.get("reasons") or []),
        "conflicts": list(decision.get("conflicts") or []),
    }


def _build_queues(decisions: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    queues = {
        "auto_accepted": [],
        "review_queue": [],
        "rejected": [],
        "abstained": [],
    }
    for decision in decisions:
        row = _queue_index(decision)
        status = str(decision.get("status") or "")
        if status == "auto_accepted":
            queues["auto_accepted"].append(row)
        elif status == "needs_review":
            queues["review_queue"].append(row)
        elif status == "abstained":
            queues["abstained"].append(row)
        else:
            queues["rejected"].append(row)
    return queues


def _decision_summary(
    decisions: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    *,
    version_id: str,
    policy: PseudoLabelPolicy,
) -> dict[str, Any]:
    grades = Counter(str(row.get("grade") or "") for row in decisions)
    statuses = Counter(str(row.get("status") or "") for row in decisions)
    tasks = Counter(str(row.get("task") or "") for row in decisions)
    conflicts = Counter(
        str(conflict.get("type") or "unknown")
        for decision in decisions
        for conflict in (decision.get("conflicts") or [])
        if isinstance(conflict, Mapping)
    )
    return {
        "schema_version": "mat-ai/pseudo-label-summary/v1",
        "version_id": version_id,
        "workflow_version": PSEUDO_WORKFLOW_VERSION,
        "policy_id": policy.policy_id,
        "policy_mode": policy.mode,
        "candidate_count": len(candidates),
        "decision_count": len(decisions),
        "grade_counts": dict(sorted(grades.items())),
        "status_counts": dict(sorted(statuses.items())),
        "task_counts": dict(sorted(tasks.items())),
        "conflict_counts": dict(sorted(conflicts.items())),
        "auto_accept_enabled": policy.mode == "calibrated",
    }


def _review_event_from_row(
    row: Mapping[str, Any],
    *,
    decisions_by_id: Mapping[str, Mapping[str, Any]],
    decisions_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    decision_id = str(row.get("decision_id") or "").strip()
    if not decision_id:
        sample_id = str(row.get("sample_id") or "").strip()
        try:
            task = normalize_task(row.get("task"))
        except PseudoLabelError as exc:
            raise PseudoLabelError(
                "review_key_invalid",
                f"review event requires decision_id or a valid sample_id/task: {exc}",
            ) from exc
        if not sample_id:
            raise PseudoLabelError(
                "review_key_missing",
                "review event requires decision_id or sample_id plus task",
            )
        decision = decisions_by_key.get((sample_id, task))
        if decision is None:
            raise PseudoLabelError(
                "review_decision_not_found",
                f"no decision for {sample_id}/{task}",
            )
        decision_id = str(decision["decision_id"])
    decision = decisions_by_id.get(decision_id)
    if decision is None:
        raise PseudoLabelError(
            "review_decision_not_found",
            f"decision not found: {decision_id}",
        )
    if row.get("sample_id") and str(row["sample_id"]) != str(decision["sample_id"]):
        raise PseudoLabelError(
            "review_sample_mismatch",
            "review event sample_id does not match the decision",
        )
    if row.get("task") and normalize_task(row["task"]) != decision["task"]:
        raise PseudoLabelError(
            "review_task_mismatch",
            "review event task does not match the decision",
        )

    action = str(row.get("decision") or "").strip().lower()
    if action not in ALLOWED_REVIEW_DECISIONS:
        raise PseudoLabelError(
            "review_action_invalid",
            "decision must be accept, reject, request_changes, or abstain",
        )
    reviewer = str(row.get("reviewer") or "").strip()
    if not reviewer:
        raise PseudoLabelError(
            "review_reviewer_missing",
            "reviewer is required",
        )
    if decision["split"] != "train" or decision["grade"] == "C":
        raise PseudoLabelError(
            "decision_not_reviewable",
            "only train decisions graded A or B can be reviewed",
        )

    candidate_id_value = row.get("candidate_id")
    candidate_id = str(candidate_id_value).strip() if candidate_id_value else None
    score_by_id = {
        str(item.get("candidate_id")): item
        for item in decision.get("candidate_scores") or []
        if isinstance(item, Mapping)
    }
    if action == "accept":
        if decision["grade"] != "B" or decision["status"] != "needs_review":
            raise PseudoLabelError(
                "review_accept_requires_review_item",
                "accept is valid only for a B-grade needs_review decision",
            )
        candidate_id = candidate_id or str(decision.get("proposed_candidate_id") or "")
        candidate_score = score_by_id.get(candidate_id)
        if not candidate_id or candidate_score is None:
            raise PseudoLabelError(
                "review_candidate_not_found",
                "accepted candidate is not part of the decision",
            )
        if not candidate_score.get("selectable", False):
            raise PseudoLabelError(
                "review_candidate_hard_failed",
                "a candidate with hard failures cannot be accepted",
            )
    elif candidate_id and candidate_id not in score_by_id:
        raise PseudoLabelError(
            "review_candidate_not_found",
            "referenced candidate is not part of the decision",
        )

    notes = str(row.get("notes") or "").strip()
    if len(notes) > 4000:
        raise PseudoLabelError(
            "review_notes_too_long",
            "review notes must be at most 4000 characters",
        )
    core = {
        "schema_version": REVIEW_EVENT_SCHEMA,
        "decision_id": decision_id,
        "sample_id": decision["sample_id"],
        "task": decision["task"],
        "decision": action,
        "candidate_id": candidate_id,
        "reviewer": reviewer,
        "notes": notes,
    }
    event_id = f"rev_{stable_sha256(core)[:24]}"
    return {
        **core,
        "event_id": event_id,
        "created_at": created_at_or_now(
            str(row.get("created_at")) if row.get("created_at") else None
        ),
    }


def _effective_state(
    *,
    version_id: str,
    decisions: Sequence[Mapping[str, Any]],
    candidates_by_id: Mapping[str, Mapping[str, Any]],
    review_events: Sequence[Mapping[str, Any]],
    policy_sha256: str,
    candidate_manifest_sha256: str,
    decision_manifest_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    latest_event: dict[str, Mapping[str, Any]] = {}
    for event in review_events:
        latest_event[str(event["decision_id"])] = event
    effective: list[dict[str, Any]] = []
    export_rows: list[dict[str, Any]] = []
    for decision in decisions:
        status = str(decision["status"])
        grade = str(decision["grade"])
        candidate_id = decision.get("selected_candidate_id")
        review_event = latest_event.get(str(decision["decision_id"]))
        if review_event is not None:
            action = str(review_event["decision"])
            if action == "accept":
                status = "human_approved"
                candidate_id = review_event.get("candidate_id")
            elif action == "reject":
                status = "rejected"
                grade = "C"
                candidate_id = None
            elif action == "request_changes":
                status = "needs_review"
                grade = "B" if grade == "A" else grade
                candidate_id = None
            elif action == "abstain":
                status = "abstained"
                grade = "C"
                candidate_id = None
        training_eligible = bool(
            status in {"auto_accepted", "human_approved"}
            and decision.get("split") == "train"
            and candidate_id
        )
        row = {
            "schema_version": EFFECTIVE_DECISION_SCHEMA,
            "version_id": version_id,
            "decision_id": decision["decision_id"],
            "sample_id": decision["sample_id"],
            "paper_id": decision.get("paper_id"),
            "group_id": decision.get("group_id"),
            "split": decision.get("split"),
            "task": decision["task"],
            "arbitration_grade": decision["grade"],
            "arbitration_status": decision["status"],
            "effective_grade": grade,
            "effective_status": status,
            "proposed_candidate_id": decision.get("proposed_candidate_id"),
            "effective_candidate_id": candidate_id,
            "training_eligible": training_eligible,
            "reasons": list(decision.get("reasons") or []),
            "conflicts": list(decision.get("conflicts") or []),
            "review_event_id": review_event.get("event_id") if review_event else None,
            "reviewer": review_event.get("reviewer") if review_event else None,
            "review_action": review_event.get("decision") if review_event else None,
        }
        effective.append(row)
        if training_eligible:
            candidate = candidates_by_id.get(str(candidate_id))
            if candidate is not None:
                export_rows.append({
                    "schema_version": TRAINING_EXPORT_SCHEMA,
                    "version_id": version_id,
                    "decision_id": decision["decision_id"],
                    "sample_id": decision["sample_id"],
                    "paper_id": decision.get("paper_id"),
                    "group_id": decision.get("group_id"),
                    "split": "train",
                    "task": decision["task"],
                    "quality_grade": grade,
                    "review_status": status,
                    "label_origin": (
                        "human_review" if status == "human_approved" else "pseudo_auto"
                    ),
                    "selected_candidate_id": candidate["candidate_id"],
                    "source_model": candidate["source_model"],
                    "model_version": candidate["model_version"],
                    "weight_sha256": candidate.get("weight_sha256"),
                    "prediction": candidate.get("prediction") or {},
                    "evidence": candidate.get("evidence") or {},
                    "confidence": candidate.get("confidence"),
                    "policy_id": decision["provenance"]["policy_id"],
                    "policy_sha256": policy_sha256,
                    "candidate_manifest_sha256": candidate_manifest_sha256,
                    "decision_manifest_sha256": decision_manifest_sha256,
                })
    summary = {
        "schema_version": "mat-ai/pseudo-label-review-summary/v1",
        "version_id": version_id,
        "decision_count": len(decisions),
        "review_event_count": len(review_events),
        "effective_grade_counts": dict(sorted(Counter(
            str(row["effective_grade"]) for row in effective
        ).items())),
        "effective_status_counts": dict(sorted(Counter(
            str(row["effective_status"]) for row in effective
        ).items())),
        "training_eligible_count": len(export_rows),
        "last_review_event_id": (
            review_events[-1].get("event_id") if review_events else None
        ),
        "decision_hashes": {
            "effective_manifest_sha256": stable_sha256(effective),
            "training_export_sha256": stable_sha256(export_rows),
            "review_audit_sha256": stable_sha256(list(review_events)),
        },
    }
    return effective, export_rows, summary


def _write_review_state(
    version_dir: Path,
    *,
    version_id: str,
    decisions: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    policy_sha256: str,
    candidate_manifest_sha256: str,
    decision_manifest_sha256: str,
) -> dict[str, Any]:
    audit_path = version_dir / DERIVED_FILES["review_audit"]
    review_events = read_jsonl(audit_path) if audit_path.is_file() else []
    candidates_by_id = {
        str(candidate["candidate_id"]): candidate for candidate in candidates
    }
    effective, export_rows, summary = _effective_state(
        version_id=version_id,
        decisions=decisions,
        candidates_by_id=candidates_by_id,
        review_events=review_events,
        policy_sha256=policy_sha256,
        candidate_manifest_sha256=candidate_manifest_sha256,
        decision_manifest_sha256=decision_manifest_sha256,
    )
    write_jsonl(version_dir / DERIVED_FILES["effective_manifest"], effective)
    write_jsonl(version_dir / DERIVED_FILES["training_export"], export_rows)
    summary["file_sha256"] = {
        "effective_manifest": sha256_file(version_dir / DERIVED_FILES["effective_manifest"]),
        "training_export": sha256_file(version_dir / DERIVED_FILES["training_export"]),
        "review_audit": sha256_file(audit_path) if audit_path.is_file() else stable_sha256([]),
    }
    write_json(version_dir / DERIVED_FILES["review_summary"], summary)
    return summary


def build_pseudo_label_version(
    root: str | Path,
    candidate_paths: Sequence[str | Path],
    policy: PseudoLabelPolicy,
    *,
    version_id: str | None = None,
    holdout_paths: Sequence[str | Path] = (),
    activate: bool = True,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build an immutable pseudo-label version and register its active pointer."""
    if not isinstance(policy, PseudoLabelPolicy):
        raise PseudoLabelError(
            "invalid_policy",
            "policy must be a PseudoLabelPolicy",
        )
    root_path = Path(root).expanduser().resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    registry = _load_registry(root_path)
    selected_version = (
        validate_version_id(version_id)
        if version_id
        else _next_version_id(root_path, registry)
    )
    versions_dir = root_path / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    final_dir = versions_dir / selected_version
    if final_dir.exists():
        raise PseudoLabelError(
            "version_already_exists",
            f"pseudo-label version already exists: {selected_version}",
        )

    holdout_samples, holdout_groups, holdout_sources = load_holdout_protection(
        holdout_paths
    )
    if not holdout_samples and not holdout_groups:
        raise PseudoLabelError(
            "holdout_lock_required",
            "a non-empty locked holdout sample or group set is required before building pseudo-labels",
        )
    candidates, candidate_meta = load_candidates(candidate_paths)
    timestamp = created_at_or_now(created_at)

    with tempfile.TemporaryDirectory(
        prefix=f".{selected_version}.",
        dir=versions_dir,
    ) as temporary_name:
        building_dir = Path(temporary_name)
        policy_path = building_dir / ARTIFACT_FILES["policy"]
        write_policy(policy_path, policy)
        policy_sha256 = sha256_file(policy_path)

        holdout_core = {
            "schema_version": "mat-ai/pseudo-label-holdout-snapshot/v1",
            "sample_ids": sorted(holdout_samples),
            "group_ids": sorted(holdout_groups),
            "sources": holdout_sources,
        }
        holdout_snapshot = {
            **holdout_core,
            "snapshot_digest": stable_sha256(holdout_core),
        }
        holdout_path = building_dir / ARTIFACT_FILES["holdout_snapshot"]
        write_json(holdout_path, holdout_snapshot)
        holdout_sha256 = sha256_file(holdout_path)

        candidate_path = building_dir / ARTIFACT_FILES["candidate_manifest"]
        write_jsonl(candidate_path, candidates)
        candidate_sha256 = sha256_file(candidate_path)

        decisions = arbitrate_candidates(
            candidates,
            policy,
            holdout_sample_ids=holdout_samples,
            holdout_group_ids=holdout_groups,
            policy_sha256=policy_sha256,
            candidate_manifest_sha256=candidate_sha256,
            version_id=selected_version,
        )
        decision_path = building_dir / ARTIFACT_FILES["decision_manifest"]
        write_jsonl(decision_path, decisions)
        decision_sha256 = sha256_file(decision_path)

        queue_rows = _build_queues(decisions)
        queue_paths = {
            "auto_accepted": ARTIFACT_FILES["queue_auto_accepted"],
            "review_queue": ARTIFACT_FILES["queue_review"],
            "rejected": ARTIFACT_FILES["queue_rejected"],
            "abstained": ARTIFACT_FILES["queue_abstained"],
        }
        queue_hashes: dict[str, str] = {}
        for queue_name, relative_path in queue_paths.items():
            path = building_dir / relative_path
            write_jsonl(path, queue_rows[queue_name])
            queue_hashes[queue_name] = sha256_file(path)

        summary = _decision_summary(
            decisions,
            candidates,
            version_id=selected_version,
            policy=policy,
        )
        summary_path = building_dir / ARTIFACT_FILES["summary"]
        write_json(summary_path, summary)
        summary_sha256 = sha256_file(summary_path)

        audit_path = building_dir / DERIVED_FILES["review_audit"]
        write_jsonl(audit_path, [])
        review_summary = _write_review_state(
            building_dir,
            version_id=selected_version,
            decisions=decisions,
            candidates=candidates,
            policy_sha256=policy_sha256,
            candidate_manifest_sha256=candidate_sha256,
            decision_manifest_sha256=decision_sha256,
        )

        digest_components = {
            "schema_version": VERSION_MANIFEST_SCHEMA,
            "workflow_version": PSEUDO_WORKFLOW_VERSION,
            "version_id": selected_version,
            "policy_sha256": policy_sha256,
            "holdout_snapshot_sha256": holdout_sha256,
            "candidate_manifest_sha256": candidate_sha256,
            "decision_manifest_sha256": decision_sha256,
            "summary_sha256": summary_sha256,
            "queue_sha256": dict(sorted(queue_hashes.items())),
            "candidate_stats": {
                "raw_records": candidate_meta["raw_records"],
                "unique_candidates": candidate_meta["unique_candidates"],
                "duplicate_records_merged": candidate_meta["duplicate_records_merged"],
            },
        }
        base_digest = stable_sha256(digest_components)
        manifest = {
            "schema_version": VERSION_MANIFEST_SCHEMA,
            "workflow_version": PSEUDO_WORKFLOW_VERSION,
            "version_id": selected_version,
            "created_at": timestamp,
            "policy_id": policy.policy_id,
            "policy_mode": policy.mode,
            "digest_components": digest_components,
            "base_digest": base_digest,
            "artifacts": {
                "policy": {
                    "path": ARTIFACT_FILES["policy"],
                    "sha256": policy_sha256,
                },
                "holdout_snapshot": {
                    "path": ARTIFACT_FILES["holdout_snapshot"],
                    "sha256": holdout_sha256,
                },
                "candidate_manifest": {
                    "path": ARTIFACT_FILES["candidate_manifest"],
                    "sha256": candidate_sha256,
                },
                "decision_manifest": {
                    "path": ARTIFACT_FILES["decision_manifest"],
                    "sha256": decision_sha256,
                },
                "summary": {
                    "path": ARTIFACT_FILES["summary"],
                    "sha256": summary_sha256,
                },
                "queues": {
                    name: {"path": path, "sha256": queue_hashes[name]}
                    for name, path in sorted(queue_paths.items())
                },
            },
            "derived_files": DERIVED_FILES,
        }
        write_json(building_dir / "version_manifest.json", manifest)
        building_dir.replace(final_dir)

    previous_active = registry.get("active_version")
    registry_entry = {
        "version_id": selected_version,
        "created_at": timestamp,
        "policy_id": policy.policy_id,
        "policy_mode": policy.mode,
        "candidate_count": len(candidates),
        "decision_count": len(decisions),
        "base_digest": base_digest,
    }
    versions = [
        item for item in registry.get("versions") or []
        if not isinstance(item, Mapping) or item.get("version_id") != selected_version
    ]
    versions.append(registry_entry)
    history = list(registry.get("history") or [])
    if activate:
        history.append({
            "action": "build",
            "version_id": selected_version,
            "from_version": previous_active,
            "to_version": selected_version,
            "created_at": timestamp,
            "reason": "initial_build" if previous_active is None else "activate_build",
        })
    registry.update({
        "schema_version": REGISTRY_SCHEMA,
        "workflow_version": PSEUDO_WORKFLOW_VERSION,
        "active_version": selected_version if activate else previous_active,
        "versions": versions,
        "history": history,
    })
    _write_registry(root_path, registry)
    return {
        "ok": True,
        "root": str(root_path),
        "version_id": selected_version,
        "version_dir": str(final_dir),
        "base_digest": base_digest,
        "policy_id": policy.policy_id,
        "policy_mode": policy.mode,
        "candidate_count": len(candidates),
        "decision_count": len(decisions),
        "grade_counts": summary["grade_counts"],
        "status_counts": summary["status_counts"],
        "training_eligible_count": review_summary["training_eligible_count"],
        "active": bool(activate),
    }


def _load_version_artifacts(version_dir: Path) -> dict[str, Any]:
    manifest = read_json(version_dir / "version_manifest.json")
    policy = parse_policy(read_json(version_dir / ARTIFACT_FILES["policy"]))
    candidates = read_jsonl(version_dir / ARTIFACT_FILES["candidate_manifest"])
    decisions = read_jsonl(version_dir / ARTIFACT_FILES["decision_manifest"])
    return {
        "manifest": manifest,
        "policy": policy,
        "candidates": candidates,
        "decisions": decisions,
    }


def _validate_review_events(
    events: Sequence[Mapping[str, Any]],
    *,
    decisions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    decisions_by_id = {
        str(decision["decision_id"]): decision
        for decision in decisions
        if decision.get("decision_id")
    }
    decisions_by_key = {
        (str(decision["sample_id"]), str(decision["task"])): decision
        for decision in decisions
        if decision.get("sample_id") and decision.get("task")
    }
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, event in enumerate(events, start=1):
        if not isinstance(event, Mapping):
            raise PseudoLabelError(
                "review_event_not_object",
                f"review event {index} is not an object",
            )
        if event.get("schema_version") != REVIEW_EVENT_SCHEMA:
            raise PseudoLabelError(
                "review_event_schema_mismatch",
                f"review event {index} has an invalid schema_version",
            )
        if not str(event.get("event_id") or "").strip():
            raise PseudoLabelError(
                "review_event_id_missing",
                f"review event {index} is missing event_id",
            )
        if not str(event.get("created_at") or "").strip():
            raise PseudoLabelError(
                "review_event_created_at_missing",
                f"review event {index} is missing created_at",
            )
        normalized = _review_event_from_row(
            event,
            decisions_by_id=decisions_by_id,
            decisions_by_key=decisions_by_key,
        )
        event_id = str(event.get("event_id") or normalized["event_id"])
        if event_id != normalized["event_id"]:
            raise PseudoLabelError(
                "review_event_id_mismatch",
                f"review event {index} has a non-deterministic event_id",
            )
        if event_id in seen_ids:
            raise PseudoLabelError(
                "review_event_duplicate",
                f"duplicate review event ID: {event_id}",
            )
        seen_ids.add(event_id)
        normalized["created_at"] = str(
            event.get("created_at") or normalized["created_at"]
        )
        validated.append(normalized)
    return validated


def record_review_decisions(
    root: str | Path,
    version_id: str,
    review_rows: Sequence[Mapping[str, Any]],
    *,
    require_active: bool = True,
) -> dict[str, Any]:
    """Append validated human review events and rebuild derived training exports."""
    root_path = Path(root).expanduser().resolve()
    validation = validate_pseudo_label_version(
        root_path,
        version_id=version_id,
        require_active=require_active,
    )
    if not validation["ok"]:
        raise PseudoLabelError(
            "version_validation_failed",
            f"cannot review invalid version {version_id}",
        )
    registry = _load_registry(root_path)
    if require_active and registry.get("active_version") != version_id:
        raise PseudoLabelError(
            "version_not_active",
            f"version {version_id} is not the active version",
        )
    version_dir = _version_dir(root_path, version_id)
    artifacts = _load_version_artifacts(version_dir)
    decisions = artifacts["decisions"]
    decisions_by_id = {
        str(decision["decision_id"]): decision for decision in decisions
    }
    decisions_by_key = {
        (str(decision["sample_id"]), str(decision["task"])): decision
        for decision in decisions
    }
    audit_path = version_dir / DERIVED_FILES["review_audit"]
    existing = read_jsonl(audit_path) if audit_path.is_file() else []
    events = _validate_review_events(existing, decisions=decisions)
    existing_ids = {str(event["event_id"]) for event in events}
    added = 0
    skipped = 0
    for row in review_rows:
        if not isinstance(row, Mapping):
            raise PseudoLabelError(
                "review_event_not_object",
                "review row must be an object",
            )
        event = _review_event_from_row(
            row,
            decisions_by_id=decisions_by_id,
            decisions_by_key=decisions_by_key,
        )
        if event["event_id"] in existing_ids:
            skipped += 1
            continue
        existing_ids.add(event["event_id"])
        events.append(event)
        added += 1
    write_jsonl(audit_path, events)
    manifest = artifacts["manifest"]
    summary = _write_review_state(
        version_dir,
        version_id=version_id,
        decisions=decisions,
        candidates=artifacts["candidates"],
        policy_sha256=manifest["artifacts"]["policy"]["sha256"],
        candidate_manifest_sha256=manifest["artifacts"]["candidate_manifest"]["sha256"],
        decision_manifest_sha256=manifest["artifacts"]["decision_manifest"]["sha256"],
    )
    return {
        "ok": True,
        "version_id": version_id,
        "added_events": added,
        "skipped_duplicate_events": skipped,
        "training_eligible_count": summary["training_eligible_count"],
        "effective_status_counts": summary["effective_status_counts"],
        "review_summary": str(version_dir / DERIVED_FILES["review_summary"]),
    }


def apply_review_decisions(version_dir: str | Path) -> dict[str, Any]:
    """Rebuild effective decisions and training export from the review audit."""
    directory = Path(version_dir).expanduser().resolve()
    artifacts = _load_version_artifacts(directory)
    manifest = artifacts["manifest"]
    audit_path = directory / DERIVED_FILES["review_audit"]
    raw_events = read_jsonl(audit_path) if audit_path.is_file() else []
    _validate_review_events(raw_events, decisions=artifacts["decisions"])
    return _write_review_state(
        directory,
        version_id=str(manifest["version_id"]),
        decisions=artifacts["decisions"],
        candidates=artifacts["candidates"],
        policy_sha256=manifest["artifacts"]["policy"]["sha256"],
        candidate_manifest_sha256=manifest["artifacts"]["candidate_manifest"]["sha256"],
        decision_manifest_sha256=manifest["artifacts"]["decision_manifest"]["sha256"],
    )


def validate_pseudo_label_version(
    root: str | Path,
    *,
    version_id: str | None = None,
    require_active: bool = True,
) -> dict[str, Any]:
    """Validate base integrity, arbitration determinism, review state, and isolation."""
    root_path = Path(root).expanduser().resolve()
    errors: list[dict[str, str]] = []
    checked: dict[str, Any] = {}

    def add_error(code: str, message: str, *, path: str | None = None) -> None:
        item = {"code": code, "message": message}
        if path:
            item["path"] = path
        errors.append(item)

    def finish() -> dict[str, Any]:
        return {
            "schema_version": VALIDATION_REPORT_SCHEMA,
            "ok": not errors,
            "failure_count": len(errors),
            "errors": errors,
            "root": str(root_path),
            "version_id": checked.get("version_id"),
            "checked": checked,
        }

    try:
        registry = _load_registry(root_path)
    except (OSError, ValueError, PseudoLabelError) as exc:
        add_error("registry_invalid", str(exc), path=REGISTRY_FILENAME)
        return finish()
    selected_version = version_id or registry.get("active_version")
    if not selected_version:
        add_error("active_version_missing", "registry has no active version")
        return finish()
    try:
        selected_version = validate_version_id(str(selected_version))
    except PseudoLabelError as exc:
        add_error("version_id_invalid", str(exc))
        return finish()
    checked["version_id"] = selected_version
    version_dir = _version_dir(root_path, selected_version)
    if not version_dir.is_dir():
        add_error(
            "version_directory_missing",
            f"version directory does not exist: {selected_version}",
        )
        return finish()

    manifest_path = version_dir / "version_manifest.json"
    if not manifest_path.is_file():
        add_error("version_manifest_missing", "version_manifest.json is missing")
        return finish()
    try:
        manifest = read_json(manifest_path)
    except (OSError, ValueError) as exc:
        add_error("version_manifest_invalid", str(exc))
        return finish()
    if not isinstance(manifest, Mapping):
        add_error("version_manifest_not_object", "version manifest must be an object")
        return finish()
    if manifest.get("schema_version") != VERSION_MANIFEST_SCHEMA:
        add_error(
            "version_schema_mismatch",
            f"expected {VERSION_MANIFEST_SCHEMA}",
        )
    if manifest.get("workflow_version") != PSEUDO_WORKFLOW_VERSION:
        add_error(
            "workflow_version_mismatch",
            f"expected {PSEUDO_WORKFLOW_VERSION}",
        )
    if manifest.get("version_id") != selected_version:
        add_error("version_id_mismatch", "manifest version_id differs from directory")

    digest_components = manifest.get("digest_components")
    if not isinstance(digest_components, Mapping):
        add_error("digest_components_missing", "digest_components is missing")
    else:
        actual_digest = stable_sha256(digest_components)
        if manifest.get("base_digest") != actual_digest:
            add_error(
                "base_digest_mismatch",
                "version base_digest does not match digest_components",
            )
        checked["base_digest"] = actual_digest

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        add_error("version_artifacts_missing", "version artifacts metadata is missing")
        artifacts = {}

    artifact_specs = {
        "policy": ARTIFACT_FILES["policy"],
        "holdout_snapshot": ARTIFACT_FILES["holdout_snapshot"],
        "candidate_manifest": ARTIFACT_FILES["candidate_manifest"],
        "decision_manifest": ARTIFACT_FILES["decision_manifest"],
        "summary": ARTIFACT_FILES["summary"],
    }
    verified_hashes: dict[str, str] = {}
    for name, relative_path in artifact_specs.items():
        metadata = artifacts.get(name)
        expected_hash = (
            str(metadata.get("sha256") or "")
            if isinstance(metadata, Mapping)
            else ""
        )
        declared_path = (
            str(metadata.get("path") or "")
            if isinstance(metadata, Mapping)
            else ""
        )
        if declared_path != relative_path:
            add_error(
                "artifact_path_mismatch",
                f"artifact {name} must use path {relative_path}",
            )
        path = version_dir / relative_path
        if not path.is_file():
            add_error(
                "artifact_missing",
                f"artifact {name} is missing: {relative_path}",
            )
            continue
        actual_hash = sha256_file(path)
        verified_hashes[name] = actual_hash
        if actual_hash != expected_hash:
            add_error(
                "artifact_hash_mismatch",
                f"artifact {name} SHA256 differs from version manifest",
            )

    queue_metadata = artifacts.get("queues")
    if not isinstance(queue_metadata, Mapping):
        add_error("queue_artifacts_missing", "queue artifacts metadata is missing")
        queue_metadata = {}
    queue_relative = {
        "auto_accepted": ARTIFACT_FILES["queue_auto_accepted"],
        "review_queue": ARTIFACT_FILES["queue_review"],
        "rejected": ARTIFACT_FILES["queue_rejected"],
        "abstained": ARTIFACT_FILES["queue_abstained"],
    }
    for name, relative_path in queue_relative.items():
        metadata = queue_metadata.get(name)
        expected_hash = (
            str(metadata.get("sha256") or "")
            if isinstance(metadata, Mapping)
            else ""
        )
        declared_path = (
            str(metadata.get("path") or "")
            if isinstance(metadata, Mapping)
            else ""
        )
        if declared_path != relative_path:
            add_error(
                "queue_artifact_path_mismatch",
                f"queue artifact {name} must use path {relative_path}",
            )
        path = version_dir / relative_path
        if not path.is_file():
            add_error(
                "queue_artifact_missing",
                f"queue artifact {name} is missing: {relative_path}",
            )
            continue
        actual_hash = sha256_file(path)
        verified_hashes[f"queue_{name}"] = actual_hash
        if actual_hash != expected_hash:
            add_error(
                "queue_artifact_hash_mismatch",
                f"queue artifact {name} SHA256 differs from version manifest",
            )

    if digest_components:
        digest_hash_bindings = {
            "policy_sha256": "policy",
            "holdout_snapshot_sha256": "holdout_snapshot",
            "candidate_manifest_sha256": "candidate_manifest",
            "decision_manifest_sha256": "decision_manifest",
            "summary_sha256": "summary",
        }
        for digest_key, artifact_name in digest_hash_bindings.items():
            if digest_components.get(digest_key) != verified_hashes.get(artifact_name):
                add_error(
                    f"digest_{artifact_name}_hash_mismatch",
                    f"{artifact_name} hash differs from digest components",
                )
        declared_queue_hashes = digest_components.get("queue_sha256")
        actual_queue_hashes = {
            name: verified_hashes[f"queue_{name}"]
            for name in queue_relative
            if f"queue_{name}" in verified_hashes
        }
        if declared_queue_hashes != actual_queue_hashes:
            add_error(
                "digest_queue_hash_mismatch",
                "queue hashes differ from digest components",
            )

    if manifest.get("derived_files") != DERIVED_FILES:
        add_error(
            "derived_files_contract_mismatch",
            "version manifest derived_files differs from the workflow contract",
        )

    policy: PseudoLabelPolicy | None = None
    policy_path = version_dir / ARTIFACT_FILES["policy"]
    if policy_path.is_file():
        try:
            policy = parse_policy(read_json(policy_path))
        except (OSError, ValueError, PseudoLabelError) as exc:
            add_error("policy_invalid", str(exc))
        else:
            if manifest.get("policy_id") != policy.policy_id:
                add_error(
                    "policy_id_mismatch",
                    "version manifest policy_id differs from policy.json",
                )
            if manifest.get("policy_mode") != policy.mode:
                add_error(
                    "policy_mode_mismatch",
                    "version manifest policy_mode differs from policy.json",
                )

    candidates: list[dict[str, Any]] = []
    candidate_path = version_dir / ARTIFACT_FILES["candidate_manifest"]
    if candidate_path.is_file():
        try:
            candidates = read_jsonl(candidate_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            add_error("candidate_manifest_invalid", str(exc))
    seen_candidate_ids: set[str] = set()
    candidates_by_id: dict[str, Mapping[str, Any]] = {}
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id") or "")
        if candidate.get("schema_version") != CANDIDATE_SCHEMA:
            add_error(
                "candidate_schema_mismatch",
                f"candidate {candidate_id or '<missing>'} has an invalid schema",
            )
        if not candidate_id or candidate_id in seen_candidate_ids:
            add_error(
                "candidate_id_duplicate_or_missing",
                f"candidate ID is duplicate or missing: {candidate_id!r}",
            )
        elif candidate_id != candidate_id_from_row(candidate):
            add_error(
                "candidate_id_mismatch",
                f"candidate ID does not match its content: {candidate_id}",
            )
        seen_candidate_ids.add(candidate_id)
        candidates_by_id[candidate_id] = candidate
    checked["candidates"] = len(candidates)
    if digest_components:
        occurrence_count = sum(
            len((candidate.get("provenance") or {}).get("occurrences") or [])
            for candidate in candidates
            if isinstance(candidate.get("provenance"), Mapping)
        )
        expected_candidate_stats = {
            "raw_records": occurrence_count,
            "unique_candidates": len(candidates),
            "duplicate_records_merged": max(0, occurrence_count - len(candidates)),
        }
        if digest_components.get("candidate_stats") != expected_candidate_stats:
            add_error(
                "candidate_stats_mismatch",
                "candidate_stats differs from candidate provenance occurrences",
            )

    holdout_samples: set[str] = set()
    holdout_groups: set[str] = set()
    holdout_path = version_dir / ARTIFACT_FILES["holdout_snapshot"]
    if holdout_path.is_file():
        try:
            holdout_snapshot = read_json(holdout_path)
            core = {
                key: holdout_snapshot[key]
                for key in ("schema_version", "sample_ids", "group_ids", "sources")
            }
            if holdout_snapshot.get("snapshot_digest") != stable_sha256(core):
                add_error(
                    "holdout_snapshot_digest_mismatch",
                    "holdout snapshot digest does not match contents",
                )
            for key in ("sample_ids", "group_ids", "sources"):
                if not isinstance(holdout_snapshot.get(key), list):
                    add_error(
                        "holdout_snapshot_invalid",
                        f"holdout snapshot field {key!r} must be a list",
                    )
            if isinstance(holdout_snapshot.get("sample_ids"), list):
                holdout_samples = {str(item) for item in holdout_snapshot["sample_ids"]}
            if isinstance(holdout_snapshot.get("group_ids"), list):
                holdout_groups = {str(item) for item in holdout_snapshot["group_ids"]}
        except (OSError, ValueError, KeyError) as exc:
            add_error("holdout_snapshot_invalid", str(exc))
    checked["holdout_locked_samples"] = len(holdout_samples)
    checked["holdout_locked_groups"] = len(holdout_groups)
    if not holdout_samples and not holdout_groups:
        add_error(
            "holdout_lock_missing",
            "version does not lock any holdout sample or group",
        )

    decisions: list[dict[str, Any]] = []
    decision_path = version_dir / ARTIFACT_FILES["decision_manifest"]
    if decision_path.is_file():
        try:
            decisions = read_jsonl(decision_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            add_error("decision_manifest_invalid", str(exc))
    if policy is not None:
        try:
            recomputed = arbitrate_candidates(
                candidates,
                policy,
                holdout_sample_ids=holdout_samples,
                holdout_group_ids=holdout_groups,
                policy_sha256=verified_hashes.get("policy", ""),
                candidate_manifest_sha256=verified_hashes.get("candidate_manifest", ""),
                version_id=selected_version,
            )
        except (PseudoLabelError, KeyError, TypeError, ValueError) as exc:
            add_error(
                "decision_recomputation_failed",
                f"could not recompute candidate arbitration: {exc}",
            )
        else:
            if recomputed != decisions:
                add_error(
                    "decision_manifest_not_deterministic",
                    "decision manifest differs from deterministic arbitration",
                )

    seen_decision_ids: set[str] = set()
    decisions_structurally_valid = True
    for decision in decisions:
        decision_id = str(decision.get("decision_id") or "")
        missing_fields = [
            field
            for field in ("decision_id", "sample_id", "task", "split", "grade", "status")
            if not decision.get(field)
        ]
        if missing_fields:
            decisions_structurally_valid = False
            add_error(
                "decision_field_missing",
                f"decision {decision_id or '<missing>'} is missing: {', '.join(missing_fields)}",
            )
        if decision.get("schema_version") != DECISION_SCHEMA:
            add_error(
                "decision_schema_mismatch",
                f"decision {decision_id or '<missing>'} has an invalid schema",
            )
        if not decision_id or decision_id in seen_decision_ids:
            add_error(
                "decision_id_duplicate_or_missing",
                f"decision ID is duplicate or missing: {decision_id!r}",
            )
        seen_decision_ids.add(decision_id)

    observed_grades = Counter(str(row.get("grade") or "") for row in decisions)
    observed_statuses = Counter(str(row.get("status") or "") for row in decisions)
    if not set(observed_grades).issubset(ALLOWED_GRADES):
        add_error("decision_grade_invalid", "decision manifest contains an invalid grade")
    if not set(observed_statuses).issubset(ALLOWED_DECISION_STATUS):
        add_error("decision_status_invalid", "decision manifest contains an invalid status")
    if policy is not None and policy.mode != "calibrated" and any(
        row.get("grade") == "A" for row in decisions
    ):
        add_error(
            "uncalibrated_auto_acceptance",
            "draft policy cannot auto-accept candidates",
        )
    for decision in decisions:
        if decision.get("grade") == "A" and (
            decision.get("status") != "auto_accepted"
            or not decision.get("selected_candidate_id")
        ):
            add_error(
                "grade_a_decision_incomplete",
                "grade A decisions require auto_accepted status and selected candidate",
            )
        selected_id = decision.get("selected_candidate_id")
        if selected_id and selected_id not in candidates_by_id:
            add_error(
                "selected_candidate_missing",
                f"decision {decision.get('decision_id')} selects a missing candidate",
            )
        if decision.get("grade") == "C" and selected_id:
            add_error(
                "grade_c_selected_candidate",
                "grade C decision cannot select a training candidate",
            )

    if decisions_structurally_valid:
        expected_queues = _build_queues(decisions)
        for name, relative_path in queue_relative.items():
            path = version_dir / relative_path
            if path.is_file():
                try:
                    actual_queue = read_jsonl(path)
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    add_error("queue_manifest_invalid", f"{name}: {exc}")
                    continue
                if actual_queue != expected_queues[name]:
                    add_error(
                        "queue_manifest_mismatch",
                        f"queue {name} differs from decision manifest",
                    )

    summary_path = version_dir / ARTIFACT_FILES["summary"]
    if summary_path.is_file() and policy is not None:
        try:
            actual_summary = read_json(summary_path)
            expected_summary = _decision_summary(
                decisions,
                candidates,
                version_id=selected_version,
                policy=policy,
            )
            if actual_summary != expected_summary:
                add_error(
                    "decision_summary_mismatch",
                    "summary.json differs from decision manifest",
                )
        except (OSError, ValueError) as exc:
            add_error("decision_summary_invalid", str(exc))

    audit_path = version_dir / DERIVED_FILES["review_audit"]
    review_events: list[dict[str, Any]] = []
    if audit_path.is_file():
        try:
            raw_events = read_jsonl(audit_path)
            review_events = _validate_review_events(raw_events, decisions=decisions)
        except (OSError, ValueError, json.JSONDecodeError, PseudoLabelError) as exc:
            add_error("review_audit_invalid", str(exc))
    else:
        add_error("review_audit_missing", "review_decisions.jsonl is missing")

    effective_rows: list[dict[str, Any]] = []
    export_rows: list[dict[str, Any]] = []
    expected_review_summary: dict[str, Any] | None = None
    if policy is not None and not errors:
        effective_rows, export_rows, expected_review_summary = _effective_state(
            version_id=selected_version,
            decisions=decisions,
            candidates_by_id=candidates_by_id,
            review_events=review_events,
            policy_sha256=verified_hashes.get("policy", ""),
            candidate_manifest_sha256=verified_hashes.get("candidate_manifest", ""),
            decision_manifest_sha256=verified_hashes.get("decision_manifest", ""),
        )
    if not errors and expected_review_summary is not None:
        for key, relative_path in (
            ("effective_manifest", DERIVED_FILES["effective_manifest"]),
            ("training_export", DERIVED_FILES["training_export"]),
        ):
            path = version_dir / relative_path
            if not path.is_file():
                add_error("derived_file_missing", f"derived file missing: {relative_path}")
                continue
            actual_rows = read_jsonl(path)
            expected_rows = effective_rows if key == "effective_manifest" else export_rows
            if actual_rows != expected_rows:
                add_error(
                    "derived_state_mismatch",
                    f"{relative_path} differs from the review audit",
                )
        review_summary_path = version_dir / DERIVED_FILES["review_summary"]
        if review_summary_path.is_file():
            actual_review_summary = read_json(review_summary_path)
            expected_with_hashes = dict(expected_review_summary)
            expected_with_hashes["file_sha256"] = {
                "effective_manifest": sha256_file(
                    version_dir / DERIVED_FILES["effective_manifest"]
                ),
                "training_export": sha256_file(
                    version_dir / DERIVED_FILES["training_export"]
                ),
                "review_audit": sha256_file(audit_path)
                if audit_path.is_file()
                else stable_sha256([]),
            }
            if actual_review_summary != expected_with_hashes:
                add_error(
                    "review_summary_mismatch",
                    "review_summary.json differs from the review audit",
                )
        else:
            add_error("review_summary_missing", "review_summary.json is missing")

    for row in export_rows:
        if row.get("schema_version") != TRAINING_EXPORT_SCHEMA:
            add_error("training_export_schema_mismatch", "invalid training export schema")
        if row.get("split") != "train":
            add_error(
                "training_export_non_train",
                "training export contains a non-train sample",
            )
        if (
            row.get("sample_id") in holdout_samples
            or row.get("group_id") in holdout_groups
            or row.get("paper_id") in holdout_groups
        ):
            add_error(
                "training_export_holdout_leak",
                "training export contains a protected holdout sample or group",
            )
        if row.get("quality_grade") == "C":
            add_error(
                "training_export_grade_c",
                "grade C labels cannot enter training export",
            )

    registry_versions = {
        str(item.get("version_id")): item
        for item in registry.get("versions") or []
        if isinstance(item, Mapping)
    }
    registered = registry_versions.get(selected_version)
    if registered is None:
        add_error("version_not_registered", f"{selected_version} is not registered")
    elif registered.get("base_digest") != manifest.get("base_digest"):
        add_error(
            "registry_digest_mismatch",
            "registry base_digest differs from version manifest",
        )
    if require_active and registry.get("active_version") != selected_version:
        add_error(
            "version_not_active",
            f"active version is {registry.get('active_version')!r}, not {selected_version}",
        )
    checked.update({
        "decisions": len(decisions),
        "review_events": len(review_events),
        "effective_decisions": len(effective_rows),
        "training_eligible": len(export_rows),
        "grade_counts": dict(sorted(observed_grades.items())),
        "status_counts": dict(sorted(observed_statuses.items())),
        "active_version": registry.get("active_version"),
    })
    return finish()


def rollback_pseudo_label_version(
    root: str | Path,
    target_version: str,
    *,
    reason: str = "rollback",
    created_at: str | None = None,
) -> dict[str, Any]:
    """Switch the active pointer to a previously validated version."""
    root_path = Path(root).expanduser().resolve()
    target = validate_version_id(target_version)
    validation = validate_pseudo_label_version(
        root_path,
        version_id=target,
        require_active=False,
    )
    if not validation["ok"]:
        raise PseudoLabelError(
            "rollback_target_invalid",
            f"target version failed validation: {target}",
        )
    registry = _load_registry(root_path)
    previous = registry.get("active_version")
    if previous == target:
        return {
            "ok": True,
            "changed": False,
            "active_version": target,
            "previous_version": previous,
            "validation": validation,
        }
    timestamp = created_at_or_now(created_at)
    previous_history = list(registry.get("history") or [])
    history = list(previous_history)
    history.append({
        "action": "rollback",
        "version_id": target,
        "from_version": previous,
        "to_version": target,
        "created_at": timestamp,
        "reason": str(reason or "rollback")[:1000],
    })
    registry["active_version"] = target
    registry["history"] = history
    _write_registry(root_path, registry)
    final_validation = validate_pseudo_label_version(
        root_path,
        version_id=target,
        require_active=True,
    )
    if not final_validation["ok"]:
        registry["active_version"] = previous
        registry["history"] = previous_history
        _write_registry(root_path, registry)
        raise PseudoLabelError(
            "rollback_validation_failed",
            f"target version became invalid after registry update: {target}",
        )
    return {
        "ok": True,
        "changed": True,
        "active_version": target,
        "previous_version": previous,
        "validation": final_validation,
    }
