"""Calibrate automatic-accept thresholds on validation-only candidate data."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    sha256_file,
    stable_sha256,
)
from matcurvs_patch.pseudolabels.arbitration import (
    _candidate_sort_key,
    _independent_source_identities,
    _pairwise_agreement,
    _prediction_curve_count,
    _shared_weight_conflicts,
    _within_source_disagreements,
    representative_candidates,
    score_candidate,
)
from matcurvs_patch.pseudolabels.candidates import load_candidates
from matcurvs_patch.pseudolabels.contracts import (
    CALIBRATION_SCHEMA,
    PseudoLabelError,
    finite_float,
    normalize_split,
    normalize_task,
)
from matcurvs_patch.pseudolabels.policy import PseudoLabelPolicy


def _load_truth_records(path: Path) -> list[Mapping[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[Any] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise PseudoLabelError(
                        "calibration_truth_invalid_json",
                        f"{path}:{line_number}: {exc}",
                    ) from exc
    else:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PseudoLabelError(
                "calibration_truth_invalid_json",
                f"{path}: {exc}",
            ) from exc
        if isinstance(payload, Mapping) and isinstance(payload.get("records"), list):
            rows = payload["records"]
        elif isinstance(payload, list):
            rows = payload
        else:
            raise PseudoLabelError(
                "calibration_truth_payload_invalid",
                "calibration truth must be a list, records object, or JSONL",
            )
    normalized: list[Mapping[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise PseudoLabelError(
                "calibration_truth_not_object",
                f"{path}: truth record {index} is not an object",
            )
        normalized.append(row)
    return normalized


def _truth_key(raw: Mapping[str, Any], *, index: int) -> tuple[str, str]:
    sample_id = str(raw.get("sample_id") or "").strip()
    if not sample_id:
        raise PseudoLabelError(
            "calibration_truth_sample_missing",
            f"truth record {index} has no sample_id",
        )
    try:
        task = normalize_task(raw.get("task"))
    except PseudoLabelError as exc:
        raise PseudoLabelError(
            "calibration_truth_task_invalid",
            f"truth record {index}: {exc}",
        ) from exc
    return sample_id, task


def _correct_ids(raw: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    present = False

    def read_values(key: str) -> set[str]:
        nonlocal present
        if key not in raw:
            return set()
        present = True
        value = raw.get(key)
        if not isinstance(value, (list, tuple)):
            raise PseudoLabelError(
                "calibration_truth_label_invalid",
                f"{key} must be a list; use an empty list when no candidate is correct",
            )
        return {
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        }

    candidate_ids = read_values("correct_candidate_ids")
    source_models = read_values("correct_source_models")
    if not present:
        raise PseudoLabelError(
            "calibration_truth_label_missing",
            "truth record requires correct_candidate_ids or correct_source_models; empty lists are allowed",
        )
    return candidate_ids, source_models


def _prepare_groups(
    candidates: Sequence[Mapping[str, Any]],
    truth_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    policy: PseudoLabelPolicy,
    *,
    holdout_sample_ids: set[str],
    holdout_group_ids: set[str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        split = str(candidate.get("split") or "")
        if split != "validation":
            raise PseudoLabelError(
                "calibration_candidate_split_invalid",
                f"calibration candidates must use split=validation, got {split!r}",
            )
        sample_id = str(candidate.get("sample_id") or "")
        group_id = str(candidate.get("group_id") or "")
        if sample_id in holdout_sample_ids or group_id in holdout_group_ids:
            raise PseudoLabelError(
                "calibration_holdout_detected",
                f"holdout candidate cannot be used for calibration: {sample_id}",
            )
        key = (str(candidate.get("sample_id") or ""), str(candidate.get("task") or ""))
        if key in truth_by_key:
            truth_group = str(
                truth_by_key[key].get("group_id")
                or truth_by_key[key].get("paper_id")
                or ""
            )
            if group_id != truth_group:
                raise PseudoLabelError(
                    "calibration_group_mismatch",
                    f"candidate group differs from validation truth for {key[0]}/{key[1]}",
                )
            grouped[key].append(candidate)

    missing = sorted(set(truth_by_key) - set(grouped))
    if missing:
        labels = ", ".join(f"{sample}/{task}" for sample, task in missing[:10])
        raise PseudoLabelError(
            "calibration_validation_candidates_missing",
            f"no validation candidates for truth groups: {labels}",
        )

    groups: list[dict[str, Any]] = []
    for key in sorted(truth_by_key):
        sample_id, task = key
        group = grouped.get(key, [])
        scores = [score_candidate(candidate, policy) for candidate in group]
        scores.sort(key=_candidate_sort_key)
        selected = next((score for score in scores if score["selectable"]), None)
        representatives = representative_candidates(group, policy=policy)
        sources = sorted({
            str(item.get("source_model") or "")
            for item in representatives
            if item.get("source_model")
        })
        independent_source_identities = _independent_source_identities(representatives)
        verified_sources = sorted({
            str(item.get("source_model") or "")
            for item in representatives
            if item.get("source_model") and policy.verify_source(item)
        })
        verified_source_identities = _independent_source_identities([
            item for item in representatives if policy.verify_source(item)
        ])
        shared_weight_conflicts = _shared_weight_conflicts(representatives)
        within_source = _within_source_disagreements(group)
        pairwise_mean, pairwise_min, _pairs = _pairwise_agreement(
            group,
            task=task,
            policy=policy,
        )
        counts = {
            str(item.get("source_model") or ""): _prediction_curve_count(
                item.get("prediction")
                if isinstance(item.get("prediction"), Mapping)
                else {}
            )
            for item in representatives
        }
        numeric_counts = [value for value in counts.values() if value is not None]
        count_disagreement = len(set(numeric_counts)) > 1

        blockers: list[str] = []
        if selected is None:
            blockers.append("no_selectable_candidate")
        else:
            if not selected["verified_source"]:
                blockers.append("source_not_verified")
            if selected.get("validation_issues"):
                blockers.append("candidate_validation_issues")
            if selected.get("missing_required_evidence"):
                blockers.append("required_evidence_missing")
            if not selected.get("required_evidence_profile_configured", False):
                blockers.append("required_evidence_profile_missing")
        if len(independent_source_identities) < policy.min_independent_sources:
            blockers.append("insufficient_independent_sources")
        if len(verified_source_identities) < policy.min_independent_sources:
            blockers.append("insufficient_verified_sources")
        if shared_weight_conflicts:
            blockers.append("shared_model_weights")
        if within_source:
            blockers.append("within_source_disagreement")
        if pairwise_mean is None:
            blockers.append("model_agreement_unavailable")
        elif (
            pairwise_mean < policy.min_pairwise_agreement
            or (pairwise_min is not None and pairwise_min < policy.min_pairwise_agreement)
        ):
            blockers.append("model_agreement_below_threshold")
        if count_disagreement:
            blockers.append("curve_count_disagreement")

        truth = truth_by_key[key]
        correct_ids, correct_sources = _correct_ids(truth)
        correct = bool(
            selected is not None
            and (
                selected["candidate_id"] in correct_ids
                or selected["source_model"] in correct_sources
            )
        )
        groups.append({
            "sample_id": sample_id,
            "task": task,
            "selected_candidate_id": (
                None if selected is None else selected["candidate_id"]
            ),
            "selected_source_model": (
                None if selected is None else selected["source_model"]
            ),
            "decision_score": (
                None if selected is None else float(selected["decision_score"])
            ),
            "ready_without_threshold": not blockers,
            "blockers": blockers,
            "verified_sources": verified_sources,
            "verified_independent_source_count": len(verified_source_identities),
            "shared_model_weights": shared_weight_conflicts,
            "within_source_disagreements": within_source,
            "correct": correct,
        })
    return groups


def calibrate_policy(
    validation_candidate_paths: Sequence[str | Path],
    truth_path: str | Path,
    base_policy: PseudoLabelPolicy,
    *,
    target_precision: float = 0.95,
    min_validation_groups: int = 10,
    min_accepted_groups: int = 1,
    holdout_sample_ids: Iterable[str] = (),
    holdout_group_ids: Iterable[str] = (),
) -> tuple[PseudoLabelPolicy, dict[str, Any]]:
    """Choose the lowest threshold meeting validation precision constraints."""
    target = finite_float(target_precision)
    if target is None or not 0.0 <= target <= 1.0:
        raise PseudoLabelError(
            "invalid_target_precision",
            "target_precision must be in [0, 1]",
        )
    if int(min_validation_groups) < 1 or int(min_accepted_groups) < 1:
        raise PseudoLabelError(
            "invalid_calibration_minimums",
            "validation and accepted group minimums must be positive",
        )

    candidates, candidate_meta = load_candidates(validation_candidate_paths)
    truth_file = Path(truth_path).expanduser().resolve()
    if not truth_file.is_file():
        raise FileNotFoundError(f"calibration truth not found: {truth_file}")
    truth_rows = _load_truth_records(truth_file)
    truth_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    validation_dataset_groups: set[str] = set()
    protected_samples = {str(value) for value in holdout_sample_ids}
    protected_groups = {str(value) for value in holdout_group_ids}
    for index, row in enumerate(truth_rows, start=1):
        key = _truth_key(row, index=index)
        split = normalize_split(row.get("split"))
        if split != "validation":
            raise PseudoLabelError(
                "calibration_split_invalid",
                f"truth record {key[0]}/{key[1]} must use split=validation",
            )
        truth_group = str(row.get("group_id") or row.get("paper_id") or "").strip()
        if not truth_group:
            raise PseudoLabelError(
                "calibration_truth_group_missing",
                f"truth record {key[0]}/{key[1]} requires group_id or paper_id",
            )
        if key[0] in protected_samples or truth_group in protected_groups:
            raise PseudoLabelError(
                "calibration_holdout_detected",
                f"holdout record cannot be used for calibration: {key[0]}/{key[1]}",
            )
        if key in truth_by_key:
            raise PseudoLabelError(
                "calibration_truth_duplicate",
                f"duplicate truth record: {key[0]}/{key[1]}",
            )
        truth_by_key[key] = row
        validation_dataset_groups.add(truth_group)
    if len(validation_dataset_groups) < int(min_validation_groups):
        raise PseudoLabelError(
            "insufficient_validation_groups",
            f"validation has {len(validation_dataset_groups)} dataset groups; at least {min_validation_groups} required",
        )

    groups = _prepare_groups(
        candidates,
        truth_by_key,
        base_policy,
        holdout_sample_ids=protected_samples,
        holdout_group_ids=protected_groups,
    )
    ready = [
        group
        for group in groups
        if group["ready_without_threshold"]
        and group["decision_score"] is not None
        and float(group["decision_score"]) >= base_policy.review_threshold
    ]
    thresholds = sorted({float(group["decision_score"]) for group in ready})
    selected_threshold: float | None = None
    selected_accepted: list[dict[str, Any]] = []
    for threshold in thresholds:
        accepted = [
            group for group in ready
            if float(group["decision_score"]) >= threshold
        ]
        if len(accepted) < int(min_accepted_groups):
            continue
        precision = sum(bool(group["correct"]) for group in accepted) / len(accepted)
        if precision + 1e-12 >= target:
            selected_threshold = threshold
            selected_accepted = accepted
            break
    if selected_threshold is None:
        raise PseudoLabelError(
            "calibration_target_unreachable",
            "no validation threshold meets the precision and sample-count constraints",
        )

    correct_count = sum(bool(group["correct"]) for group in selected_accepted)
    achieved_precision = correct_count / len(selected_accepted)
    coverage = len(selected_accepted) / len(groups)
    truth_sha256 = sha256_file(truth_file)
    validation_manifest_sha256 = stable_sha256({
        "candidate_source_sha256": sorted(
            item["sha256"] for item in candidate_meta["sources"]
        ),
        "truth_sha256": truth_sha256,
        "truth_groups": len(truth_by_key),
        "dataset_groups": len(validation_dataset_groups),
        "policy_base_sha256": base_policy.digest(),
    })
    calibration = {
        "validation_manifest_sha256": validation_manifest_sha256,
        "truth_file_sha256": truth_sha256,
        "validation_groups": len(groups),
        "dataset_groups": len(validation_dataset_groups),
        "ready_groups": len(ready),
        "accepted_groups": len(selected_accepted),
        "correct_groups": correct_count,
        "target_precision": float(target),
        "achieved_precision": round(achieved_precision, 8),
        "coverage": round(coverage, 8),
        "threshold_kind": "decision_score_not_probability",
    }
    calibrated = base_policy.with_calibration(
        accept_threshold=float(selected_threshold),
        calibration=calibration,
    )
    report = {
        "schema_version": CALIBRATION_SCHEMA,
        "ok": True,
        "policy_before_sha256": base_policy.digest(),
        "policy_after_sha256": calibrated.digest(),
        "validation_manifest_sha256": validation_manifest_sha256,
        "candidate_sources": candidate_meta["sources"],
        "truth_file": str(truth_file),
        "truth_file_sha256": truth_sha256,
        "criteria": {
            "target_precision": float(target),
            "min_validation_groups": int(min_validation_groups),
            "min_accepted_groups": int(min_accepted_groups),
            "base_review_threshold": base_policy.review_threshold,
        },
        "result": {
            "accept_threshold": float(selected_threshold),
            "threshold_kind": "decision_score_not_probability",
            "validation_groups": len(groups),
            "dataset_groups": len(validation_dataset_groups),
            "ready_groups": len(ready),
            "accepted_groups": len(selected_accepted),
            "correct_groups": correct_count,
            "achieved_precision": round(achieved_precision, 8),
            "coverage": round(coverage, 8),
        },
        "groups": groups,
    }
    return calibrated, report
