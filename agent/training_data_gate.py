"""Confidence-gated selection of real MatCurvs extractions for training.

The scores emitted by MatCurvs are rule self-checks, not calibrated
probabilities.  This module therefore evaluates each training use separately
and keeps the evidence needed to audit the decision.  In particular, bridge
columns created for occluded curves are marked as inferred and are excluded
from point-level supervision.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import json
import math


POLICY_SCHEMA = "mat-ai/confidence-training-policy/v1"
DECISION_SCHEMA = "mat-ai/confidence-training-decision/v1"

TASK_FOREGROUND = "foreground_mask"
TASK_X_AXIS = "x_axis"
TASK_CURVE_COUNT = "curve_count"
TASK_LABEL_BINDING = "label_binding"
TASK_INSTANCE_IDENTITY = "instance_identity"

PHYSICAL_X_SPACES = {"real", "x_real_y_pixel"}


@dataclass(frozen=True)
class TrainingGatePolicy:
    min_curve_confidence: float = 0.90
    min_x_calibration_confidence: float = 0.90
    min_count_confidence: float = 0.85
    min_auto_k_margin: float = 0.20
    min_label_binding_confidence: float = 0.85
    min_assignment_margin_px: float = 0.0
    min_curve_points: int = 8
    min_curve_coverage: float = 0.60
    max_bridge_residual_px: float = 3.0
    max_bridges_per_curve_for_review: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": POLICY_SCHEMA,
            "min_curve_confidence": self.min_curve_confidence,
            "min_x_calibration_confidence": self.min_x_calibration_confidence,
            "min_count_confidence": self.min_count_confidence,
            "min_auto_k_margin": self.min_auto_k_margin,
            "min_label_binding_confidence": self.min_label_binding_confidence,
            "min_assignment_margin_px": self.min_assignment_margin_px,
            "min_curve_points": self.min_curve_points,
            "min_curve_coverage": self.min_curve_coverage,
            "max_bridge_residual_px": self.max_bridge_residual_px,
            "max_bridges_per_curve_for_review": self.max_bridges_per_curve_for_review,
        }


def _finite_float(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _point_list(curve: dict[str, Any]) -> list[list[float]]:
    for key in ("pixel_points", "x_real_y_pixel_points", "real_points"):
        raw = curve.get(key)
        if not isinstance(raw, list):
            continue
        points: list[list[float]] = []
        for point in raw:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            x = _finite_float(point[0])
            y = _finite_float(point[1])
            if x is not None and y is not None:
                points.append([x, y])
        if points:
            return points
    return []


def _curve_coverage(curve: dict[str, Any], points: list[list[float]]) -> float | None:
    explicit = _finite_float(curve.get("data_coverage"))
    if explicit is not None:
        return explicit
    if len(points) < 2:
        return 0.0
    xs = [point[0] for point in points]
    span = max(xs) - min(xs)
    if span <= 0:
        return 0.0
    return len(points) / (span + 1.0)


def _bridge_ranges(curve: dict[str, Any]) -> tuple[list[list[float]], list[float]]:
    ranges: list[list[float]] = []
    residuals: list[float] = []
    for bridge in curve.get("occlusion_bridges") or []:
        if not isinstance(bridge, dict):
            continue
        left = _finite_float(bridge.get("left_x"))
        right = _finite_float(bridge.get("right_x"))
        if left is not None and right is not None and right > left:
            ranges.append([round(left, 4), round(right, 4)])
        residual = _finite_float(bridge.get("residual_px"))
        if residual is not None:
            residuals.append(abs(residual))
    return ranges, residuals


def _tangent_switches(curve: dict[str, Any]) -> list[float]:
    switches: list[float] = []
    for repair in curve.get("tangent_identity_repairs") or []:
        if not isinstance(repair, dict):
            continue
        switch_x = _finite_float(repair.get("switch_x"))
        if switch_x is not None:
            switches.append(switch_x)
    return sorted(switches)


def _curve_supervision(curve: dict[str, Any]) -> dict[str, Any]:
    points = _point_list(curve)
    bridges, residuals = _bridge_ranges(curve)
    switches = _tangent_switches(curve)

    inferred_indices: list[int] = []
    observed_indices: list[int] = []
    for index, (x, _y) in enumerate(points):
        is_bridge = any(left + 0.25 < x < right - 0.25 for left, right in bridges)
        (inferred_indices if is_bridge else observed_indices).append(index)

    return {
        "curve_index": int(curve.get("_curve_index") or 0),
        "label": curve.get("label"),
        "confidence": _finite_float(curve.get("confidence")),
        "point_count": len(points),
        "observed_point_count": len(observed_indices),
        "inferred_point_count": len(inferred_indices),
        "observed_point_indices": observed_indices,
        "inferred_point_indices": inferred_indices,
        "exclude_occlusion_ranges": bridges,
        "max_bridge_residual_px": max(residuals, default=None),
        "identity_uncertain_from_x": min(switches, default=None),
        "appearance_supervision_allowed": bool(observed_indices),
        "identity_supervision_allowed": bool(observed_indices) and not switches,
    }


def _bindings(raw: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("series_bindings", "label_bindings"):
        value = raw.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    semantics = raw.get("semantic_context")
    if isinstance(semantics, dict):
        for key in ("series_bindings", "label_bindings"):
            value = semantics.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def _task_result(tier: str, reasons: list[str], **details: Any) -> dict[str, Any]:
    return {"tier": tier, "reasons": reasons, **details}


def _tier_from_checks(
    *,
    hard_c: list[str],
    review_b: list[str],
) -> str:
    if hard_c:
        return "C"
    if review_b:
        return "B"
    return "A"


def select_training_record(
    record: dict[str, Any],
    *,
    source_file: str | None = None,
    panel_id: str | None = None,
    policy: TrainingGatePolicy | None = None,
) -> dict[str, Any]:
    """Classify one MatCurvs extraction for confidence-gated training use."""
    policy = policy or TrainingGatePolicy()
    raw = record.get("result") if isinstance(record.get("result"), dict) else record
    raw = dict(raw or {})
    curves_raw = [item for item in (raw.get("curves") or []) if isinstance(item, dict)]
    curves = [{**curve, "_curve_index": index + 1} for index, curve in enumerate(curves_raw)]
    curve_audits = [_curve_supervision(curve) for curve in curves]

    status = str(raw.get("status") or "").strip().lower()
    coordinate_space = str(raw.get("coordinate_space") or "").strip().lower()
    if not coordinate_space:
        spaces = {
            str(curve.get("coordinate_space") or "").strip().lower()
            for curve in curves
            if curve.get("coordinate_space")
        }
        coordinate_space = next(iter(spaces)) if len(spaces) == 1 else ""

    fallback_used = bool(raw.get("fallback_used")) or bool(raw.get("fallback_tool"))
    review_required = bool(raw.get("review_required"))
    review_reasons = [
        str(item) for item in (raw.get("review_reasons") or []) if str(item or "")
    ]
    completeness = raw.get("curve_completeness")
    if not isinstance(completeness, dict):
        completeness = {}
    completeness_passed = completeness.get("passed")

    hard_c_common: list[str] = []
    review_b_common: list[str] = []
    if status in {"error", "failed", "degraded"}:
        hard_c_common.append(f"status:{status}")
    elif status in {"partial", "needs_review"}:
        review_b_common.append(f"status:{status}")
    if not curves:
        hard_c_common.append("no_curves")
    if fallback_used:
        hard_c_common.append("fallback_used")
    if completeness_passed is False:
        hard_c_common.append("curve_completeness_failed")
    if review_required:
        review_b_common.append("review_required")
    review_b_common.extend(f"review_reason:{reason}" for reason in review_reasons)

    # Geometry quality is required for any task.  Short curves remain useful
    # only after human review; empty/degenerate curves cannot be supervised.
    geometry_b: list[str] = []
    for audit in curve_audits:
        if audit["point_count"] == 0:
            hard_c_common.append(f"curve_{audit['curve_index']}:no_points")
            continue
        if audit["point_count"] < policy.min_curve_points:
            geometry_b.append(f"curve_{audit['curve_index']}:too_few_points")
        confidence = audit["confidence"]
        if confidence is None:
            geometry_b.append(f"curve_{audit['curve_index']}:missing_confidence")
        elif confidence < policy.min_curve_confidence:
            geometry_b.append(f"curve_{audit['curve_index']}:low_confidence")
        curve = curves[audit["curve_index"] - 1]
        coverage = _curve_coverage(curve, _point_list(curve))
        if coverage is not None and coverage < policy.min_curve_coverage:
            geometry_b.append(f"curve_{audit['curve_index']}:low_coverage")
        if audit["inferred_point_count"] and not audit["observed_point_count"]:
            hard_c_common.append(f"curve_{audit['curve_index']}:bridges_only")

    bridge_b: list[str] = []
    bridge_c: list[str] = []
    for audit in curve_audits:
        index = audit["curve_index"]
        bridge_count = len(audit["exclude_occlusion_ranges"])
        residual = audit["max_bridge_residual_px"]
        if bridge_count > policy.max_bridges_per_curve_for_review:
            bridge_c.append(f"curve_{index}:multiple_bridges")
        elif bridge_count:
            bridge_b.append(f"curve_{index}:occlusion_bridge_excluded")
        if residual is not None and residual > policy.max_bridge_residual_px:
            bridge_c.append(f"curve_{index}:large_bridge_residual")

    # Foreground union masks do not require physical x calibration, but a K
    # conflict can still omit or invent an entire curve.
    count_resolution = raw.get("count_resolution")
    if not isinstance(count_resolution, dict):
        count_resolution = {}
    arbiter = count_resolution.get("auto_k_arbiter")
    if not isinstance(arbiter, dict):
        arbiter = raw.get("auto_k_arbiter") if isinstance(raw.get("auto_k_arbiter"), dict) else {}
    count_reasons_b: list[str] = []
    count_reasons_c: list[str] = []
    arbiter_margin = _finite_float(arbiter.get("margin"))
    arbiter_review = arbiter.get("review_required")
    count_confidence = _finite_float(
        count_resolution.get("confidence")
        or raw.get("count_confidence")
    )
    if arbiter:
        count_margin = arbiter_margin if arbiter_margin is not None else 0.0
        if bool(arbiter_review) or count_margin < policy.min_auto_k_margin:
            count_reasons_b.append("auto_k_low_margin")
    elif count_confidence is not None:
        if count_confidence < policy.min_count_confidence:
            count_reasons_b.append("count_confidence_below_auto_threshold")
            if count_confidence < 0.70:
                count_reasons_c.append("count_confidence_too_low")
    elif panel_id is not None or source_file is not None:
        count_reasons_b.append("count_evidence_missing")

    foreground_b = [*review_b_common, *geometry_b, *bridge_b, *count_reasons_b]
    foreground_c = [*hard_c_common, *bridge_c, *count_reasons_c]
    foreground = _task_result(
        _tier_from_checks(hard_c=foreground_c, review_b=foreground_b),
        [*foreground_c, *foreground_b],
    )

    # x-axis calibration is a separate task.  Appearance extraction in pixel
    # coordinates can still be useful even when physical-axis training is not.
    calibration = raw.get("calibration")
    if not isinstance(calibration, dict):
        calibration = {}
    x_quality = calibration.get("x_quality")
    if not isinstance(x_quality, dict):
        x_quality = {}
    x_confidence = _finite_float(
        raw.get("x_calibration_confidence")
        or calibration.get("calibration_confidence")
        or raw.get("calibration_confidence")
        or x_quality.get("confidence")
    )
    x_calibrated = bool(
        calibration.get("x_axis_calibrated")
        or x_quality.get("calibrated")
        or coordinate_space in PHYSICAL_X_SPACES
    )
    x_hard_c: list[str] = []
    x_review_b: list[str] = []
    if coordinate_space not in PHYSICAL_X_SPACES or not x_calibrated:
        x_hard_c.append("physical_x_not_calibrated")
    if x_confidence is None:
        x_review_b.append("x_calibration_confidence_missing")
    elif x_confidence < policy.min_x_calibration_confidence:
        if x_confidence < max(0.80, policy.min_x_calibration_confidence - 0.10):
            x_hard_c.append("x_calibration_confidence_too_low")
        else:
            x_review_b.append("x_calibration_confidence_below_auto_threshold")
    if coordinate_space not in PHYSICAL_X_SPACES:
        x_hard_c.append(f"coordinate_space:{coordinate_space or 'unknown'}")
    x_axis = _task_result(
        _tier_from_checks(
            hard_c=[*hard_c_common, *x_hard_c],
            review_b=[*review_b_common, *x_review_b],
        ),
        [*hard_c_common, *x_hard_c, *review_b_common, *x_review_b],
        coordinate_space=coordinate_space,
        confidence=x_confidence,
    )

    # Curve count is independently useful for count models and pseudo-label K.
    curve_count = _task_result(
        _tier_from_checks(
            hard_c=[*hard_c_common, *count_reasons_c],
            review_b=[*review_b_common, *count_reasons_b],
        ),
        [*hard_c_common, *count_reasons_c, *review_b_common, *count_reasons_b],
        selected_count=len(curves),
        count_confidence=count_confidence,
        auto_k_margin=arbiter_margin,
    )

    # Label binding is evaluated only when labels actually exist.  A panel
    # without labels is not a negative label-training example.
    bindings = _bindings(raw)
    semantic_context = raw.get("semantic_context")
    if not isinstance(semantic_context, dict):
        semantic_context = {}
    label_reasons_b: list[str] = []
    label_reasons_c: list[str] = []
    label_confidences: list[float] = []
    assignment_margins: list[float] = []
    bound_curves: list[int] = []
    bound_labels: list[str] = []
    for binding in bindings:
        label = str(binding.get("series") or binding.get("label") or "").strip()
        curve_index_raw = binding.get("curve_index")
        curve_index = int(curve_index_raw) if isinstance(curve_index_raw, (int, float)) else None
        if curve_index is not None:
            bound_curves.append(curve_index)
        if label:
            bound_labels.append(label.casefold())
        confidence = _finite_float(binding.get("binding_confidence"))
        if confidence is None:
            label_reasons_b.append("label_binding_confidence_missing")
        else:
            label_confidences.append(confidence)
            if confidence < policy.min_label_binding_confidence:
                label_reasons_b.append("label_binding_confidence_below_auto_threshold")
        margin = _finite_float(binding.get("assignment_margin_px"))
        if margin is not None:
            assignment_margins.append(margin)
            if margin < policy.min_assignment_margin_px:
                label_reasons_b.append("label_assignment_margin_below_auto_threshold")
    if len(bound_curves) != len(set(bound_curves)):
        label_reasons_c.append("duplicate_curve_label_binding")
    if len(bound_labels) != len(set(bound_labels)):
        label_reasons_c.append("duplicate_bound_label")
    if bool(semantic_context.get("label_binding_review_required")):
        label_reasons_b.append("label_binding_review_required")
    if bindings and len(bindings) != len(curves):
        label_reasons_b.append("partial_curve_label_coverage")
    if bindings:
        label_binding = _task_result(
            _tier_from_checks(
                hard_c=[*hard_c_common, *label_reasons_c],
                review_b=[*review_b_common, *label_reasons_b],
            ),
            [*hard_c_common, *label_reasons_c, *review_b_common, *label_reasons_b],
            binding_count=len(bindings),
            minimum_binding_confidence=min(label_confidences, default=None),
            minimum_assignment_margin_px=min(assignment_margins, default=None),
        )
    else:
        label_binding = _task_result("not_applicable", ["no_explicit_labels"])

    # Instance identity has an extra constraint: a repaired tangent/crossing
    # tail is allowed for a union mask, but not as confident identity truth.
    identity_b = list(foreground_b)
    identity_c = list(foreground_c)
    for audit in curve_audits:
        if audit["identity_uncertain_from_x"] is not None:
            identity_b.append(
                f"curve_{audit['curve_index']}:tangent_identity_repair"
            )
        if not audit["identity_supervision_allowed"] and audit["observed_point_count"]:
            identity_b.append(
                f"curve_{audit['curve_index']}:identity_supervision_disabled"
            )
    instance_identity = _task_result(
        _tier_from_checks(hard_c=identity_c, review_b=identity_b),
        [*identity_c, *identity_b],
    )

    tiers = {
        TASK_FOREGROUND: foreground,
        TASK_X_AXIS: x_axis,
        TASK_CURVE_COUNT: curve_count,
        TASK_LABEL_BINDING: label_binding,
        TASK_INSTANCE_IDENTITY: instance_identity,
    }
    accepted_tasks = sorted(
        task for task, item in tiers.items() if item["tier"] == "A"
    )
    review_tasks = sorted(
        task for task, item in tiers.items() if item["tier"] == "B"
    )
    if accepted_tasks:
        overall_tier = "A"
    elif review_tasks:
        overall_tier = "B"
    else:
        overall_tier = "C"

    resolved_panel_id = panel_id or raw.get("panel_id")
    if not resolved_panel_id and source_file:
        resolved_panel_id = Path(source_file).stem

    return {
        "schema_version": DECISION_SCHEMA,
        "policy_schema_version": POLICY_SCHEMA,
        "panel_id": resolved_panel_id,
        "source_file": source_file,
        "tier": overall_tier,
        "task_tiers": tiers,
        "accepted_tasks": accepted_tasks,
        "review_tasks": review_tasks,
        "confidence_inputs": {
            "overall_confidence": _finite_float(
                raw.get("overall_confidence") or raw.get("confidence")
            ),
            "x_calibration_confidence": x_confidence,
            "auto_k_margin": arbiter_margin,
            "label_binding_confidence": min(label_confidences, default=None),
        },
        "curve_count": len(curves),
        "coordinate_space": coordinate_space,
        "curves": curve_audits,
        "supervision_policy": {
            "exclude_inferred_bridge_points": True,
            "exclude_identity_after_tangent_repair": True,
            "requires_human_review_for_tier_b": True,
        },
    }


def summarize_decisions(decisions: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(decisions)
    by_tier = Counter(str(row.get("tier") or "unknown") for row in rows)
    by_task_tier: dict[str, dict[str, int]] = {}
    for task in (
        TASK_FOREGROUND,
        TASK_X_AXIS,
        TASK_CURVE_COUNT,
        TASK_LABEL_BINDING,
        TASK_INSTANCE_IDENTITY,
    ):
        by_task_tier[task] = dict(Counter(
            str(((row.get("task_tiers") or {}).get(task) or {}).get("tier") or "unknown")
            for row in rows
        ))
    return {
        "schema_version": POLICY_SCHEMA,
        "records": len(rows),
        "overall_tiers": dict(by_tier),
        "task_tiers": by_task_tier,
        "curves": sum(int(row.get("curve_count") or 0) for row in rows),
        "observed_points": sum(
            int(curve.get("observed_point_count") or 0)
            for row in rows
            for curve in row.get("curves") or []
        ),
        "inferred_bridge_points": sum(
            int(curve.get("inferred_point_count") or 0)
            for row in rows
            for curve in row.get("curves") or []
        ),
    }


def write_decision_bundle(
    decisions: list[dict[str, Any]],
    output_dir: Path,
    *,
    policy: TrainingGatePolicy | None = None,
) -> dict[str, Any]:
    """Write compact JSONL queues and a summary without copying image data."""
    policy = policy or TrainingGatePolicy()
    output_dir.mkdir(parents=True, exist_ok=True)
    buckets = {"A": "accepted.jsonl", "B": "review_queue.jsonl", "C": "rejected.jsonl"}
    counts: dict[str, int] = {}
    for tier, filename in buckets.items():
        selected = [row for row in decisions if row.get("tier") == tier]
        counts[tier] = len(selected)
        path = output_dir / filename
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
            encoding="utf-8",
        )
        temporary.replace(path)
    summary = {
        **summarize_decisions(decisions),
        "policy": policy.as_dict(),
        "outputs": buckets,
        "bucket_counts": counts,
    }
    summary_path = output_dir / "summary.json"
    temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(summary_path)
    return summary
