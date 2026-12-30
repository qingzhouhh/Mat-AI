"""WP10.5 governed legend-binding groundwork and synthetic-domain evaluation."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from matcurvs_patch.data_governance.contracts import (
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.reference_benchmarks import (
    load_synthetic_samples,
    validate_frozen_benchmark,
)


SCHEMA_VERSION = "mat-ai/wp10.5-legend-binding/v1"
ACCEPTANCE_SCHEMA_VERSION = "mat-ai/wp10.5-acceptance/v1"
CONFIG_RELATIVE_PATH = "configs/model_optimization/legend_binding_v1.json"
ANNOTATION_CONTRACT_RELATIVE_PATH = (
    "configs/scientific_validation/legend_binding_annotation.v1.json"
)
RESULT_FILENAME = "WP10_5_LEGEND_BINDING.json"
REPORT_FILENAME = "WP10_5_LEGEND_BINDING_REPORT.md"
ACCEPTANCE_FILENAME = "WP10_5_ACCEPTANCE.json"
ARTIFACT_MANIFEST_FILENAME = "ARTIFACT_MANIFEST.json"
SHA256SUMS_FILENAME = "SHA256SUMS"
BINDING_ROWS_FILENAME = "wp10_5_binding_rows.jsonl"
CONTROL_ROWS_FILENAME = "wp10_5_control_rows.jsonl"
ANNOTATION_PLAN_FILENAME = "LEGEND_BINDING_ANNOTATION_PLAN.md"
REVIEW_POLICY_FILENAME = "LEGEND_BINDING_REVIEW_POLICY.md"

KNOWN_LINE_STYLES = {"solid", "dashed", "dotted"}
INDEPENDENT_EVIDENCE_TYPES = {
    "legend_text",
    "line_style",
    "marker",
    "human_confirmation",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(parsed) if math.isfinite(parsed) else float(default)


def _rounded(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    parsed = float(value)
    return round(parsed, digits) if math.isfinite(parsed) else None


def _latency_summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None}
    array = np.asarray(values, dtype=float)
    return {
        "p50": _rounded(float(np.percentile(array, 50))),
        "p95": _rounded(float(np.percentile(array, 95))),
    }


def load_legend_binding_contract(
    project_root: str | Path,
) -> tuple[Path, dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    path = root / CONFIG_RELATIVE_PATH
    if not path.is_file():
        raise ModelOptimizationError(
            "wp10_5_config_missing",
            f"missing experiment config: {CONFIG_RELATIVE_PATH}",
        )
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise ModelOptimizationError(
            "wp10_5_config_invalid",
            "WP10.5 config must be a JSON object",
        )
    if payload.get("schema_version") != "mat-ai/wp10.5-legend-binding-config/v1":
        raise ModelOptimizationError(
            "wp10_5_config_schema_mismatch",
            "unexpected WP10.5 config schema",
        )
    return path, dict(payload)


def validate_pinned_sources(
    project_root: str | Path,
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify pinned inputs and return relative, digest-backed references."""
    root = Path(project_root).expanduser().resolve()
    expected = config.get("source_integrity") or {}
    refs: list[dict[str, Any]] = []
    errors: list[str] = []
    for relative, digest in sorted(expected.items()):
        target = root / str(relative)
        if not target.is_file():
            errors.append(f"source_missing:{relative}")
            continue
        actual = sha256_file(target)
        if actual != str(digest):
            errors.append(f"source_sha256_mismatch:{relative}")
        refs.append({
            "path": str(relative),
            "sha256": actual,
            "role": "pinned_source",
        })
    for relative in (
        CONFIG_RELATIVE_PATH,
        ANNOTATION_CONTRACT_RELATIVE_PATH,
        *[str(item) for item in config.get("historical_references") or []],
    ):
        target = root / relative
        if not target.is_file():
            errors.append(f"context_source_missing:{relative}")
            continue
        refs.append({
            "path": relative,
            "sha256": sha256_file(target),
            "role": (
                "experiment_contract"
                if relative in {CONFIG_RELATIVE_PATH, ANNOTATION_CONTRACT_RELATIVE_PATH}
                else "historical_context_reference"
            ),
        })
    deduplicated = {item["path"]: item for item in refs}
    return [deduplicated[key] for key in sorted(deduplicated)], errors


def chart_type_decision(
    chart_type: str | None,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Enable guarded binding evidence only for explicitly scoped chart types."""
    normalized = str(chart_type or "unknown").strip().lower() or "unknown"
    enabled = {
        str(item).strip().lower()
        for item in policy.get("enabled_chart_types") or []
    }
    disabled = {
        str(item).strip().lower()
        for item in policy.get("known_disabled_chart_types") or []
    }
    if normalized in enabled:
        return {
            "chart_type": normalized,
            "eligible": True,
            "behavior": "enabled_guarded_candidate",
            "reason": "explicitly_enabled_chart_type",
        }
    if normalized in disabled:
        return {
            "chart_type": normalized,
            "eligible": False,
            "behavior": str(policy.get("unknown_behavior") or "abstain"),
            "reason": "known_disabled_chart_type",
        }
    return {
        "chart_type": normalized,
        "eligible": False,
        "behavior": str(policy.get("unknown_behavior") or "abstain"),
        "reason": "unknown_chart_type_fail_closed",
    }


def _dominant_background(pixels: np.ndarray) -> np.ndarray:
    values_array = np.asarray(pixels).reshape(-1, 3)
    if values_array.size == 0:
        return np.zeros(3, dtype=float)
    quantized = (values_array // 16).astype(np.int32)
    keys = quantized[:, 0] * 256 + quantized[:, 1] * 16 + quantized[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    mode_key = values[int(np.argmax(counts))]
    background_pixels = values_array[keys == mode_key]
    return np.median(background_pixels.astype(float), axis=0)


def _run_lengths(indices: np.ndarray) -> list[int]:
    if len(indices) == 0:
        return []
    runs: list[int] = []
    current = 1
    previous = int(indices[0])
    for value in indices[1:]:
        integer = int(value)
        if integer == previous + 1:
            current += 1
        else:
            runs.append(current)
            current = 1
        previous = integer
    runs.append(current)
    return runs


def classify_line_style(
    column_occupancy: np.ndarray,
    extraction: Mapping[str, Any],
) -> dict[str, Any]:
    """Classify interrupted ink runs without treating long failures as a style."""
    occupied = np.asarray(column_occupancy, dtype=bool).reshape(-1)
    indices = np.flatnonzero(occupied)
    if len(indices) == 0:
        return {
            "line_style": "unreadable",
            "style_status": "unreadable",
            "gap_run_count": 0,
            "median_on_run_px": None,
            "median_gap_px": None,
        }
    on_runs = _run_lengths(indices)
    on_median = float(np.median(on_runs))
    gaps: list[int] = []
    for left, right in zip(indices[:-1], indices[1:]):
        delta = int(right) - int(left) - 1
        if delta > 0:
            gaps.append(delta)
    if not gaps:
        return {
            "line_style": "solid",
            "style_status": "assessed",
            "gap_run_count": 0,
            "median_on_run_px": round(on_median, 3),
            "median_gap_px": 0.0,
        }
    gap_median = float(np.median(gaps)) if gaps else 0.0
    minimum_gap_runs = max(1, int(extraction.get("style_min_gap_runs") or 3))
    dotted_max_run = float(extraction.get("style_dotted_max_median_run_px") or 12.0)
    dashed_max_run = float(extraction.get("style_dashed_max_median_run_px") or 100.0)
    dashed_min_gap = float(extraction.get("style_dashed_min_median_gap_px") or 20.0)
    if len(gaps) >= minimum_gap_runs:
        if on_median <= dotted_max_run:
            style = "dotted"
        elif on_median <= dashed_max_run and gap_median >= dashed_min_gap:
            style = "dashed"
        else:
            style = "interrupted"
    else:
        style = "interrupted"
    return {
        "line_style": style,
        "style_status": "assessed" if style in KNOWN_LINE_STYLES else "interrupted",
        "gap_run_count": len(gaps),
        "median_on_run_px": round(on_median, 3),
        "median_gap_px": round(gap_median, 3),
    }


def extract_swatch_signature(
    image: np.ndarray,
    box: Sequence[float] | None,
    extraction: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract color and line-style evidence from a supplied legend swatch box."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return {"readable": False, "reason": "image_unavailable"}
    if not isinstance(box, Sequence) or len(box) < 4:
        return {"readable": False, "reason": "invalid_swatch_box"}
    try:
        x0, y0, x1, y1 = (int(round(float(value))) for value in box[:4])
    except (TypeError, ValueError):
        return {"readable": False, "reason": "invalid_swatch_box"}
    height, width = image.shape[:2]
    x0, x1 = sorted((max(0, min(width, x0)), max(0, min(width, x1))))
    y0, y1 = sorted((max(0, min(height, y0)), max(0, min(height, y1))))
    if (x1 - x0) < 1 or (y1 - y0) < 1:
        return {"readable": False, "reason": "swatch_box_out_of_bounds"}
    crop = image[y0 : y1 + 1, x0 : x1 + 1]
    pixels = crop.reshape(-1, 3).astype(float)
    background = _dominant_background(crop)
    distances = np.linalg.norm(pixels - background, axis=1)
    peak = float(np.percentile(distances, 98)) if len(distances) else 0.0
    min_contrast = float(extraction.get("min_swatch_contrast") or 18.0)
    if peak < min_contrast:
        return {
            "readable": False,
            "reason": "insufficient_swatch_contrast",
            "contrast": _rounded(peak, 3),
        }
    ink_fraction = float(extraction.get("ink_threshold_fraction_of_peak") or 0.55)
    core_fraction = float(extraction.get("core_threshold_fraction_of_peak") or 0.80)
    ink_mask = distances >= max(min_contrast, peak * ink_fraction)
    core_mask = distances >= max(min_contrast, peak * core_fraction)
    ink_pixels = int(ink_mask.sum())
    minimum_ink = int(extraction.get("min_swatch_ink_pixels") or 12)
    if ink_pixels < minimum_ink:
        return {
            "readable": False,
            "reason": "insufficient_swatch_ink_pixels",
            "ink_pixels": ink_pixels,
            "contrast": _rounded(peak, 3),
        }
    color_mask = core_mask if int(core_mask.sum()) > 0 else ink_mask
    color = np.median(pixels[color_mask], axis=0)
    ink_image = ink_mask.reshape(crop.shape[:2])
    column_occupancy = ink_image.any(axis=0)
    style = classify_line_style(column_occupancy, extraction)
    return {
        "readable": True,
        "color_bgr": [_rounded(value, 3) for value in color],
        "color_contrast": _rounded(peak, 3),
        "ink_pixels": ink_pixels,
        **style,
        "marker": "unknown",
        "marker_status": "not_assessed",
        "extraction_box": [x0, y0, x1, y1],
    }


def extract_curve_signature(
    image: np.ndarray,
    instance_mask: np.ndarray,
    centerline_mask: np.ndarray,
    extraction: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract curve color and style from supplied instance/centerline masks."""
    if image is None or image.size == 0:
        return {"readable": False, "reason": "image_unavailable"}
    mask = np.asarray(instance_mask) > 0
    centerline = np.asarray(centerline_mask) > 0
    if mask.shape != image.shape[:2] or centerline.shape != image.shape[:2]:
        return {"readable": False, "reason": "mask_shape_mismatch"}
    ink_pixels = int(mask.sum())
    minimum_ink = int(extraction.get("min_curve_ink_pixels") or 12)
    if ink_pixels < minimum_ink:
        return {
            "readable": False,
            "reason": "insufficient_curve_ink_pixels",
            "ink_pixels": ink_pixels,
        }
    pixels = image[mask].astype(float)
    if len(pixels) == 0:
        return {"readable": False, "reason": "empty_curve_mask"}
    color = np.median(pixels, axis=0)
    if int(centerline.sum()) == 0:
        style = {
            "line_style": "unreadable",
            "style_status": "unreadable",
            "gap_run_count": 0,
            "median_on_run_px": None,
            "median_gap_px": None,
        }
    else:
        column_occupancy = centerline.any(axis=0)
        style = classify_line_style(column_occupancy, extraction)
    return {
        "readable": True,
        "color_bgr": [_rounded(value, 3) for value in color],
        "ink_pixels": ink_pixels,
        **style,
        "marker": "unknown",
        "marker_status": "not_assessed",
    }


def _color_similarity(
    left: Sequence[float],
    right: Sequence[float],
    extraction: Mapping[str, Any],
) -> tuple[float, float]:
    denominator = float(extraction.get("color_distance_denominator") or 441.6729559300637)
    raw_distance = float(
        np.linalg.norm(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))
    )
    normalized = raw_distance / denominator if denominator > 0 else 0.0
    return raw_distance, normalized


def _score_guarded_candidate(
    entry_signature: Mapping[str, Any],
    curve_signature: Mapping[str, Any],
    *,
    entry_panel: str,
    curve_panel: str,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    extraction = config.get("extraction") or {}
    binding = config.get("binding") or {}
    if not entry_signature.get("readable") or not curve_signature.get("readable"):
        return {"eligible": False, "reason": "unreadable_signature"}
    if entry_panel != curve_panel:
        return {"eligible": False, "reason": "panel_mismatch"}
    raw_distance, normalized = _color_similarity(
        entry_signature["color_bgr"],
        curve_signature["color_bgr"],
        extraction,
    )
    max_distance = float(binding.get("max_color_distance_normalized") or 0.12)
    if normalized > max_distance:
        return {
            "eligible": False,
            "reason": "color_distance_exceeded",
            "color_distance_normalized": _rounded(normalized),
        }
    color_similarity = max(0.0, 1.0 - normalized / max_distance) if max_distance > 0 else 0.0
    entry_style = str(entry_signature.get("line_style") or "unreadable")
    curve_style = str(curve_signature.get("line_style") or "unreadable")
    style_config = binding.get("style_similarity") or {}
    if entry_style in KNOWN_LINE_STYLES and curve_style in KNOWN_LINE_STYLES:
        if entry_style == curve_style:
            style_similarity = float(style_config.get("matched") or 1.0)
            style_status = "matched"
            style_basis = "line_style_match"
        else:
            if bool(style_config.get("hard_reject_mismatch", True)):
                return {
                    "eligible": False,
                    "reason": "style_mismatch",
                    "style_mismatch": True,
                    "color_distance_normalized": _rounded(normalized),
                    "style_pair": [entry_style, curve_style],
                }
            style_similarity = float(style_config.get("mismatch") or 0.0)
            style_status = "mismatch"
            style_basis = "line_style_mismatch"
    else:
        style_similarity = float(style_config.get("unavailable_or_interrupted") or 0.5)
        style_status = "unavailable"
        style_basis = "line_style_unavailable"
    weights = binding.get("weights") or {}
    color_weight = float(weights.get("color_similarity") or 0.8)
    style_weight = float(weights.get("line_style_similarity") or 0.2)
    total_weight = color_weight + style_weight
    score = (
        (color_weight * color_similarity + style_weight * style_similarity) / total_weight
        if total_weight > 0
        else 0.0
    )
    evidence_types = ["line_color"]
    if style_status == "matched":
        evidence_types.append("line_style")
    return {
        "eligible": True,
        "curve_panel": curve_panel,
        "color_distance_raw": _rounded(raw_distance, 3),
        "color_distance_normalized": _rounded(normalized),
        "color_similarity": _rounded(color_similarity),
        "style_status": style_status,
        "style_basis": style_basis,
        "style_pair": [entry_style, curve_style],
        "style_similarity": _rounded(style_similarity),
        "evidence_score": _rounded(score),
        "evidence_types": evidence_types,
    }


def _abstained_result(
    *,
    method: str,
    reason: str,
    chart_decision: Mapping[str, Any] | None = None,
    candidates: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "method": method,
        "binding_status": "abstained",
        "abstained": True,
        "review_required": True,
        "candidate_proposal": False,
        "curve_id": None,
        "curve_panel_id": None,
        "evidence_score": None,
        "evidence_types": [],
        "abstain_reason": reason,
        "review_reason": None,
        "chart_type_decision": dict(chart_decision) if chart_decision else None,
        "top_candidates": [dict(item) for item in (candidates or [])[:3]],
    }


def bind_legend_entry(
    entry: Mapping[str, Any],
    curves: Sequence[Mapping[str, Any]],
    *,
    method: str,
    chart_type: str | None,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind one observed legend entry to supplied curve signatures under a policy."""
    extraction = config.get("extraction") or {}
    binding = config.get("binding") or {}
    entry_signature = entry.get("swatch_signature") or {}
    if not entry_signature.get("readable"):
        return _abstained_result(method=method, reason="swatch_unreadable")
    readable_curves = [
        dict(item)
        for item in curves
        if (item.get("signature") or {}).get("readable")
    ]
    if not readable_curves:
        return _abstained_result(method=method, reason="no_readable_curves")
    entry_panel = str(entry.get("panel_id") or "")

    if method == "legacy_color_only_global":
        scored = []
        for curve in readable_curves:
            raw, normalized = _color_similarity(
                entry_signature["color_bgr"],
                curve["signature"]["color_bgr"],
                extraction,
            )
            scored.append({
                "curve_id": str(curve["curve_id"]),
                "curve_panel_id": str(curve.get("panel_id") or ""),
                "color_distance_raw": _rounded(raw, 3),
                "color_distance_normalized": _rounded(normalized),
                "evidence_score": _rounded(max(0.0, 1.0 - normalized)),
                "evidence_types": ["line_color"],
                "panel_match": str(curve.get("panel_id") or "") == entry_panel,
            })
        scored.sort(key=lambda item: (
            float(item["color_distance_normalized"] or 0.0),
            item["curve_id"],
        ))
        best = scored[0]
        return {
            "method": method,
            "binding_status": "bound",
            "abstained": False,
            "review_required": False,
            "candidate_proposal": True,
            "curve_id": best["curve_id"],
            "curve_panel_id": best["curve_panel_id"],
            "evidence_score": best["evidence_score"],
            "evidence_types": best["evidence_types"],
            "abstain_reason": None,
            "review_reason": None,
            "chart_type_decision": None,
            "top_candidates": scored[:3],
        }

    chart_decision = chart_type_decision(chart_type, config.get("chart_type_policy") or {})
    if not chart_decision["eligible"]:
        return _abstained_result(
            method=method,
            reason="chart_type_not_enabled",
            chart_decision=chart_decision,
        )
    require_panel_match = bool(binding.get("require_panel_match", True))
    eligible_candidates: list[dict[str, Any]] = []
    rejected_candidates: list[dict[str, Any]] = []
    for curve in readable_curves:
        curve_panel = str(curve.get("panel_id") or "")
        if require_panel_match and curve_panel != entry_panel:
            rejected_candidates.append({
                "curve_id": str(curve["curve_id"]),
                "curve_panel_id": curve_panel,
                "eligible": False,
                "reason": "panel_mismatch",
            })
            continue
        scored = _score_guarded_candidate(
            entry_signature,
            curve["signature"],
            entry_panel=entry_panel,
            curve_panel=curve_panel,
            config=config,
        )
        item = {
            "curve_id": str(curve["curve_id"]),
            "curve_panel_id": curve_panel,
            **scored,
        }
        if scored.get("eligible"):
            eligible_candidates.append(item)
        else:
            rejected_candidates.append(item)
    eligible_candidates.sort(key=lambda item: (
        -float(item.get("evidence_score") or 0.0),
        item["curve_id"],
    ))
    if not eligible_candidates:
        reason = "no_supported_candidate"
        if any(item.get("reason") == "style_mismatch" for item in rejected_candidates):
            reason = "style_mismatch"
        return _abstained_result(
            method=method,
            reason=reason,
            chart_decision=chart_decision,
            candidates=rejected_candidates,
        )
    top = eligible_candidates[0]
    second_score = (
        float(eligible_candidates[1].get("evidence_score") or 0.0)
        if len(eligible_candidates) > 1
        else 0.0
    )
    margin = float(top.get("evidence_score") or 0.0) - second_score
    ambiguity_margin = float(binding.get("ambiguity_margin") or 0.12)
    minimum_score = float(binding.get("min_evidence_score") or 0.72)
    if len(eligible_candidates) > 1 and margin < ambiguity_margin:
        return _abstained_result(
            method=method,
            reason="ambiguous_candidate",
            chart_decision=chart_decision,
            candidates=eligible_candidates,
        )
    if float(top.get("evidence_score") or 0.0) < minimum_score:
        return _abstained_result(
            method=method,
            reason="evidence_score_below_threshold",
            chart_decision=chart_decision,
            candidates=eligible_candidates,
        )
    return {
        "method": method,
        "binding_status": "needs_review",
        "abstained": False,
        "review_required": True,
        "candidate_proposal": True,
        "curve_id": top["curve_id"],
        "curve_panel_id": top["curve_panel_id"],
        "evidence_score": top.get("evidence_score"),
        "evidence_types": list(top.get("evidence_types") or []),
        "abstain_reason": None,
        "review_reason": "requires_legend_text_or_human_confirmation",
        "chart_type_decision": chart_decision,
        "top_candidates": eligible_candidates[:3],
        "rejected_candidates": rejected_candidates[:3],
        "ambiguity_margin": _rounded(margin),
    }


def _binding_has_independent_evidence(result: Mapping[str, Any]) -> bool:
    return bool(set(result.get("evidence_types") or []) & INDEPENDENT_EVIDENCE_TYPES)


def summarize_binding_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    """Aggregate proposal agreement, abstention and unsupported-reported metrics."""
    total = len(rows)
    reported: list[Mapping[str, Any]] = []
    proposals: list[Mapping[str, Any]] = []
    abstained = 0
    review_required = 0
    panel_leakage = 0
    unreviewed_proposals = 0
    style_mismatch_proposals = 0
    latencies: list[float] = []
    for row in rows:
        result = row.get("result") or {}
        status = str(result.get("binding_status") or "")
        if status == "abstained":
            abstained += 1
        if status in {"bound", "confirmed_human"}:
            reported.append(row)
        if result.get("candidate_proposal") or status in {"bound", "needs_review", "confirmed_human"}:
            if result.get("curve_id"):
                proposals.append(row)
            if status in {"bound", "needs_review"} and not result.get("review_required"):
                unreviewed_proposals += 1
            if "style_mismatch" in (result.get("evidence_types") or []):
                style_mismatch_proposals += 1
        if status == "needs_review":
            review_required += 1
        if (
            result.get("curve_id")
            and result.get("curve_panel_id")
            and str(result.get("curve_panel_id")) != str(row.get("panel_id") or "")
        ):
            panel_leakage += 1
        latency = row.get("latency_ms")
        if latency is not None:
            latencies.append(float(latency))

    def correct_proposals(records: Sequence[Mapping[str, Any]]) -> int:
        return sum(
            1
            for row in records
            if str((row.get("result") or {}).get("curve_id") or "")
            == str(row.get("truth_curve_id") or "")
        )

    proposal_correct = correct_proposals(proposals)
    reported_correct = correct_proposals(reported)
    unsupported = [
        row for row in reported
        if not _binding_has_independent_evidence(row.get("result") or {})
    ]
    reported_accuracy = reported_correct / len(reported) if reported else None
    candidate_agreement = proposal_correct / len(proposals) if proposals else None
    unsupported_rate = len(unsupported) / len(reported) if reported else None
    return {
        "method": method,
        "denominator_total": total,
        "reported_binding_count": len(reported),
        "supported_reported_binding_count": len(reported) - len(unsupported),
        "unsupported_binding_count": len(unsupported),
        "unsupported_binding_rate": _rounded(unsupported_rate),
        "proposal_count": len(proposals),
        "proposal_coverage": _rounded(len(proposals) / total if total else 0.0),
        "candidate_proposal_agreement": _rounded(candidate_agreement),
        "correct_proposal_count": proposal_correct,
        "wrong_proposal_count": len(proposals) - proposal_correct,
        "reported_binding_accuracy": _rounded(reported_accuracy),
        "confirmed_binding_accuracy": None,
        "binding_accuracy": None,
        "binding_accuracy_null_reason": (
            "No human-confirmed binding is emitted; synthetic candidates remain proposals "
            "and are reported as candidate proposal agreement only."
        ),
        "abstention_count": abstained,
        "abstention_rate": _rounded(abstained / total if total else 0.0),
        "human_review_count": review_required,
        "human_review_rate": _rounded(review_required / total if total else 0.0),
        "unreviewed_proposal_count": unreviewed_proposals,
        "style_mismatch_proposal_count": style_mismatch_proposals,
        "panel_leakage_count": panel_leakage,
        "latency_ms": _latency_summary(latencies),
        "claim_scope": "deterministic_generator_domain_candidate_agreement_not_human_gold",
    }


def evaluate_candidate_gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate a guarded candidate without treating abstention as correctness."""
    checks: dict[str, bool] = {}
    unsupported_limit = float(gate.get("maximum_unsupported_binding_rate") or 0.0)
    unsupported_rate = candidate.get("unsupported_binding_rate")
    checks["unsupported_binding_rate_within_limit"] = (
        int(candidate.get("reported_binding_count") or 0) == 0
        if unsupported_rate is None
        else float(unsupported_rate) <= unsupported_limit + 1e-9
    )
    checks["panel_leakage_zero"] = (
        int(candidate.get("panel_leakage_count") or 0)
        <= int(gate.get("maximum_panel_leakage_count") or 0)
    )
    checks["style_mismatch_proposals_within_limit"] = (
        int(candidate.get("style_mismatch_proposal_count") or 0)
        <= int(gate.get("maximum_style_mismatch_proposals") or 0)
    )
    checks["all_proposals_require_review"] = (
        int(candidate.get("unreviewed_proposal_count") or 0)
        <= int(gate.get("maximum_unreviewed_proposal_count") or 0)
    )
    checks["proposal_coverage_within_floor"] = (
        float(candidate.get("proposal_coverage") or 0.0)
        >= float(gate.get("minimum_proposal_coverage") or 0.0) - 1e-9
    )
    baseline_agreement = baseline.get("candidate_proposal_agreement")
    candidate_agreement = candidate.get("candidate_proposal_agreement")
    required_gain = float(gate.get("minimum_accuracy_over_baseline") or 0.0)
    checks["candidate_agreement_not_below_baseline"] = (
        baseline_agreement is not None
        and candidate_agreement is not None
        and float(candidate_agreement) + 1e-9
        >= float(baseline_agreement) + required_gain
    )
    failures = [name for name, passed in checks.items() if not passed]
    return {
        "passed": not failures,
        "checks": checks,
        "failures": failures,
        "selection_on_this_split_allowed": False,
    }


def audit_governance_legend_truth(
    project_root: str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Read governed manifests and report the actual legend-label gap without inference."""
    root = Path(project_root).expanduser().resolve()
    dataset_root = root / str((config.get("scope") or {})["governance_dataset"])
    dataset_manifest = read_json(dataset_root / "dataset_manifest.json")
    samples = read_jsonl(dataset_root / "manifest.jsonl")
    labels = read_jsonl(dataset_root / "label_manifest.jsonl")
    sample_by_id = {str(row.get("sample_id")): row for row in samples}
    label_by_id = {str(row.get("sample_id")): row for row in labels}
    split_label_counts: Counter[str] = Counter()
    split_sample_counts: Counter[str] = Counter()
    split_curve_counts: Counter[str] = Counter()
    legend_tasks = 0
    legend_payloads = 0
    legend_sample_ids: set[str] = set()
    for sample in samples:
        split = str(sample.get("split") or "unknown")
        split_sample_counts[split] += 1
        split_curve_counts[split] += int(sample.get("annotation_curve_count") or 0)
    for sample_id, label in label_by_id.items():
        sample = sample_by_id.get(sample_id) or {}
        split = str(sample.get("split") or "unknown")
        task_labels = {str(item).lower() for item in label.get("task_labels") or []}
        if "legend" in task_labels:
            legend_tasks += 1
            legend_sample_ids.add(sample_id)
        if label.get("legend"):
            legend_payloads += 1
            legend_sample_ids.add(sample_id)
    for sample_id in legend_sample_ids:
        sample = sample_by_id.get(sample_id) or {}
        split = str(sample.get("split") or "unknown")
        split_label_counts[split] += 1
    label_origin_counts = Counter(
        str(row.get("label_origin") or "unknown") for row in labels
    )
    return {
        "dataset_path": str((config.get("scope") or {})["governance_dataset"]),
        "dataset_version": dataset_manifest.get("dataset_version"),
        "dataset_digest": dataset_manifest.get("dataset_digest"),
        "holdout_locked": bool(dataset_manifest.get("holdout_locked")),
        "holdout_evaluated": False,
        "sample_count": int(dataset_manifest.get("sample_count") or len(samples)),
        "curve_count": int(dataset_manifest.get("curve_count") or 0),
        "sample_counts_by_split": dict(sorted(split_sample_counts.items())),
        "curve_counts_by_split": dict(sorted(split_curve_counts.items())),
        "label_origin_counts": dict(sorted(label_origin_counts.items())),
        "legend_task_label_count": legend_tasks,
        "legend_payload_count": legend_payloads,
        "legend_label_count": len(legend_sample_ids),
        "legend_label_count_by_split": dict(sorted(split_label_counts.items())),
        "governed_accuracy_reportable": False,
        "readiness": "requires_supervised_legend_truth",
        "blocking_reason": (
            "The governed stage4-v1 manifests contain zero legend binding labels; "
            "synthetic mapping is evaluation-relevant only and cannot replace real-paper truth."
        ),
    }


def _load_mask(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def _scenario_chart_type(scenario: str, config: Mapping[str, Any]) -> str:
    mapping = (config.get("chart_type_policy") or {}).get(
        "synthetic_scenario_chart_types"
    ) or {}
    return str(mapping.get(scenario) or "unknown")


def evaluate_synthetic_legend_binding(
    project_root: str | Path,
    benchmark_root: str | Path,
    config: Mapping[str, Any],
    *,
    split: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate supplied-box binding on a frozen synthetic split."""
    root = Path(project_root).expanduser().resolve()
    bench = Path(benchmark_root).expanduser().resolve()
    extraction = config.get("extraction") or {}
    candidate_configs = list((config.get("binding") or {}).get("candidates") or [])
    samples = [
        sample for sample in load_synthetic_samples(bench)
        if str(sample.get("split") or "") == split
    ]
    samples.sort(key=lambda item: str(item.get("sample_id") or ""))
    rows: list[dict[str, Any]] = []
    sample_summaries: list[dict[str, Any]] = []

    for sample in samples:
        image_path = bench / str(sample.get("image_path") or "")
        image = cv2.imread(str(image_path)) if image_path.is_file() else None
        if image is None:
            raise ModelOptimizationError(
                "wp10_5_synthetic_image_missing",
                f"synthetic image unavailable for {sample.get('sample_id')}",
            )
        curve_records: list[dict[str, Any]] = []
        mask_by_id = {
            str(item.get("curve_id")): item
            for item in sample.get("instance_masks") or []
            if isinstance(item, Mapping)
        }
        center_by_id = {
            str(item.get("curve_id")): item
            for item in sample.get("centerlines") or []
            if isinstance(item, Mapping)
        }
        for curve_id, mask_record in sorted(mask_by_id.items()):
            mask = _load_mask(bench / str(mask_record.get("path") or ""))
            center_record = center_by_id.get(curve_id) or {}
            centerline = _load_mask(bench / str(center_record.get("path") or ""))
            signature = (
                extract_curve_signature(image, mask, centerline, extraction)
                if mask is not None and centerline is not None
                else {"readable": False, "reason": "curve_geometry_unavailable"}
            )
            curve_records.append({
                "curve_id": curve_id,
                "panel_id": str(mask_record.get("panel_id") or ""),
                "signature": signature,
            })

        truth_bindings = list(sample.get("legend_to_curve_mapping") or [])
        scenario = str(sample.get("scenario") or "unknown")
        chart_type = _scenario_chart_type(scenario, config)
        for index, truth in enumerate(truth_bindings):
            entry_id = f"{sample.get('sample_id')}:legend_{index + 1:03d}"
            entry = {
                "legend_entry_id": entry_id,
                "panel_id": str(truth.get("panel_id") or ""),
                "swatch_box": list(truth.get("swatch_box") or []),
                "swatch_signature": extract_swatch_signature(
                    image,
                    truth.get("swatch_box") or [],
                    extraction,
                ),
            }
            for candidate in candidate_configs:
                started = time.perf_counter()
                result = bind_legend_entry(
                    entry,
                    curve_records,
                    method=str(candidate.get("method") or ""),
                    chart_type=chart_type,
                    config=config,
                )
                latency_ms = (time.perf_counter() - started) * 1000.0
                rows.append({
                    "schema_version": "mat-ai/wp10.5-binding-row/v1",
                    "sample_id": str(sample.get("sample_id") or ""),
                    "scenario": scenario,
                    "scenario_family": str(sample.get("scenario_family") or ""),
                    "chart_type": chart_type,
                    "legend_entry_id": entry_id,
                    "legend_box": list(truth.get("legend_box") or []),
                    "swatch_box": list(truth.get("swatch_box") or []),
                    "panel_id": str(truth.get("panel_id") or ""),
                    "swatch_signature": entry["swatch_signature"],
                    "oracle_input_scope": (
                        "legend box and curve instance/centerline are supplied by the frozen "
                        "generator; localization and curve detection are not evaluated"
                    ),
                    "truth_curve_id": str(truth.get("curve_id") or ""),
                    "truth_label": str(truth.get("label") or ""),
                    "candidate_id": str(candidate.get("candidate_id") or ""),
                    "latency_ms": _rounded(latency_ms, 6),
                    "result": result,
                })
        sample_summaries.append({
            "sample_id": str(sample.get("sample_id") or ""),
            "scenario": scenario,
            "chart_type": chart_type,
            "curve_count": len(curve_records),
            "legend_entry_count": len(truth_bindings),
        })

    summaries: dict[str, Any] = {}
    for candidate in candidate_configs:
        candidate_id = str(candidate.get("candidate_id") or "")
        method = str(candidate.get("method") or "")
        selected_rows = [
            row for row in rows if row.get("candidate_id") == candidate_id
        ]
        summaries[candidate_id] = summarize_binding_results(
            selected_rows,
            method=method,
        )
    benchmark_summary = {
        "benchmark_id": "wp9-independent-reference-v1",
        "split": split,
        "samples": len(samples),
        "legend_entries": sum(item["legend_entry_count"] for item in sample_summaries),
        "curves": sum(item["curve_count"] for item in sample_summaries),
        "scenarios": dict(sorted(Counter(
            item["scenario"] for item in sample_summaries
        ).items())),
        "oracle_input_scope": [
            "legend_box",
            "swatch_box",
            "legend_panel_id",
            "curve_instance_mask",
            "curve_centerline",
            "curve_panel_id",
        ],
        "claim_scope": "deterministic_generator_domain_candidate_agreement_only",
    }
    return {
        "dataset": benchmark_summary,
        "candidates": summaries,
        "baseline_candidate_id": candidate_configs[0]["candidate_id"],
        "guarded_candidate_id": candidate_configs[-1]["candidate_id"],
    }, rows


def _control_signature(
    color_bgr: Sequence[float],
    line_style: str,
    *,
    readable: bool = True,
) -> dict[str, Any]:
    if not readable:
        return {"readable": False, "reason": "controlled_unreadable_signature"}
    return {
        "readable": True,
        "color_bgr": [float(value) for value in color_bgr],
        "line_style": line_style,
        "style_status": "assessed" if line_style in KNOWN_LINE_STYLES else "interrupted",
        "marker": "unknown",
        "marker_status": "not_assessed",
    }


def evaluate_control_cases(config: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic fail-closed controls that do not depend on generator pixels."""
    red = [20.0, 20.0, 220.0]
    blue = [220.0, 40.0, 20.0]
    controls = [
        {
            "control_id": "cross_panel_same_color",
            "entry_panel": "panel_1",
            "entry": _control_signature(red, "solid"),
            "curves": [
                {"curve_id": "curve_other_panel", "panel_id": "panel_2", "signature": _control_signature(red, "solid")},
                {"curve_id": "curve_same_panel", "panel_id": "panel_1", "signature": _control_signature(blue, "solid")},
            ],
            "expected_guarded_status": "abstained",
            "expected_guarded_curve_id": None,
        },
        {
            "control_id": "same_panel_duplicate_color",
            "entry_panel": "panel_1",
            "entry": _control_signature(red, "solid"),
            "curves": [
                {"curve_id": "curve_a", "panel_id": "panel_1", "signature": _control_signature(red, "solid")},
                {"curve_id": "curve_b", "panel_id": "panel_1", "signature": _control_signature(red, "solid")},
            ],
            "expected_guarded_status": "abstained",
            "expected_guarded_curve_id": None,
        },
        {
            "control_id": "style_mismatch",
            "entry_panel": "panel_1",
            "entry": _control_signature(red, "solid"),
            "curves": [
                {"curve_id": "curve_dashed", "panel_id": "panel_1", "signature": _control_signature(red, "dashed")},
            ],
            "expected_guarded_status": "abstained",
            "expected_guarded_curve_id": None,
        },
        {
            "control_id": "style_supported_proposal",
            "entry_panel": "panel_1",
            "entry": _control_signature(red, "dashed"),
            "curves": [
                {"curve_id": "curve_match", "panel_id": "panel_1", "signature": _control_signature(red, "dashed")},
            ],
            "expected_guarded_status": "needs_review",
            "expected_guarded_curve_id": "curve_match",
        },
        {
            "control_id": "unique_color_proposal",
            "entry_panel": "panel_1",
            "entry": _control_signature(red, "solid"),
            "curves": [
                {"curve_id": "curve_match", "panel_id": "panel_1", "signature": _control_signature(red, "solid")},
                {"curve_id": "curve_other", "panel_id": "panel_1", "signature": _control_signature(blue, "solid")},
            ],
            "expected_guarded_status": "needs_review",
            "expected_guarded_curve_id": "curve_match",
        },
        {
            "control_id": "unreadable_swatch",
            "entry_panel": "panel_1",
            "entry": _control_signature(red, "solid", readable=False),
            "curves": [
                {"curve_id": "curve_match", "panel_id": "panel_1", "signature": _control_signature(red, "solid")},
            ],
            "expected_guarded_status": "abstained",
            "expected_guarded_curve_id": None,
        },
    ]
    wells: list[dict[str, Any]] = []
    for case in controls:
        entry = {
            "legend_entry_id": case["control_id"],
            "panel_id": case["entry_panel"],
            "swatch_signature": case["entry"],
        }
        baseline = bind_legend_entry(
            entry,
            case["curves"],
            method="legacy_color_only_global",
            chart_type="functional_line_chart",
            config=config,
        )
        guarded = bind_legend_entry(
            entry,
            case["curves"],
            method="guarded_multi_evidence",
            chart_type="functional_line_chart",
            config=config,
        )
        passed = (
            guarded.get("binding_status") == case["expected_guarded_status"]
            and guarded.get("curve_id") == case["expected_guarded_curve_id"]
        )
        wells.append({
            "schema_version": "mat-ai/wp10.5-control-row/v1",
            "control_id": case["control_id"],
            "expected_guarded_status": case["expected_guarded_status"],
            "expected_guarded_curve_id": case["expected_guarded_curve_id"],
            "passed": passed,
            "legacy_color_only": baseline,
            "guarded_multi_evidence": guarded,
        })
    return {
        "control_count": len(wells),
        "passed_control_count": sum(1 for row in wells if row["passed"]),
        "all_passed": all(row["passed"] for row in wells),
    }, wells


def _candidate_metrics(section: Mapping[str, Any], candidate_id: str) -> dict[str, Any]:
    candidates = section.get("candidates") or {}
    value = candidates.get(candidate_id)
    if not isinstance(value, Mapping):
        raise ModelOptimizationError(
            "wp10_5_candidate_missing",
            f"missing candidate metrics: {candidate_id}",
        )
    return dict(value)


def _build_annotation_plan(
    report: Mapping[str, Any],
) -> str:
    governance = report.get("governance_gap") or {}
    return "\n".join([
        "# Legend Binding 真实论文标注与人工复核计划",
        "",
        "本计划只定义后续数据治理规则，不创建标签、不训练模型，也不改变现有数据拆分。",
        "",
        "## 当前事实",
        "",
        f"- 治理数据 `{governance.get('dataset_version')}` 共 {governance.get('sample_count')} 个样本，legend 标签数为 {governance.get('legend_label_count')}。",
        "- 冻结 WP9 合成集可以验证框内颜色/线型证据和弃权逻辑，但不能替代真实论文人工真值。",
        "- 本轮即使产出合成域候选关联，也一律保留 `needs_review`，不输出材料相、元素或样品身份结论。",
        "",
        "## 标注对象与字段",
        "",
        "每条记录至少包含：`annotation_id`、`sample_id`、`paper_group_id`、`source_image_sha256`、`legend_entry_id`、`curve_id`、`panel_id`、`legend_box_pixels`、`swatch_box_pixels`、`curve_instance_mask_sha256`、`binding_status`、`binding_basis`、`evidence_types`、`abstain_reason`、`annotator_id` 和 `annotated_at`。",
        "",
        "颜色只能作为证据之一。要把记录标为 `accepted`，至少还需要图例文字、线型、标记符、明确 panel 对应关系或人工目视复核中的一种非颜色证据。只有颜色相似的记录最多标记为 `needs_review`。",
        "",
        "## 双人标注与隔离",
        "",
        "- 两名标注员独立完成同一批图例条目，不得互相查看结果。",
        "- 两人不一致时由第三方仲裁，保留原始记录和修订链。",
        "- 按 `paper_group_id` 隔离 Train、Validation 与 Holdout，防止同一论文的近似图跨集合泄漏。",
        "- Holdout 在完成标注、复核、去重和权限记录后锁定；锁定后只允许一次受控评估。",
        "- 每条记录必须绑定论文、PDF、页、Figure、Panel 和图像 SHA-256，并具有可核验的图片使用权限。",
        "",
        "## 进入准确率评估的条件",
        "",
        "只有同时满足双人标注、冲突仲裁、paper-group 隔离、Holdout 锁定、图片授权和哈希绑定后，才可以计算真实论文上的 `binding_accuracy`、`unsupported_binding_rate`、`abstention_rate` 和 `human_review_rate`。任何模型候选、伪标签或合成映射都不能填入人工真值字段。",
        "",
    ])


def _build_review_policy(report: Mapping[str, Any]) -> str:
    conclusion = report.get("conclusion") or {}
    return "\n".join([
        "# WP10.5 Legend Binding 人工复核策略",
        "",
        f"- 当前候选状态：`{conclusion.get('candidate_status')}`。",
        "- `needs_review`：给出了具体曲线候选，但证据只来自受控合成输入或颜色/线型启发式，必须由人工确认。",
        "- `abstained`：没有稳定候选，或存在面板冲突、颜色歧义、线型冲突、图型未启用、swatch/曲线不可读等情况。",
        "- 人工复核时先看 panel 和图例文字，再核对颜色、线型和标记符；不得根据颜色直接推断 Al、Fe、相组成、价态或样品身份。",
        "- 修改结论必须走不可变 Revision，保留原候选、证据分数、弃权原因和 Reviewer ID。",
        "- 本策略不修改 `model_promotion_allowed`、`release_ready` 或任何发布门禁。",
        "",
    ])


def _build_report_markdown(report: Mapping[str, Any]) -> str:
    governance = report["governance_gap"]
    validation = report["synthetic_validation"]
    test = report["synthetic_test"]
    baseline_id = validation["baseline_candidate_id"]
    guarded_id = validation["guarded_candidate_id"]
    base_val = validation["candidates"][baseline_id]
    guard_val = validation["candidates"][guarded_id]
    base_test = test["candidates"][baseline_id]
    guard_test = test["candidates"][guarded_id]
    gate = report["validation_gate"]
    confirm = report["confirmatory_check"]
    controls = report["controls"]
    conclusion = report["conclusion"]
    lines = [
        "# WP10.5 Legend Binding 阶段报告",
        "",
        f"生成时间：`{report['generated_at']}`。本阶段只做数据治理准备和冻结合成域验证，不训练模型、不修改权重、不启动服务、不执行 Git 写操作。",
        "",
        "## 结论",
        "",
        f"- 当前保留候选：`{conclusion.get('selected_candidate_id')}`，状态为 `{conclusion.get('candidate_status')}`。",
        "- 候选只输出曲线与图例的待复核关联，不输出材料相、元素或样品身份。",
        "- 真实论文的 legend 标签仍为 0，因此不能报告真实论文准确率或 Human Gold Accuracy。",
        "- 图例定位、图例文字 OCR、标记符识别和曲线实例检测均未在本轮评测；本轮输入框和曲线实例来自冻结生成器。",
        "",
        "## 治理数据现状",
        "",
        f"- stage4-v1：{governance['sample_count']} 个样本、{governance['curve_count']} 条曲线，Holdout 已锁定且未评估。",
        f"- legend task labels：{governance['legend_label_count']}；真实论文 legend 关联不可评估。",
        f"- 当前 readiness：`{governance['readiness']}`。",
        "",
        "## 方法",
        "",
        "1. 在给定 swatch 框内估计背景与墨迹颜色，并按水平占用段区分 solid、dashed、dotted 和 interrupted。",
        "2. 在给定曲线 mask 内估计曲线颜色，在 centerline 上估计线型。",
        "3. 受控候选强制要求同一 panel；颜色距离超限、线型冲突、候选过近或证据分数不足时直接 abstain。",
        "4. 即使存在唯一高分候选，本阶段也只给出 `needs_review`，因为真实图例文字和人工确认尚未接入。",
        "",
        "## 冻结合成 Validation",
        "",
        "| 方法 | 条目 | 候选覆盖 | 候选一致性 | 未支持的上报绑定率 | Abstain | 人工复核 | Panel 泄漏 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| {baseline_id} | {base_val['denominator_total']} | {base_val['proposal_coverage']:.4f} | {_fmt(base_val['candidate_proposal_agreement'])} | {_fmt(base_val['unsupported_binding_rate'])} | {base_val['abstention_rate']:.4f} | {base_val['human_review_rate']:.4f} | {base_val['panel_leakage_count']} |",
        f"| {guarded_id} | {guard_val['denominator_total']} | {guard_val['proposal_coverage']:.4f} | {_fmt(guard_val['candidate_proposal_agreement'])} | {_fmt(guard_val['unsupported_binding_rate'])} | {guard_val['abstention_rate']:.4f} | {guard_val['human_review_rate']:.4f} | {guard_val['panel_leakage_count']} |",
        "",
        f"Validation gate：`passed={gate['passed']}`；失败项：`{', '.join(gate['failures']) or '无'}`。",
        "",
        "## 冻结合成 Test 方向复核",
        "",
        "| 方法 | 条目 | 候选覆盖 | 候选一致性 | 未支持的上报绑定率 | Abstain | 人工复核 | Panel 泄漏 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| {baseline_id} | {base_test['denominator_total']} | {base_test['proposal_coverage']:.4f} | {_fmt(base_test['candidate_proposal_agreement'])} | {_fmt(base_test['unsupported_binding_rate'])} | {base_test['abstention_rate']:.4f} | {base_test['human_review_rate']:.4f} | {base_test['panel_leakage_count']} |",
        f"| {guarded_id} | {guard_test['denominator_total']} | {guard_test['proposal_coverage']:.4f} | {_fmt(guard_test['candidate_proposal_agreement'])} | {_fmt(guard_test['unsupported_binding_rate'])} | {guard_test['abstention_rate']:.4f} | {guard_test['human_review_rate']:.4f} | {guard_test['panel_leakage_count']} |",
        "",
        f"Test 仅用于方向复核，不参与选择；复核 `passed={confirm['passed']}`。其中 `anomalous_chart` 被图型保护直接弃权，`multi_panel` 只允许同 panel 关联。",
        "",
        "## 风险控制回归",
        "",
        f"受控失败样例 {controls['passed_control_count']}/{controls['control_count']} 通过；覆盖跨 panel 同色、同 panel 同色歧义、线型冲突、线型匹配、唯一颜色候选和不可读 swatch。",
        "",
        "## 证据边界",
        "",
        f"- 这里的 `candidate_proposal_agreement` 只是 `{base_val['claim_scope']}`，不是 Human Gold Accuracy。",
        "- `binding_accuracy` 保持 `null`：本阶段没有发出人工确认绑定；把待复核候选冒充确认结果会越过科学边界。",
        "- 标记符识别只在契约中预留字段；冻结生成器不含 marker，因此未声称 marker 已通过评测。",
        "- 当前未修改 WP10.1–WP10.4、Stage 4 Holdout、Round 2 Holdout、生产配置或模型权重。",
        "",
        "## 下一步",
        "",
        "先按 `LEGEND_BINDING_ANNOTATION_PLAN.md` 补真实论文人工图例标注与图片权利记录，再接入真实 OCR/标记符证据。WP10.6 尚未启动。",
        "",
        "状态保持：`model_promotion_allowed=false`、`release_ready=false`、`wp10_6_started=false`。",
        "",
    ]
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    return f"{float(value):.4f}"


def _write_artifacts(
    audit_dir: Path,
    *,
    report: dict[str, Any],
    acceptance: dict[str, Any],
    binding_rows: Sequence[Mapping[str, Any]],
    control_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if audit_dir.exists() and any(audit_dir.iterdir()):
        raise FileExistsError(f"audit directory is not empty: {audit_dir}")
    audit_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(audit_dir / BINDING_ROWS_FILENAME, binding_rows)
    write_jsonl(audit_dir / CONTROL_ROWS_FILENAME, control_rows)
    report = dict(report)
    report["content_digest"] = stable_sha256({
        key: value for key, value in report.items() if key != "content_digest"
    })
    write_json(audit_dir / RESULT_FILENAME, report)
    acceptance = dict(acceptance)
    acceptance["legend_binding_content_digest"] = report["content_digest"]
    acceptance["verification_errors"] = []
    write_json(audit_dir / ACCEPTANCE_FILENAME, acceptance)
    (audit_dir / REPORT_FILENAME).write_text(
        _build_report_markdown(report),
        encoding="utf-8",
    )
    (audit_dir / ANNOTATION_PLAN_FILENAME).write_text(
        _build_annotation_plan(report),
        encoding="utf-8",
    )
    (audit_dir / REVIEW_POLICY_FILENAME).write_text(
        _build_review_policy(report),
        encoding="utf-8",
    )
    artifact_paths = [
        BINDING_ROWS_FILENAME,
        CONTROL_ROWS_FILENAME,
        RESULT_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
        ANNOTATION_PLAN_FILENAME,
        REVIEW_POLICY_FILENAME,
    ]
    manifest = {
        "schema_version": "mat-ai/wp10.5-artifact-manifest/v1",
        "stage": "WP10.5",
        "generated_at": utc_now_iso(),
        "artifacts": [
            {
                "path": relative,
                "bytes": (audit_dir / relative).stat().st_size,
                "sha256": sha256_file(audit_dir / relative),
            }
            for relative in artifact_paths
        ],
    }
    write_json(audit_dir / ARTIFACT_MANIFEST_FILENAME, manifest)
    checksum_lines = []
    for relative in sorted([*artifact_paths, ARTIFACT_MANIFEST_FILENAME]):
        checksum_lines.append(f"{sha256_file(audit_dir / relative)}  {relative}")
    (audit_dir / SHA256SUMS_FILENAME).write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    return report


def run_wp10_5_legend_binding(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    _config_path, config = load_legend_binding_contract(root)
    sources, source_errors = validate_pinned_sources(root, config)
    if source_errors:
        raise ModelOptimizationError(
            "wp10_5_pinned_source_mismatch",
            ", ".join(source_errors),
        )
    scope = config.get("scope") or {}
    benchmark_root = root / str(scope["independent_benchmark"])
    frozen_validation = validate_frozen_benchmark(
        benchmark_root,
        project_root=root,
        expected_freeze_sha256=str(
            scope.get("independent_benchmark_freeze_sha256") or ""
        ),
    )
    if not frozen_validation.get("ok"):
        raise ModelOptimizationError(
            "wp10_5_independent_benchmark_not_frozen",
            ", ".join(str(item) for item in frozen_validation.get("errors") or []),
        )

    governance_gap = audit_governance_legend_truth(root, config)
    validation, validation_rows = evaluate_synthetic_legend_binding(
        root,
        benchmark_root,
        config,
        split=str(scope.get("synthetic_validation_split") or "validation"),
    )
    synthetic_test, test_rows = evaluate_synthetic_legend_binding(
        root,
        benchmark_root,
        config,
        split=str(scope.get("synthetic_confirmatory_split") or "test"),
    )
    baseline_id = validation["baseline_candidate_id"]
    guarded_id = validation["guarded_candidate_id"]
    validation_gate = evaluate_candidate_gate(
        _candidate_metrics(validation, baseline_id),
        _candidate_metrics(validation, guarded_id),
        config.get("validation_gate") or {},
    )
    confirmatory_check = evaluate_candidate_gate(
        _candidate_metrics(synthetic_test, baseline_id),
        _candidate_metrics(synthetic_test, guarded_id),
        config.get("confirmatory_gate") or {},
    )
    controls, control_rows = evaluate_control_cases(config)
    selected_id = guarded_id if validation_gate["passed"] and confirmatory_check["passed"] else None
    candidate_status = (
        "synthetic_domain_candidate_pending_human_review"
        if selected_id
        else "no_candidate_selected"
    )
    summary = (
        "保留 guarded_multi_evidence_v1 作为合成域待复核候选；真实论文标签仍缺失，不能晋级或发布。"
        if selected_id
        else "受控候选未同时通过 Validation 与 Test 方向复核，不保留候选。"
    )
    boundary = {
        "formal_release": False,
        "historical_stage4_holdout_reused": False,
        "historical_round2_holdout_reused": False,
        "training_executed": False,
        "model_weights_modified": False,
        "production_configuration_modified": False,
        "production_service_modified": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "git_write_operations": False,
        "human_gold_accuracy_claimed": False,
        "real_paper_accuracy_claimed": False,
        "legend_localization_evaluated": False,
        "legend_text_ocr_evaluated": False,
        "marker_recognition_evaluated": False,
        "synthetic_scope": "deterministic_generator_supplied_box_domain_only",
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": "WP10.5",
        "status": "experiment_complete",
        "generated_at": utc_now_iso(),
        "sources": sources,
        "scope": {
            "evaluation_unit": "legend_entry",
            "oracle_inputs": list(scope.get("oracle_inputs") or []),
            "not_evaluated_in_this_stage": list(
                scope.get("not_evaluated_in_this_stage") or []
            ),
            "claim_boundaries": dict(config.get("claim_boundaries") or {}),
            "chart_type_policy": dict(config.get("chart_type_policy") or {}),
        },
        "governance_gap": governance_gap,
        "independent_reference_validation": {
            "freeze_validation": {
                "ok": bool(frozen_validation.get("ok")),
                "errors": list(frozen_validation.get("errors") or []),
                "checked_files": int(frozen_validation.get("checked_files") or 0),
                "freeze_sha256": frozen_validation.get("freeze_sha256"),
                "historical_holdout_reused": bool(
                    frozen_validation.get("historical_holdout_reused")
                ),
            },
        },
        "synthetic_validation": validation,
        "synthetic_test": synthetic_test,
        "validation_gate": validation_gate,
        "confirmatory_check": confirmatory_check,
        "controls": controls,
        "conclusion": {
            "candidate_status": candidate_status,
            "selected_candidate_id": selected_id,
            "summary": summary,
        },
        "boundary": boundary,
    }
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA_VERSION,
        "stage": "WP10.5",
        "generated_at": utc_now_iso(),
        "wp10_5_legend_binding_complete": True,
        "experiment_executed": True,
        "synthetic_evaluation_executed": True,
        "governed_real_paper_evaluation_executed": False,
        "training_executed": False,
        "model_weights_modified": False,
        "historical_stage4_holdout_reused": False,
        "historical_round2_holdout_reused": False,
        "historical_reports_overwritten": False,
        "service_started_or_stopped": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "git_write_operations": False,
        "candidate_status": candidate_status,
        "selected_candidate_id": selected_id,
        "model_promotion_allowed": False,
        "release_ready": False,
        "g7_ready": False,
        "human_gold_evaluation_complete": False,
        "scientific_validation_complete": False,
        "legend_localization_evaluated": False,
        "legend_text_ocr_evaluated": False,
        "marker_recognition_evaluated": False,
        "wp10_6_started": False,
        "verification_errors": [],
    }
    validation_binding_rows = [dict(row, dataset_role="synthetic_validation") for row in validation_rows]
    test_binding_rows = [dict(row, dataset_role="synthetic_test") for row in test_rows]
    written = _write_artifacts(
        destination,
        report=report,
        acceptance=acceptance,
        binding_rows=[*validation_binding_rows, *test_binding_rows],
        control_rows=control_rows,
    )
    return {
        "audit_dir": str(destination),
        "status": written["status"],
        "candidate_status": candidate_status,
        "selected_candidate_id": selected_id,
        "model_promotion_allowed": False,
        "release_ready": False,
        "wp10_6_started": False,
        "content_digest": written["content_digest"],
    }


def _contains_local_absolute_path(value: Any) -> bool:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return "/root/" in text or "/autodl-tmp/" in text


def verify_wp10_5_legend_binding(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    if destination.is_file():
        destination = destination.parent
    errors: list[str] = []
    required = (
        RESULT_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
        ANNOTATION_PLAN_FILENAME,
        REVIEW_POLICY_FILENAME,
        BINDING_ROWS_FILENAME,
        CONTROL_ROWS_FILENAME,
        ARTIFACT_MANIFEST_FILENAME,
        SHA256SUMS_FILENAME,
    )
    for filename in required:
        if not (destination / filename).is_file():
            errors.append(f"required_file_missing:{filename}")
    checked_artifacts = 0
    checksum_path = destination / SHA256SUMS_FILENAME
    if checksum_path.is_file():
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, relative = line.split(None, 1)
            target = destination / relative.strip()
            checked_artifacts += 1
            if not target.is_file():
                errors.append(f"checksum_target_missing:{relative.strip()}")
            elif sha256_file(target) != expected:
                errors.append(f"checksum_mismatch:{relative.strip()}")
    manifest_path = destination / ARTIFACT_MANIFEST_FILENAME
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        for item in manifest.get("artifacts") or []:
            if not isinstance(item, Mapping):
                continue
            relative = str(item.get("path") or "")
            target = destination / relative
            if not target.is_file():
                errors.append(f"manifest_target_missing:{relative}")
            elif sha256_file(target) != item.get("sha256"):
                errors.append(f"manifest_sha256_mismatch:{relative}")
    result_path = destination / RESULT_FILENAME
    report: dict[str, Any] = {}
    if result_path.is_file():
        report = read_json(result_path)
        expected_digest = stable_sha256({
            key: value for key, value in report.items() if key != "content_digest"
        })
        if report.get("content_digest") != expected_digest:
            errors.append("result_content_digest_mismatch")
        for source in report.get("sources") or []:
            relative = str(source.get("path") or "")
            target = root / relative
            if not target.is_file():
                errors.append(f"source_missing:{relative}")
            elif sha256_file(target) != source.get("sha256"):
                errors.append(f"source_sha256_mismatch:{relative}")
        governance = report.get("governance_gap") or {}
        if int(governance.get("legend_label_count") or 0) != 0:
            errors.append("governance_legend_label_count_changed")
        if governance.get("governed_accuracy_reportable") is not False:
            errors.append("governed_accuracy_must_remain_false")
        boundary = report.get("boundary") or {}
        for field in (
            "formal_release",
            "historical_stage4_holdout_reused",
            "historical_round2_holdout_reused",
            "training_executed",
            "model_weights_modified",
            "human_gold_accuracy_claimed",
            "real_paper_accuracy_claimed",
            "legend_localization_evaluated",
            "legend_text_ocr_evaluated",
            "marker_recognition_evaluated",
        ):
            if boundary.get(field) is not False:
                errors.append(f"report_boundary_must_remain_false:{field}")
        if _contains_local_absolute_path(report):
            errors.append("result_contains_local_absolute_path")
    for text_file in (REPORT_FILENAME, ANNOTATION_PLAN_FILENAME, REVIEW_POLICY_FILENAME):
        path = destination / text_file
        if path.is_file() and _contains_local_absolute_path(path.read_text(encoding="utf-8")):
            errors.append(f"text_artifact_contains_local_absolute_path:{text_file}")
    for jsonl_file in (BINDING_ROWS_FILENAME, CONTROL_ROWS_FILENAME):
        path = destination / jsonl_file
        if path.is_file():
            for row in read_jsonl(path):
                if _contains_local_absolute_path(row):
                    errors.append(f"jsonl_contains_local_absolute_path:{jsonl_file}")
                    break
    acceptance_path = destination / ACCEPTANCE_FILENAME
    if acceptance_path.is_file():
        acceptance = read_json(acceptance_path)
        if acceptance.get("legend_binding_content_digest") != report.get("content_digest"):
            errors.append("acceptance_content_digest_mismatch")
        for field in (
            "governed_real_paper_evaluation_executed",
            "training_executed",
            "model_weights_modified",
            "historical_stage4_holdout_reused",
            "historical_round2_holdout_reused",
            "service_started_or_stopped",
            "external_download_executed",
            "dependency_install_executed",
            "git_write_operations",
            "model_promotion_allowed",
            "release_ready",
            "g7_ready",
            "human_gold_evaluation_complete",
            "scientific_validation_complete",
            "legend_localization_evaluated",
            "legend_text_ocr_evaluated",
            "marker_recognition_evaluated",
            "wp10_6_started",
        ):
            if acceptance.get(field) is not False:
                errors.append(f"acceptance_must_remain_false:{field}")
        if acceptance.get("wp10_5_legend_binding_complete") is not True:
            errors.append("wp10_5_complete_must_be_true")
    control_path = destination / CONTROL_ROWS_FILENAME
    if control_path.is_file():
        controls = read_jsonl(control_path)
        if not controls or not all(row.get("passed") is True for row in controls):
            errors.append("control_cases_not_all_passed")
    return {
        "ok": not errors,
        "errors": errors,
        "checked_artifacts": checked_artifacts,
        "result_sha256": sha256_file(result_path) if result_path.is_file() else None,
    }


def audit_dir_name() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"wp10_5_legend_binding_{stamp}"


def write_wp10_5_legend_binding(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = (
        Path(audit_dir).expanduser().resolve()
        if audit_dir
        else root / "docs" / "audit" / audit_dir_name()
    )
    result = run_wp10_5_legend_binding(root, destination)
    verification = verify_wp10_5_legend_binding(root, destination)
    result.update({
        "verification": verification,
        "ok": bool(verification.get("ok")),
    })
    return result
