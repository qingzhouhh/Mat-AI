"""WP10.6 governed axis-calibration replay and fail-closed mapping audit."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import math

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


LEGACY_SCHEMA_VERSION = "mat-ai/wp10.6-axis-calibration/v1"
SCHEMA_VERSION = "mat-ai/wp10.6-axis-calibration/v2"
LEGACY_ACCEPTANCE_SCHEMA_VERSION = "mat-ai/wp10.6-acceptance/v1"
ACCEPTANCE_SCHEMA_VERSION = "mat-ai/wp10.6-acceptance/v2"
LEGACY_CONFIG_SCHEMA_VERSION = "mat-ai/wp10.6-axis-calibration-config/v1"
CONFIG_SCHEMA_VERSION = "mat-ai/wp10.6-axis-calibration-config/v2"
SUPPORTED_CONFIG_SCHEMAS = frozenset({
    LEGACY_CONFIG_SCHEMA_VERSION,
    CONFIG_SCHEMA_VERSION,
})
LEGACY_CONFIG_RELATIVE_PATH = "configs/model_optimization/axis_calibration_v1.json"
CONFIG_RELATIVE_PATH = "configs/model_optimization/axis_calibration_v2.json"
CURRENT_FREEZE_VERSION = "v2"
ARTIFACT_MANIFEST_SCHEMA_VERSION = "mat-ai/wp10.6-artifact-manifest/v2"
RESULT_FILENAME = "WP10_6_AXIS_CALIBRATION.json"
REPORT_FILENAME = "WP10_6_AXIS_CALIBRATION_REPORT.md"
ACCEPTANCE_FILENAME = "WP10_6_ACCEPTANCE.json"
ARTIFACT_MANIFEST_FILENAME = "ARTIFACT_MANIFEST.json"
SHA256SUMS_FILENAME = "SHA256SUMS"
GOVERNANCE_ROWS_FILENAME = "wp10_6_governance_rows.jsonl"
REFERENCE_ROWS_FILENAME = "wp10_6_reference_rows.jsonl"
CONTROL_ROWS_FILENAME = "wp10_6_control_rows.jsonl"
DATA_GAPS_FILENAME = "AXIS_CALIBRATION_DATA_GAPS.md"

KNOWN_SCALES = frozenset({"linear", "log10"})


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rounded(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(fraction)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _resolve_contract_path(
    root: Path,
    config_path: str | Path | None = None,
) -> tuple[Path, str]:
    raw = Path(config_path) if config_path is not None else Path(CONFIG_RELATIVE_PATH)
    path = (raw if raw.is_absolute() else root / raw).resolve()
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ModelOptimizationError(
            "wp10_6_config_outside_project",
            f"experiment config must stay inside project: {raw}",
        ) from exc
    return path, relative


def load_axis_calibration_contract(
    project_root: str | Path,
    config_path: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    path, relative = _resolve_contract_path(root, config_path)
    if not path.is_file():
        raise ModelOptimizationError(
            "wp10_6_config_missing",
            f"missing experiment config: {relative}",
        )
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise ModelOptimizationError(
            "wp10_6_config_invalid",
            "WP10.6 config must be a JSON object",
        )
    schema_version = str(payload.get("schema_version") or "")
    if schema_version not in SUPPORTED_CONFIG_SCHEMAS:
        raise ModelOptimizationError(
            "wp10_6_config_schema_mismatch",
            "unexpected WP10.6 config schema",
        )
    if schema_version == CONFIG_SCHEMA_VERSION:
        if payload.get("freeze_version") != CURRENT_FREEZE_VERSION:
            raise ModelOptimizationError(
                "wp10_6_freeze_version_mismatch",
                "WP10.6 v2 config must declare freeze_version=v2",
            )
        supersedes = payload.get("supersedes")
        if not isinstance(supersedes, Mapping) or any(
            not supersedes.get(field)
            for field in (
                "config_path",
                "config_sha256",
                "frozen_source_path",
                "frozen_source_sha256",
                "historical_audit",
            )
        ):
            raise ModelOptimizationError(
                "wp10_6_supersedes_invalid",
                "WP10.6 v2 config must declare complete v1 supersedes evidence",
            )
    policy = payload.get("mapping_policy")
    if not isinstance(policy, Mapping) or policy.get("candidate_id") != "guarded_axis_mapping_v1":
        raise ModelOptimizationError(
            "wp10_6_mapping_policy_invalid",
            "WP10.6 guarded mapping policy is missing or invalid",
        )
    return path, dict(payload)


def validate_pinned_sources(
    project_root: str | Path,
    config: Mapping[str, Any],
    *,
    config_path: str | Path | None = None,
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
    _, selected_contract = _resolve_contract_path(root, config_path)
    for relative in (
        selected_contract,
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
                if relative == selected_contract
                else "historical_context_reference"
            ),
        })
    deduplicated = {item["path"]: item for item in refs}
    return [deduplicated[key] for key in sorted(deduplicated)], errors


def _parse_tick_item(item: Any, axis: str) -> dict[str, float] | None:
    value_raw: Any = None
    location: Any = None
    if isinstance(item, Mapping):
        value_raw = item.get("value")
        location = item.get("pixel")
        if location is None:
            location = item.get("location")
        if location is None:
            pixel_x = _finite(item.get("pixel_x"))
            pixel_y = _finite(item.get("pixel_y"))
            if pixel_x is not None and pixel_y is not None:
                location = pixel_x if axis == "x" else pixel_y
    elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        if len(item) >= 2:
            value_raw = item[0]
            location = item[1]
    value = _finite(value_raw)
    if value is None or location is None:
        return None
    pixel: float | None = None
    if isinstance(location, Mapping):
        point = [_finite(location.get("x")), _finite(location.get("y"))]
        if point[0] is not None and point[1] is not None:
            pixel = point[0] if axis == "x" else point[1]
    elif isinstance(location, Sequence) and not isinstance(location, (str, bytes)):
        index = 0 if axis == "x" else 1
        if len(location) > index:
            pixel = _finite(location[index])
    else:
        pixel = _finite(location)
    if pixel is None:
        return None
    return {"value": float(value), "pixel": float(pixel)}


def parse_axis_ticks(raw_ticks: Any, axis: str) -> list[dict[str, float]]:
    if not isinstance(raw_ticks, Sequence) or isinstance(raw_ticks, (str, bytes)):
        return []
    parsed = [
        item
        for raw in raw_ticks
        if (item := _parse_tick_item(raw, axis)) is not None
    ]
    return sorted(parsed, key=lambda tick: (tick["pixel"], tick["value"]))


def _pixel_bounds_from_line(axis_line: Any, axis: str) -> tuple[float, float] | None:
    if not isinstance(axis_line, Sequence) or isinstance(axis_line, (str, bytes)):
        return None
    if len(axis_line) < 4:
        return None
    numbers = [_finite(axis_line[index]) for index in range(4)]
    if any(number is None for number in numbers):
        return None
    if axis == "x":
        first, second = float(numbers[0]), float(numbers[2])  # type: ignore[arg-type]
    else:
        first, second = float(numbers[1]), float(numbers[3])  # type: ignore[arg-type]
    low, high = sorted((first, second))
    return (low, high) if high > low else None


def _multiset_close(left: Sequence[float], right: Sequence[float]) -> bool:
    if len(left) != len(right) or not left:
        return False
    left_sorted = sorted(float(item) for item in left)
    right_sorted = sorted(float(item) for item in right)
    scale = max(1.0, *(abs(item) for item in [*left_sorted, *right_sorted]))
    tolerance = max(1e-3, 1e-6 * scale)
    return all(
        abs(first - second) <= tolerance
        for first, second in zip(left_sorted, right_sorted)
    )


def _linear_fit(points: Sequence[Mapping[str, float]], scale: str) -> tuple[float, float] | None:
    if len(points) < 2:
        return None
    xs = [float(point["pixel"]) for point in points]
    ys = [
        math.log10(float(point["value"])) if scale == "log10" else float(point["value"])
        for point in points
    ]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    if denominator <= 1e-12:
        return None
    slope = sum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(xs, ys)
    ) / denominator
    if not math.isfinite(slope) or abs(slope) <= 1e-15:
        return None
    intercept = y_mean - slope * x_mean
    if not math.isfinite(intercept):
        return None
    return float(slope), float(intercept)


def _transform_value(value: float, scale: str) -> float:
    return math.log10(value) if scale == "log10" else value


def _fit_ranked_scale(
    ticks: Sequence[Mapping[str, float]],
    scale: str,
    axis_span: float,
    policy: Mapping[str, Any],
) -> dict[str, Any] | None:
    if len(ticks) < 2 or axis_span <= 0:
        return None
    values = [float(tick["value"]) for tick in ticks]
    if scale == "log10" and any(value <= 0 for value in values):
        return None
    transformed = [_transform_value(value, scale) for value in values]
    total_span = max(transformed) - min(transformed)
    if total_span <= 1e-12:
        return None
    tolerance = float(policy.get("fit_tolerance_norm", 0.02))
    minimum_ticks = int(policy.get("minimum_ticks_for_verified", 3))
    best: dict[str, Any] | None = None
    for left in range(len(ticks) - 1):
        for right in range(left + 1, len(ticks)):
            if abs(float(ticks[right]["pixel"]) - float(ticks[left]["pixel"])) < 1.0:
                continue
            pair = [ticks[left], ticks[right]]
            fit = _linear_fit(pair, scale)
            if fit is None:
                continue
            slope, intercept = fit
            residuals = [
                abs(slope * float(tick["pixel"]) + intercept - transformed_value)
                / total_span
                for tick, transformed_value in zip(ticks, transformed)
            ]
            inlier_indices = [
                index for index, residual in enumerate(residuals) if residual <= tolerance
            ]
            if len(inlier_indices) < 2:
                continue
            inliers = sorted(
                [ticks[index] for index in inlier_indices],
                key=lambda tick: (float(tick["pixel"]), float(tick["value"])),
            )
            refined = _linear_fit(inliers, scale)
            if refined is None:
                continue
            slope, intercept = refined
            inlier_transformed = [
                _transform_value(float(tick["value"]), scale) for tick in inliers
            ]
            ordered_pixels = [float(tick["pixel"]) for tick in inliers]
            pixel_steps = [
                ordered_pixels[index + 1] - ordered_pixels[index]
                for index in range(len(ordered_pixels) - 1)
            ]
            value_steps = [
                inlier_transformed[index + 1] - inlier_transformed[index]
                for index in range(len(inlier_transformed) - 1)
            ]
            if not (
                all(step > 1e-12 for step in pixel_steps)
                and (
                    all(step > 1e-12 for step in value_steps)
                    or all(step < -1e-12 for step in value_steps)
                )
            ):
                continue
            residual_norm = [
                abs(slope * float(tick["pixel"]) + intercept - transformed_value)
                / total_span
                for tick, transformed_value in zip(inliers, inlier_transformed)
            ]
            rms = math.sqrt(
                sum(residual * residual for residual in residual_norm) / len(residual_norm)
            )
            pixel_coverage = (
                max(ordered_pixels) - min(ordered_pixels)
            ) / max(axis_span, 1e-12)
            inlier_fraction = len(inliers) / len(ticks)
            candidate = {
                "scale": scale,
                "coefficients": [float(slope), float(intercept)],
                "inliers": inliers,
                "rejected": [
                    dict(tick)
                    for index, tick in enumerate(ticks)
                    if index not in set(inlier_indices)
                ],
                "residual_norm": float(max(residual_norm)),
                "rms_norm": float(rms),
                "pixel_coverage": float(pixel_coverage),
                "inlier_fraction": float(inlier_fraction),
                "meets_verified_gate": (
                    len(inliers) >= minimum_ticks
                    and rms <= float(policy.get("max_accepted_fit_residual_norm", 0.02))
                    and pixel_coverage >= float(policy.get("minimum_pixel_coverage_verified", 0.35))
                    and inlier_fraction >= float(policy.get("minimum_inlier_fraction", 0.6))
                ),
                "total_value_ratio": (
                    max(values) / min(values)
                    if all(value > 0 for value in values)
                    else None
                ),
            }
            score = (
                int(bool(candidate["meets_verified_gate"])),
                len(inliers),
                -rms,
                pixel_coverage,
                -float(max(residual_norm)),
            )
            if best is None or score > best["_score"]:
                candidate["_score"] = score
                best = candidate
    if best is not None:
        best.pop("_score", None)
    return best


def _prediction_from_coefficients(
    scale: str,
    coefficients: Sequence[float] | None,
    pixel: float,
) -> float | None:
    if not coefficients or len(coefficients) < 2:
        return None
    value = float(coefficients[0]) * float(pixel) + float(coefficients[1])
    if scale == "log10":
        if not math.isfinite(value) or value < -300.0 or value > 300.0:
            return None
        value = 10.0 ** value
    return float(value) if math.isfinite(value) else None


def _scale_disagreement(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    pixel_bounds: tuple[float, float],
    raw_span: float,
) -> float | None:
    if raw_span <= 1e-12:
        return None
    low, high = sorted(pixel_bounds)
    differences: list[float] = []
    for index in range(9):
        pixel = low + (high - low) * index / 8.0
        first_value = _prediction_from_coefficients(
            str(first["scale"]), first.get("coefficients"), pixel
        )
        second_value = _prediction_from_coefficients(
            str(second["scale"]), second.get("coefficients"), pixel
        )
        if first_value is None or second_value is None:
            return math.inf
        differences.append(abs(first_value - second_value) / raw_span)
    return max(differences)


def _base_mapping_outcome(
    *,
    candidate_id: str,
    axis: str,
    status: str,
    scale: str | None,
    coefficients: Sequence[float] | None,
    selected_ticks: Sequence[Mapping[str, float]],
    rejected_ticks: Sequence[Mapping[str, Any]],
    diagnostics: Mapping[str, Any],
    reasons: Sequence[str],
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "axis": axis,
        "status": status,
        "mapping_ready": status == "verified",
        "review_required": status != "verified",
        "selected_scale": scale,
        "coefficients": (
            [float(coefficients[0]), float(coefficients[1])]
            if coefficients is not None and len(coefficients) >= 2
            else None
        ),
        "selected_ticks": [
            {"pixel": float(tick["pixel"]), "value": float(tick["value"])}
            for tick in selected_ticks
        ],
        "rejected_ticks": [dict(tick) for tick in rejected_ticks],
        "diagnostics": dict(diagnostics),
        "reasons": sorted(set(str(reason) for reason in reasons)),
    }


def evaluate_axis_mapping(
    raw_ticks: Any,
    *,
    axis: str,
    pixel_bounds: tuple[float, float] | Sequence[float] | None = None,
    declared_scale: str | None = None,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit an axis only when tick consensus and scale evidence are sufficient."""
    if axis not in {"x", "y"}:
        raise ValueError(f"unsupported axis: {axis!r}")
    if declared_scale is not None and declared_scale not in KNOWN_SCALES:
        raise ValueError(f"unsupported declared scale: {declared_scale!r}")
    effective_policy = dict(policy or {})
    candidate_id = str(effective_policy.get("candidate_id") or "guarded_axis_mapping_v1")
    parsed = parse_axis_ticks(raw_ticks, axis)
    diagnostics: dict[str, Any] = {
        "raw_tick_count": len(parsed),
        "input_tick_count": (
            len(raw_ticks)
            if isinstance(raw_ticks, Sequence) and not isinstance(raw_ticks, (str, bytes))
            else None
        ),
        "scale_fit_residuals": {},
        "candidate_scales": [],
        "declared_scale": declared_scale,
    }
    if len(parsed) < 2:
        return _base_mapping_outcome(
            candidate_id=candidate_id,
            axis=axis,
            status="abstained",
            scale=None,
            coefficients=None,
            selected_ticks=[],
            rejected_ticks=parsed,
            diagnostics=diagnostics,
            reasons=["fewer_than_two_ticks"],
        )

    rejected: list[dict[str, Any]] = []
    grouped: dict[float, list[dict[str, float]]] = defaultdict(list)
    for tick in parsed:
        grouped[round(float(tick["pixel"]), 6)].append(tick)
    clean_ticks: list[dict[str, float]] = []
    for pixel_key in sorted(grouped):
        group = grouped[pixel_key]
        values = [float(tick["value"]) for tick in group]
        if len(group) > 1 and max(values) - min(values) > 1e-9:
            for tick in group:
                rejected.append({**tick, "reason": "conflicting_duplicate_pixel"})
            continue
        clean_ticks.append(dict(group[0]))
    clean_ticks.sort(key=lambda tick: (tick["pixel"], tick["value"]))
    if rejected:
        diagnostics["conflicting_duplicate_pixel_count"] = len(rejected)
    if len(clean_ticks) < 2:
        return _base_mapping_outcome(
            candidate_id=candidate_id,
            axis=axis,
            status="abstained",
            scale=None,
            coefficients=None,
            selected_ticks=[],
            rejected_ticks=rejected,
            diagnostics=diagnostics,
            reasons=["fewer_than_two_unique_ticks"],
        )

    if pixel_bounds is None:
        bounds = (
            min(float(tick["pixel"]) for tick in clean_ticks),
            max(float(tick["pixel"]) for tick in clean_ticks),
        )
    else:
        if len(pixel_bounds) < 2:
            raise ValueError("pixel_bounds must contain two values")
        low, high = sorted((float(pixel_bounds[0]), float(pixel_bounds[1])))
        bounds = (low, high)
    axis_span = bounds[1] - bounds[0]
    if axis_span <= 1e-12:
        return _base_mapping_outcome(
            candidate_id=candidate_id,
            axis=axis,
            status="abstained",
            scale=None,
            coefficients=None,
            selected_ticks=[],
            rejected_ticks=rejected + clean_ticks,
            diagnostics=diagnostics,
            reasons=["degenerate_axis_pixel_span"],
        )
    diagnostics["axis_pixel_span"] = float(axis_span)
    diagnostics["pixel_bounds"] = [float(bounds[0]), float(bounds[1])]

    values = [float(tick["value"]) for tick in clean_ticks]
    pixels = [float(tick["pixel"]) for tick in clean_ticks]
    if _multiset_close(values, pixels) or _multiset_close(values, bounds):
        return _base_mapping_outcome(
            candidate_id=candidate_id,
            axis=axis,
            status="abstained",
            scale=None,
            coefficients=None,
            selected_ticks=[],
            rejected_ticks=rejected + clean_ticks,
            diagnostics=diagnostics,
            reasons=["placeholder_tick_values_match_pixel_coordinates"],
        )

    margin = max(
        float(effective_policy.get("bounds_margin_pixels", 2.0)),
        float(effective_policy.get("bounds_margin_ratio", 0.02)) * axis_span,
    )
    in_bounds: list[dict[str, float]] = []
    for tick in clean_ticks:
        if bounds[0] - margin <= float(tick["pixel"]) <= bounds[1] + margin:
            in_bounds.append(tick)
        else:
            rejected.append({**tick, "reason": "outside_axis_pixel_bounds"})
    if len(in_bounds) < 2:
        return _base_mapping_outcome(
            candidate_id=candidate_id,
            axis=axis,
            status="abstained",
            scale=None,
            coefficients=None,
            selected_ticks=[],
            rejected_ticks=rejected,
            diagnostics=diagnostics,
            reasons=["fewer_than_two_ticks_within_axis_bounds"],
        )
    if len(clean_ticks) - len(in_bounds):
        diagnostics["out_of_bounds_rejected_count"] = len(clean_ticks) - len(in_bounds)

    positive = all(float(tick["value"]) > 0 for tick in in_bounds)
    value_ratio = (
        max(float(tick["value"]) for tick in in_bounds)
        / min(float(tick["value"]) for tick in in_bounds)
        if positive
        else None
    )
    diagnostics["value_ratio"] = _rounded(value_ratio)

    if len(in_bounds) == 2:
        coverage = abs(
            float(in_bounds[1]["pixel"]) - float(in_bounds[0]["pixel"])
        ) / axis_span
        diagnostics["pixel_coverage"] = float(coverage)
        if coverage < float(effective_policy.get("minimum_pixel_coverage_two_tick", 0.5)):
            return _base_mapping_outcome(
                candidate_id=candidate_id,
                axis=axis,
                status="abstained",
                scale=None,
                coefficients=None,
                selected_ticks=[],
                rejected_ticks=rejected + in_bounds,
                diagnostics=diagnostics,
                reasons=["insufficient_pixel_coverage"],
            )
        if (
            declared_scale is None
            and positive
            and value_ratio is not None
            and value_ratio >= float(
                effective_policy.get("two_tick_ambiguity_value_ratio", 10.0)
            )
        ):
            return _base_mapping_outcome(
                candidate_id=candidate_id,
                axis=axis,
                status="abstained",
                scale=None,
                coefficients=None,
                selected_ticks=[],
                rejected_ticks=rejected + in_bounds,
                diagnostics=diagnostics,
                reasons=["ambiguous_two_tick_scale"],
            )
        scale = declared_scale or "linear"
        if scale == "log10" and not positive:
            return _base_mapping_outcome(
                candidate_id=candidate_id,
                axis=axis,
                status="unsupported",
                scale=None,
                coefficients=None,
                selected_ticks=[],
                rejected_ticks=rejected + in_bounds,
                diagnostics=diagnostics,
                reasons=["log_scale_requires_positive_ticks"],
            )
        coefficients = _linear_fit(in_bounds, scale)
        reasons = ["two_tick_mapping_requires_review"]
        if (
            scale == "log10"
            and value_ratio is not None
            and value_ratio < float(effective_policy.get("log_min_value_ratio", 10.0))
        ):
            reasons.append("declared_log_scale_low_dynamic_range")
        return _base_mapping_outcome(
            candidate_id=candidate_id,
            axis=axis,
            status="needs_review",
            scale=scale,
            coefficients=coefficients,
            selected_ticks=in_bounds,
            rejected_ticks=rejected,
            diagnostics=diagnostics,
            reasons=reasons,
        )

    allowed_scales = ["linear"]
    log_min_ratio = float(effective_policy.get("log_min_value_ratio", 10.0))
    if positive and (
        (value_ratio is not None and value_ratio >= log_min_ratio)
        or declared_scale == "log10"
    ):
        allowed_scales.append("log10")
    diagnostics["candidate_scales"] = list(allowed_scales)

    fits = {
        scale: fit
        for scale in allowed_scales
        if (fit := _fit_ranked_scale(in_bounds, scale, axis_span, effective_policy)) is not None
    }
    diagnostics["scale_fit_residuals"] = {
        scale: {
            "inlier_count": len(fit["inliers"]),
            "rms_norm": _rounded(fit["rms_norm"]),
            "max_residual_norm": _rounded(fit["residual_norm"]),
            "pixel_coverage": _rounded(fit["pixel_coverage"]),
            "inlier_fraction": _rounded(fit["inlier_fraction"]),
            "meets_verified_gate": bool(fit["meets_verified_gate"]),
        }
        for scale, fit in sorted(fits.items())
    }
    valid_fits = {
        scale: fit for scale, fit in fits.items() if fit["meets_verified_gate"]
    }

    if declared_scale is not None:
        if declared_scale == "log10" and not positive:
            return _base_mapping_outcome(
                candidate_id=candidate_id,
                axis=axis,
                status="unsupported",
                scale=None,
                coefficients=None,
                selected_ticks=[],
                rejected_ticks=rejected + in_bounds,
                diagnostics=diagnostics,
                reasons=["log_scale_requires_positive_ticks"],
            )
        declared_fit = valid_fits.get(declared_scale)
        if declared_fit is None:
            return _base_mapping_outcome(
                candidate_id=candidate_id,
                axis=axis,
                status="abstained",
                scale=None,
                coefficients=None,
                selected_ticks=[],
                rejected_ticks=rejected + in_bounds,
                diagnostics=diagnostics,
                reasons=["declared_scale_conflict"],
            )
        selected = declared_fit
        selected_scale = declared_scale
        status = "verified"
        reasons: list[str] = []
        if (
            declared_scale == "log10"
            and value_ratio is not None
            and value_ratio < log_min_ratio
        ):
            status = "needs_review"
            reasons.append("declared_log_scale_low_dynamic_range")
    else:
        if not valid_fits:
            best = max(
                fits.values(),
                key=lambda fit: (
                    len(fit["inliers"]),
                    -float(fit["rms_norm"]),
                    float(fit["pixel_coverage"]),
                ),
                default=None,
            )
            if best is None or len(best["inliers"]) < int(
                effective_policy.get("minimum_ticks_for_verified", 3)
            ):
                return _base_mapping_outcome(
                    candidate_id=candidate_id,
                    axis=axis,
                    status="abstained",
                    scale=None,
                    coefficients=None,
                    selected_ticks=[],
                    rejected_ticks=rejected + in_bounds,
                    diagnostics=diagnostics,
                    reasons=["insufficient_tick_consensus"],
                )
            if best["rms_norm"] > float(
                effective_policy.get("max_accepted_fit_residual_norm", 0.02)
            ):
                status = "unsupported"
                reasons = ["nonlinear_or_corrupt_scale"]
            elif best["pixel_coverage"] < float(
                effective_policy.get("minimum_pixel_coverage_verified", 0.35)
            ):
                status = "abstained"
                reasons = ["insufficient_pixel_coverage"]
            else:
                status = "abstained"
                reasons = ["inconsistent_tick_consensus"]
            return _base_mapping_outcome(
                candidate_id=candidate_id,
                axis=axis,
                status=status,
                scale=None,
                coefficients=None,
                selected_ticks=[],
                rejected_ticks=rejected + in_bounds,
                diagnostics=diagnostics,
                reasons=reasons,
            )
        if len(valid_fits) > 1:
            linear_fit = valid_fits["linear"]
            log_fit = valid_fits["log10"]
            disagreement = _scale_disagreement(
                linear_fit,
                log_fit,
                bounds,
                max(float(tick["value"]) for tick in in_bounds)
                - min(float(tick["value"]) for tick in in_bounds),
            )
            diagnostics["scale_disagreement_norm"] = _rounded(disagreement)
            if disagreement is None or disagreement > float(
                effective_policy.get("max_scale_disagreement_norm", 0.03)
            ):
                return _base_mapping_outcome(
                    candidate_id=candidate_id,
                    axis=axis,
                    status="abstained",
                    scale=None,
                    coefficients=None,
                    selected_ticks=[],
                    rejected_ticks=rejected + in_bounds,
                    diagnostics=diagnostics,
                    reasons=["ambiguous_scale"],
                )
            selected = min(valid_fits.values(), key=lambda fit: float(fit["rms_norm"]))
        else:
            selected = next(iter(valid_fits.values()))
        selected_scale = str(selected["scale"])
        status = "verified"
        reasons = []

    return _base_mapping_outcome(
        candidate_id=candidate_id,
        axis=axis,
        status=status,
        scale=selected_scale,
        coefficients=selected["coefficients"],
        selected_ticks=selected["inliers"],
        rejected_ticks=[*rejected, *selected["rejected"]],
        diagnostics={
            **diagnostics,
            "inlier_count": len(selected["inliers"]),
            "inlier_fraction": _rounded(selected["inlier_fraction"]),
            "pixel_coverage": _rounded(selected["pixel_coverage"]),
            "fit_residual_norm": _rounded(selected["rms_norm"]),
            "max_inlier_residual_norm": _rounded(selected["residual_norm"]),
        },
        reasons=reasons,
    )


def permissive_axis_mapping(
    raw_ticks: Any,
    *,
    axis: str,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Diagnostic comparator that fits every usable tick without fail-closed gates."""
    effective_policy = dict(policy or {})
    candidate_id = str(
        effective_policy.get("permissive_baseline_id") or "permissive_all_tick_fit_v1"
    )
    ticks = parse_axis_ticks(raw_ticks, axis)
    unique_pixels: dict[float, dict[str, float]] = {}
    for tick in ticks:
        unique_pixels.setdefault(round(float(tick["pixel"]), 6), dict(tick))
    usable = [unique_pixels[key] for key in sorted(unique_pixels)]
    if len(usable) < 2:
        return _base_mapping_outcome(
            candidate_id=candidate_id,
            axis=axis,
            status="mapping_unavailable",
            scale=None,
            coefficients=None,
            selected_ticks=[],
            rejected_ticks=usable,
            diagnostics={"raw_tick_count": len(ticks), "unique_pixel_count": len(usable)},
            reasons=["fewer_than_two_unique_ticks"],
        )
    linear = _linear_fit(usable, "linear")
    if linear is None:
        return _base_mapping_outcome(
            candidate_id=candidate_id,
            axis=axis,
            status="mapping_unavailable",
            scale=None,
            coefficients=None,
            selected_ticks=[],
            rejected_ticks=usable,
            diagnostics={"raw_tick_count": len(ticks), "unique_pixel_count": len(usable)},
            reasons=["degenerate_axis_fit"],
        )
    values = [float(tick["value"]) for tick in usable]
    positive = all(value > 0 for value in values)
    ratio = max(values) / min(values) if positive else 0.0
    scale = "linear"
    coefficients = linear
    if positive and ratio >= float(effective_policy.get("log_min_value_ratio", 10.0)):
        log_fit = _linear_fit(usable, "log10")
        if log_fit is not None:
            linear_errors = _fit_error(usable, "linear", linear)
            log_errors = _fit_error(usable, "log10", log_fit)
            if log_errors < 0.9 * linear_errors:
                scale = "log10"
                coefficients = log_fit
    return _base_mapping_outcome(
        candidate_id=candidate_id,
        axis=axis,
        status="mapping_emitted",
        scale=scale,
        coefficients=coefficients,
        selected_ticks=usable,
        rejected_ticks=[],
        diagnostics={
            "raw_tick_count": len(ticks),
            "unique_pixel_count": len(usable),
            "value_ratio": _rounded(ratio if positive else None),
            "fit_residual_norm": _rounded(_fit_error(usable, scale, coefficients)),
        },
        reasons=[],
    ) | {"mapping_ready": True}


def _fit_error(
    ticks: Sequence[Mapping[str, float]],
    scale: str,
    coefficients: Sequence[float],
) -> float:
    transformed = [_transform_value(float(tick["value"]), scale) for tick in ticks]
    span = max(transformed) - min(transformed)
    if span <= 1e-12:
        return math.inf
    residuals = [
        abs(
            float(coefficients[0]) * float(tick["pixel"])
            + float(coefficients[1])
            - value
        )
        / span
        for tick, value in zip(ticks, transformed)
    ]
    return math.sqrt(sum(value * value for value in residuals) / len(residuals))


def mapping_value(mapping: Mapping[str, Any], pixel: float) -> float | None:
    if not mapping.get("mapping_ready"):
        return None
    scale = mapping.get("selected_scale")
    if scale not in KNOWN_SCALES:
        return None
    return _prediction_from_coefficients(str(scale), mapping.get("coefficients"), pixel)


def evaluate_mapping_against_truth(
    mapping: Mapping[str, Any],
    truth_ticks: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
    if not mapping.get("mapping_ready") or len(truth_ticks) < 2:
        return {
            "evaluated": False,
            "truth_tick_count": len(truth_ticks),
            "normalized_errors": [],
            "scale_domain_normalized_errors": [],
            "max_normalized_error": None,
            "rmse_normalized_error": None,
        }
    truth_values = [float(tick["value"]) for tick in truth_ticks]
    raw_span = max(truth_values) - min(truth_values)
    if raw_span <= 1e-12:
        return {
            "evaluated": False,
            "truth_tick_count": len(truth_ticks),
            "normalized_errors": [],
            "scale_domain_normalized_errors": [],
            "max_normalized_error": None,
            "rmse_normalized_error": None,
        }
    normalized: list[float] = []
    scale_normalized: list[float] = []
    scale = str(mapping.get("selected_scale") or "linear")
    transformed_truth = [_transform_value(value, scale) for value in truth_values]
    scale_span = max(transformed_truth) - min(transformed_truth)
    for tick in truth_ticks:
        predicted = mapping_value(mapping, float(tick["pixel"]))
        if predicted is None:
            continue
        truth_value = float(tick["value"])
        normalized.append(abs(predicted - truth_value) / raw_span)
        if scale == "log10" and predicted > 0 and truth_value > 0 and scale_span > 1e-12:
            scale_normalized.append(
                abs(math.log10(predicted) - math.log10(truth_value)) / scale_span
            )
        else:
            scale_normalized.append(abs(predicted - truth_value) / raw_span)
    if not normalized or len(normalized) != len(truth_ticks):
        return {
            "evaluated": False,
            "truth_tick_count": len(truth_ticks),
            "normalized_errors": [],
            "scale_domain_normalized_errors": [],
            "max_normalized_error": None,
            "rmse_normalized_error": None,
        }
    return {
        "evaluated": True,
        "truth_tick_count": len(truth_ticks),
        "normalized_errors": [_rounded(value, 9) for value in normalized],
        "scale_domain_normalized_errors": [_rounded(value, 9) for value in scale_normalized],
        "max_normalized_error": _rounded(max(normalized), 9),
        "rmse_normalized_error": _rounded(
            math.sqrt(sum(value * value for value in normalized) / len(normalized)),
            9,
        ),
    }


def _tick_spacing_nonuniform(ticks: Sequence[Mapping[str, float]]) -> bool:
    ordered = sorted(float(tick["pixel"]) for tick in ticks)
    gaps = [ordered[index + 1] - ordered[index] for index in range(len(ordered) - 1)]
    if len(gaps) < 2 or max(gaps) <= 0:
        return False
    return (max(gaps) - min(gaps)) / max(gaps) > 0.05


def evaluate_reference_benchmark(
    project_root: str | Path,
    benchmark_root: str | Path,
    config: Mapping[str, Any],
    *,
    split: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = Path(project_root).expanduser().resolve()
    source = Path(benchmark_root).expanduser().resolve()
    samples = [
        sample for sample in load_synthetic_samples(source)
        if str(sample.get("split")) == split
    ]
    policy = dict(config.get("mapping_policy") or {})
    gate_config = dict(config.get("reference_gate") or {})
    rows: list[dict[str, Any]] = []
    scenario_counts: Counter[str] = Counter()
    scale_counts: Counter[str] = Counter()
    scenario_map: dict[str, str] = {}
    nonuniform_axes = 0
    for sample in samples:
        sample_id = str(sample.get("sample_id") or "")
        scenario = str(sample.get("scenario") or "")
        scenario_counts[scenario] += 1
        scenario_map[sample_id] = scenario
        for panel in sample.get("axis_calibration_ground_truth") or []:
            if not isinstance(panel, Mapping):
                continue
            panel_id = str(panel.get("panel_id") or "")
            for axis in ("x", "y"):
                truth_scale = str(panel.get(f"{axis}_scale") or "")
                if truth_scale not in KNOWN_SCALES:
                    continue
                truth_ticks = parse_axis_ticks(panel.get(f"{axis}_ticks"), axis)
                axis_bounds = _pixel_bounds_from_line(panel.get(f"{axis}_axis_line"), axis)
                guarded = evaluate_axis_mapping(
                    truth_ticks,
                    axis=axis,
                    pixel_bounds=axis_bounds,
                    declared_scale=None,
                    policy=policy,
                )
                permissive = permissive_axis_mapping(
                    truth_ticks,
                    axis=axis,
                    policy=policy,
                )
                guarded_errors = evaluate_mapping_against_truth(guarded, truth_ticks)
                permissive_errors = evaluate_mapping_against_truth(permissive, truth_ticks)
                nonuniform = _tick_spacing_nonuniform(truth_ticks)
                nonuniform_axes += int(nonuniform)
                scale_counts[truth_scale] += 1
                guarded_scale_correct = (
                    bool(guarded.get("mapping_ready"))
                    and guarded.get("selected_scale") == truth_scale
                )
                permissive_scale_correct = (
                    bool(permissive.get("mapping_ready"))
                    and permissive.get("selected_scale") == truth_scale
                )
                rows.append({
                    "dataset_role": f"synthetic_{split}",
                    "sample_id": sample_id,
                    "scenario": scenario,
                    "panel_id": panel_id,
                    "axis": axis,
                    "truth_scale": truth_scale,
                    "truth_tick_count": len(truth_ticks),
                    "truth_nonuniform_tick_spacing": nonuniform,
                    "panel_box": list(panel.get("box") or []),
                    "axis_pixel_bounds": list(axis_bounds or []),
                    "truth_ticks": truth_ticks,
                    "guarded": guarded,
                    "permissive": permissive,
                    "guarded_scale_correct": guarded_scale_correct,
                    "guarded_error": guarded_errors,
                    "permissive_scale_correct": permissive_scale_correct,
                    "permissive_error": permissive_errors,
                })

    def summarize(method: str) -> dict[str, Any]:
        ready = [row for row in rows if row[method].get("mapping_ready")]
        scale_correct = [row for row in ready if row[f"{method}_scale_correct"]]
        error_rows = [row for row in ready if (row[f"{method}_error"] or {}).get("evaluated")]
        maximums = [
            float(row[f"{method}_error"]["max_normalized_error"])
            for row in error_rows
            if row[f"{method}_error"].get("max_normalized_error") is not None
        ]
        rmse_values = [
            float(row[f"{method}_error"]["rmse_normalized_error"])
            for row in error_rows
            if row[f"{method}_error"].get("rmse_normalized_error") is not None
        ]
        return {
            "axes_total": len(rows),
            "mapping_ready_count": len(ready),
            "mapping_ready_rate": _rounded(len(ready) / len(rows)) if rows else 0.0,
            "mapping_abstained_or_unsupported_count": len(rows) - len(ready),
            "scale_correct_count": len(scale_correct),
            "scale_correct_rate": (
                _rounded(len(scale_correct) / len(ready)) if ready else None
            ),
            "error_evaluated_axes": len(error_rows),
            "max_normalized_error": _rounded(max(maximums), 9) if maximums else None,
            "mean_axis_rmse_normalized": (
                _rounded(sum(rmse_values) / len(rmse_values), 9) if rmse_values else None
            ),
            "status_counts": dict(sorted(Counter(
                str(row[method].get("status") or "unknown") for row in rows
            ).items())),
        }

    summary = {
        "split": split,
        "sample_count": len(samples),
        "panel_count": sum(
            len(sample.get("axis_calibration_ground_truth") or [])
            for sample in samples
        ),
        "axes_total": len(rows),
        "scenario_sample_counts": dict(sorted(scenario_counts.items())),
        "truth_scale_counts": dict(sorted(scale_counts.items())),
        "nonuniform_tick_axis_count": nonuniform_axes,
        "guarded": summarize("guarded"),
        "permissive": summarize("permissive"),
        "evidence_scope": (
            "ground_truth_ticks_replayed_into_mapping_logic_only; "
            "does_not_evaluate_live_ocr_or_tick_detection"
        ),
    }
    gate = evaluate_reference_gate(summary, gate_config, split=split)
    summary["gate"] = gate
    return summary, rows


def evaluate_reference_gate(
    summary: Mapping[str, Any],
    gate: Mapping[str, Any],
    *,
    split: str,
) -> dict[str, Any]:
    guarded = summary.get("guarded") or {}
    prefix = "validation" if split == "validation" else "test"
    failures: list[str] = []
    axes_total = int(summary.get("axes_total") or 0)
    ready_rate = float(guarded.get("mapping_ready_rate") or 0.0)
    scale_rate = guarded.get("scale_correct_rate")
    max_error = guarded.get("max_normalized_error")
    if axes_total <= 0:
        failures.append("no_axes_evaluated")
    if ready_rate < float(gate.get(f"minimum_{prefix}_ready_rate", 1.0)):
        failures.append("mapping_ready_rate_below_gate")
    if scale_rate is None or float(scale_rate) < float(
        gate.get(f"minimum_{prefix}_scale_correct_rate", 1.0)
    ):
        failures.append("scale_correct_rate_below_gate")
    if max_error is None or float(max_error) > float(
        gate.get(f"maximum_{prefix}_error_norm", 0.02)
    ):
        failures.append("mapping_error_above_gate")
    return {
        "passed": not failures,
        "failures": failures,
        "axes_total": axes_total,
    }


def audit_governance_axis_calibration(
    project_root: str | Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit archived Validation evidence without inventing missing tick truth."""
    root = Path(project_root).expanduser().resolve()
    scope = config.get("scope") or {}
    policy = config.get("mapping_policy") or {}
    report_path = root / str(scope.get("governance_baseline_report") or "")
    rows_path = root / str(scope.get("governance_baseline_rows") or "")
    if not report_path.is_file() or not rows_path.is_file():
        raise ModelOptimizationError(
            "wp10_6_governance_baseline_missing",
            "archived governance Validation baseline is missing",
        )
    report = read_json(report_path)
    source_rows = read_jsonl(rows_path)
    error_gate = float(policy.get("max_governance_axis_error_norm", 0.05))
    rows: list[dict[str, Any]] = []
    for source_row in source_rows:
        sample_id = str(source_row.get("sample_id") or "")
        paper_id = str(source_row.get("paper_id") or "")
        for axis in ("x", "y"):
            axis_row = (source_row.get("axes") or {}).get(axis) or {}
            calibration = axis_row.get("calibration") or {}
            tick_audit = axis_row.get("tick_audit") or {}
            mapping_calibrated = bool(
                axis_row.get("mapping_calibrated") or calibration.get("calibrated")
            )
            truth_usable = bool(tick_audit.get("usable"))
            normalized_errors = [
                float(value)
                for value in calibration.get("normalized_errors") or []
                if _finite(value) is not None
            ]
            maximum_error = max(normalized_errors) if normalized_errors else None
            if mapping_calibrated and truth_usable and normalized_errors:
                if maximum_error is not None and maximum_error > error_gate:
                    audit_status = "baseline_exceeds_error_gate"
                    review_reason = "mapping_error_above_predeclared_gate"
                else:
                    audit_status = "baseline_within_error_gate"
                    review_reason = None
            elif mapping_calibrated and truth_usable:
                audit_status = "baseline_calibrated_without_scored_error"
                review_reason = "mapping_error_not_available"
            elif mapping_calibrated:
                audit_status = "mapping_not_verifiable_without_trusted_tick_truth"
                review_reason = "trusted_numeric_tick_truth_missing"
            elif truth_usable:
                audit_status = "baseline_abstained_with_trusted_tick_truth"
                review_reason = "baseline_mapping_unavailable"
            else:
                audit_status = "unverifiable_baseline_abstained"
                review_reason = "both_mapping_and_trusted_tick_truth_unavailable"
            rows.append({
                "dataset_role": "governance_validation_archived_baseline",
                "sample_id": sample_id,
                "paper_id": paper_id,
                "axis": axis,
                "baseline_mapping_kind": axis_row.get("mapping_kind"),
                "baseline_mapping_calibrated": mapping_calibrated,
                "truth_tick_usable": truth_usable,
                "truth_tick_count": int(tick_audit.get("tick_count") or 0),
                "truth_usable_tick_count": int(tick_audit.get("usable_tick_count") or 0),
                "truth_excluded_tick_count": len(tick_audit.get("excluded_ticks") or []),
                "truth_tick_issues": list(tick_audit.get("issues") or []),
                "evaluated_normalized_tick_count": len(normalized_errors),
                "max_normalized_tick_error": _rounded(maximum_error, 9),
                "rmse_normalized_tick_error": _rounded(
                    math.sqrt(
                        sum(value * value for value in normalized_errors)
                        / len(normalized_errors)
                    ),
                    9,
                ) if normalized_errors else None,
                "error_gate_norm": error_gate,
                "audit_status": audit_status,
                "review_reason": review_reason,
            })

    by_axis: dict[str, dict[str, Any]] = {}
    for axis in ("x", "y"):
        subset = [row for row in rows if row["axis"] == axis]
        status_counts = Counter(str(row["audit_status"]) for row in subset)
        error_values = [
            float(row["max_normalized_tick_error"])
            for row in subset
            if row["max_normalized_tick_error"] is not None
        ]
        by_axis[axis] = {
            "axes_total": len(subset),
            "baseline_mapping_calibrated_count": sum(
                bool(row["baseline_mapping_calibrated"]) for row in subset
            ),
            "trusted_truth_axes": sum(bool(row["truth_tick_usable"]) for row in subset),
            "calibrated_with_trusted_truth_count": sum(
                bool(row["baseline_mapping_calibrated"]) and bool(row["truth_tick_usable"])
                for row in subset
            ),
            "calibrated_without_trusted_truth_count": sum(
                bool(row["baseline_mapping_calibrated"]) and not bool(row["truth_tick_usable"])
                for row in subset
            ),
            "unavailable_with_trusted_truth_count": sum(
                not bool(row["baseline_mapping_calibrated"]) and bool(row["truth_tick_usable"])
                for row in subset
            ),
            "error_evaluated_axes": len(error_values),
            "within_error_gate_count": status_counts.get("baseline_within_error_gate", 0),
            "exceeds_error_gate_count": status_counts.get("baseline_exceeds_error_gate", 0),
            "max_normalized_axis_error": _rounded(max(error_values), 9) if error_values else None,
            "status_counts": dict(sorted(status_counts.items())),
        }

    axis_metrics = ((report.get("tasks") or {}).get("axis_calibration") or {}).get(
        "metrics"
    ) or {}
    coordinate_metrics = ((report.get("tasks") or {}).get("coordinate_calibration") or {}).get(
        "metrics"
    ) or {}
    selected_axis_metrics = {
        key: axis_metrics.get(key)
        for key in (
            "axis_detection_f1",
            "plot_box_iou",
            "tick_detection_f1",
            "tick_detection_strict_f1",
            "tick_truth_coverage",
            "x_tick_truth_coverage",
            "y_tick_truth_coverage",
        )
    }
    selected_coordinate_metrics = {
        key: coordinate_metrics.get(key)
        for key in (
            "x_axis_calibrated_rate",
            "x_mapping_evaluated_axes",
            "x_tick_error_mean_norm",
            "x_tick_error_median_norm",
            "x_tick_error_rmse_norm",
            "x_tick_error_p90_norm",
            "y_axis_calibrated_rate",
            "y_mapping_evaluated_axes",
        )
    }
    summary = {
        "dataset": dict(report.get("dataset") or {}),
        "evaluation_id": report.get("evaluation_id"),
        "replayed_archived_baseline": True,
        "live_ocr_execution_performed": False,
        "archived_axis_metrics": selected_axis_metrics,
        "archived_coordinate_metrics": selected_coordinate_metrics,
        "axes_total": len(rows),
        "by_axis": by_axis,
        "replay_limitation": (
            "归档 baseline rows 只保留 mapping kind/calibrated、truth tick audit 与误差汇总，"
            "没有原始 OCR tick 列表和拟合系数；因此不能从归档行重新计算 guarded_axis_mapping_v1。"
        ),
        "status": "partially_audited_insufficient_axis_truth",
        "scientifically_verified": False,
        "human_gold_claimed": False,
    }
    return summary, rows


def _control_cases() -> list[dict[str, Any]]:
    return [
        {
            "control_id": "linear_irregular_value_steps",
            "axis": "x",
            "pixel_bounds": [0.0, 500.0],
            "declared_scale": None,
            "ticks": [
                {"value": 0.0, "pixel": 0.0},
                {"value": 1.0, "pixel": 100.0},
                {"value": 2.7, "pixel": 270.0},
                {"value": 5.0, "pixel": 500.0},
            ],
            "expected_status": "verified",
            "expected_scale": "linear",
            "expected_mapping_ready": True,
        },
        {
            "control_id": "linear_nonuniform_tick_spacing",
            "axis": "x",
            "pixel_bounds": [40.0, 600.0],
            "declared_scale": None,
            "ticks": [
                {"value": 0.0, "pixel": 40.0},
                {"value": 1.0, "pixel": 60.0},
                {"value": 5.0, "pixel": 300.0},
                {"value": 10.0, "pixel": 600.0},
            ],
            "expected_status": "verified",
            "expected_scale": "linear",
            "expected_mapping_ready": True,
            "expected_nonuniform_tick_spacing": True,
        },
        {
            "control_id": "log10_decade_ticks",
            "axis": "x",
            "pixel_bounds": [40.0, 600.0],
            "declared_scale": None,
            "ticks": [
                {"value": 1.0, "pixel": 40.0},
                {"value": 10.0, "pixel": 220.0},
                {"value": 100.0, "pixel": 400.0},
                {"value": 1000.0, "pixel": 580.0},
            ],
            "expected_status": "verified",
            "expected_scale": "log10",
            "expected_mapping_ready": True,
        },
        {
            "control_id": "near_constant_positive_ticks_stay_linear",
            "axis": "y",
            "pixel_bounds": [0.0, 300.0],
            "declared_scale": None,
            "ticks": [
                {"value": 103.0, "pixel": 0.0},
                {"value": 102.0, "pixel": 100.0},
                {"value": 101.0, "pixel": 200.0},
                {"value": 100.0, "pixel": 300.0},
            ],
            "expected_status": "verified",
            "expected_scale": "linear",
            "expected_mapping_ready": True,
        },
        {
            "control_id": "nonmonotonic_outlier_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 100.0],
            "declared_scale": None,
            "ticks": [
                {"value": 0.0, "pixel": 0.0},
                {"value": 25.0, "pixel": 25.0},
                {"value": 50.0, "pixel": 50.0},
                {"value": 75.0, "pixel": 75.0},
                {"value": 400.0, "pixel": 80.0},
                {"value": 100.0, "pixel": 100.0},
            ],
            "expected_status": "verified",
            "expected_scale": "linear",
            "expected_mapping_ready": True,
            "expected_min_rejected": 1,
        },
        {
            "control_id": "out_of_bounds_tick_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 100.0],
            "declared_scale": None,
            "ticks": [
                {"value": 0.0, "pixel": 0.0},
                {"value": 25.0, "pixel": 25.0},
                {"value": 50.0, "pixel": 50.0},
                {"value": 75.0, "pixel": 75.0},
                {"value": 100.0, "pixel": 100.0},
                {"value": 50.0, "pixel": 130.0},
            ],
            "expected_status": "verified",
            "expected_scale": "linear",
            "expected_mapping_ready": True,
            "expected_min_rejected": 1,
        },
        {
            "control_id": "nonlinear_scale_shape_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 300.0],
            "declared_scale": None,
            "ticks": [
                {"value": 0.0, "pixel": 0.0},
                {"value": 1.0, "pixel": 100.0},
                {"value": 9.0, "pixel": 200.0},
                {"value": 10.0, "pixel": 300.0},
            ],
            "expected_status": "abstained",
            "expected_scale": None,
            "expected_mapping_ready": False,
            "expected_reason": "insufficient_tick_consensus",
        },
        {
            "control_id": "irreducible_residual_noise_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 300.0],
            "declared_scale": None,
            "ticks": [
                {"value": 0.0, "pixel": 0.0},
                {"value": 4.0, "pixel": 100.0},
                {"value": 6.0, "pixel": 200.0},
                {"value": 10.0, "pixel": 300.0},
            ],
            "expected_status": "abstained",
            "expected_scale": None,
            "expected_mapping_ready": False,
            "expected_reason": "insufficient_tick_consensus",
        },
        {
            "control_id": "two_tick_ambiguous_decades_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 500.0],
            "declared_scale": None,
            "ticks": [
                {"value": 1.0, "pixel": 0.0},
                {"value": 100.0, "pixel": 250.0},
            ],
            "expected_status": "abstained",
            "expected_scale": None,
            "expected_mapping_ready": False,
            "expected_reason": "ambiguous_two_tick_scale",
        },
        {
            "control_id": "two_tick_well_covered_linear_needs_review",
            "axis": "x",
            "pixel_bounds": [0.0, 100.0],
            "declared_scale": None,
            "ticks": [
                {"value": 10.0, "pixel": 0.0},
                {"value": 20.0, "pixel": 100.0},
            ],
            "expected_status": "needs_review",
            "expected_scale": "linear",
            "expected_mapping_ready": False,
            "expected_reason": "two_tick_mapping_requires_review",
        },
        {
            "control_id": "two_tick_declared_log_needs_review",
            "axis": "x",
            "pixel_bounds": [0.0, 100.0],
            "declared_scale": "log10",
            "ticks": [
                {"value": 1.0, "pixel": 0.0},
                {"value": 10.0, "pixel": 100.0},
            ],
            "expected_status": "needs_review",
            "expected_scale": "log10",
            "expected_mapping_ready": False,
            "expected_reason": "two_tick_mapping_requires_review",
        },
        {
            "control_id": "two_tick_low_coverage_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 400.0],
            "declared_scale": None,
            "ticks": [
                {"value": 10.0, "pixel": 0.0},
                {"value": 20.0, "pixel": 100.0},
            ],
            "expected_status": "abstained",
            "expected_scale": None,
            "expected_mapping_ready": False,
            "expected_reason": "insufficient_pixel_coverage",
        },
        {
            "control_id": "pixel_placeholder_ticks_rejected",
            "axis": "x",
            "pixel_bounds": [40.0, 560.0],
            "declared_scale": None,
            "ticks": [
                {"value": 40.0, "pixel": 40.0},
                {"value": 560.0, "pixel": 560.0},
            ],
            "expected_status": "abstained",
            "expected_scale": None,
            "expected_mapping_ready": False,
            "expected_reason": "placeholder_tick_values_match_pixel_coordinates",
        },
        {
            "control_id": "declared_scale_conflict_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 600.0],
            "declared_scale": "linear",
            "ticks": [
                {"value": 1.0, "pixel": 0.0},
                {"value": 10.0, "pixel": 200.0},
                {"value": 100.0, "pixel": 400.0},
                {"value": 1000.0, "pixel": 600.0},
            ],
            "expected_status": "abstained",
            "expected_scale": None,
            "expected_mapping_ready": False,
            "expected_reason": "declared_scale_conflict",
        },
        {
            "control_id": "declared_log_low_range_needs_review",
            "axis": "x",
            "pixel_bounds": [0.0, 200.0],
            "declared_scale": "log10",
            "ticks": [
                {"value": 1.0, "pixel": 0.0},
                {"value": 2.0, "pixel": 100.0},
                {"value": 4.0, "pixel": 200.0},
            ],
            "expected_status": "needs_review",
            "expected_scale": "log10",
            "expected_mapping_ready": False,
            "expected_reason": "declared_log_scale_low_dynamic_range",
        },
        {
            "control_id": "log_scale_nonpositive_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 200.0],
            "declared_scale": "log10",
            "ticks": [
                {"value": 0.0, "pixel": 0.0},
                {"value": 10.0, "pixel": 100.0},
                {"value": 100.0, "pixel": 200.0},
            ],
            "expected_status": "unsupported",
            "expected_scale": None,
            "expected_mapping_ready": False,
            "expected_reason": "log_scale_requires_positive_ticks",
        },
        {
            "control_id": "conflicting_duplicate_pixel_rejected",
            "axis": "x",
            "pixel_bounds": [0.0, 100.0],
            "declared_scale": None,
            "ticks": [
                {"value": 0.0, "pixel": 0.0},
                {"value": 1.0, "pixel": 0.0},
                {"value": 10.0, "pixel": 100.0},
            ],
            "expected_status": "abstained",
            "expected_scale": None,
            "expected_mapping_ready": False,
            "expected_reason": "fewer_than_two_unique_ticks",
        },
    ]


def evaluate_control_cases(config: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    policy = dict(config.get("mapping_policy") or {})
    rows: list[dict[str, Any]] = []
    for case in _control_cases():
        guarded = evaluate_axis_mapping(
            case["ticks"],
            axis=str(case["axis"]),
            pixel_bounds=case["pixel_bounds"],
            declared_scale=case.get("declared_scale"),
            policy=policy,
        )
        permissive = permissive_axis_mapping(
            case["ticks"],
            axis=str(case["axis"]),
            policy=policy,
        )
        failures: list[str] = []
        if guarded.get("status") != case["expected_status"]:
            failures.append("status_mismatch")
        if guarded.get("selected_scale") != case["expected_scale"]:
            failures.append("scale_mismatch")
        if guarded.get("mapping_ready") != case["expected_mapping_ready"]:
            failures.append("mapping_ready_mismatch")
        expected_reason = case.get("expected_reason")
        if expected_reason and expected_reason not in (guarded.get("reasons") or []):
            failures.append("expected_reason_missing")
        if case.get("expected_min_rejected") and len(guarded.get("rejected_ticks") or []) < int(
            case["expected_min_rejected"]
        ):
            failures.append("rejected_tick_count_too_small")
        observed_nonuniform = _tick_spacing_nonuniform(
            parse_axis_ticks(case["ticks"], str(case["axis"]))
        )
        if "expected_nonuniform_tick_spacing" in case and observed_nonuniform != bool(
            case["expected_nonuniform_tick_spacing"]
        ):
            failures.append("nonuniform_spacing_mismatch")
        rows.append({
            "control_id": case["control_id"],
            "axis": case["axis"],
            "pixel_bounds": case["pixel_bounds"],
            "declared_scale": case.get("declared_scale"),
            "input_ticks": case["ticks"],
            "observed_nonuniform_tick_spacing": observed_nonuniform,
            "expected": {
                "status": case["expected_status"],
                "scale": case["expected_scale"],
                "mapping_ready": case["expected_mapping_ready"],
                "reason": case.get("expected_reason"),
            },
            "guarded": guarded,
            "permissive": permissive,
            "failures": failures,
            "passed": not failures,
        })
    passed = sum(bool(row["passed"]) for row in rows)
    guarded_rejected = sum(not bool(row["guarded"].get("mapping_ready")) for row in rows)
    permissive_ready_when_guarded_rejected = sum(
        not bool(row["guarded"].get("mapping_ready"))
        and bool(row["permissive"].get("mapping_ready"))
        for row in rows
    )
    summary = {
        "control_count": len(rows),
        "passed_control_count": passed,
        "failed_control_count": len(rows) - passed,
        "guarded_not_mapping_ready_count": guarded_rejected,
        "permissive_ready_when_guarded_rejected_count": permissive_ready_when_guarded_rejected,
        "all_passed": passed == len(rows) and bool(rows),
        "evidence_scope": "deterministic_controlled_axis_cases_not_human_gold",
    }
    return summary, rows


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "null"
    return f"{float(value):.{digits}f}"


def _build_report_markdown(report: Mapping[str, Any]) -> str:
    governance = report["governance_baseline_audit"]
    validation = report["independent_reference_validation"]
    test = report["independent_reference_test"]
    controls = report["controls"]
    x_axis = governance["by_axis"]["x"]
    y_axis = governance["by_axis"]["y"]
    archived_axis = governance["archived_axis_metrics"]
    archived_coord = governance["archived_coordinate_metrics"]
    conclusion = report["conclusion"]
    lines = [
        "# WP10.6 Axis Calibration 阶段报告",
        "",
        f"生成时间：`{report['generated_at']}`。本阶段只在本地做只读回放、受控映射实验、审计报告和测试；不启动服务、不修改生产轴校准、不训练模型、不读取历史 Holdout，也不执行 Git 写操作。",
        "",
        "## 结论",
        "",
        f"- 受控候选：`{conclusion['selected_candidate_id']}`；状态：`{conclusion['candidate_status']}`。",
        f"- 冻结 WP9 Validation / Test 的 GT 刻度回放均通过：Validation {validation['guarded']['mapping_ready_count']}/{validation['axes_total']}，Test {test['guarded']['mapping_ready_count']}/{test['axes_total']}。",
        f"- 确定性故障用例：{controls['passed_control_count']}/{controls['control_count']} 通过；不合格映射均保持 `mapping_ready=false`。",
        "- 这些结果只证明轴映射数学逻辑在给定刻度上的行为，不是 OCR、刻度检测、真实论文 Y 轴校准或科学有效性准确率。",
        "",
        "## 治理 Validation 归档基线审计",
        "",
        "| 轴 | 轴数 | 基线已校准 | 有可信数值真值 | 已校准且有真值 | 门限内 | 超门限 | 最大归一化误差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| X | {x_axis['axes_total']} | {x_axis['baseline_mapping_calibrated_count']} | {x_axis['trusted_truth_axes']} | {x_axis['calibrated_with_trusted_truth_count']} | {x_axis['within_error_gate_count']} | {x_axis['exceeds_error_gate_count']} | {_fmt(x_axis['max_normalized_axis_error'])} |",
        f"| Y | {y_axis['axes_total']} | {y_axis['baseline_mapping_calibrated_count']} | {y_axis['trusted_truth_axes']} | {y_axis['calibrated_with_trusted_truth_count']} | {y_axis['within_error_gate_count']} | {y_axis['exceeds_error_gate_count']} | {_fmt(y_axis['max_normalized_axis_error'])} |",
        "",
        f"归档基线原始指标：Axis Detection F1=`{_fmt(archived_axis.get('axis_detection_f1'))}`，Plot Box IoU=`{_fmt(archived_axis.get('plot_box_iou'))}`，Tick F1=`{_fmt(archived_axis.get('tick_detection_f1'))}`，Strict Tick F1=`{_fmt(archived_axis.get('tick_detection_strict_f1'))}`；X/Y 数值刻度真值覆盖率分别为 `{_fmt(archived_axis.get('x_tick_truth_coverage'))}` / `{_fmt(archived_axis.get('y_tick_truth_coverage'))}`。",
        "",
        f"归档 X 映射误差：均值 `{_fmt(archived_coord.get('x_tick_error_mean_norm'))}`、中位数 `{_fmt(archived_coord.get('x_tick_error_median_norm'))}`、P90 `{_fmt(archived_coord.get('x_tick_error_p90_norm'))}`、RMSE `{_fmt(archived_coord.get('x_tick_error_rmse_norm'))}`。Y 轴没有已校准且有可信数值真值的轴，不能报告 Y 映射准确率。",
        "",
        "归档 rows 不含原始 OCR tick 列表和拟合系数，因此本阶段不能从归档结果重新运行 `guarded_axis_mapping_v1`；这里只审计已有坏例风险和真值覆盖缺口。",
        "",
        "## 冻结 WP9 合成基准回放",
        "",
        "| Split | 样本 | Panel | 轴 | 映射可用 | Scale 正确率 | 最大重建误差 | 门禁 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        f"| Validation | {validation['sample_count']} | {validation['panel_count']} | {validation['axes_total']} | {validation['guarded']['mapping_ready_count']}/{validation['axes_total']} | {_fmt(validation['guarded']['scale_correct_rate'])} | {_fmt(validation['guarded']['max_normalized_error'], 9)} | {validation['gate']['passed']} |",
        f"| Test | {test['sample_count']} | {test['panel_count']} | {test['axes_total']} | {test['guarded']['mapping_ready_count']}/{test['axes_total']} | {_fmt(test['guarded']['scale_correct_rate'])} | {_fmt(test['guarded']['max_normalized_error'], 9)} | {test['gate']['passed']} |",
        "",
        "回放输入是冻结基准提供的真实 GT tick 值和像素，不是模型从图片中检测出的 tick。冻结 Validation/Test 的 GT 全部为线性轴、均匀刻度，因此本次回放没有验证真实 log 轴或非均匀刻度泛化。Test 只作方向复核，不参与候选选择。",
        "",
        "## Axis Type 与异常校准控制",
        "",
        "受控候选按以下顺序 fail-closed：解析刻度 → 拒绝冲突重复像素 → 识别占位刻度 → 过滤越界刻度 → 检查两点覆盖与线性/对数歧义 → 在候选 scale 内寻找一致 inlier → 检查残差、覆盖率和 inlier 比例 → 检查 scale 分歧 → 输出 `verified / needs_review / abstained / unsupported`。只有 `verified` 才设置 `mapping_ready=true`。",
        "",
        f"17 个控制用例覆盖线性、log10、近常数正值、小数跨度量级、非均匀刻度、非单调异常值、越界刻度、非线性残差、两点歧义、低覆盖、占位刻度、声明 scale 冲突、log 非正值和重复像素冲突；通过 {controls['passed_control_count']}/{controls['control_count']}。其中 {controls['permissive_ready_when_guarded_rejected_count']} 个受控拒绝场景中，`permissive_all_tick_fit_v1` 仍会发出映射，而受控候选保持不可用。",
        "",
        "## 证据边界与缺口",
        "",
        "- 未执行 live OCR，未离线重新检测刻度或坐标轴；只审计既有归档基线并回放 GT 刻度。",
        "- 治理 Validation 的真值覆盖严重偏向 X 轴，Y 轴不能支持校准准确率结论。",
        "- 冻结 WP9 Validation/Test 没有 log 轴和非均匀刻度；相关验证仅来自明确标注的确定性控制用例。",
        "- 真实论文图表的图像权利、独立人工真值和上游 OCR 误差未在本阶段解决。",
        "- 未修改 WP10.1–WP10.5、Stage 4 Holdout、Round 2 Holdout、生产算法或服务。",
        "",
        "## 下一步",
        "",
        "先按 `AXIS_CALIBRATION_DATA_GAPS.md` 补齐真实论文 Y 轴数值刻度、log/非均匀刻度和 OCR 原始 tick 证据，再考虑把 guarded mapping 接入生产。WP10.7 尚未启动。",
        "",
        "状态保持：`model_promotion_allowed=false`、`scientific_validation_complete=false`、`release_ready=false`、`wp10_7_started=false`。",
        "",
    ]
    return "\n".join(lines)


def _build_data_gaps_markdown(report: Mapping[str, Any]) -> str:
    governance = report["governance_baseline_audit"]
    x_axis = governance["by_axis"]["x"]
    y_axis = governance["by_axis"]["y"]
    validation = report["independent_reference_validation"]
    test = report["independent_reference_test"]
    lines = [
        "# Axis Calibration 数据缺口与接入前置",
        "",
        "本文件只记录缺口和建议，不修改现有数据、基准或 Holdout。",
        "",
        "## 1. 真实论文 Y 轴数值真值不足",
        "",
        f"- 治理 Validation：X 轴可信数值刻度轴 {x_axis['trusted_truth_axes']}/{x_axis['axes_total']}；Y 轴仅 {y_axis['trusted_truth_axes']}/{y_axis['axes_total']}，且“已校准且有真值”为 {y_axis['calibrated_with_trusted_truth_count']}。",
        "- 现有 Y 轴标注大量是被排除的像素坐标或轴端点占位值。下一步需要许可清晰的真实论文 Y 轴数值刻度标注，且必须保留原始像素位置。",
        "",
        "## 2. 冻结 WP9 Validation/Test 未覆盖 log 与非均匀刻度",
        "",
        f"- Validation Truth scale：`{json.dumps(validation['truth_scale_counts'], ensure_ascii=False, sort_keys=True)}`；非均匀刻度轴 {validation['nonuniform_tick_axis_count']}。",
        f"- Test Truth scale：`{json.dumps(test['truth_scale_counts'], ensure_ascii=False, sort_keys=True)}`；非均匀刻度轴 {test['nonuniform_tick_axis_count']}。",
        "- 虽然生成器的 train 包含 `dotted_log_axis`，本轮没有把它当作 Validation/Test 证据。后续应新建独立版本基准，而不是静默修改当前冻结版本。",
        "",
        "## 3. 归档 OCR 证据不可重放",
        "",
        "- 现有 baseline rows 没有保存每个轴的原始 OCR tick、删除项和拟合系数，因此无法在同样输入上重新执行更严格的 mapping gate。",
        "- 后续评估应保留 raw ticks、outlier reasons、scale 候选残差和最终决策，同时继续避免把真值写回生产输入。",
        "",
        "## 4. 科学准入边界",
        "",
        "- 受控数学验证不能替代真实图表端到端验证，也不能替代独立人工真值。",
        "- log 轴、非均匀刻度和 Y 轴在补足证据前继续保持未验证状态。",
        "- 不修改 MatCurvs 锁定 Holdout；任何新增评估集都应按 Paper-group 隔离、记录许可并独立冻结。",
        "",
    ]
    return "\n".join(lines)


def _write_artifacts(
    audit_dir: Path,
    *,
    report: dict[str, Any],
    acceptance: dict[str, Any],
    governance_rows: Sequence[Mapping[str, Any]],
    reference_rows: Sequence[Mapping[str, Any]],
    control_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if audit_dir.exists() and any(audit_dir.iterdir()):
        raise FileExistsError(f"audit directory is not empty: {audit_dir}")
    audit_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(audit_dir / GOVERNANCE_ROWS_FILENAME, governance_rows)
    write_jsonl(audit_dir / REFERENCE_ROWS_FILENAME, reference_rows)
    write_jsonl(audit_dir / CONTROL_ROWS_FILENAME, control_rows)
    report = dict(report)
    report["content_digest"] = stable_sha256({
        key: value for key, value in report.items() if key != "content_digest"
    })
    write_json(audit_dir / RESULT_FILENAME, report)
    acceptance = dict(acceptance)
    acceptance["axis_calibration_content_digest"] = report["content_digest"]
    acceptance["verification_errors"] = []
    write_json(audit_dir / ACCEPTANCE_FILENAME, acceptance)
    (audit_dir / REPORT_FILENAME).write_text(
        _build_report_markdown(report),
        encoding="utf-8",
    )
    (audit_dir / DATA_GAPS_FILENAME).write_text(
        _build_data_gaps_markdown(report),
        encoding="utf-8",
    )
    artifact_paths = [
        GOVERNANCE_ROWS_FILENAME,
        REFERENCE_ROWS_FILENAME,
        CONTROL_ROWS_FILENAME,
        RESULT_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
        DATA_GAPS_FILENAME,
    ]
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA_VERSION,
        "stage": "WP10.6",
        "freeze_version": report.get("freeze_version"),
        "revision_id": (report.get("revision") or {}).get("revision_id"),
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


def run_wp10_6_axis_calibration(
    project_root: str | Path,
    audit_dir: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    selected_config_path, config = load_axis_calibration_contract(root, config_path)
    sources, source_errors = validate_pinned_sources(
        root,
        config,
        config_path=selected_config_path,
    )
    if source_errors:
        raise ModelOptimizationError(
            "wp10_6_pinned_source_mismatch",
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
            "wp10_6_independent_benchmark_not_frozen",
            ", ".join(str(item) for item in frozen_validation.get("errors") or []),
        )

    governance, governance_rows = audit_governance_axis_calibration(root, config)
    validation, validation_rows = evaluate_reference_benchmark(
        root,
        benchmark_root,
        config,
        split=str(scope.get("synthetic_validation_split") or "validation"),
    )
    test, test_rows = evaluate_reference_benchmark(
        root,
        benchmark_root,
        config,
        split=str(scope.get("synthetic_confirmatory_split") or "test"),
    )
    controls, control_rows = evaluate_control_cases(config)
    reference_rows = [
        *[dict(row, dataset_role="synthetic_validation") for row in validation_rows],
        *[dict(row, dataset_role="synthetic_test_direction_only") for row in test_rows],
    ]
    policy = dict(config.get("mapping_policy") or {})
    core_checks = {
        "pinned_sources_match": True,
        "frozen_wp9_integrity": bool(frozen_validation.get("ok")),
        "wp9_validation_gt_replay_gate": bool(validation.get("gate", {}).get("passed")),
        "wp9_test_direction_gate": bool(test.get("gate", {}).get("passed")),
        "controlled_fail_closed_cases": bool(controls.get("all_passed")),
        "governance_holdout_not_used": scope.get("allow_historical_stage4_holdout") is False,
        "round2_holdout_not_used": scope.get("historical_round2_holdout_allowed") is False,
    }
    candidate_retained = all(core_checks.values())
    candidate_status = (
        "controlled_math_candidate_pending_real_axis_truth"
        if candidate_retained
        else "no_candidate_selected"
    )
    selected_candidate_id = (
        str(policy.get("candidate_id")) if candidate_retained else None
    )
    boundary = {
        "formal_release": False,
        "historical_stage4_holdout_reused": False,
        "historical_round2_holdout_reused": False,
        "training_executed": False,
        "model_weights_modified": False,
        "production_algorithm_modified": False,
        "production_configuration_modified": False,
        "production_service_modified": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "service_started_or_stopped": False,
        "live_ocr_execution_performed": False,
        "git_write_operations": False,
        "human_gold_claimed": False,
        "real_paper_axis_accuracy_claimed": False,
        "log_axis_benchmark_verified": False,
        "nonuniform_tick_benchmark_verified": False,
        "y_axis_numeric_calibration_verified": False,
        "scientific_validation_complete": False,
    }
    revision = {
        "freeze_version": str(config.get("freeze_version") or "v1"),
        "revision_id": str(
            config.get("revision_id") or "wp10.6-axis-calibration-v1"
        ),
        "supersedes": dict(config.get("supersedes") or {}),
        "revision_reason": config.get("revision_reason"),
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": "WP10.6",
        "freeze_version": revision["freeze_version"],
        "revision": revision,
        "status": "experiment_complete",
        "generated_at": utc_now_iso(),
        "sources": sources,
        "scope": {
            "evaluation_unit": scope.get("evaluation_unit"),
            "replayed_inputs": list(scope.get("replayed_inputs") or []),
            "not_evaluated_in_this_stage": list(
                scope.get("not_evaluated_in_this_stage") or []
            ),
            "mapping_policy": policy,
            "claim_boundaries": dict(config.get("claim_boundaries") or {}),
        },
        "governance_baseline_audit": governance,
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
            **validation,
        },
        "independent_reference_test": test,
        "controls": controls,
        "core_checks": core_checks,
        "conclusion": {
            "selected_candidate_id": selected_candidate_id,
            "candidate_status": candidate_status,
            "summary": (
                "受控轴映射在冻结 WP9 GT 刻度回放和故障控制中符合门禁；"
                "真实论文 Y 轴数值真值、log 轴与非均匀刻度基准仍不足，不能晋级或发布。"
                if candidate_retained
                else "受控轴映射未通过全部数学回放或故障控制门禁。"
            ),
        },
        "boundary": boundary,
    }
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA_VERSION,
        "stage": "WP10.6",
        "freeze_version": revision["freeze_version"],
        "revision": revision,
        "generated_at": utc_now_iso(),
        "wp10_6_axis_calibration_complete": candidate_retained,
        "experiment_executed": True,
        "archived_governance_baseline_audited": True,
        "frozen_wp9_validation_replayed": True,
        "frozen_wp9_test_replayed": True,
        "controlled_axis_cases_executed": True,
        "live_ocr_execution_performed": False,
        "real_paper_axis_accuracy_reportable": False,
        "y_axis_numeric_calibration_verified": False,
        "log_axis_benchmark_verified": False,
        "nonuniform_tick_benchmark_verified": False,
        "human_gold_evaluation_complete": False,
        "scientific_validation_complete": False,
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
        "selected_candidate_id": selected_candidate_id,
        "model_promotion_allowed": False,
        "release_ready": False,
        "g7_ready": False,
        "wp10_7_started": False,
        "verification_errors": [],
    }
    written = _write_artifacts(
        destination,
        report=report,
        acceptance=acceptance,
        governance_rows=governance_rows,
        reference_rows=reference_rows,
        control_rows=control_rows,
    )
    return {
        "audit_dir": str(destination),
        "status": written["status"],
        "candidate_status": candidate_status,
        "selected_candidate_id": selected_candidate_id,
        "model_promotion_allowed": False,
        "release_ready": False,
        "wp10_7_started": False,
        "content_digest": written["content_digest"],
    }


def _contains_local_absolute_path(value: Any) -> bool:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return "/root/" in text or "/autodl-tmp/" in text


def verify_wp10_6_axis_calibration(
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
        DATA_GAPS_FILENAME,
        GOVERNANCE_ROWS_FILENAME,
        REFERENCE_ROWS_FILENAME,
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
        report_schema = str(report.get("schema_version") or "")
        if report_schema not in {LEGACY_SCHEMA_VERSION, SCHEMA_VERSION}:
            errors.append("result_schema_version_unsupported")
        if report_schema == SCHEMA_VERSION:
            if report.get("freeze_version") != CURRENT_FREEZE_VERSION:
                errors.append("result_freeze_version_mismatch")
            revision = report.get("revision") or {}
            supersedes = revision.get("supersedes") or {}
            if not isinstance(supersedes, Mapping) or not supersedes.get("config_sha256"):
                errors.append("result_supersedes_evidence_missing")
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
        boundary = report.get("boundary") or {}
        for field in (
            "formal_release",
            "historical_stage4_holdout_reused",
            "historical_round2_holdout_reused",
            "training_executed",
            "model_weights_modified",
            "production_algorithm_modified",
            "production_configuration_modified",
            "production_service_modified",
            "external_download_executed",
            "dependency_install_executed",
            "service_started_or_stopped",
            "live_ocr_execution_performed",
            "git_write_operations",
            "human_gold_claimed",
            "real_paper_axis_accuracy_claimed",
            "log_axis_benchmark_verified",
            "nonuniform_tick_benchmark_verified",
            "y_axis_numeric_calibration_verified",
            "scientific_validation_complete",
        ):
            if boundary.get(field) is not False:
                errors.append(f"report_boundary_must_remain_false:{field}")
        governance = report.get("governance_baseline_audit") or {}
        y_axis = (governance.get("by_axis") or {}).get("y") or {}
        if int(y_axis.get("calibrated_with_trusted_truth_count") or 0) != 0:
            errors.append("y_axis_evidence_gap_changed_without_review")
        if (report.get("independent_reference_validation") or {}).get(
            "gate", {}
        ).get("passed") is not True:
            errors.append("validation_replay_gate_not_passed")
        if (report.get("independent_reference_test") or {}).get(
            "gate", {}
        ).get("passed") is not True:
            errors.append("test_direction_gate_not_passed")
        if _contains_local_absolute_path(report):
            errors.append("result_contains_local_absolute_path")
    for text_file in (REPORT_FILENAME, DATA_GAPS_FILENAME):
        path = destination / text_file
        if path.is_file() and _contains_local_absolute_path(path.read_text(encoding="utf-8")):
            errors.append(f"text_artifact_contains_local_absolute_path:{text_file}")
    for jsonl_file in (
        GOVERNANCE_ROWS_FILENAME,
        REFERENCE_ROWS_FILENAME,
        CONTROL_ROWS_FILENAME,
    ):
        path = destination / jsonl_file
        if path.is_file():
            for row in read_jsonl(path):
                if _contains_local_absolute_path(row):
                    errors.append(f"jsonl_contains_local_absolute_path:{jsonl_file}")
                    break
    acceptance_path = destination / ACCEPTANCE_FILENAME
    if acceptance_path.is_file():
        acceptance = read_json(acceptance_path)
        acceptance_schema = str(acceptance.get("schema_version") or "")
        if acceptance_schema not in {
            LEGACY_ACCEPTANCE_SCHEMA_VERSION,
            ACCEPTANCE_SCHEMA_VERSION,
        }:
            errors.append("acceptance_schema_version_unsupported")
        if report.get("schema_version") == SCHEMA_VERSION:
            if acceptance_schema != ACCEPTANCE_SCHEMA_VERSION:
                errors.append("acceptance_schema_version_mismatch")
            if acceptance.get("freeze_version") != CURRENT_FREEZE_VERSION:
                errors.append("acceptance_freeze_version_mismatch")
        if acceptance.get("axis_calibration_content_digest") != report.get("content_digest"):
            errors.append("acceptance_content_digest_mismatch")
        for field in (
            "live_ocr_execution_performed",
            "real_paper_axis_accuracy_reportable",
            "y_axis_numeric_calibration_verified",
            "log_axis_benchmark_verified",
            "nonuniform_tick_benchmark_verified",
            "human_gold_evaluation_complete",
            "scientific_validation_complete",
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
            "wp10_7_started",
        ):
            if acceptance.get(field) is not False:
                errors.append(f"acceptance_must_remain_false:{field}")
        if acceptance.get("wp10_6_axis_calibration_complete") is not True:
            errors.append("wp10_6_complete_must_be_true")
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
    return f"wp10_6_axis_calibration_{CURRENT_FREEZE_VERSION}_{stamp}"


def write_wp10_6_axis_calibration(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = (
        Path(audit_dir).expanduser().resolve()
        if audit_dir
        else root / "docs" / "audit" / audit_dir_name()
    )
    result = run_wp10_6_axis_calibration(
        root,
        destination,
        config_path=config_path,
    )
    verification = verify_wp10_6_axis_calibration(root, destination)
    result.update({
        "verification": verification,
        "ok": bool(verification.get("ok")),
    })
    return result

