"""Validate human corrections and materialize immutable revision artifacts.

##20261220 qing.zhou [PROJECT-ONLY] [HUMAN-IN-THE-LOOP]
Review decisions are metadata, while corrected results must be reproducible and
auditable.  This module validates a small correction schema, applies it to a
copy of the parent extraction, writes a new versioned JSON + training manifest,
and never mutates the original artifact.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.artifacts import LocalArtifactStore
from agent.contracts import TaskContext, resolve_within_root, sha256_file
from agent.secret_safety import sanitize_value


ROOT = Path(__file__).resolve().parents[1]
REVISION_SCHEMA = "materials-agent/review-revision/v1"
CORRECTION_SCHEMA = "materials-agent/review-corrections/v1"
ALLOWED_FIELDS = {
    "axis_mapping",
    "legend_bindings",
    "enabled_curves",
    "peaks",
    "family",
    "material_context",
    "notes",
}


class ReviewRevisionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _finite_number(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ReviewRevisionError(
            "invalid_correction_number",
            f"{field} must be numeric",
        ) from exc
    if not math.isfinite(number):
        raise ReviewRevisionError(
            "invalid_correction_number",
            f"{field} must be finite",
        )
    return number


def _positive_index(value: Any, field: str) -> int:
    try:
        index = int(value)
    except (TypeError, ValueError) as exc:
        raise ReviewRevisionError(
            "invalid_curve_index",
            f"{field} must be a 1-based integer",
        ) from exc
    if index < 1:
        raise ReviewRevisionError(
            "invalid_curve_index",
            f"{field} must be >= 1",
        )
    return index


def _axis_mapping_spec(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReviewRevisionError(
            "invalid_axis_mapping",
            "axis_mapping must be an object",
        )
    allowed = {"slope", "intercept", "coefficients", "kind", "x_ticks", "source"}
    unknown = set(value) - allowed
    if unknown:
        raise ReviewRevisionError(
            "unsupported_axis_mapping_field",
            f"unsupported axis_mapping fields: {sorted(unknown)}",
        )
    kind = str(value.get("kind") or "linear").strip().lower()
    if kind not in {"linear", "log10"}:
        raise ReviewRevisionError(
            "invalid_axis_mapping",
            "axis_mapping.kind must be linear or log10",
        )
    source = str(value.get("source") or "pixel").strip().lower()
    if source not in {"pixel", "current_x"}:
        raise ReviewRevisionError(
            "invalid_axis_mapping",
            "axis_mapping.source must be pixel or current_x",
        )
    ticks = value.get("x_ticks")
    if ticks is not None:
        if not isinstance(ticks, list) or len(ticks) < 2 or len(ticks) > 64:
            raise ReviewRevisionError(
                "invalid_axis_ticks",
                "axis_mapping.x_ticks must contain 2–64 tick objects",
            )
        pairs: list[tuple[float, float]] = []
        for item in ticks:
            if not isinstance(item, dict):
                raise ReviewRevisionError(
                    "invalid_axis_ticks",
                    "each x_tick must be an object with pixel and value",
                )
            pixel = _finite_number(item.get("pixel"), "x_ticks.pixel")
            tick_value = _finite_number(item.get("value"), "x_ticks.value")
            if kind == "log10" and tick_value <= 0:
                raise ReviewRevisionError(
                    "invalid_axis_ticks",
                    "log10 x tick values must be positive",
                )
            pairs.append((pixel, tick_value))
        p_mean = sum(pair[0] for pair in pairs) / len(pairs)
        y_values = [
            math.log10(pair[1]) if kind == "log10" else pair[1]
            for pair in pairs
        ]
        y_mean = sum(y_values) / len(y_values)
        denominator = sum((pair[0] - p_mean) ** 2 for pair in pairs)
        if denominator <= 1e-18:
            raise ReviewRevisionError(
                "invalid_axis_ticks",
                "x_ticks must span at least two distinct pixel positions",
            )
        slope = sum(
            (pair[0] - p_mean) * (tick_value - y_mean)
            for pair, tick_value in zip(pairs, y_values)
        ) / denominator
        intercept = y_mean - slope * p_mean
        return {
            "slope": slope,
            "intercept": intercept,
            "kind": kind,
            "source": source,
            "fit_from_x_ticks": len(pairs),
        }
    coefficients = value.get("coefficients")
    if coefficients is not None:
        if not isinstance(coefficients, list) or len(coefficients) != 2:
            raise ReviewRevisionError(
                "invalid_axis_mapping",
                "axis_mapping.coefficients must be [slope, intercept]",
            )
        slope = _finite_number(coefficients[0], "coefficients[0]")
        intercept = _finite_number(coefficients[1], "coefficients[1]")
    else:
        if "slope" not in value or "intercept" not in value:
            raise ReviewRevisionError(
                "invalid_axis_mapping",
                "axis_mapping needs slope+intercept, coefficients or x_ticks",
            )
        slope = _finite_number(value.get("slope"), "axis_mapping.slope")
        intercept = _finite_number(value.get("intercept"), "axis_mapping.intercept")
    if abs(slope) <= 1e-15:
        raise ReviewRevisionError(
            "invalid_axis_mapping",
            "axis_mapping slope must be non-zero",
        )
    return {
        "slope": slope,
        "intercept": intercept,
        "kind": kind,
        "source": source,
    }


def _legend_bindings(value: Any) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for key, label in value.items():
            output.append({
                "curve_index": _positive_index(key, "legend_bindings key"),
                "label": str(label or "").strip()[:240],
            })
    elif isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                raise ReviewRevisionError(
                    "invalid_legend_bindings",
                    "legend_bindings list items must be objects",
                )
            output.append({
                "curve_index": _positive_index(
                    item.get("curve_index"),
                    "legend_bindings.curve_index",
                ),
                "label": str(item.get("label") or "").strip()[:240],
            })
    else:
        raise ReviewRevisionError(
            "invalid_legend_bindings",
            "legend_bindings must be a list or curve-index mapping",
        )
    if any(not item["label"] for item in output):
        raise ReviewRevisionError(
            "invalid_legend_bindings",
            "legend binding label must be non-empty",
        )
    return output


def _peak_bindings(value: Any) -> list[dict[str, Any]]:
    raw_items: list[tuple[Any, Any]] = []
    if isinstance(value, dict):
        raw_items = [(
            key,
            peaks if isinstance(peaks, list) else [peaks],
        ) for key, peaks in value.items()]
    elif isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                raise ReviewRevisionError(
                    "invalid_peak_corrections",
                    "peaks list items must be objects",
                )
            raw_items.append((item.get("curve_index"), item.get("peaks") or []))
    else:
        raise ReviewRevisionError(
            "invalid_peak_corrections",
            "peaks must be a list or curve-index mapping",
        )
    output: list[dict[str, Any]] = []
    for raw_index, raw_peaks in raw_items:
        curve_index = _positive_index(raw_index, "peaks.curve_index")
        peak_list = raw_peaks if isinstance(raw_peaks, list) else [raw_peaks]
        if len(peak_list) > 100:
            raise ReviewRevisionError(
                "invalid_peak_corrections",
                "each curve may contain at most 100 corrected peaks",
            )
        normalized_peaks: list[dict[str, Any]] = []
        for peak in peak_list:
            if isinstance(peak, dict):
                position = peak.get("peak_position")
                if position is None:
                    position = peak.get("binding_energy_eV")
                if position is None:
                    position = peak.get("x")
                record = {"peak_position": round(_finite_number(position, "peak_position"), 9)}
                for key in ("relative_intensity", "detection_confidence"):
                    if peak.get(key) is not None:
                        record[key] = round(_finite_number(peak[key], key), 9)
                if peak.get("binding_energy_eV") is not None:
                    record["binding_energy_eV"] = round(
                        _finite_number(peak["binding_energy_eV"], "binding_energy_eV"),
                        9,
                    )
            else:
                record = {"peak_position": round(_finite_number(peak, "peak_position"), 9)}
            normalized_peaks.append(record)
        output.append({
            "curve_index": curve_index,
            "peaks": normalized_peaks,
        })
    return output


def validate_corrections(corrections: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize the public review-correction schema."""
    if not isinstance(corrections, dict) or not corrections:
        raise ReviewRevisionError(
            "empty_corrections",
            "corrections must be a non-empty object",
        )
    unknown = set(corrections) - ALLOWED_FIELDS
    if unknown:
        raise ReviewRevisionError(
            "unsupported_correction_field",
            f"unsupported correction fields: {sorted(unknown)}",
        )
    normalized: dict[str, Any] = {"schema_version": CORRECTION_SCHEMA}
    if corrections.get("axis_mapping") is not None:
        normalized["axis_mapping"] = _axis_mapping_spec(corrections["axis_mapping"])
    if corrections.get("legend_bindings") is not None:
        normalized["legend_bindings"] = _legend_bindings(corrections["legend_bindings"])
    if corrections.get("enabled_curves") is not None:
        values = corrections["enabled_curves"]
        if not isinstance(values, list) or not values or len(values) > 128:
            raise ReviewRevisionError(
                "invalid_enabled_curves",
                "enabled_curves must be a non-empty list of 1-based indices",
            )
        normalized["enabled_curves"] = sorted({
            _positive_index(value, "enabled_curves[]") for value in values
        })
    if corrections.get("peaks") is not None:
        normalized["peaks"] = _peak_bindings(corrections["peaks"])
    if corrections.get("family") is not None:
        family = str(corrections["family"]).strip()
        if not family or len(family) > 64:
            raise ReviewRevisionError(
                "invalid_family_correction",
                "family must be a short non-empty label",
            )
        normalized["family"] = family
    if corrections.get("material_context") is not None:
        context = corrections["material_context"]
        if not isinstance(context, dict):
            raise ReviewRevisionError(
                "invalid_material_context",
                "material_context must be an object",
            )
        serialized = json.dumps(context, ensure_ascii=False, default=str)
        if len(serialized) > 8000:
            raise ReviewRevisionError(
                "invalid_material_context",
                "material_context is too large",
            )
        normalized["material_context"] = sanitize_value(context)
    if corrections.get("notes") is not None:
        normalized["notes"] = str(corrections["notes"])[:4000]
    return normalized


def _extract_payload(document: dict[str, Any]) -> dict[str, Any]:
    raw = document.get("result")
    if isinstance(raw, dict) and isinstance(raw.get("curves"), list):
        return copy.deepcopy(raw)
    chart_data = document.get("chart_data")
    if isinstance(chart_data, dict) and isinstance(chart_data.get("curves"), list):
        return copy.deepcopy(chart_data)
    return copy.deepcopy(document)


def _apply_axis_mapping(payload: dict[str, Any], spec: dict[str, Any]) -> None:
    curves = payload.get("curves")
    if not isinstance(curves, list) or not curves:
        raise ReviewRevisionError(
            "parent_curves_missing",
            "parent extraction has no curves to correct",
        )
    slope = float(spec["slope"])
    intercept = float(spec["intercept"])
    kind = str(spec["kind"])
    source = str(spec["source"])

    def transform(pixel_value: float) -> float:
        mapped = slope * pixel_value + intercept
        return 10.0 ** mapped if kind == "log10" else mapped

    for curve in curves:
        if not isinstance(curve, dict):
            continue
        pixel_points = curve.get("pixel_points") if isinstance(curve.get("pixel_points"), list) else None
        existing_real = (
            curve.get("x_real_y_pixel_points")
            if isinstance(curve.get("x_real_y_pixel_points"), list)
            else None
        )
        if source == "pixel":
            points = pixel_points or curve.get("points")
        else:
            points = existing_real or curve.get("points")
        if not isinstance(points, list):
            continue
        corrected = []
        for index, point in enumerate(points):
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                x_value = _finite_number(point[0], "curve point x")
                y_value = _finite_number(point[1], "curve point y")
            except ReviewRevisionError:
                continue
            corrected.append([round(transform(x_value), 9), y_value])
        if not corrected:
            continue
        curve["x_real_y_pixel_points"] = corrected
        original_space = str(curve.get("coordinate_space") or "").lower()
        curve["coordinate_space"] = "real" if original_space == "real" else "x_real_y_pixel"
        curve["axis_correction_source"] = "human_review"
        curve["axis_correction_coefficients"] = [slope, intercept]
        curve["axis_correction_kind"] = kind
        stats = curve.get("stats")
        if isinstance(stats, dict):
            stats["x_min"] = round(min(point[0] for point in corrected), 9)
            stats["x_max"] = round(max(point[0] for point in corrected), 9)

    calibration = payload.get("calibration")
    if not isinstance(calibration, dict):
        calibration = {}
        payload["calibration"] = calibration
    calibration["x"] = {
        "coefficients": [slope, intercept],
        "kind": kind,
        "method": "human_review_axis_mapping",
        "source": source,
    }
    calibration["x_axis_calibrated"] = True
    calibration["calibration_confidence"] = 0.95
    calibration["confidence_source"] = "human_author_confirmed_axis"
    coordinate_space = (
        "real"
        if all(str(item.get("coordinate_space") or "") == "real" for item in curves if isinstance(item, dict))
        else "x_real_y_pixel"
    )
    calibration["coordinate_space"] = coordinate_space
    payload["coordinate_space"] = coordinate_space


def _set_series_label(payload: dict[str, Any], curve_index: int, label: str) -> None:
    curves = payload.get("curves") or []
    if curve_index > len(curves):
        raise ReviewRevisionError(
            "curve_index_out_of_range",
            f"curve {curve_index} exceeds curve count {len(curves)}",
        )
    curve = curves[curve_index - 1]
    if not isinstance(curve, dict):
        raise ReviewRevisionError("invalid_parent_curve", f"curve {curve_index} is not an object")
    curve["label"] = label
    curve["series_label"] = label
    semantics = payload.get("semantic_context")
    if isinstance(semantics, dict):
        labels = list(semantics.get("series_labels") or [])
        while len(labels) < len(curves):
            labels.append(f"curve_{len(labels) + 1}")
        labels[curve_index - 1] = label
        semantics["series_labels"] = labels
        bindings = [item for item in semantics.get("series_bindings") or [] if isinstance(item, dict)]
        bindings = [item for item in bindings if int(item.get("curve_index") or 0) != curve_index]
        bindings.append({
            "curve_index": curve_index,
            "series": label,
            "binding_source": "human_review",
            "confidence": 1.0,
        })
        semantics["series_bindings"] = sorted(bindings, key=lambda item: int(item.get("curve_index") or 0))
    peak_analysis = payload.get("peak_analysis")
    if isinstance(peak_analysis, list):
        for item in peak_analysis:
            if isinstance(item, dict) and int(item.get("curve_index") or 0) == curve_index:
                item["series"] = label
    chart_analysis = payload.get("chart_analysis")
    if isinstance(chart_analysis, dict):
        chart_analysis["series"] = [
            str(item.get("label") or f"curve_{index}")
            for index, item in enumerate(curves, 1)
            if isinstance(item, dict)
        ]


def _apply_peaks(payload: dict[str, Any], bindings: list[dict[str, Any]]) -> None:
    curves = payload.get("curves") or []
    existing = payload.get("peak_analysis")
    peak_analysis = [item for item in existing if isinstance(item, dict)] if isinstance(existing, list) else []
    for binding in bindings:
        curve_index = int(binding["curve_index"])
        if curve_index > len(curves):
            raise ReviewRevisionError(
                "curve_index_out_of_range",
                f"curve {curve_index} exceeds curve count {len(curves)}",
            )
        curve = curves[curve_index - 1] if isinstance(curves[curve_index - 1], dict) else {}
        label = str(curve.get("label") or f"curve_{curve_index}")
        peak_analysis = [
            item for item in peak_analysis
            if int(item.get("curve_index") or 0) != curve_index
        ]
        peak_analysis.append({
            "series": label,
            "curve_index": curve_index,
            "source": "human_review",
            "peaks": copy.deepcopy(binding["peaks"]),
        })
    payload["peak_analysis"] = sorted(
        peak_analysis,
        key=lambda item: int(item.get("curve_index") or 0),
    )


def _apply_enabled_curves(payload: dict[str, Any], enabled: list[int]) -> None:
    curves = payload.get("curves") or []
    if not isinstance(curves, list):
        raise ReviewRevisionError("parent_curves_missing", "parent curves are not a list")
    out_of_range = [index for index in enabled if index > len(curves)]
    if out_of_range:
        raise ReviewRevisionError(
            "curve_index_out_of_range",
            f"enabled curves exceed curve count: {out_of_range}",
        )
    mapping = {old: new for new, old in enumerate(enabled, 1)}
    payload["curves"] = [curves[index - 1] for index in enabled]
    if "curve_count" in payload:
        payload["curve_count"] = len(enabled)
    if "n_curves" in payload:
        payload["n_curves"] = len(enabled)
    semantics = payload.get("semantic_context")
    if isinstance(semantics, dict):
        labels = list(semantics.get("series_labels") or [])
        semantics["series_labels"] = [
            str(labels[index - 1]) if index - 1 < len(labels) else str(curves[index - 1].get("label") or f"curve_{index}")
            for index in enabled
            if isinstance(curves[index - 1], dict)
        ]
        rebound = []
        for item in semantics.get("series_bindings") or []:
            if not isinstance(item, dict):
                continue
            old = int(item.get("curve_index") or 0)
            if old in mapping:
                rebound.append({**item, "curve_index": mapping[old]})
        semantics["series_bindings"] = rebound
    peak_analysis = payload.get("peak_analysis")
    if isinstance(peak_analysis, list):
        remapped = []
        for item in peak_analysis:
            if not isinstance(item, dict):
                continue
            old = int(item.get("curve_index") or 0)
            if old in mapping:
                remapped.append({**item, "curve_index": mapping[old]})
        payload["peak_analysis"] = sorted(
            remapped,
            key=lambda item: int(item.get("curve_index") or 0),
        )
    chart_analysis = payload.get("chart_analysis")
    if isinstance(chart_analysis, dict):
        chart_analysis["series"] = [
            str(item.get("label") or f"curve_{index}")
            for index, item in enumerate(payload["curves"], 1)
            if isinstance(item, dict)
        ]
        if "n_curves" in chart_analysis:
            chart_analysis["n_curves"] = len(payload["curves"])


def _apply_corrections(payload: dict[str, Any], corrections: dict[str, Any]) -> dict[str, Any]:
    corrected = copy.deepcopy(payload)
    if corrections.get("axis_mapping") is not None:
        _apply_axis_mapping(corrected, corrections["axis_mapping"])
    for binding in corrections.get("legend_bindings") or []:
        _set_series_label(corrected, int(binding["curve_index"]), str(binding["label"]))
    if corrections.get("peaks") is not None:
        _apply_peaks(corrected, corrections["peaks"])
    if corrections.get("family"):
        semantics = corrected.get("semantic_context")
        if not isinstance(semantics, dict):
            semantics = {}
            corrected["semantic_context"] = semantics
        semantics["technique"] = corrections["family"]
        semantics["family_correction_source"] = "human_review"
        chart_analysis = corrected.get("chart_analysis")
        if isinstance(chart_analysis, dict):
            chart_analysis["chart_family"] = corrections["family"]
    if corrections.get("material_context") is not None:
        corrected["material_context"] = copy.deepcopy(corrections["material_context"])
    if corrections.get("enabled_curves") is not None:
        _apply_enabled_curves(corrected, corrections["enabled_curves"])
    return corrected


def _safe_parent_path(value: str, *, project_root: Path | None = None) -> Path:
    if not value:
        raise ReviewRevisionError(
            "review_result_file_missing",
            "review has no result_file to correct",
        )
    root_path = Path(project_root or ROOT).resolve()
    path = Path(value).expanduser()
    resolved = (path if path.is_absolute() else root_path / path).resolve()
    try:
        resolved.relative_to(root_path)
    except ValueError as exc:
        raise ReviewRevisionError(
            "review_result_path_invalid",
            "result_file escapes the project root",
        ) from exc
    if not resolved.is_file():
        raise ReviewRevisionError(
            "review_result_file_missing",
            "review result_file does not exist",
        )
    return resolved


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _append_training_manifest(
    record: dict[str, Any],
    *,
    project_root: Path | None = None,
) -> Path:
    root_path = Path(project_root or ROOT).resolve()
    manifest = root_path / "data" / "reviews" / "training_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest.with_suffix(".lock")
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            with manifest.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return manifest


def list_review_revisions_readonly(
    review_id: str,
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Read immutable revision manifests without creating or repairing files."""
    normalized = str(review_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,80}", normalized):
        raise ReviewRevisionError("invalid_review_id", "review_id is invalid")
    project_root = Path(root or ROOT).resolve()
    revision_root = (
        project_root / "data" / "reviews" / "corrected" / normalized
    )
    if not revision_root.is_dir():
        return {"items": [], "corrupt": 0}

    items: list[dict[str, Any]] = []
    corrupt = 0
    for manifest_path in sorted(revision_root.glob("*/revision.json")):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            corrupt += 1
            continue
        if not isinstance(payload, dict):
            corrupt += 1
            continue
        items.append(payload)
    items.sort(
        key=lambda item: (
            str(item.get("created_at") or ""),
            str(item.get("revision_id") or ""),
        ),
        reverse=True,
    )
    return {"items": items, "corrupt": corrupt}


def materialize_review_corrections(
    review: dict[str, Any],
    corrections: dict[str, Any],
    *,
    reviewer: str,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Create a corrected artifact revision and a human-review training record."""
    project_root = Path(root or ROOT).resolve()
    normalized = validate_corrections(corrections)
    review_id = str(review.get("review_id") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,80}", review_id):
        raise ReviewRevisionError("invalid_review_id", "review_id is invalid")
    parent_path = _safe_parent_path(
        str(review.get("result_file") or ""),
        project_root=project_root,
    )
    try:
        parent_document = json.loads(parent_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewRevisionError(
            "parent_extraction_unreadable",
            "parent result_file is not valid JSON",
        ) from exc
    if not isinstance(parent_document, dict):
        raise ReviewRevisionError(
            "parent_extraction_unreadable",
            "parent result_file must contain a JSON object",
        )
    parent_sha256 = sha256_file(parent_path)
    corrections_text = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    corrections_sha256 = _sha256_bytes(corrections_text.encode("utf-8"))
    revision_base = project_root / "data" / "reviews" / "corrected" / review_id
    if revision_base.is_dir():
        for manifest_path in sorted(revision_base.glob("*/revision.json")):
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (
                existing.get("parent_sha256") == parent_sha256
                and existing.get("corrections_sha256") == corrections_sha256
                and existing.get("corrected_file")
                and Path(existing["corrected_file"]).is_file()
            ):
                return existing

    payload = _extract_payload(parent_document)
    corrected_payload = _apply_corrections(payload, normalized)
    revision_id = "revcorr_" + time_stamp() + "_" + corrections_sha256[:8] + uuid.uuid4().hex[:6]
    revision_dir = revision_base / revision_id
    corrected_file = revision_dir / "extraction.corrected.json"
    created_at = _now()
    revision_meta = {
        "schema_version": REVISION_SCHEMA,
        "revision_id": revision_id,
        "review_id": review_id,
        "parent_artifact": str(parent_path),
        "parent_sha256": parent_sha256,
        "parent_unchanged": True,
        "source": "human_review",
        "corrected_by": str(reviewer or review.get("user_id") or "local-user")[:200],
        "created_at": created_at,
        "corrections_schema_version": CORRECTION_SCHEMA,
        "corrections_sha256": corrections_sha256,
        "corrections": normalized,
    }
    corrected_payload["review_revision"] = revision_meta
    _atomic_write_json(corrected_file, corrected_payload)
    corrected_sha256 = sha256_file(corrected_file)
    task_context = TaskContext(
        user_id=str(review.get("user_id") or "local-user"),
        session_id=review_id,
        task_id=uuid.uuid4().hex[:20],
        request_id=uuid.uuid4().hex[:20],
    )
    artifact = LocalArtifactStore(
        project_root / "data" / "artifacts",
    ).register(
        corrected_file,
        artifact_type="corrected_extraction",
        producer="human_review",
        context=task_context,
        user_root=project_root,
        expected_sha256=corrected_sha256,
        metadata={
            "parent_artifact": str(parent_path),
            "parent_sha256": parent_sha256,
            "review_id": review_id,
            "revision_id": revision_id,
            "correction_schema_version": CORRECTION_SCHEMA,
            "corrected_by": str(
                reviewer or review.get("user_id") or "local-user"
            )[:200],
        },
    )
    training_record = {
        "schema_version": "materials-agent/training-record/v1",
        "record_id": f"hr_{revision_id}",
        "created_at": created_at,
        "source_type": "human_review",
        "review_id": review_id,
        "revision_id": revision_id,
        "reviewer": str(reviewer or review.get("user_id") or "local-user")[:200],
        "parent_artifact": str(parent_path),
        "parent_sha256": parent_sha256,
        "corrected_artifact": str(corrected_file),
        "corrected_artifact_id": artifact.get("artifact_id"),
        "corrected_sha256": corrected_sha256,
        "corrections_sha256": corrections_sha256,
        "corrections_schema_version": CORRECTION_SCHEMA,
        "split": "human_reviewed",
        "use_for_training": True,
        "original_evidence_preserved": True,
    }
    training_path = revision_dir / "training_record.json"
    _atomic_write_json(training_path, training_record)
    training_manifest = _append_training_manifest(
        training_record,
        project_root=project_root,
    )
    revision_meta.update({
        "corrected_file": str(corrected_file),
        "corrected_sha256": corrected_sha256,
        "artifact_id": artifact.get("artifact_id"),
        "training_record": str(training_path),
        "training_manifest": str(training_manifest),
    })
    _atomic_write_json(revision_dir / "revision.json", revision_meta)
    if sha256_file(parent_path) != parent_sha256:
        raise RuntimeError("parent artifact changed while materializing review revision")
    return revision_meta


def time_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
