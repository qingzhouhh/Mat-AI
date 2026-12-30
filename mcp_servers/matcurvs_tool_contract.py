"""Pure tool-contract helpers for the MatCurvs MCP facade.

These functions own JSON conversion, retry classification, degradation
reason normalization, the common result envelope and bounded progress output.
They intentionally have no dependency on the large tool implementation so
unit tests and other adapters can import them without loading the full
pipeline.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def json_default(value: Any) -> Any:
    """Serialize NumPy/path values produced by CV and Plottracer stages."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def retryable_process_error(message: str) -> bool:
    text = str(message).lower()
    return any(token in text for token in (
        "timeout",
        "timed out",
        "temporarily unavailable",
        "resource temporarily unavailable",
        "connection reset",
        "out of memory",
        "cuda error",
        "killed",
    ))


def curve_degradation_reasons(
    data: Any,
    source: str,
    explicit: list[str] | None = None,
) -> list[str]:
    """Convert calibration/count/binding defects into stable reason codes."""
    reasons: list[str] = list(explicit or [])
    payload = data if isinstance(data, dict) else {}
    for item in payload.get("degradation_reasons") or []:
        if item and str(item) not in reasons:
            reasons.append(str(item))

    def add(reason: str) -> None:
        if reason and reason not in reasons:
            reasons.append(reason)

    source_text = str(source or "")
    # Local MatCurvs engines (trained foreground / Plottracer / Axis YOLO)
    # are supported production paths, not defects.  A missing upstream
    # official checkpoint is provenance, not a degradation reason.
    if source_text.startswith("degraded:"):
        add("opencv_pixel_fallback")

    calibration = payload.get("calibration")
    if isinstance(calibration, dict) and calibration:
        if not calibration.get("x_axis_calibrated", False):
            add("x_axis_calibration_failed")
        coordinate_space = str(
            calibration.get("coordinate_space")
            or payload.get("coordinate_space")
            or ""
        )
        if coordinate_space == "normalized_manual":
            add("normalized_coordinates_only")
        elif coordinate_space == "pixel":
            add("pixel_coordinates_only")
    elif source_text.startswith(("plottracer", "matcurvs_lite", "matcurvs_official")):
        add("coordinate_calibration_missing")

    if (
        payload.get("count_review_required")
        or payload.get("review_required")
        and payload.get("count_source")
        in {"cv_fallback", "vision_model_cached", "auto"}
    ):
        add("curve_count_unconfirmed")
    semantics = payload.get("semantic_context")
    if isinstance(semantics, dict):
        confidence = semantics.get("series_label_confidence")
        if (
            semantics.get("label_binding_review_required")
            or (
                isinstance(confidence, (int, float))
                and confidence < 0.65
            )
        ):
            add("legend_binding_unconfirmed")
    if isinstance(calibration, dict):
        semantic_check = calibration.get("semantic_check") or {}
        if semantic_check and semantic_check.get("passed") is False:
            add("axis_semantic_conflict")
        if calibration.get("endpoint_recovery_review_required"):
            add("x_axis_endpoint_extrapolated")
    return list(dict.fromkeys(reasons))


def tool_result(
    tool: str,
    params: dict,
    data: Any,
    source: str,
    caveat: str,
    status: str = "ok",
    attempts: int = 0,
    degradation_reasons: list[str] | None = None,
) -> dict:
    """Build the stable MatCurvs MCP result envelope."""
    if status == "degraded":
        reasons = (
            curve_degradation_reasons(data, source, degradation_reasons)
            if tool == "extract_curves"
            else list(dict.fromkeys(degradation_reasons or []))
        )
        if not reasons:
            reasons = ["unspecified_degraded_path"]
        if isinstance(data, dict):
            data["degradation_reasons"] = reasons
        else:
            data = {"value": data, "degradation_reasons": reasons}
    return {
        "tool": tool,
        "params": params,
        "result": data,
        "source": source,
        "caveat": caveat,
        "status": status,
        "attempts": attempts,
    }


def write_tool_progress(
    progress_file: str | None,
    *,
    stage: str,
    label: str,
    progress: float,
    progress_root: Path,
) -> None:
    """Publish a bounded, atomic progress checkpoint under ``progress_root``."""
    if not progress_file:
        return
    try:
        path = Path(progress_file).expanduser().resolve()
        path.relative_to(Path(progress_root).resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{stage}.tmp")
        temporary.write_text(
            json.dumps({
                "stage": stage,
                "label": label,
                "detail": label,
                "progress": round(max(0.0, min(1.0, progress)), 4),
                "updated_at": time.time(),
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except (OSError, ValueError):
        return


__all__ = [
    "curve_degradation_reasons",
    "json_default",
    "retryable_process_error",
    "tool_result",
    "write_tool_progress",
]
