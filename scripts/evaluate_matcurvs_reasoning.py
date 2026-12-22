#!/usr/bin/env python3
"""Run and score MatCurvs-Reasoning questions with deterministic curve tools."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.materials_calc import analyze_curve_file


DEFAULT_RELATIVE_TOLERANCE = {
    "y_at_x": 0.03,
    "argmax_in_range": 0.03,
    "fwhm_main_peak": 0.10,
    "stacked_intensity_offset": 0.10,
    "raman_top3_peaks": 0.03,
    "raman_id_ig_ratio": 0.10,
    "eis_high_freq_intercept": 0.10,
    "y_amplitude": 0.03,
}

PREDICTION_FIELD = {
    "y_at_x": "y_at_x",
    "argmax_in_range": "argmax_x",
    "fwhm_main_peak": "fwhm",
    "stacked_intensity_offset": "offset_upper_minus_lower",
    "raman_top3_peaks": "top_peaks_x",
    "raman_id_ig_ratio": "id_ig_ratio",
    "eis_high_freq_intercept": "high_frequency_intercept",
    "y_amplitude": "y_amplitude",
}


def _task_arguments(record: dict[str, Any]) -> dict[str, Any]:
    task = str(record["task"])
    if task == "y_at_x":
        return {
            "curve_label": record.get("curve_label"),
            "x_query": record.get("x_query"),
        }
    if task == "argmax_in_range":
        return {
            "curve_label": record.get("curve_label"),
            "range_a": record.get("range_a"),
            "range_b": record.get("range_b"),
        }
    if task == "stacked_intensity_offset":
        return {
            "curve_label": record.get("curve_label_lower"),
            "secondary_curve_label": record.get("curve_label_upper"),
        }
    if task in {
        "fwhm_main_peak",
        "raman_top3_peaks",
        "raman_id_ig_ratio",
        "eis_high_freq_intercept",
        "y_amplitude",
    }:
        return {"curve_label": record.get("curve_label")}
    return {}


def _resolve_curve_file(
    record: dict[str, Any],
    dataset_root: Path,
    prediction_root: Path | None,
    prediction_manifest: dict[str, str],
    source_mode: str,
) -> Path | None:
    panel = str(record["panel"])
    if source_mode == "predictions":
        for key in (str(record.get("panel_id") or ""), panel):
            if key and key in prediction_manifest:
                return Path(prediction_manifest[key])
        if prediction_root is not None:
            for suffix in (".json", ".csv"):
                candidate = prediction_root / f"{panel}{suffix}"
                if candidate.is_file():
                    return candidate
        return None

    l1_relative = record.get("l1_json_path")
    if l1_relative:
        candidate = dataset_root / str(l1_relative)
        if candidate.is_file():
            return candidate
    image_relative = record.get("image_path")
    if image_relative:
        stem = Path(str(image_relative)).stem
        candidate = dataset_root / "l1" / "annotations" / f"{stem}.json"
        if candidate.is_file():
            return candidate
    return None


def _relative_error(predicted: float, target: float) -> float:
    scale = max(abs(float(target)), 1e-9)
    return abs(float(predicted) - float(target)) / scale


def _score_value(
    predicted: Any,
    target: Any,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> tuple[bool, float]:
    if predicted is None:
        return False, float("inf")
    if isinstance(target, list):
        if not isinstance(predicted, list) or len(predicted) != len(target):
            return False, float("inf")
        errors = [
            _relative_error(left, right)
            for left, right in zip(predicted, target)
        ]
        error = max(errors, default=0.0)
        passed = all(
            abs(float(left) - float(right))
            <= absolute_tolerance
            + relative_tolerance * max(abs(float(right)), 1e-9)
            for left, right in zip(predicted, target)
        )
        return passed, error
    error = _relative_error(float(predicted), float(target))
    passed = abs(float(predicted) - float(target)) <= (
        absolute_tolerance
        + relative_tolerance * max(abs(float(target)), 1e-9)
    )
    return passed, error


def _identity_range_error(
    curve_file: Path,
    labels: list[str | None],
) -> float | None:
    if curve_file.suffix.lower() != ".json":
        return None
    try:
        payload = json.loads(curve_file.read_text(encoding="utf-8"))
        curves = payload.get("curves") or []
    except Exception:
        return None
    errors = []
    for label in labels:
        if not label:
            continue
        selected = next(
            (
                curve for curve in curves
                if str(curve.get("label")) == str(label)
            ),
            None,
        )
        if selected is None:
            continue
        value = selected.get("identity_range_error")
        if value is not None:
            errors.append(float(value))
    return max(errors) if errors else None


def _aggregate(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get(key) or "unknown")].append(row)
    return {
        name: {
            "questions": len(group),
            "executed": sum(row["executed"] for row in group),
            "passed": sum(row["passed"] for row in group),
            "accuracy": (
                sum(row["passed"] for row in group) / len(group)
                if group else 0.0
            ),
            "accuracy_when_executed": (
                sum(row["passed"] for row in group)
                / max(1, sum(row["executed"] for row in group))
            ),
        }
        for name, group in sorted(buckets.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/"
            "datasets/matcurvs/train/l2/"
            "matcurvs_reasoning/mr_set_rigorous.jsonl"
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            "/root/for_SICCAS/Mat-AI/matcurvs/datasets/matcurvs/train"
        ),
    )
    parser.add_argument(
        "--source",
        choices=("manual", "predictions"),
        default="manual",
        help="manual uses L1 JSON; predictions uses extracted curve files",
    )
    parser.add_argument("--prediction-root", type=Path)
    parser.add_argument("--prediction-manifest", type=Path)
    parser.add_argument(
        "--only-available",
        action="store_true",
        help="Score only questions whose panel has a prediction file",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--relative-tolerance", type=float)
    parser.add_argument("--absolute-tolerance", type=float, default=1e-6)
    parser.add_argument(
        "--max-identity-range-error",
        type=float,
        default=0.35,
        help="Reject curves whose range-based L2 identity match is too poor",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    prediction_manifest = {}
    if args.prediction_manifest:
        prediction_manifest = json.loads(
            args.prediction_manifest.read_text(encoding="utf-8")
        )
    if args.source == "predictions" and not (
        args.prediction_root or prediction_manifest
    ):
        raise SystemExit(
            "--source predictions requires --prediction-root "
            "or --prediction-manifest"
        )

    records = [
        json.loads(line)
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.tasks:
        selected = set(args.tasks)
        records = [record for record in records if record["task"] in selected]
    if args.limit:
        records = records[: args.limit]
    if args.only_available:
        available = []
        for record in records:
            curve_file = _resolve_curve_file(
                record,
                args.dataset_root,
                args.prediction_root,
                prediction_manifest,
                args.source,
            )
            if curve_file is not None:
                available.append(record)
        records = available

    rows = []
    for record in records:
        task = str(record["task"])
        curve_file = _resolve_curve_file(
            record,
            args.dataset_root,
            args.prediction_root,
            prediction_manifest,
            args.source,
        )
        if curve_file is None:
            rows.append({
                **record,
                "executed": False,
                "passed": False,
                "predicted": None,
                "relative_error": None,
                "error": "curve file not found",
            })
            continue
        task_args = _task_arguments(record)
        identity_error = _identity_range_error(
            curve_file,
            [
                task_args.get("curve_label"),
                task_args.get("secondary_curve_label"),
            ],
        )
        if (
            identity_error is not None
            and identity_error > float(args.max_identity_range_error)
        ):
            rows.append({
                **record,
                "curve_file": str(curve_file),
                "executed": False,
                "passed": False,
                "predicted": None,
                "relative_error": None,
                "identity_range_error": identity_error,
                "error": "identity range match rejected",
            })
            continue
        result = analyze_curve_file(
            str(curve_file),
            task=task,
            **task_args,
        )
        payload = result.get("result") or {}
        field = PREDICTION_FIELD.get(task)
        predicted = payload.get(field) if field else None
        executed = (
            field is not None
            and "error" not in payload
            and predicted is not None
        )
        relative_tolerance = (
            float(args.relative_tolerance)
            if args.relative_tolerance is not None
            else DEFAULT_RELATIVE_TOLERANCE.get(task, 0.05)
        )
        passed, relative_error = _score_value(
            predicted,
            record.get("gt_answer"),
            relative_tolerance,
            float(args.absolute_tolerance),
        ) if executed else (False, float("inf"))
        rows.append({
            **record,
            "curve_file": str(curve_file),
            "executed": executed,
            "passed": bool(executed and passed),
            "predicted": predicted,
            "relative_error": (
                round(relative_error, 9)
                if math.isfinite(relative_error)
                else None
            ),
            "relative_tolerance": relative_tolerance,
            "identity_range_error": identity_error,
            "reasoning_result": payload,
            "error": payload.get("error"),
        })

    summary = {
        "questions_file": str(args.questions),
        "source": args.source,
        "questions": len(rows),
        "executed": sum(row["executed"] for row in rows),
        "passed": sum(row["passed"] for row in rows),
        "accuracy": (
            sum(row["passed"] for row in rows) / len(rows)
            if rows else 0.0
        ),
        "execution_rate": (
            sum(row["executed"] for row in rows) / len(rows)
            if rows else 0.0
        ),
        "accuracy_when_executed": (
            sum(row["passed"] for row in rows)
            / max(1, sum(row["executed"] for row in rows))
        ),
        "by_task": _aggregate(rows, "task"),
        "by_family": _aggregate(rows, "family"),
        "by_level": _aggregate(rows, "level"),
        "by_gt_source": _aggregate(rows, "gt_source"),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items()
        if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
