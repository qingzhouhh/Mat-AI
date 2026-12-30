#!/usr/bin/env python3
"""Validate a versioned evaluation report against the Mat-AI protocol."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "evaluation" / "protocol.v1.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TASK_STATUSES = {"evaluated", "not_evaluated", "not_applicable", "not_available"}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _find_non_finite(value: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(value, float) and not math.isfinite(value):
        errors.append(f"{path} must be finite")
    elif isinstance(value, dict):
        for key, child in value.items():
            errors.extend(_find_non_finite(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_find_non_finite(child, f"{path}[{index}]"))
    return errors


def _validate_metric(
    name: str,
    value: Any,
    metric_spec: dict[str, Any],
    path: str,
) -> list[str]:
    errors: list[str] = []
    if not _is_number(value):
        return [f"{path}.{name} must be a finite number"]
    numeric = float(value)
    if not math.isfinite(numeric):
        return [f"{path}.{name} must be finite"]
    minimum = metric_spec.get("min")
    maximum = metric_spec.get("max")
    if minimum is not None and numeric < float(minimum):
        errors.append(f"{path}.{name} must be >= {minimum}")
    if maximum is not None and numeric > float(maximum):
        errors.append(f"{path}.{name} must be <= {maximum}")
    return errors


def validate_evaluation_report(
    report: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Return deterministic validation errors and warnings for one report."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(report, dict):
        return {
            "ok": False,
            "errors": ["report root must be a JSON object"],
            "warnings": [],
        }

    errors.extend(_find_non_finite(report))
    expected_schema = protocol.get("report_schema_version")
    if report.get("schema_version") != expected_schema:
        errors.append(
            f"$.schema_version must equal {expected_schema!r}"
        )
    if not _is_non_empty_string(report.get("evaluation_id")):
        errors.append("$.evaluation_id must be a non-empty string")

    dataset = report.get("dataset")
    if not isinstance(dataset, dict):
        errors.append("$.dataset must be an object")
        dataset = {}
    for key in ("id", "version"):
        if not _is_non_empty_string(dataset.get(key)):
            errors.append(f"$.dataset.{key} must be a non-empty string")
    allowed_splits = set(protocol.get("allowed_dataset_splits") or [])
    split = dataset.get("split")
    if split not in allowed_splits:
        errors.append(f"$.dataset.split must be one of {sorted(allowed_splits)}")
    counts = dataset.get("counts")
    if not isinstance(counts, dict):
        errors.append("$.dataset.counts must be an object")
        counts = {}
    if not _is_non_negative_int(counts.get("panels")) or counts.get("panels", 0) <= 0:
        errors.append("$.dataset.counts.panels must be a positive integer")
    for key in ("curves", "papers"):
        if key in counts and not _is_non_negative_int(counts.get(key)):
            errors.append(f"$.dataset.counts.{key} must be a non-negative integer")

    holdout_rule = protocol.get("holdout_rule") or {}
    manifest_sha256 = dataset.get("manifest_sha256")
    if split == "holdout":
        if holdout_rule.get("requires_locked_flag") and dataset.get("locked") is not True:
            errors.append("$.dataset.locked must be true for holdout")
        if holdout_rule.get("forbids_tuning") and dataset.get("tuning_allowed") is not False:
            errors.append("$.dataset.tuning_allowed must be false for holdout")
        if holdout_rule.get("requires_manifest_sha256"):
            if not isinstance(manifest_sha256, str) or not SHA256_RE.fullmatch(manifest_sha256):
                errors.append("$.dataset.manifest_sha256 must be a lowercase SHA-256 for holdout")
    elif manifest_sha256 is not None:
        if not isinstance(manifest_sha256, str) or not SHA256_RE.fullmatch(manifest_sha256):
            errors.append("$.dataset.manifest_sha256 must be null or a lowercase SHA-256")

    settings = report.get("settings")
    if not isinstance(settings, dict):
        errors.append("$.settings must be an object")
        settings = {}
    for key, protocol_key in (
        ("mode", "allowed_modes"),
        ("coordinate_space", "allowed_coordinate_spaces"),
        ("scale", "allowed_scales"),
        ("cache", "allowed_cache_policies"),
    ):
        allowed = set(protocol.get(protocol_key) or [])
        if settings.get(key) not in allowed:
            errors.append(f"$.settings.{key} must be one of {sorted(allowed)}")
    seeds = settings.get("seeds")
    if not isinstance(seeds, list) or any(
        not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds
    ):
        errors.append("$.settings.seeds must be a list of integers")
    code_commit = settings.get("code_commit")
    if code_commit is not None and not _is_non_empty_string(code_commit):
        errors.append("$.settings.code_commit must be null or a non-empty string")

    task_specs = protocol.get("tasks") or {}
    tasks = report.get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        errors.append("$.tasks must be a non-empty object")
        tasks = {}
    for task_name, task in tasks.items():
        if task_name not in task_specs:
            errors.append(f"$.tasks.{task_name} is not defined by the protocol")
            continue
        if not isinstance(task, dict):
            errors.append(f"$.tasks.{task_name} must be an object")
            continue
        status = task.get("status")
        if status not in TASK_STATUSES:
            errors.append(
                f"$.tasks.{task_name}.status must be one of {sorted(TASK_STATUSES)}"
            )
            continue
        if status != "evaluated":
            if not _is_non_empty_string(task.get("reason")):
                errors.append(
                    f"$.tasks.{task_name}.reason is required when status is {status!r}"
                )
            continue

        spec = task_specs[task_name] or {}
        metrics = task.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"$.tasks.{task_name}.metrics must be an object")
            continue
        required_metrics = set(spec.get("required_metrics") or [])
        missing = sorted(required_metrics - set(metrics))
        if missing:
            errors.append(
                f"$.tasks.{task_name}.metrics is missing required keys: {missing}"
            )
        metric_ranges = spec.get("metric_ranges") or {}
        for metric_name, metric_value in metrics.items():
            if metric_name not in metric_ranges:
                warnings.append(
                    f"$.tasks.{task_name}.metrics.{metric_name} has no range in the protocol"
                )
                continue
            errors.extend(
                _validate_metric(
                    metric_name,
                    metric_value,
                    metric_ranges[metric_name] or {},
                    f"$.tasks.{task_name}.metrics",
                )
            )
        if spec.get("requires_metric_unit") and not _is_non_empty_string(
            task.get("metric_unit")
        ):
            errors.append(
                f"$.tasks.{task_name}.metric_unit is required for this task"
            )

    performance = report.get("performance")
    if not isinstance(performance, dict):
        errors.append("$.performance must be an object")
        performance = {}
    if performance.get("gpu_integrity") not in {"passed", "failed", "not_checked"}:
        errors.append(
            "$.performance.gpu_integrity must be passed, failed, or not_checked"
        )
    latency = performance.get("latency_ms")
    if not isinstance(latency, dict):
        errors.append("$.performance.latency_ms must be an object")
        latency = {}
    for key in ("cold_p50", "cold_p95", "warm_p50", "warm_p95"):
        value = latency.get(key)
        if value is not None and (not _is_number(value) or float(value) < 0 or not math.isfinite(float(value))):
            errors.append(
                f"$.performance.latency_ms.{key} must be null or a non-negative finite number"
            )

    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        errors.append("$.provenance must be an object")
        provenance = {}
    if not _is_non_empty_string(provenance.get("command")):
        errors.append("$.provenance.command must be a non-empty string")
    generated_at = provenance.get("generated_at")
    if not _is_non_empty_string(generated_at):
        errors.append("$.provenance.generated_at must be an ISO-8601 string")
    else:
        try:
            datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
        except ValueError:
            errors.append("$.provenance.generated_at must be a valid ISO-8601 string")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "evaluation_id": report.get("evaluation_id"),
        "protocol_version": protocol.get("schema_version"),
    }


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Evaluation report JSON")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    try:
        report = _load_json(args.input)
        protocol = _load_json(args.protocol)
        result = validate_evaluation_report(report, protocol)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result = {"ok": False, "errors": [str(exc)], "warnings": []}

    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif result["ok"]:
        print(f"evaluation report valid: {result.get('evaluation_id')}")
    else:
        print("evaluation report invalid", file=sys.stderr)
        for error in result["errors"]:
            print(f"- {error}", file=sys.stderr)
    for warning in result.get("warnings") or []:
        print(f"warning: {warning}", file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
