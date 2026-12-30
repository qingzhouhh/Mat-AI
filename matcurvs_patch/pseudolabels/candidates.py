"""Load and normalize heterogeneous pseudo-label candidates into one schema."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    sha256_file,
    stable_sha256,
)
from matcurvs_patch.pseudolabels.contracts import (
    CANDIDATE_SCHEMA,
    PseudoLabelError,
    clamp_unit,
    finite_float,
    is_sha256,
    normalize_split,
    normalize_task,
)


def _read_candidate_payload(path: Path) -> list[Mapping[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[Mapping[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise PseudoLabelError(
                        "candidate_jsonl_invalid",
                        f"{path}:{line_number}: {exc}",
                    ) from exc
                if not isinstance(value, Mapping):
                    raise PseudoLabelError(
                        "candidate_not_object",
                        f"{path}:{line_number}: expected a JSON object",
                    )
                rows.append(value)
        return rows

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PseudoLabelError(
            "candidate_json_invalid",
            f"{path}: {exc}",
        ) from exc
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, Mapping) and isinstance(payload.get("candidates"), list):
        rows = payload["candidates"]
    elif isinstance(payload, Mapping):
        rows = [payload]
    else:
        raise PseudoLabelError(
            "candidate_payload_invalid",
            f"{path}: expected an object, object list, or candidates array",
        )
    normalized: list[Mapping[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise PseudoLabelError(
                "candidate_not_object",
                f"{path}: candidate {index} is not an object",
            )
        normalized.append(row)
    return normalized


def _required_text(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    text = str(value).strip() if value is not None else ""
    if not text:
        raise PseudoLabelError(
            "candidate_required_field_missing",
            f"candidate field {key!r} is required",
        )
    return text


def _normalize_prediction(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, list):
        return {"items": list(value)}
    raise PseudoLabelError(
        "candidate_prediction_invalid",
        "candidate prediction must be an object or list",
    )


def _normalized_string_list(
    raw: Mapping[str, Any],
    key: str,
    validation_issues: list[str],
) -> list[str]:
    value = raw.get(key)
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        validation_issues.append(f"{key}_not_list")
        return []
    return sorted({
        str(item).strip()
        for item in value
        if item is not None and str(item).strip()
    })


def candidate_id_from_row(candidate: Mapping[str, Any]) -> str:
    """Recompute the stable candidate ID from content fields."""
    raw_evidence = candidate.get("evidence")
    evidence = (
        dict(sorted((str(key), value) for key, value in raw_evidence.items()))
        if isinstance(raw_evidence, Mapping)
        else {}
    )
    raw_failures = candidate.get("hard_failures")
    hard_failures = (
        sorted({
            str(item)
            for item in raw_failures
            if str(item).strip()
        })
        if isinstance(raw_failures, (list, tuple))
        else []
    )
    core = {
        "schema_version": CANDIDATE_SCHEMA,
        "sample_id": candidate.get("sample_id"),
        "task": candidate.get("task"),
        "source_model": candidate.get("source_model"),
        "model_version": candidate.get("model_version"),
        "weight_sha256": candidate.get("weight_sha256"),
        "prediction": candidate.get("prediction"),
        "confidence": candidate.get("confidence"),
        "evidence": evidence,
        "hard_failures": hard_failures,
    }
    return f"cand_{stable_sha256(core)[:24]}"


def normalize_candidate_record(
    raw: Mapping[str, Any],
    *,
    source_file: str,
    source_file_sha256: str,
    record_index: int,
) -> dict[str, Any]:
    """Normalize one raw candidate and attach a content-addressed ID."""
    sample_id = _required_text(raw, "sample_id")
    task = normalize_task(raw.get("task"))
    source_model = _required_text(raw, "source_model")
    model_version = str(raw.get("model_version") or "").strip()
    validation_issues: list[str] = []
    if not model_version:
        model_version = "unspecified"
        validation_issues.append("model_version_missing")

    weight_sha256_raw = raw.get("weight_sha256")
    weight_sha256: str | None = None
    if weight_sha256_raw not in (None, ""):
        text = str(weight_sha256_raw).strip().lower()
        if is_sha256(text):
            weight_sha256 = text
        else:
            validation_issues.append("weight_sha256_invalid")

    prediction = _normalize_prediction(raw.get("prediction"))
    confidence, confidence_valid = clamp_unit(raw.get("confidence"))
    if "confidence" not in raw:
        validation_issues.append("confidence_missing")
    elif not confidence_valid:
        validation_issues.append("confidence_out_of_range_or_invalid")

    evidence: dict[str, float] = {}
    raw_evidence = raw.get("evidence")
    if raw_evidence is not None and not isinstance(raw_evidence, Mapping):
        validation_issues.append("evidence_not_object")
        raw_evidence = {}
    for key, value in (raw_evidence or {}).items():
        number = finite_float(value)
        if number is None:
            validation_issues.append(f"evidence_invalid:{key}")
            continue
        if not 0.0 <= number <= 1.0:
            validation_issues.append(f"evidence_out_of_range:{key}")
        evidence[str(key)] = float(number)

    hard_failures = _normalized_string_list(
        raw,
        "hard_failures",
        validation_issues,
    )
    split = normalize_split(raw.get("split") or raw.get("dataset_split"))
    paper_id_value = raw.get("paper_id")
    paper_id = str(paper_id_value).strip() if paper_id_value is not None else ""
    paper_id = paper_id or None
    group_id_value = raw.get("group_id")
    group_id = str(group_id_value).strip() if group_id_value is not None else paper_id
    if not group_id:
        group_id = None

    semantic_core = {
        "schema_version": CANDIDATE_SCHEMA,
        "sample_id": sample_id,
        "task": task,
        "source_model": source_model,
        "model_version": model_version,
        "weight_sha256": weight_sha256,
        "prediction": prediction,
        "confidence": confidence,
        "evidence": dict(sorted(evidence.items())),
        "hard_failures": hard_failures,
    }
    candidate_id = candidate_id_from_row(semantic_core)
    occurrence = {
        "source_file": str(Path(source_file).resolve()),
        "source_file_sha256": source_file_sha256,
        "record_index": int(record_index),
        "split": split,
        "group_id": group_id,
        "paper_id": paper_id,
    }
    return {
        **semantic_core,
        "candidate_id": candidate_id,
        "panel_id": (
            str(raw.get("panel_id")).strip()
            if raw.get("panel_id") is not None
            else None
        ),
        "paper_id": paper_id,
        "group_id": group_id,
        "split": split,
        "source_status": raw.get("status"),
        "validation_issues": sorted(set(validation_issues)),
        "provenance": {"occurrences": [occurrence]},
        "status": "candidate",
    }


def _reconcile_duplicate_metadata(candidate: dict[str, Any]) -> None:
    """Carry split/group metadata across duplicate occurrences without hiding conflicts."""
    occurrences = candidate["provenance"]["occurrences"]
    splits = sorted({str(item.get("split") or "unclassified") for item in occurrences})
    groups = sorted({str(item.get("group_id")) for item in occurrences if item.get("group_id")})
    papers = sorted({str(item.get("paper_id")) for item in occurrences if item.get("paper_id")})
    issues = set(candidate.get("validation_issues") or [])
    if len(splits) == 1:
        candidate["split"] = splits[0]
    else:
        candidate["split"] = "conflict"
        issues.add("split_conflict_across_duplicates")
    if len(groups) == 1 and all(item.get("group_id") for item in occurrences):
        candidate["group_id"] = groups[0]
    else:
        candidate["group_id"] = None
        if groups and (len(groups) > 1 or any(not item.get("group_id") for item in occurrences)):
            issues.add("group_conflict_or_missing_across_duplicates")
    if len(papers) == 1 and all(item.get("paper_id") for item in occurrences):
        candidate["paper_id"] = papers[0]
    else:
        candidate["paper_id"] = None
        if papers and (len(papers) > 1 or any(not item.get("paper_id") for item in occurrences)):
            issues.add("paper_conflict_or_missing_across_duplicates")
    candidate["validation_issues"] = sorted(issues)


def normalize_records(
    records: Iterable[tuple[Mapping[str, Any], str, str, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize records from iterable ``(raw, path, sha256, index)`` tuples."""
    merged: dict[str, dict[str, Any]] = {}
    raw_count = 0
    duplicate_count = 0
    for raw, source_file, source_sha256, record_index in records:
        raw_count += 1
        candidate = normalize_candidate_record(
            raw,
            source_file=source_file,
            source_file_sha256=source_sha256,
            record_index=record_index,
        )
        candidate_id = candidate["candidate_id"]
        existing = merged.get(candidate_id)
        if existing is None:
            merged[candidate_id] = candidate
            continue
        duplicate_count += 1
        existing["provenance"]["occurrences"].extend(
            candidate["provenance"]["occurrences"]
        )
        _reconcile_duplicate_metadata(existing)
    ordered = sorted(
        merged.values(),
        key=lambda row: (
            row["sample_id"],
            row["task"],
            row["source_model"],
            row["model_version"],
            row["candidate_id"],
        ),
    )
    return ordered, {
        "raw_records": raw_count,
        "unique_candidates": len(ordered),
        "duplicate_records_merged": duplicate_count,
    }


def load_candidates(
    paths: Sequence[str | Path],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load JSON or JSONL candidate files and return normalized candidates."""
    records: list[tuple[Mapping[str, Any], str, str, int]] = []
    sources: list[dict[str, Any]] = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"candidate source not found: {path}")
        file_sha256 = sha256_file(path)
        rows = _read_candidate_payload(path)
        sources.append({
            "path": str(path),
            "sha256": file_sha256,
            "records": len(rows),
        })
        for index, row in enumerate(rows, start=1):
            records.append((row, str(path), file_sha256, index))
    candidates, stats = normalize_records(records)
    return candidates, {"sources": sources, **stats}


def normalize_candidates(
    records: Sequence[Mapping[str, Any]],
    *,
    source_file: str = "<memory>",
) -> list[dict[str, Any]]:
    """Normalize in-memory records for programmatic callers and tests."""
    payload = [
        (record, source_file, stable_sha256(record), index)
        for index, record in enumerate(records, start=1)
    ]
    rows, _stats = normalize_records(payload)
    return rows
