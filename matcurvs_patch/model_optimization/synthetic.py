"""Versioned synthetic-data loading and usage snapshots."""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
)


def safe_dataset_path(root: Path, relative: str, *, label: str) -> Path:
    resolved_root = Path(root).resolve()
    resolved = (resolved_root / str(relative)).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"{label} escapes its dataset root: {relative!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def stratified_synthetic_sample(
    rows: list[dict[str, Any]],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(rows):
        return sorted(rows, key=lambda row: str(row.get("sample_id") or ""))
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(str(row.get("scenario") or "unknown"), []).append(row)
    rng = random.Random(int(seed))
    for scenario in sorted(buckets):
        bucket = sorted(
            buckets[scenario],
            key=lambda row: str(row.get("sample_id") or ""),
        )
        rng.shuffle(bucket)
        buckets[scenario] = bucket
    selected: list[dict[str, Any]] = []
    positions = {scenario: 0 for scenario in buckets}
    scenarios = sorted(buckets)
    while len(selected) < limit:
        progressed = False
        for scenario in scenarios:
            position = positions[scenario]
            bucket = buckets[scenario]
            if position >= len(bucket):
                continue
            selected.append(bucket[position])
            positions[scenario] = position + 1
            progressed = True
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return sorted(selected, key=lambda row: str(row.get("sample_id") or ""))


def load_versioned_synthetic_dataset(
    directory: Path,
    *,
    required_task: str,
    require_foreground_mask: bool = False,
    require_annotation: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate a synthetic release and expose only task-eligible samples."""
    root = Path(directory).resolve()
    manifest_path = root / "dataset_manifest.json"
    rows_path = root / "manifest.jsonl"
    if not manifest_path.is_file() or not rows_path.is_file():
        raise ValueError(
            "synthetic directory must contain dataset_manifest.json and "
            f"manifest.jsonl: {root}"
        )
    dataset_manifest = read_json(manifest_path)
    if dataset_manifest.get("schema_version") != "mat-ai/synthetic-dataset/v1":
        raise ValueError(f"unsupported synthetic dataset schema in {manifest_path}")
    digest_core = dict(dataset_manifest)
    declared_digest = str(digest_core.pop("dataset_digest", "") or "")
    if not declared_digest or stable_sha256(digest_core) != declared_digest:
        raise ValueError(f"synthetic dataset digest mismatch: {manifest_path}")
    declared_manifest_sha = str(dataset_manifest.get("manifest_sha256") or "")
    if sha256_file(rows_path) != declared_manifest_sha:
        raise ValueError(f"synthetic manifest hash mismatch: {rows_path}")

    available: list[dict[str, Any]] = []
    for line in rows_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if required_task not in (row.get("task_labels") or []):
            continue
        if int(row.get("curve_count") or 0) < 1:
            continue
        image_path = safe_dataset_path(
            root,
            row.get("image_path") or "",
            label="synthetic image",
        )
        mask_path = None
        if require_foreground_mask:
            mask_path = safe_dataset_path(
                root,
                row.get("foreground_mask_path") or "",
                label="synthetic foreground mask",
            )
        annotation_path = None
        if require_annotation:
            annotation_path = safe_dataset_path(
                root,
                row.get("annotation_path") or "",
                label="synthetic annotation",
            )
        available.append({
            "sample_id": str(row.get("sample_id") or ""),
            "scenario": str(row.get("scenario") or "unknown"),
            "dataset_dir": str(root),
            "image_path": image_path,
            "mask_path": mask_path,
            "annotation_path": annotation_path,
            "image_sha256": str(row.get("image_sha256") or ""),
            "annotation_sha256": str(row.get("annotation_sha256") or ""),
            "difficulty_tags": list(row.get("difficulty_tags") or []),
        })
    if not available:
        raise ValueError(
            f"synthetic dataset has no eligible {required_task} records: {root}"
        )
    descriptor = {
        "dataset_dir": str(root),
        "dataset_digest": declared_digest,
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "manifest_sha256": declared_manifest_sha,
        "available_samples": len(available),
        # Retained for schema-v1 synthetic snapshots already in the registry.
        "available_foreground_samples": len(available),
    }
    return available, descriptor


def build_synthetic_usage_snapshot(
    selected: list[dict[str, Any]],
    descriptors: list[dict[str, Any]],
    *,
    limit: int,
    seed: int,
    task: str,
) -> dict[str, Any]:
    scenario_counts: dict[str, int] = {}
    selected_by_dir: dict[str, int] = {}
    for row in selected:
        scenario = str(row.get("scenario") or "unknown")
        scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
        dataset_dir = str(row.get("dataset_dir") or "")
        selected_by_dir[dataset_dir] = selected_by_dir.get(dataset_dir, 0) + 1
    components: list[dict[str, Any]] = []
    for descriptor in sorted(descriptors, key=lambda item: item["dataset_dir"]):
        dataset_dir = str(descriptor["dataset_dir"])
        available = int(
            descriptor.get("available_samples")
            or descriptor.get("available_foreground_samples")
            or 0
        )
        components.append({
            **descriptor,
            "available_samples": available,
            "available_foreground_samples": int(
                descriptor.get("available_foreground_samples") or available
            ),
            "selected_samples": int(selected_by_dir.get(dataset_dir, 0)),
        })
    identity = [
        f"{row.get('dataset_dir', '')}:{row.get('sample_id', '')}"
        for row in selected
    ]
    available_total = sum(
        int(item.get("available_samples") or 0) for item in components
    )
    snapshot_core = {
        "schema_version": "mat-ai/synthetic-usage-snapshot/v1",
        "task": task,
        "components": components,
        "available_samples": available_total,
        "available_foreground_samples": available_total,
        "selected_samples": len(selected),
        "requested_limit": int(limit),
        "selection_seed": int(seed),
        "selection_policy": "deterministic_scenario_round_robin",
        "selected_scenario_counts": dict(sorted(scenario_counts.items())),
        "selected_sample_ids_sha256": stable_sha256(sorted(identity)),
    }
    return {
        **snapshot_core,
        "snapshot_digest": stable_sha256(snapshot_core),
    }
