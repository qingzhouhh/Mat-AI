"""Group-safe train/validation/holdout assignment and holdout locking."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import random
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    HOLDOUT_LOCK_SCHEMA,
    SPLITTER_VERSION,
    SPLIT_MANIFEST_SCHEMA,
    VALID_SPLITS,
    read_json,
    sha256_file,
    stable_sha256,
)


SPLIT_ORDER = ("train", "val", "holdout")
SUPPORTED_GROUP_KEYS = frozenset({"paper_id", "base_id", "group_id", "source_id"})


class SplitConfigurationError(ValueError):
    """Raised when grouping or holdout inputs cannot be split safely."""


def read_holdout_ids(path: str | Path | None) -> tuple[list[str], str | None]:
    if path is None:
        return [], None
    source = Path(path)
    if not source.is_file():
        raise SplitConfigurationError(f"holdout file does not exist: {source}")
    ids = sorted({
        line.strip()
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    })
    return ids, sha256_file(source)


def _group_value(sample: Mapping[str, Any], group_key: str) -> str:
    value = str(sample.get(group_key) or "").strip()
    if not value:
        raise SplitConfigurationError(
            f"sample {sample.get('sample_id', '<unknown>')} has no {group_key}"
        )
    return value


def plan_group_splits(
    samples: Sequence[Mapping[str, Any]],
    *,
    holdout_ids: Sequence[str] = (),
    seed: int = 42,
    val_fraction: float = 0.2,
    group_key: str = "paper_id",
    expand_holdout_groups: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign every sample to one split without putting one group in two splits."""
    if group_key not in SUPPORTED_GROUP_KEYS:
        raise SplitConfigurationError(f"unsupported group_key: {group_key}")
    if not 0.0 <= val_fraction < 1.0:
        raise SplitConfigurationError("val_fraction must be in [0, 1)")
    if not samples:
        raise SplitConfigurationError("cannot split an empty sample collection")

    sample_ids = [str(sample.get("sample_id") or "") for sample in samples]
    if any(not value for value in sample_ids):
        raise SplitConfigurationError("every sample requires a non-empty sample_id")
    if len(set(sample_ids)) != len(sample_ids):
        raise SplitConfigurationError("sample_id values must be unique")

    by_lookup: dict[str, str] = {}
    for sample, sample_id in zip(samples, sample_ids):
        by_lookup[sample_id] = sample_id
        source_id = str(sample.get("source_id") or "")
        if source_id:
            existing = by_lookup.get(source_id)
            if existing is not None and existing != sample_id:
                raise SplitConfigurationError(
                    f"source_id {source_id!r} resolves to multiple samples"
                )
            by_lookup[source_id] = sample_id

    explicit_ids: list[str] = []
    unknown_ids: list[str] = []
    for raw_id in holdout_ids:
        identifier = str(raw_id).strip()
        if not identifier:
            continue
        resolved = by_lookup.get(identifier)
        if resolved is None:
            unknown_ids.append(identifier)
        elif resolved not in explicit_ids:
            explicit_ids.append(resolved)
    if unknown_ids:
        raise SplitConfigurationError(
            "holdout IDs not present in sample inventory: " + ", ".join(unknown_ids[:10])
        )
    explicit_ids.sort()

    groups: dict[str, list[str]] = {}
    sample_group: dict[str, str] = {}
    for sample, sample_id in zip(samples, sample_ids):
        group = _group_value(sample, group_key)
        groups.setdefault(group, []).append(sample_id)
        sample_group[sample_id] = group
    for members in groups.values():
        members.sort()

    explicit_set = set(explicit_ids)
    holdout_groups = sorted({sample_group[sample_id] for sample_id in explicit_ids})
    expanded_ids = sorted(
        sample_id
        for group in holdout_groups
        for sample_id in groups[group]
    )
    mixed_groups = sorted({
        group
        for group in holdout_groups
        if any(sample_id not in explicit_set for sample_id in groups[group])
    })
    if mixed_groups and not expand_holdout_groups:
        raise SplitConfigurationError(
            "holdout groups also contain non-holdout samples: "
            + ", ".join(mixed_groups[:10])
        )

    holdout_set = set(expanded_ids)
    remaining_groups = sorted(
        group for group, members in groups.items()
        if not any(sample_id in holdout_set for sample_id in members)
    )
    remaining_count = sum(len(groups[group]) for group in remaining_groups)
    target_val = (
        max(1, round(remaining_count * val_fraction))
        if val_fraction > 0.0 and remaining_count > 0
        else 0
    )

    rng = random.Random(int(seed))
    shuffled_groups = list(remaining_groups)
    rng.shuffle(shuffled_groups)
    val_groups: list[str] = []
    val_count = 0
    if target_val > 0 and len(shuffled_groups) > 1:
        for group in shuffled_groups:
            if val_count >= target_val:
                break
            if len(val_groups) + 1 >= len(shuffled_groups):
                break
            val_groups.append(group)
            val_count += len(groups[group])
    val_group_set = set(val_groups)
    train_groups = sorted(set(remaining_groups) - val_group_set)
    val_groups = sorted(val_group_set)

    split_by_sample: dict[str, str] = {}
    for sample_id in expanded_ids:
        split_by_sample[sample_id] = "holdout"
    for group in val_groups:
        for sample_id in groups[group]:
            split_by_sample[sample_id] = "val"
    for group in train_groups:
        for sample_id in groups[group]:
            split_by_sample[sample_id] = "train"

    assigned_rows: list[dict[str, Any]] = []
    for sample, sample_id in zip(samples, sample_ids):
        split = split_by_sample[sample_id]
        if split not in VALID_SPLITS:
            raise AssertionError(f"invalid split generated: {split}")
        row = dict(sample)
        row["split"] = split
        row["split_group_key"] = group_key
        row["split_group_id"] = sample_group[sample_id]
        assigned_rows.append(row)

    sample_ids_by_split = {
        split: sorted(
            sample_id
            for sample_id, assigned in split_by_sample.items()
            if assigned == split
        )
        for split in SPLIT_ORDER
    }
    groups_by_split = {
        "train": train_groups,
        "val": val_groups,
        "holdout": holdout_groups,
    }
    plan: dict[str, Any] = {
        "splitter_version": SPLITTER_VERSION,
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "group_key": group_key,
        "expand_holdout_groups": bool(expand_holdout_groups),
        "explicit_holdout_ids": explicit_ids,
        "expanded_holdout_ids": expanded_ids,
        "holdout_group_expansion": {
            "added_sample_ids": sorted(holdout_set - explicit_set),
            "expanded_groups": sorted({
                group for group in holdout_groups
                if any(sample_id not in explicit_set for sample_id in groups[group])
            }),
        },
        "sample_ids_by_split": sample_ids_by_split,
        "group_ids_by_split": groups_by_split,
        "sample_counts": {
            split: len(sample_ids_by_split[split]) for split in SPLIT_ORDER
        },
        "group_counts": {
            split: len(groups_by_split[split]) for split in SPLIT_ORDER
        },
        "curve_counts_by_split": _sum_counts(
            assigned_rows,
            split_to_key="split",
            value_key="annotation_curve_count",
        ),
    }
    return assigned_rows, plan


def _sum_counts(
    rows: Sequence[Mapping[str, Any]],
    *,
    split_to_key: str,
    value_key: str,
) -> dict[str, int]:
    totals = {split: 0 for split in SPLIT_ORDER}
    for row in rows:
        split = str(row.get(split_to_key) or "")
        if split not in totals:
            continue
        try:
            totals[split] += int(row.get(value_key) or 0)
        except (TypeError, ValueError):
            continue
    return totals


def build_split_manifest(
    plan: Mapping[str, Any],
    *,
    dataset_version: str,
    sample_manifest_sha256: str,
    label_manifest_sha256: str,
    holdout_source: str | None,
    holdout_source_sha256: str | None,
) -> dict[str, Any]:
    payload = {
        "schema_version": SPLIT_MANIFEST_SCHEMA,
        "dataset_version": str(dataset_version),
        **{key: value for key, value in plan.items()},
        "holdout_source": holdout_source,
        "holdout_source_sha256": holdout_source_sha256,
        "sample_manifest_sha256": sample_manifest_sha256,
        "label_manifest_sha256": label_manifest_sha256,
    }
    payload["split_manifest_digest"] = stable_sha256(payload)
    return payload


def build_holdout_lock(
    split_manifest: Mapping[str, Any],
    *,
    split_manifest_sha256: str,
) -> dict[str, Any]:
    sample_ids = split_manifest.get("sample_ids_by_split", {})
    group_ids = split_manifest.get("group_ids_by_split", {})
    payload = {
        "schema_version": HOLDOUT_LOCK_SCHEMA,
        "dataset_version": str(split_manifest.get("dataset_version") or ""),
        "group_key": str(split_manifest.get("group_key") or ""),
        "locked_sample_ids": sorted(sample_ids.get("holdout", [])),
        "locked_group_ids": sorted(group_ids.get("holdout", [])),
        "explicit_holdout_ids": sorted(
            split_manifest.get("explicit_holdout_ids", [])
        ),
        "sample_manifest_sha256": str(
            split_manifest.get("sample_manifest_sha256") or ""
        ),
        "split_manifest_sha256": str(split_manifest_sha256),
    }
    payload["lock_digest"] = stable_sha256(payload)
    return payload


def validate_group_isolation(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
) -> dict[str, Any]:
    groups_by_split: dict[str, set[str]] = {
        split: set() for split in SPLIT_ORDER
    }
    samples_by_split: dict[str, set[str]] = {
        split: set() for split in SPLIT_ORDER
    }
    for row in rows:
        split = str(row.get("split") or "")
        group = str(row.get(group_key) or "")
        if split in groups_by_split and group:
            groups_by_split[split].add(group)
            samples_by_split[split].add(str(row.get("sample_id") or ""))
    overlaps: dict[str, list[str]] = {}
    for left_index, left in enumerate(SPLIT_ORDER):
        for right in SPLIT_ORDER[left_index + 1 :]:
            overlap = sorted(groups_by_split[left] & groups_by_split[right])
            if overlap:
                overlaps[f"{left}_{right}"] = overlap
    return {
        "group_key": group_key,
        "group_counts": {
            split: len(groups_by_split[split]) for split in SPLIT_ORDER
        },
        "sample_counts": {
            split: len(samples_by_split[split]) for split in SPLIT_ORDER
        },
        "overlaps": overlaps,
        "ok": not overlaps,
    }


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise SplitConfigurationError("split manifest must be a JSON object")
    return value
