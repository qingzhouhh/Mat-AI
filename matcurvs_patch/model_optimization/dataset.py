"""Read model data through a validated governance view and isolate leakage."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
)
from matcurvs_patch.data_governance.manifest import MANIFEST_FILENAMES
from matcurvs_patch.data_governance.validation import (
    validate_governance_dataset,
)
from matcurvs_patch.model_optimization.contracts import (
    BLOCKING_ANNOTATION_ISSUES,
    DATASET_USAGE_SNAPSHOT_SCHEMA,
    DEFAULT_ALLOWED_LABEL_ORIGINS,
    DEFAULT_ALLOWED_QUALITY,
    DEFAULT_ALLOWED_REVIEW,
    PSEUDO_TRAIN_LABEL_ORIGINS,
    SPLIT_ALIASES,
    SUPPORTED_TASKS,
    SYNTHETIC_LABEL_ORIGINS,
    TASK_REQUIRED_LABELS,
    VALID_DATASET_SPLITS,
    ModelOptimizationError,
)


@dataclass(frozen=True)
class GovernedDatasetView:
    """An immutable, task-specific view over a validated dataset release."""

    dataset_dir: Path
    task: str
    dataset_id: str
    dataset_version: str
    dataset_digest: str
    sample_manifest_sha256: str
    holdout_lock_digest: str
    group_key: str
    rows_by_split: Mapping[str, tuple[dict[str, Any], ...]]
    exclusions: tuple[dict[str, Any], ...]
    quarantine_groups: tuple[dict[str, Any], ...]
    snapshot_core: Mapping[str, Any]
    validation_report: Mapping[str, Any] | None

    @property
    def snapshot_digest(self) -> str:
        return stable_sha256(self.snapshot_core)

    def snapshot(self) -> dict[str, Any]:
        payload = dict(self.snapshot_core)
        payload["snapshot_digest"] = self.snapshot_digest
        return payload

    def records(self, split: str) -> list[dict[str, Any]]:
        normalized = normalize_split_name(split)
        if normalized not in self.rows_by_split:
            raise ModelOptimizationError(
                "split_not_in_usage_view",
                f"split {normalized!r} is not available in this usage view",
            )
        return [dict(row) for row in self.rows_by_split[normalized]]

    def normalized_annotation_path(self, row: Mapping[str, Any]) -> Path:
        return self.dataset_dir / str(row["normalized_annotation_path"])

    def source_annotation_path(self, row: Mapping[str, Any]) -> Path:
        path = Path(str(row["annotation_path"]))
        if path.is_absolute():
            return path
        return self.dataset_dir / path

    def image_path(self, row: Mapping[str, Any]) -> Path:
        path = Path(str(row["image_path"]))
        if path.is_absolute():
            return path
        return self.dataset_dir / path

    def counts(self) -> dict[str, int]:
        return {
            split: len(rows)
            for split, rows in sorted(self.rows_by_split.items())
        }


def normalize_split_name(value: str) -> str:
    normalized = SPLIT_ALIASES.get(str(value).strip().lower())
    if normalized is None or normalized not in VALID_DATASET_SPLITS:
        raise ModelOptimizationError(
            "unknown_dataset_split",
            f"unknown dataset split: {value!r}",
        )
    return normalized


def _issue_codes(issues: Iterable[Any]) -> set[str]:
    codes: set[str] = set()
    for issue in issues:
        text = str(issue)
        codes.add(text.rsplit(":", 1)[-1])
    return codes


def _duplicate_components(
    duplicate_report: Mapping[str, Any],
) -> list[list[str]]:
    """Build transitive duplicate components from exact and near groups."""
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    for collection_name in ("exact_groups", "near_groups"):
        for group in duplicate_report.get(collection_name) or []:
            if not isinstance(group, Mapping):
                continue
            members = [
                str(value) for value in group.get("sample_ids") or []
                if str(value)
            ]
            for member in members[1:]:
                union(members[0], member)
    for pair in duplicate_report.get("near_pairs") or []:
        if not isinstance(pair, Mapping):
            continue
        left = str(pair.get("left") or "")
        right = str(pair.get("right") or "")
        if left and right:
            union(left, right)

    components: defaultdict[str, list[str]] = defaultdict(list)
    for item in parent:
        components[find(item)].append(item)
    return sorted(
        (sorted(members) for members in components.values() if len(members) > 1),
        key=lambda members: members[0],
    )


def _cross_split_quarantine(
    rows: Sequence[Mapping[str, Any]],
    duplicate_report: Mapping[str, Any],
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    """Return sample exclusion reasons and auditable quarantine groups.

    Holdout membership is never expanded or rewritten. When a duplicate
    component touches Holdout, only non-Holdout members are excluded. When it
    only spans Train and Validation, all members are excluded because moving a
    sample would silently change either split.
    """
    split_by_id = {
        str(row["sample_id"]): str(row.get("split") or "")
        for row in rows
    }
    reasons: defaultdict[str, set[str]] = defaultdict(set)
    groups: list[dict[str, Any]] = []
    for members in _duplicate_components(duplicate_report):
        present = {
            split_by_id[sample_id]
            for sample_id in members
            if sample_id in split_by_id
            and split_by_id[sample_id] in VALID_DATASET_SPLITS
        }
        if len(present) < 2:
            continue
        has_holdout = "holdout" in present
        excluded = [
            sample_id
            for sample_id in members
            if sample_id in split_by_id
            and (not has_holdout or split_by_id[sample_id] != "holdout")
        ]
        reason = (
            "cross_split_duplicate_with_holdout"
            if has_holdout
            else "cross_split_duplicate_between_training_splits"
        )
        for sample_id in excluded:
            reasons[sample_id].add(reason)
        groups.append({
            "sample_ids": members,
            "splits": sorted(present),
            "reason": reason,
            "excluded_sample_ids": sorted(excluded),
        })
    return reasons, groups


def _selection_reasons(
    row: Mapping[str, Any],
    *,
    task: str,
    split: str,
    allowed_quality: frozenset[str],
    allowed_review: frozenset[str],
    allowed_label_origins: frozenset[str],
) -> list[str]:
    reasons: list[str] = []
    if row.get("split") != split:
        reasons.append("split_mismatch")
    if str(row.get("quality_level") or "") not in allowed_quality:
        reasons.append("quality_not_allowed")
    if str(row.get("review_status") or "") not in allowed_review:
        reasons.append("review_not_approved")
    if str(row.get("label_origin") or "") not in allowed_label_origins:
        reasons.append("label_origin_not_allowed")
    required_label = TASK_REQUIRED_LABELS[task]
    labels = {str(value) for value in row.get("task_labels") or []}
    if required_label is not None and required_label not in labels:
        reasons.append(f"task_label_missing:{required_label}")
    if int(row.get("annotation_viable_curve_count") or 0) < 1:
        reasons.append("no_viable_curves")
    blocking = sorted(
        _issue_codes(row.get("annotation_issues") or [])
        & BLOCKING_ANNOTATION_ISSUES
    )
    if blocking:
        reasons.append("blocking_annotation_issues:" + ",".join(blocking))
    return reasons


def _assert_cross_split_isolation(
    included_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    group_key: str,
) -> None:
    group_to_split: dict[str, str] = {}
    image_to_split: dict[str, str] = {}
    for split, rows in included_by_split.items():
        for row in rows:
            group_id = str(row.get(group_key) or row.get("group_id") or "")
            if group_id:
                previous = group_to_split.setdefault(group_id, split)
                if previous != split:
                    raise ModelOptimizationError(
                        "group_leakage_after_filtering",
                        f"group {group_id!r} appears in {previous!r} and {split!r}",
                    )
            image_hash = str(row.get("image_sha256") or "")
            if image_hash:
                previous = image_to_split.setdefault(image_hash, split)
                if previous != split:
                    raise ModelOptimizationError(
                        "exact_duplicate_leakage_after_filtering",
                        f"image SHA256 appears in {previous!r} and {split!r}",
                    )


def _verify_declared_manifest_files(
    root: Path,
    dataset_manifest: Mapping[str, Any],
) -> None:
    """Verify manifest integrity even when optional asset validation is skipped."""
    declared_files = dataset_manifest.get("manifest_files")
    declared_hashes = dataset_manifest.get("manifest_sha256")
    if not isinstance(declared_files, Mapping) or not isinstance(
        declared_hashes, Mapping
    ):
        raise ModelOptimizationError(
            "governance_manifest_hashes_missing",
            "dataset manifest must declare manifest_files and manifest_sha256",
        )
    required_roles = {"samples", "labels", "splits", "holdout_lock", "duplicates"}
    missing_roles = sorted(required_roles - set(declared_files) - set(declared_hashes))
    if missing_roles:
        raise ModelOptimizationError(
            "governance_manifest_hashes_incomplete",
            "missing declared manifest roles: " + ", ".join(missing_roles),
        )
    resolved_root = root.resolve()
    for role in sorted(required_roles):
        relative = str(declared_files.get(role) or "")
        expected = str(declared_hashes.get(role) or "")
        if not relative or not expected:
            raise ModelOptimizationError(
                "governance_manifest_hashes_incomplete",
                f"manifest role {role!r} must declare a path and SHA-256",
            )
        path = (resolved_root / relative).resolve()
        if not path.is_relative_to(resolved_root):
            raise ModelOptimizationError(
                "governance_manifest_path_invalid",
                f"manifest role {role!r} escapes the dataset directory",
            )
        if not path.is_file():
            raise ModelOptimizationError(
                "governance_manifest_file_missing",
                f"manifest role {role!r} is missing: {relative}",
            )
        if sha256_file(path) != expected:
            raise ModelOptimizationError(
                "governance_manifest_hash_mismatch",
                f"manifest role {role!r} hash does not match dataset_manifest.json",
            )


def load_governed_dataset(
    dataset_dir: str | Path,
    task: str,
    *,
    splits: Sequence[str] = ("train", "val", "holdout"),
    verify_dataset: bool = True,
    verify_image_quality: bool = True,
    allowed_quality: Iterable[str] = DEFAULT_ALLOWED_QUALITY,
    allowed_review: Iterable[str] = DEFAULT_ALLOWED_REVIEW,
    allowed_label_origins: Iterable[str] = DEFAULT_ALLOWED_LABEL_ORIGINS,
    allow_synthetic: bool = False,
    allow_pseudo_in_train: bool = False,
) -> GovernedDatasetView:
    """Load one task-specific usage view without changing the source release."""
    if task not in SUPPORTED_TASKS:
        raise ModelOptimizationError(
            "unsupported_model_task",
            f"unsupported model task: {task!r}",
        )
    requested_splits = tuple(sorted({normalize_split_name(item) for item in splits}))
    if not requested_splits:
        raise ModelOptimizationError("empty_split_request", "at least one split is required")

    root = Path(dataset_dir).resolve()
    dataset_manifest_path = root / MANIFEST_FILENAMES["dataset"]
    sample_path = root / MANIFEST_FILENAMES["samples"]
    split_path = root / MANIFEST_FILENAMES["splits"]
    holdout_path = root / MANIFEST_FILENAMES["holdout_lock"]
    duplicate_path = root / MANIFEST_FILENAMES["duplicates"]
    required = (
        dataset_manifest_path,
        sample_path,
        split_path,
        holdout_path,
        duplicate_path,
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise ModelOptimizationError(
            "governance_files_missing",
            f"missing governance files: {', '.join(missing)}",
        )

    validation_report: dict[str, Any] | None = None
    if verify_dataset:
        validation_report = validate_governance_dataset(
            root,
            verify_source_assets=True,
            verify_image_quality=verify_image_quality,
        )
        if not validation_report.get("ok"):
            codes = sorted({
                str(error.get("code") or "validation_error")
                for error in validation_report.get("errors") or []
            })
            raise ModelOptimizationError(
                "dataset_validation_failed",
                "governance validation failed: " + ", ".join(codes),
            )

    dataset_manifest = read_json(dataset_manifest_path)
    rows = read_jsonl(sample_path)
    split_manifest = read_json(split_path)
    holdout_lock = read_json(holdout_path)
    duplicate_report = read_json(duplicate_path)
    if not all(isinstance(item, Mapping) for item in (
        dataset_manifest,
        split_manifest,
        holdout_lock,
        duplicate_report,
    )):
        raise ModelOptimizationError(
            "governance_manifest_invalid",
            "governance manifests must be JSON objects",
        )

    declared_digest = str(dataset_manifest.get("dataset_digest") or "")
    core = dict(dataset_manifest)
    core.pop("dataset_digest", None)
    if stable_sha256(core) != declared_digest:
        raise ModelOptimizationError(
            "dataset_digest_mismatch",
            "dataset manifest digest does not match its contents",
        )
    if not bool(dataset_manifest.get("holdout_locked")):
        raise ModelOptimizationError(
            "holdout_not_locked",
            "dataset release requires a non-empty locked Holdout split",
        )
    _verify_declared_manifest_files(root, dataset_manifest)

    allowed_quality_set = frozenset(str(item) for item in allowed_quality)
    allowed_review_set = frozenset(str(item) for item in allowed_review)
    base_origins = {str(item) for item in allowed_label_origins}
    base_origins.discard("*")
    if allow_synthetic:
        base_origins.update(SYNTHETIC_LABEL_ORIGINS)
    origins_by_split = {
        split: frozenset(
            base_origins
            | (
                set(PSEUDO_TRAIN_LABEL_ORIGINS)
                if split == "train" and allow_pseudo_in_train
                else set()
            )
        )
        for split in requested_splits
    }

    duplicate_reasons, quarantine_groups = _cross_split_quarantine(
        rows,
        duplicate_report,
    )
    rows_by_split: dict[str, list[dict[str, Any]]] = {
        split: [] for split in requested_splits
    }
    exclusions: list[dict[str, Any]] = []
    for row in rows:
        row_split = str(row.get("split") or "")
        if row_split not in requested_splits:
            continue
        sample_id = str(row.get("sample_id") or "")
        reasons = _selection_reasons(
            row,
            task=task,
            split=row_split,
            allowed_quality=allowed_quality_set,
            allowed_review=allowed_review_set,
            allowed_label_origins=origins_by_split[row_split],
        )
        reasons.extend(sorted(duplicate_reasons.get(sample_id, set())))
        if reasons:
            exclusions.append({
                "sample_id": sample_id,
                "split": row_split,
                "reasons": sorted(set(reasons)),
            })
            continue
        rows_by_split[row_split].append(dict(row))

    included_by_split = {
        split: tuple(sorted(items, key=lambda row: str(row.get("sample_id") or "")))
        for split, items in rows_by_split.items()
    }
    for split, items in included_by_split.items():
        if not items:
            raise ModelOptimizationError(
                "empty_governed_split",
                f"split {split!r} has no eligible samples for task {task!r}",
            )
    if "holdout" in included_by_split and not included_by_split["holdout"]:
        raise ModelOptimizationError(
            "empty_holdout",
            "Holdout must remain non-empty",
        )

    group_key = str(split_manifest.get("group_key") or "group_id")
    _assert_cross_split_isolation(included_by_split, group_key=group_key)

    source_counts = Counter(str(row.get("split") or "") for row in rows)
    exclusion_counts = Counter(
        reason
        for exclusion in exclusions
        for reason in exclusion["reasons"]
    )
    group_counts = {
        split: len({
            str(row.get(group_key) or row.get("group_id") or "")
            for row in items
        })
        for split, items in included_by_split.items()
    }
    snapshot_core: dict[str, Any] = {
        "schema_version": DATASET_USAGE_SNAPSHOT_SCHEMA,
        "dataset_id": str(dataset_manifest.get("source") or ""),
        "dataset_version": str(dataset_manifest.get("dataset_version") or ""),
        "dataset_digest": declared_digest,
        "sample_manifest_sha256": str(
            (dataset_manifest.get("manifest_sha256") or {}).get("samples") or ""
        ),
        "holdout_lock_digest": str(dataset_manifest.get("holdout_lock_digest") or ""),
        "group_key": group_key,
        "task": task,
        "required_task_label": TASK_REQUIRED_LABELS[task],
        "requested_splits": list(requested_splits),
        "selection_policy": {
            "allowed_quality": sorted(allowed_quality_set),
            "allowed_review": sorted(allowed_review_set),
            "allowed_label_origins_by_split": {
                split: sorted(origins_by_split[split])
                for split in requested_splits
            },
            "blocking_annotation_issues": sorted(BLOCKING_ANNOTATION_ISSUES),
            "cross_split_duplicate_policy": "quarantine_without_mutating_splits",
        },
        "source_sample_counts_by_split": {
            split: int(source_counts.get(split, 0))
            for split in requested_splits
        },
        "included_sample_counts_by_split": {
            split: len(items)
            for split, items in included_by_split.items()
        },
        "included_group_counts_by_split": group_counts,
        "included_curve_counts_by_split": {
            split: sum(int(row.get("annotation_viable_curve_count") or 0) for row in items)
            for split, items in included_by_split.items()
        },
        "included_sample_ids_by_split": {
            split: [str(row["sample_id"]) for row in items]
            for split, items in included_by_split.items()
        },
        "excluded_count": len(exclusions),
        "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
        "exclusions": sorted(
            exclusions,
            key=lambda item: (item["split"], item["sample_id"]),
        ),
        "quarantine_groups": sorted(
            quarantine_groups,
            key=lambda item: item["sample_ids"][0],
        ),
    }

    return GovernedDatasetView(
        dataset_dir=root,
        task=task,
        dataset_id=str(dataset_manifest.get("source") or ""),
        dataset_version=str(dataset_manifest.get("dataset_version") or ""),
        dataset_digest=declared_digest,
        sample_manifest_sha256=str(
            (dataset_manifest.get("manifest_sha256") or {}).get("samples") or ""
        ),
        holdout_lock_digest=str(dataset_manifest.get("holdout_lock_digest") or ""),
        group_key=group_key,
        rows_by_split={
            split: tuple(items)
            for split, items in included_by_split.items()
        },
        exclusions=tuple(snapshot_core["exclusions"]),
        quarantine_groups=tuple(snapshot_core["quarantine_groups"]),
        snapshot_core=snapshot_core,
        validation_report=validation_report,
    )
