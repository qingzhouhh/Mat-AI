"""Validate dataset governance manifests, provenance, isolation, and locks."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    ANNOTATION_SCHEMA,
    DATA_GOVERNANCE_SCHEMA,
    HOLDOUT_LOCK_SCHEMA,
    LABEL_MANIFEST_SCHEMA,
    SAMPLE_MANIFEST_SCHEMA,
    SPLIT_MANIFEST_SCHEMA,
    VALID_REVIEW_STATUS,
    VALID_SPLITS,
    VALIDATION_REPORT_SCHEMA,
    missing_required_fields,
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
)
from matcurvs_patch.data_governance.images import (
    detect_duplicate_groups,
    inspect_image,
)
from matcurvs_patch.data_governance.licenses import get_license_record
from matcurvs_patch.data_governance.manifest import (
    MANIFEST_FILENAMES,
)
from matcurvs_patch.data_governance.splitting import (
    SUPPORTED_GROUP_KEYS,
    validate_group_isolation,
)


def _safe_relative(base: Path, value: Any) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    root = base.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def _sha_matches(path: Path, expected: Any) -> bool:
    return isinstance(expected, str) and len(expected) == 64 and sha256_file(path) == expected


def _coerce_nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if number < 0:
        return None
    return number


def validate_governance_dataset(
    output_dir: str | Path,
    *,
    data_root: str | Path | None = None,
    verify_source_assets: bool = True,
    verify_image_quality: bool = True,
) -> dict[str, Any]:
    """Return a machine-readable validation report without modifying files."""
    output = Path(output_dir).resolve()
    relocated_root = Path(data_root).resolve() if data_root is not None else None
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def add_error(
        code: str,
        message: str,
        *,
        path: str | None = None,
        sample_id: str | None = None,
    ) -> None:
        item: dict[str, Any] = {"code": code, "message": message}
        if path:
            item["path"] = path
        if sample_id:
            item["sample_id"] = sample_id
        errors.append(item)

    def add_warning(
        code: str,
        message: str,
        *,
        sample_id: str | None = None,
    ) -> None:
        item: dict[str, Any] = {"code": code, "message": message}
        if sample_id:
            item["sample_id"] = sample_id
        warnings.append(item)

    def finish() -> dict[str, Any]:
        return {
            "schema_version": VALIDATION_REPORT_SCHEMA,
            "ok": not errors,
            "failure_count": len(errors),
            "warning_count": len(warnings),
            "errors": errors,
            "warnings": warnings,
            "output_dir": str(output),
            "checked": checked,
        }

    checked: dict[str, Any] = {"samples": 0}
    dataset_path = output / MANIFEST_FILENAMES["dataset"]
    if not dataset_path.is_file():
        add_error(
            "dataset_manifest_missing",
            "dataset_manifest.json is missing",
            path=MANIFEST_FILENAMES["dataset"],
        )
        return finish()
    try:
        dataset_manifest = read_json(dataset_path)
    except (OSError, json.JSONDecodeError) as exc:
        add_error(
            "dataset_manifest_invalid_json",
            str(exc),
            path=MANIFEST_FILENAMES["dataset"],
        )
        return finish()
    if not isinstance(dataset_manifest, Mapping):
        add_error(
            "dataset_manifest_not_object",
            "dataset_manifest.json must contain a JSON object",
            path=MANIFEST_FILENAMES["dataset"],
        )
        return finish()
    if dataset_manifest.get("schema_version") != DATA_GOVERNANCE_SCHEMA:
        add_error(
            "dataset_manifest_schema_mismatch",
            f"expected {DATA_GOVERNANCE_SCHEMA}",
            path=MANIFEST_FILENAMES["dataset"],
        )
    digest_payload = dict(dataset_manifest)
    expected_digest = digest_payload.pop("dataset_digest", None)
    actual_digest = stable_sha256(digest_payload)
    if expected_digest != actual_digest:
        add_error(
            "dataset_digest_mismatch",
            "dataset manifest digest does not match its contents",
            path=MANIFEST_FILENAMES["dataset"],
        )
    checked["dataset_digest"] = expected_digest

    declared_files = dataset_manifest.get("manifest_files")
    if not isinstance(declared_files, Mapping):
        declared_files = {}
    declared_hashes = dataset_manifest.get("manifest_sha256")
    if not isinstance(declared_hashes, Mapping):
        declared_hashes = {}

    actual_hashes: dict[str, str] = {}
    for key in ("samples", "labels", "splits", "holdout_lock", "duplicates"):
        filename = str(declared_files.get(key) or MANIFEST_FILENAMES[key])
        path = _safe_relative(output, filename)
        if path is None or not path.is_file():
            add_error(
                "manifest_file_missing",
                f"required manifest file is missing: {filename}",
                path=filename,
            )
            continue
        actual_hash = sha256_file(path)
        actual_hashes[key] = actual_hash
        expected_hash = declared_hashes.get(key)
        if actual_hash != expected_hash:
            add_error(
                "manifest_hash_mismatch",
                f"hash mismatch for {filename}",
                path=filename,
            )
    if errors:
        return finish()

    split_path = output / str(declared_files.get("splits") or MANIFEST_FILENAMES["splits"])
    label_path = output / str(declared_files.get("labels") or MANIFEST_FILENAMES["labels"])
    holdout_path = output / str(
        declared_files.get("holdout_lock") or MANIFEST_FILENAMES["holdout_lock"]
    )
    duplicate_path = output / str(
        declared_files.get("duplicates") or MANIFEST_FILENAMES["duplicates"]
    )
    sample_path = output / str(
        declared_files.get("samples") or MANIFEST_FILENAMES["samples"]
    )
    try:
        split_manifest = read_json(split_path)
        holdout_lock = read_json(holdout_path)
        duplicate_report = read_json(duplicate_path)
        samples = read_jsonl(sample_path)
        labels = read_jsonl(label_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        add_error("manifest_read_failed", str(exc))
        return finish()

    if not isinstance(split_manifest, Mapping):
        add_error("split_manifest_invalid", "split manifest must be a JSON object")
        return finish()
    if split_manifest.get("schema_version") != SPLIT_MANIFEST_SCHEMA:
        add_error("split_manifest_schema_mismatch", "unexpected split manifest schema")
    split_digest_payload = dict(split_manifest)
    split_digest = split_digest_payload.pop("split_manifest_digest", None)
    if split_digest != stable_sha256(split_digest_payload):
        add_error("split_manifest_digest_mismatch", "split manifest digest mismatch")
    if split_manifest.get("sample_manifest_sha256") != actual_hashes["samples"]:
        add_error("split_sample_hash_mismatch", "split manifest references another sample manifest")
    if split_manifest.get("label_manifest_sha256") != actual_hashes["labels"]:
        add_error("split_label_hash_mismatch", "split manifest references another label manifest")

    if not isinstance(holdout_lock, Mapping):
        add_error("holdout_lock_invalid", "holdout lock must be a JSON object")
        return finish()
    if holdout_lock.get("schema_version") != HOLDOUT_LOCK_SCHEMA:
        add_error("holdout_lock_schema_mismatch", "unexpected holdout lock schema")
    lock_payload = dict(holdout_lock)
    lock_digest = lock_payload.pop("lock_digest", None)
    if lock_digest != stable_sha256(lock_payload):
        add_error("holdout_lock_digest_mismatch", "holdout lock digest mismatch")
    if holdout_lock.get("split_manifest_sha256") != actual_hashes["splits"]:
        add_error("holdout_lock_split_hash_mismatch", "holdout lock references another split manifest")
    if holdout_lock.get("sample_manifest_sha256") != actual_hashes["samples"]:
        add_error("holdout_lock_sample_hash_mismatch", "holdout lock references another sample manifest")
    if dataset_manifest.get("holdout_lock_digest") != lock_digest:
        add_error("holdout_lock_dataset_mismatch", "dataset manifest references another holdout lock")

    split_ids = split_manifest.get("sample_ids_by_split")
    split_groups = split_manifest.get("group_ids_by_split")
    if not isinstance(split_ids, Mapping) or not isinstance(split_groups, Mapping):
        add_error("split_manifest_structure_invalid", "split ID/group maps are missing")
        return finish()
    split_group_key = str(split_manifest.get("group_key") or "")
    normalized_split_ids = {
        split: sorted(str(value) for value in split_ids.get(split, []))
        for split in ("train", "val", "holdout")
    }
    locked_ids = sorted(str(value) for value in holdout_lock.get("locked_sample_ids", []))
    if locked_ids != normalized_split_ids["holdout"]:
        add_error(
            "holdout_lock_membership_mismatch",
            "locked holdout IDs differ from the split manifest",
        )
    locked_groups = sorted(str(value) for value in holdout_lock.get("locked_group_ids", []))
    split_holdout_groups = sorted(str(value) for value in split_groups.get("holdout", []))
    if locked_groups != split_holdout_groups:
        add_error(
            "holdout_lock_group_mismatch",
            "locked holdout groups differ from the split manifest",
        )
    if split_group_key not in SUPPORTED_GROUP_KEYS:
        add_error(
            "split_group_key_invalid",
            f"unsupported split group key: {split_group_key or '<empty>'}",
        )

    samples_by_id: dict[str, Mapping[str, Any]] = {}
    duplicate_sample_ids: list[str] = []
    duplicate_source_ids: list[str] = []
    seen_source_ids: set[str] = set()
    for index, sample in enumerate(samples, start=1):
        checked["samples"] = index
        if not isinstance(sample, Mapping):
            add_error("sample_not_object", f"manifest row {index} is not an object")
            continue
        missing = missing_required_fields(sample)
        if missing:
            add_error(
                "sample_required_fields_missing",
                "missing required fields: " + ", ".join(missing),
                sample_id=str(sample.get("sample_id") or f"row_{index}"),
            )
        sample_id = str(sample.get("sample_id") or "")
        if sample_id in samples_by_id:
            duplicate_sample_ids.append(sample_id)
        else:
            samples_by_id[sample_id] = sample
        source_id = str(sample.get("source_id") or "")
        if source_id in seen_source_ids:
            duplicate_source_ids.append(source_id)
        else:
            seen_source_ids.add(source_id)
        if sample.get("schema_version") != SAMPLE_MANIFEST_SCHEMA:
            add_error(
                "sample_schema_mismatch",
                f"expected {SAMPLE_MANIFEST_SCHEMA}",
                sample_id=sample_id,
            )
        if sample.get("split") not in VALID_SPLITS:
            add_error("invalid_split", f"invalid split: {sample.get('split')}", sample_id=sample_id)
        if sample.get("review_status") not in VALID_REVIEW_STATUS:
            add_error(
                "invalid_review_status",
                f"invalid review status: {sample.get('review_status')}",
                sample_id=sample_id,
            )
        if sample.get("quality_level") not in {"A", "B", "C"}:
            add_error(
                "invalid_quality_level",
                f"invalid quality level: {sample.get('quality_level')}",
                sample_id=sample_id,
            )
        tool_versions = sample.get("tool_versions")
        if not isinstance(tool_versions, Mapping) or not tool_versions:
            add_error("tool_versions_missing", "tool_versions must be non-empty", sample_id=sample_id)
        elif tool_versions.get("annotation_converter") != sample.get("annotation_version"):
            add_error(
                "annotation_version_lineage_mismatch",
                "tool_versions.annotation_converter differs from annotation_version",
                sample_id=sample_id,
            )
        if not isinstance(sample.get("task_labels"), list):
            add_error("task_labels_invalid", "task_labels must be a list", sample_id=sample_id)

    if duplicate_sample_ids:
        add_error(
            "duplicate_sample_ids",
            "duplicate sample IDs: " + ", ".join(sorted(set(duplicate_sample_ids))[:10]),
        )
    if duplicate_source_ids:
        add_error(
            "duplicate_source_ids",
            "duplicate source IDs: " + ", ".join(sorted(set(duplicate_source_ids))[:10]),
        )

    actual_split_ids = {
        split: sorted(
            sample_id
            for sample_id, sample in samples_by_id.items()
            if sample.get("split") == split
        )
        for split in ("train", "val", "holdout")
    }
    if actual_split_ids != normalized_split_ids:
        add_error(
            "split_membership_mismatch",
            "sample split assignments differ from split_manifest.json",
        )
    declared_split_counts = split_manifest.get("sample_counts")
    actual_split_counts = {split: len(actual_split_ids[split]) for split in actual_split_ids}
    if declared_split_counts != actual_split_counts:
        add_error(
            "split_counts_mismatch",
            "dataset split counts do not match manifest",
        )
    checked["split_counts"] = actual_split_counts

    if split_group_key in SUPPORTED_GROUP_KEYS:
        actual_split_groups = {
            split: sorted({
                str(sample.get(split_group_key) or "")
                for sample in samples_by_id.values()
                if sample.get("split") == split
                and str(sample.get(split_group_key) or "")
            })
            for split in ("train", "val", "holdout")
        }
        declared_split_groups = {
            split: sorted(str(value) for value in split_groups.get(split, []))
            for split in ("train", "val", "holdout")
        }
        if actual_split_groups != declared_split_groups:
            add_error(
                "split_group_membership_mismatch",
                "sample groups differ from group_ids_by_split in split manifest",
            )
    if not actual_split_ids["holdout"]:
        add_warning(
            "holdout_empty",
            "dataset has no locked holdout samples; it is not ready for version gating",
        )
    if bool(dataset_manifest.get("holdout_locked")) != bool(actual_split_ids["holdout"]):
        add_error(
            "dataset_holdout_state_mismatch",
            "dataset manifest holdout_locked differs from split assignments",
        )
    declared_holdout_groups = dataset_manifest.get("holdout_group_count")
    if declared_holdout_groups is not None:
        coerced_holdout_groups = _coerce_nonnegative_int(declared_holdout_groups)
        if coerced_holdout_groups != len(split_groups.get("holdout", [])):
            add_error(
                "dataset_holdout_group_count_mismatch",
                "dataset manifest holdout_group_count differs from split manifest",
            )

    if split_group_key:
        isolation = validate_group_isolation(samples, group_key=split_group_key)
        if not isolation["ok"]:
            add_error(
                "group_split_leakage",
                "groups cross dataset splits: "
                + json.dumps(isolation["overlaps"], ensure_ascii=False, sort_keys=True),
            )
        checked["group_isolation"] = isolation
        holdout_groups = {
            str(sample.get(split_group_key) or "")
            for sample in samples
            if sample.get("split") == "holdout"
        }
        leakage_ids = sorted(
            str(sample.get("sample_id") or "")
            for sample in samples
            if sample.get("split") in {"train", "val"}
            and str(sample.get(split_group_key) or "") in holdout_groups
        )
        if leakage_ids:
            add_error(
                "holdout_group_leakage",
                "non-holdout samples share a locked holdout group: "
                + ", ".join(leakage_ids[:10]),
            )
        if split_group_key != "paper_id":
            paper_isolation = validate_group_isolation(samples, group_key="paper_id")
            if not paper_isolation["ok"]:
                add_warning(
                    "paper_group_overlap",
                    "paper_id overlaps detected while split group_key is "
                    + split_group_key,
                )

    label_by_id: dict[str, Mapping[str, Any]] = {}
    for index, label in enumerate(labels, start=1):
        if not isinstance(label, Mapping):
            add_error("label_row_not_object", f"label manifest row {index} is not an object")
            continue
        sample_id = str(label.get("sample_id") or "")
        if label.get("schema_version") != LABEL_MANIFEST_SCHEMA:
            add_error(
                "label_schema_mismatch",
                f"expected {LABEL_MANIFEST_SCHEMA}",
                sample_id=sample_id,
            )
        if sample_id in label_by_id:
            add_error("duplicate_label_row", "duplicate label manifest row", sample_id=sample_id)
        label_by_id[sample_id] = label
    if set(label_by_id) != set(samples_by_id):
        add_error(
            "label_sample_set_mismatch",
            "label manifest sample IDs differ from the sample manifest",
        )

    unknown_license_sources: set[str] = set()
    duplicate_rows: list[dict[str, Any]] = []
    curve_total = 0
    viable_total = 0
    for sample_id, sample in sorted(samples_by_id.items()):
        duplicate_rows.append(dict(sample))
        label = label_by_id.get(sample_id)
        if label is not None:
            for key in (
                "annotation_sha256",
                "annotation_version",
                "normalized_annotation_sha256",
                "label_origin",
                "review_status",
            ):
                if label.get(key) != sample.get(key):
                    add_error(
                        "label_sample_mismatch",
                        f"label field {key} differs from sample manifest",
                        sample_id=sample_id,
                    )

        normalized_path = _safe_relative(output, sample.get("normalized_annotation_path"))
        if normalized_path is None or not normalized_path.is_file():
            add_error(
                "normalized_annotation_missing",
                "normalized annotation file is missing or escapes output_dir",
                sample_id=sample_id,
            )
        else:
            actual_normalized_hash = sha256_file(normalized_path)
            if actual_normalized_hash != sample.get("normalized_annotation_sha256"):
                add_error(
                    "normalized_annotation_hash_mismatch",
                    "normalized annotation hash mismatch",
                    sample_id=sample_id,
                )
            if label is not None and actual_normalized_hash != label.get(
                "normalized_annotation_sha256"
            ):
                add_error(
                    "label_normalized_hash_mismatch",
                    "label manifest references another normalized annotation",
                    sample_id=sample_id,
                )
            try:
                annotation = read_json(normalized_path)
            except (OSError, json.JSONDecodeError) as exc:
                add_error(
                    "normalized_annotation_invalid_json",
                    str(exc),
                    sample_id=sample_id,
                )
                annotation = None
            if isinstance(annotation, Mapping):
                if annotation.get("schema_version") != ANNOTATION_SCHEMA:
                    add_error(
                        "normalized_annotation_schema_mismatch",
                        f"expected {ANNOTATION_SCHEMA}",
                        sample_id=sample_id,
                    )
                if annotation.get("annotation_version") != sample.get("annotation_version"):
                    add_error(
                        "normalized_annotation_version_mismatch",
                        "normalized annotation version differs from manifest",
                        sample_id=sample_id,
                    )
                annotation_curves = _coerce_nonnegative_int(
                    annotation.get("curve_count", 0)
                )
                sample_curves = _coerce_nonnegative_int(
                    sample.get("annotation_curve_count", 0)
                )
                annotation_viable = _coerce_nonnegative_int(
                    annotation.get("viable_curve_count", 0)
                )
                if annotation_curves is None or sample_curves is None:
                    add_error(
                        "annotation_curve_count_invalid",
                        "curve_count must be a non-negative integer",
                        sample_id=sample_id,
                    )
                elif annotation_curves != sample_curves:
                    add_error(
                        "normalized_annotation_count_mismatch",
                        "normalized curve_count differs from manifest",
                        sample_id=sample_id,
                    )
                if annotation_curves is not None:
                    curve_total += annotation_curves
                if annotation_viable is None:
                    add_error(
                        "annotation_viable_count_invalid",
                        "viable_curve_count must be a non-negative integer",
                        sample_id=sample_id,
                    )
                else:
                    viable_total += annotation_viable
                if annotation_viable == 0:
                    add_warning(
                        "no_viable_curves",
                        "normalized annotation has no viable curve",
                        sample_id=sample_id,
                    )

        if verify_source_assets:
            image_candidates: list[Path] = []
            raw_image = sample.get("image_path")
            if isinstance(raw_image, str) and Path(raw_image).is_file():
                image_candidates.append(Path(raw_image))
            if relocated_root is not None:
                relocated_image = _safe_relative(relocated_root, sample.get("image_relpath"))
                if relocated_image is not None and relocated_image.is_file():
                    image_candidates.append(relocated_image)
            if not image_candidates:
                add_error(
                    "source_image_missing",
                    "source image cannot be resolved from image_path or data_root",
                    sample_id=sample_id,
                )
            else:
                for image_path in image_candidates:
                    if not _sha_matches(image_path, sample.get("image_sha256")):
                        add_error(
                            "source_image_hash_mismatch",
                            f"source image hash mismatch: {image_path.name}",
                            sample_id=sample_id,
                        )
                if verify_image_quality:
                    try:
                        inspection = inspect_image(image_candidates[0])
                    except OSError as exc:
                        add_error(
                            "source_image_inspection_failed",
                            str(exc),
                            sample_id=sample_id,
                        )
                    else:
                        if not inspection.readable:
                            add_error(
                                "source_image_unreadable",
                                "source image cannot be decoded",
                                sample_id=sample_id,
                            )
                        if inspection.width != sample.get("image_width") or inspection.height != sample.get("image_height"):
                            add_error(
                                "image_dimension_mismatch",
                                "source image dimensions differ from manifest",
                                sample_id=sample_id,
                            )
                        if inspection.quality_level != sample.get("quality_level"):
                            add_error(
                                "image_quality_mismatch",
                                "source image quality level differs from manifest",
                                sample_id=sample_id,
                            )
                        if inspection.perceptual_hash != sample.get("perceptual_hash"):
                            add_error(
                                "image_fingerprint_mismatch",
                                "source image perceptual hash differs from manifest",
                                sample_id=sample_id,
                            )

            annotation_candidates: list[Path] = []
            raw_annotation = sample.get("annotation_path")
            if isinstance(raw_annotation, str) and Path(raw_annotation).is_file():
                annotation_candidates.append(Path(raw_annotation))
            if relocated_root is not None:
                relocated_annotation = _safe_relative(
                    relocated_root,
                    sample.get("source_annotation_relpath"),
                )
                if (
                    relocated_annotation is not None
                    and relocated_annotation.is_file()
                    and relocated_annotation.suffix.lower() == ".json"
                ):
                    annotation_candidates.append(relocated_annotation)
            if not annotation_candidates:
                add_error(
                    "source_annotation_missing",
                    "source annotation cannot be resolved from annotation_path or data_root",
                    sample_id=sample_id,
                )
            else:
                for annotation_path in annotation_candidates:
                    if not _sha_matches(annotation_path, sample.get("annotation_sha256")):
                        add_error(
                            "source_annotation_hash_mismatch",
                            f"source annotation hash mismatch: {annotation_path.name}",
                            sample_id=sample_id,
                        )

        license_record = get_license_record(str(sample.get("source") or ""))
        expected_license = str(license_record.get("license_status") or "unknown")
        if sample.get("license_status") != expected_license:
            add_error(
                "license_status_mismatch",
                "sample license status differs from the local license registry",
                sample_id=sample_id,
            )
        if expected_license == "unknown":
            unknown_license_sources.add(str(sample.get("source") or "unknown"))

    for source in sorted(unknown_license_sources):
        add_warning(
            "license_status_unknown",
            f"license status is unknown for source {source!r}",
        )

    expected_samples = _coerce_nonnegative_int(
        dataset_manifest.get("sample_count")
    )
    if expected_samples != len(samples_by_id):
        add_error(
            "dataset_sample_count_mismatch",
            "dataset manifest sample_count differs from sample manifest",
        )
    expected_curves = _coerce_nonnegative_int(
        dataset_manifest.get("curve_count")
    )
    if expected_curves != curve_total:
        add_error(
            "dataset_curve_count_mismatch",
            "dataset manifest curve_count differs from normalized annotations",
        )
    if dataset_manifest.get("split_counts") != actual_split_counts:
        add_error(
            "dataset_split_counts_mismatch",
            "dataset manifest split counts differ from sample manifest",
        )

    recomputed_duplicates = detect_duplicate_groups(duplicate_rows)
    if recomputed_duplicates != duplicate_report:
        add_error(
            "duplicate_report_mismatch",
            "duplicate_report.json differs from a deterministic recomputation",
        )

    report_path = output / MANIFEST_FILENAMES["report"]
    if not report_path.is_file():
        add_error("dataset_report_missing", "dataset_report.json is missing")
    else:
        try:
            dataset_report = read_json(report_path)
        except (OSError, json.JSONDecodeError) as exc:
            add_warning("dataset_report_invalid", str(exc))
        else:
            if (
                isinstance(dataset_report, Mapping)
                and dataset_report.get("dataset_digest") != expected_digest
            ):
                add_error(
                    "dataset_report_digest_mismatch",
                    "dataset_report.json references another dataset digest",
                )

    checked.update({
        "curves": curve_total,
        "viable_curves": viable_total,
        "quality_levels": dict(sorted(Counter(
            str(sample.get("quality_level") or "unknown")
            for sample in samples_by_id.values()
        ).items())),
        "exact_duplicate_groups": recomputed_duplicates["counts"]["exact_groups"],
        "near_duplicate_groups": recomputed_duplicates["counts"]["near_groups"],
    })
    return finish()
