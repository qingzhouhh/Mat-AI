"""Build an auditable, read-only-source dataset manifest."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any

from matcurvs_patch.data_governance.annotations import normalize_annotation
from matcurvs_patch.data_governance.contracts import (
    DATA_GOVERNANCE_SCHEMA,
    DATA_GOVERNANCE_VERSION,
    LABEL_MANIFEST_SCHEMA,
    MANIFEST_BUILDER_VERSION,
    SAMPLE_MANIFEST_SCHEMA,
    VALID_REVIEW_STATUS,
    json_document_text,
    read_json,
    sha256_bytes,
    sha256_file,
    stable_sha256,
    utc_now_iso,
    write_json,
    write_jsonl,
)
from matcurvs_patch.data_governance.images import (
    detect_duplicate_groups,
    inspect_image,
)
from matcurvs_patch.data_governance.licenses import get_license_record
from matcurvs_patch.data_governance.splitting import (
    build_holdout_lock,
    build_split_manifest,
    plan_group_splits,
    read_holdout_ids,
)


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
MATCURVS_ID_PATTERN = re.compile(
    r"^(?P<paper_id>[A-Za-z0-9][A-Za-z0-9._-]*)_(?P<panel_id>\d+)$"
)

MANIFEST_FILENAMES = {
    "samples": "manifest.jsonl",
    "labels": "label_manifest.jsonl",
    "splits": "split_manifest.json",
    "holdout_lock": "holdout_lock.json",
    "dataset": "dataset_manifest.json",
    "duplicates": "duplicate_report.json",
    "report": "dataset_report.json",
}


class DatasetBuildError(ValueError):
    """Raised when a source cannot be represented without ambiguity."""


def _sanitize_identifier(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "sample"


def _resolve_source_identity(
    source: str,
    source_id: str,
) -> tuple[str, str, str]:
    """Resolve explicit source contracts without inferring label semantics.

    MatCurvs filenames follow ``<paper_id>_<panel_index>``. Other sources use
    the opaque source ID for both paper and base identity until an adapter is
    supplied.
    """
    if source in {"matcurvs_l1", "matcurvs_l2"}:
        match = MATCURVS_ID_PATTERN.fullmatch(source_id)
        if match is None:
            raise DatasetBuildError(
                f"MatCurvs source_id does not follow paper_panel contract: {source_id}"
            )
        paper_id = match.group("paper_id")
        base_id = source_id
        return paper_id, base_id, paper_id
    return source_id, source_id, source_id


def _inventory_source(
    data_root: Path,
) -> tuple[dict[str, Path], dict[str, Path], list[dict[str, Any]]]:
    images_dir = data_root / "images"
    annotations_dir = data_root / "annotations"
    images: dict[str, Path] = {}
    annotations: dict[str, Path] = {}
    rejects: list[dict[str, Any]] = []
    duplicate_image_ids: set[str] = set()
    duplicate_annotation_ids: set[str] = set()

    if images_dir.is_dir():
        for path in sorted(images_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            existing = images.get(path.stem)
            if path.stem in duplicate_image_ids:
                continue
            if existing is not None:
                duplicate_image_ids.add(path.stem)
                rejects.append({
                    "source_id": path.stem,
                    "reason": "multiple_images_for_source_id",
                    "paths": sorted([existing.name, path.name]),
                })
                images.pop(path.stem, None)
                continue
            images[path.stem] = path

    if annotations_dir.is_dir():
        for path in sorted(annotations_dir.glob("*.json")):
            if not path.is_file():
                continue
            existing = annotations.get(path.stem)
            if path.stem in duplicate_annotation_ids:
                continue
            if existing is not None:
                duplicate_annotation_ids.add(path.stem)
                rejects.append({
                    "source_id": path.stem,
                    "reason": "multiple_annotations_for_source_id",
                    "paths": sorted([existing.name, path.name]),
                })
                annotations.pop(path.stem, None)
                continue
            annotations[path.stem] = path

    image_ids = set(images)
    annotation_ids = set(annotations)
    for source_id in sorted(annotation_ids - image_ids):
        rejects.append({
            "source_id": source_id,
            "reason": "missing_image",
            "annotation_relpath": annotations[source_id]
            .relative_to(data_root)
            .as_posix(),
        })
    for source_id in sorted(image_ids - annotation_ids):
        rejects.append({
            "source_id": source_id,
            "reason": "missing_annotation",
            "image_relpath": images[source_id]
            .relative_to(data_root)
            .as_posix(),
        })
    return images, annotations, rejects


def _segments_intersect(
    a1: Sequence[float],
    a2: Sequence[float],
    b1: Sequence[float],
    b2: Sequence[float],
) -> bool:
    def orientation(
        p: Sequence[float],
        q: Sequence[float],
        r: Sequence[float],
    ) -> float:
        return (
            (float(q[0]) - float(p[0])) * (float(r[1]) - float(p[1]))
            - (float(q[1]) - float(p[1])) * (float(r[0]) - float(p[0]))
        )

    def on_segment(
        p: Sequence[float],
        q: Sequence[float],
        r: Sequence[float],
    ) -> bool:
        return (
            min(float(p[0]), float(r[0])) - 1e-9
            <= float(q[0])
            <= max(float(p[0]), float(r[0])) + 1e-9
            and min(float(p[1]), float(r[1])) - 1e-9
            <= float(q[1])
            <= max(float(p[1]), float(r[1])) + 1e-9
        )

    o1 = orientation(a1, a2, b1)
    o2 = orientation(a1, a2, b2)
    o3 = orientation(b1, b2, a1)
    o4 = orientation(b1, b2, a2)
    epsilon = 1e-9
    if ((o1 > epsilon and o2 < -epsilon) or (o1 < -epsilon and o2 > epsilon)):
        if ((o3 > epsilon and o4 < -epsilon) or (o3 < -epsilon and o4 > epsilon)):
            return True
    if abs(o1) <= epsilon and on_segment(a1, b1, a2):
        return True
    if abs(o2) <= epsilon and on_segment(a1, b2, a2):
        return True
    if abs(o3) <= epsilon and on_segment(b1, a1, b2):
        return True
    if abs(o4) <= epsilon and on_segment(b1, a2, b2):
        return True
    return False


def _bboxes_overlap(
    left: Sequence[float] | None,
    right: Sequence[float] | None,
) -> bool:
    if left is None or right is None or len(left) < 4 or len(right) < 4:
        return False
    return not (
        float(left[2]) < float(right[0])
        or float(right[2]) < float(left[0])
        or float(left[3]) < float(right[1])
        or float(right[3]) < float(left[1])
    )


def _has_crossing(curves: Sequence[Mapping[str, Any]]) -> bool:
    for left_index, left in enumerate(curves):
        left_points = left.get("pixel_points")
        if not isinstance(left_points, list) or len(left_points) < 2:
            continue
        for right in curves[left_index + 1 :]:
            if not _bboxes_overlap(left.get("bbox"), right.get("bbox")):
                continue
            right_points = right.get("pixel_points")
            if not isinstance(right_points, list) or len(right_points) < 2:
                continue
            for a1, a2 in zip(left_points, left_points[1:]):
                for b1, b2 in zip(right_points, right_points[1:]):
                    if _segments_intersect(a1, a2, b1, b2):
                        return True
    return False


def derive_difficulty_tags(
    normalized_annotation: Mapping[str, Any],
    *,
    width: int,
    height: int,
) -> list[str]:
    tags = {
        str(tag)
        for tag in normalized_annotation.get("difficulty_tags", [])
        if isinstance(tag, str) and tag
    }
    curves = [
        curve for curve in normalized_annotation.get("curves", [])
        if isinstance(curve, Mapping)
    ]
    styles = {str(curve.get("style") or "solid").lower() for curve in curves}
    if "dashed" in styles:
        tags.add("dashed")
    if "dotted" in styles:
        tags.add("dotted")
    if len(curves) >= 5:
        tags.add("crowded")
    if len(curves) >= 2 and _has_crossing(curves):
        tags.add("crossing")

    colors = [
        tuple(round(float(value), 2) for value in curve["color_bgr"])
        for curve in curves
        if isinstance(curve.get("color_bgr"), list)
        and len(curve["color_bgr"]) == 3
    ]
    if len(colors) != len(set(colors)):
        tags.add("same_color")
    if any(curve.get("occlusion_ranges") for curve in curves):
        tags.add("occluded")
    if any(len(curve.get("visible_index_ranges") or []) > 1 for curve in curves):
        tags.add("broken_curve")

    axis = normalized_annotation.get("axis")
    if isinstance(axis, Mapping):
        if len(axis.get("plot_boxes") or []) > 1 or len(axis.get("plot_axes") or []) > 1:
            tags.add("multi_panel")
        scales = {
            str(axis.get("scale") or "").lower(),
            str(axis.get("x_scale") or "").lower(),
            str(axis.get("y_scale") or "").lower(),
        }
        if any("log" in scale for scale in scales):
            tags.add("log_axis")
    legend_entries = [
        entry
        for entry in normalized_annotation.get("legend") or []
        if isinstance(entry, Mapping)
    ]
    legend_boxes = {
        tuple(entry["legend_box"])
        for entry in legend_entries
        if isinstance(entry.get("legend_box"), list)
        and len(entry["legend_box"]) == 4
    }
    if legend_boxes:
        largest_legend = max(
            sum(
                1
                for entry in legend_entries
                if isinstance(entry.get("legend_box"), list)
                and tuple(entry["legend_box"]) == legend_box
            )
            for legend_box in legend_boxes
        )
        if largest_legend >= 4:
            tags.add("dense_legend")
    elif len(legend_entries) >= 4:
        tags.add("dense_legend")
    if width < 160 or height < 120:
        tags.add("low_resolution")
    if any(
        isinstance(curve.get("bbox"), list)
        and len(curve["bbox"]) >= 4
        and float(curve["bbox"][2]) - float(curve["bbox"][0]) >= 0.5 * width
        for curve in curves
    ):
        tags.add("long_curve")
    return sorted(tags)


def _build_sample_record(
    *,
    data_root: Path,
    output_dir: Path,
    image_path: Path,
    annotation_path: Path,
    source: str,
    source_version: str,
    label_origin: str,
    review_status: str,
    created_at: str,
    group_key: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    source_id = image_path.stem
    sample_id = f"{_sanitize_identifier(source)}__{_sanitize_identifier(source_id)}"
    paper_id, base_id, default_group_id = _resolve_source_identity(source, source_id)
    if group_key == "base_id":
        group_id = base_id
    elif group_key == "source_id":
        group_id = source_id
    else:
        group_id = default_group_id

    inspection = inspect_image(image_path)
    if not inspection.readable:
        raise DatasetBuildError(f"unreadable image: {image_path.name}")
    raw_annotation = read_json(annotation_path)
    if not isinstance(raw_annotation, Mapping):
        raise DatasetBuildError(f"annotation must be an object: {annotation_path.name}")
    normalized = normalize_annotation(
        raw_annotation,
        image_size=(inspection.width, inspection.height),
    )

    annotation_version = str(normalized["annotation_version"])
    normalized_relpath = f"processed/annotations/{sample_id}.json"
    normalized_text = json_document_text(normalized)
    normalized_sha256 = sha256_bytes(normalized_text.encode("utf-8"))
    task_labels = sorted({
        str(label)
        for label in normalized.get("task_labels", [])
        if isinstance(label, str) and label
    })
    difficulty_tags = derive_difficulty_tags(
        normalized,
        width=inspection.width,
        height=inspection.height,
    )
    license_record = get_license_record(source)
    source_annotation_relpath = annotation_path.relative_to(data_root).as_posix()
    image_relpath = image_path.relative_to(data_root).as_posix()
    annotation_sha256 = sha256_file(annotation_path)

    row = {
        "schema_version": SAMPLE_MANIFEST_SCHEMA,
        "sample_id": sample_id,
        "source": source,
        "source_version": source_version,
        "source_id": source_id,
        "paper_id": paper_id,
        "base_id": base_id,
        "group_id": group_id,
        "image_path": str(image_path.resolve()),
        "image_relpath": image_relpath,
        "image_sha256": inspection.image_sha256,
        "perceptual_hash": inspection.perceptual_hash,
        "image_width": inspection.width,
        "image_height": inspection.height,
        "image_quality": inspection.as_dict(),
        "annotation_path": str(annotation_path.resolve()),
        "source_annotation_relpath": source_annotation_relpath,
        "annotation_sha256": annotation_sha256,
        "annotation_version": annotation_version,
        "normalized_annotation_path": normalized_relpath,
        "normalized_annotation_sha256": normalized_sha256,
        "annotation_curve_count": int(normalized.get("curve_count") or 0),
        "annotation_viable_curve_count": int(
            normalized.get("viable_curve_count") or 0
        ),
        "annotation_issues": list(normalized.get("issues") or []),
        "label_origin": label_origin,
        "quality_level": inspection.quality_level,
        "review_status": review_status,
        "license_status": str(license_record.get("license_status") or "unknown"),
        "redistribution_status": str(
            license_record.get("redistribution") or "verification_required"
        ),
        "split": "train",
        "task_labels": task_labels,
        "difficulty_tags": difficulty_tags,
        "tool_versions": {
            "governance": DATA_GOVERNANCE_VERSION,
            "manifest_builder": MANIFEST_BUILDER_VERSION,
            "annotation_converter": annotation_version,
        },
        "created_at": created_at,
    }
    label_row = {
        "schema_version": LABEL_MANIFEST_SCHEMA,
        "sample_id": sample_id,
        "source": source,
        "source_id": source_id,
        "annotation_path": str(annotation_path.resolve()),
        "annotation_relpath": source_annotation_relpath,
        "annotation_sha256": annotation_sha256,
        "annotation_version": annotation_version,
        "normalized_annotation_path": normalized_relpath,
        "normalized_annotation_sha256": normalized_sha256,
        "annotation_schema_version": str(normalized.get("schema_version") or ""),
        "curve_count": int(normalized.get("curve_count") or 0),
        "viable_curve_count": int(normalized.get("viable_curve_count") or 0),
        "label_origin": label_origin,
        "review_status": review_status,
        "license_status": row["license_status"],
        "task_labels": task_labels,
        "difficulty_tags": difficulty_tags,
        "issues": list(normalized.get("issues") or []),
    }
    return row, label_row, normalized_text


def _count_value_counts(
    rows: Iterable[Mapping[str, Any]],
    field: str,
) -> dict[str, int]:
    counts = Counter(str(row.get(field) or "unknown") for row in rows)
    return dict(sorted(counts.items()))


def _count_list_values(
    rows: Iterable[Mapping[str, Any]],
    field: str,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        values = row.get(field)
        if isinstance(values, list):
            counts.update(str(value) for value in values)
    return dict(sorted(counts.items()))


def build_governance_dataset(
    *,
    data_root: str | Path,
    output_dir: str | Path,
    source: str = "matcurvs_l1",
    source_version: str = "v1",
    dataset_version: str = "v1",
    group_key: str = "paper_id",
    hold_file: str | Path | None = None,
    seed: int = 42,
    val_fraction: float = 0.2,
    label_origin: str = "upstream_annotation",
    review_status: str = "pending",
    created_at: str | None = None,
    expand_holdout_groups: bool = True,
) -> dict[str, Any]:
    """Build manifests, normalized labels, groups, and holdout lock.

    Source images and annotations are only read. Normalized annotations and
    governance reports are written under ``output_dir``.
    """
    root = Path(data_root).resolve()
    output = Path(output_dir).resolve()
    hold_path = Path(hold_file).resolve() if hold_file is not None else None
    if not root.is_dir():
        raise DatasetBuildError(f"data root does not exist: {root}")
    if review_status not in VALID_REVIEW_STATUS:
        raise DatasetBuildError(f"invalid review_status: {review_status}")
    if not label_origin.strip():
        raise DatasetBuildError("label_origin must not be empty")
    if hold_path is not None and not hold_path.is_file():
        raise DatasetBuildError(f"holdout file does not exist: {hold_path}")
    timestamp = created_at or utc_now_iso()

    images, annotations, rejects = _inventory_source(root)
    matched_ids = sorted(set(images) & set(annotations))
    if len(rejects) and not matched_ids:
        raise DatasetBuildError("no valid image/annotation pairs were found")

    rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    normalized_documents: dict[str, str] = {}
    for source_id in matched_ids:
        try:
            row, label_row, normalized_text = _build_sample_record(
                data_root=root,
                output_dir=output,
                image_path=images[source_id],
                annotation_path=annotations[source_id],
                source=source,
                source_version=source_version,
                label_origin=label_origin,
                review_status=review_status,
                created_at=timestamp,
                group_key=group_key,
            )
        except (DatasetBuildError, OSError, ValueError, json.JSONDecodeError) as exc:
            rejects.append({
                "source_id": source_id,
                "reason": "sample_ingestion_failed",
                "detail": str(exc),
            })
            continue
        rows.append(row)
        label_rows.append(label_row)
        normalized_documents[str(row["normalized_annotation_path"])] = normalized_text

    if not rows:
        raise DatasetBuildError("no readable samples were produced")
    duplicate_sample_ids = [
        sample_id
        for sample_id, count in Counter(row["sample_id"] for row in rows).items()
        if count > 1
    ]
    if duplicate_sample_ids:
        raise DatasetBuildError(
            "sample_id collision after sanitization: "
            + ", ".join(sorted(duplicate_sample_ids))
        )

    holdout_ids, holdout_sha256 = read_holdout_ids(hold_path)
    assigned_rows, split_plan = plan_group_splits(
        rows,
        holdout_ids=holdout_ids,
        seed=seed,
        val_fraction=val_fraction,
        group_key=group_key,
        expand_holdout_groups=expand_holdout_groups,
    )
    rows_by_id = {row["sample_id"]: row for row in assigned_rows}
    label_rows_by_id = {row["sample_id"]: row for row in label_rows}
    ordered_rows = [rows_by_id[sample_id] for sample_id in sorted(rows_by_id)]
    ordered_labels = [
        label_rows_by_id[row["sample_id"]] for row in ordered_rows
    ]

    output.mkdir(parents=True, exist_ok=True)
    for relpath, text in normalized_documents.items():
        destination = output / relpath
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")

    sample_manifest_path = output / MANIFEST_FILENAMES["samples"]
    label_manifest_path = output / MANIFEST_FILENAMES["labels"]
    write_jsonl(sample_manifest_path, ordered_rows)
    write_jsonl(label_manifest_path, ordered_labels)
    sample_manifest_sha256 = sha256_file(sample_manifest_path)
    label_manifest_sha256 = sha256_file(label_manifest_path)

    split_manifest = build_split_manifest(
        split_plan,
        dataset_version=dataset_version,
        sample_manifest_sha256=sample_manifest_sha256,
        label_manifest_sha256=label_manifest_sha256,
        holdout_source=str(hold_path) if hold_path is not None else None,
        holdout_source_sha256=holdout_sha256,
    )
    split_manifest_path = output / MANIFEST_FILENAMES["splits"]
    write_json(split_manifest_path, split_manifest)
    split_manifest_sha256 = sha256_file(split_manifest_path)

    holdout_lock = build_holdout_lock(
        split_manifest,
        split_manifest_sha256=split_manifest_sha256,
    )
    holdout_lock_path = output / MANIFEST_FILENAMES["holdout_lock"]
    write_json(holdout_lock_path, holdout_lock)
    holdout_lock_sha256 = sha256_file(holdout_lock_path)

    duplicate_report = detect_duplicate_groups(ordered_rows)
    duplicate_report_path = output / MANIFEST_FILENAMES["duplicates"]
    write_json(duplicate_report_path, duplicate_report)
    duplicate_report_sha256 = sha256_file(duplicate_report_path)

    license_sources = [str(get_license_record(source)["source"])]
    publication_eligible = not any(
        bool(row.get("redistribution_status") in {
            "review_required",
            "verification_required",
        })
        for row in ordered_rows
    )
    dataset_core = {
        "schema_version": DATA_GOVERNANCE_SCHEMA,
        "dataset_version": dataset_version,
        "source": source,
        "source_version": source_version,
        "created_at": timestamp,
        "sample_count": len(ordered_rows),
        "curve_count": sum(
            int(row["annotation_curve_count"]) for row in ordered_rows
        ),
        "split_counts": split_manifest["sample_counts"],
        "holdout_locked": bool(split_manifest["sample_ids_by_split"]["holdout"]),
        "holdout_group_count": len(split_manifest["group_ids_by_split"]["holdout"]),
        "manifest_files": {
            name: MANIFEST_FILENAMES[name]
            for name in ("samples", "labels", "splits", "holdout_lock", "duplicates")
        },
        "manifest_sha256": {
            "samples": sample_manifest_sha256,
            "labels": label_manifest_sha256,
            "splits": split_manifest_sha256,
            "holdout_lock": holdout_lock_sha256,
            "duplicates": duplicate_report_sha256,
        },
        "holdout_lock_digest": holdout_lock["lock_digest"],
        "license_sources": license_sources,
        "publication_eligible": publication_eligible,
        "governance_version": DATA_GOVERNANCE_VERSION,
        "builder_version": MANIFEST_BUILDER_VERSION,
    }
    dataset_manifest = dict(dataset_core)
    dataset_manifest["dataset_digest"] = stable_sha256(dataset_core)
    dataset_manifest_path = output / MANIFEST_FILENAMES["dataset"]
    write_json(dataset_manifest_path, dataset_manifest)

    issues_by_code: Counter[str] = Counter()
    for row in ordered_rows:
        for issue in row.get("annotation_issues") or []:
            code = str(issue).split(":", 1)[-1]
            issues_by_code[code] += 1
    report = {
        "schema_version": DATA_GOVERNANCE_SCHEMA,
        "dataset_digest": dataset_manifest["dataset_digest"],
        "counts": {
            "samples": len(ordered_rows),
            "curves": dataset_core["curve_count"],
            "viable_curves": sum(
                int(row["annotation_viable_curve_count"]) for row in ordered_rows
            ),
            "papers": len({row["paper_id"] for row in ordered_rows}),
            "base_images": len({row["base_id"] for row in ordered_rows}),
            "rejects": len(rejects),
            "exact_duplicate_groups": duplicate_report["counts"]["exact_groups"],
            "near_duplicate_groups": duplicate_report["counts"]["near_groups"],
        },
        "splits": {
            "sample_counts": split_manifest["sample_counts"],
            "group_counts": split_manifest["group_counts"],
            "curve_counts": split_manifest["curve_counts_by_split"],
            "group_key": group_key,
            "holdout_group_expansion": split_plan["holdout_group_expansion"],
            "holdout_locked": bool(split_manifest["sample_ids_by_split"]["holdout"]),
        },
        "quality": _count_value_counts(ordered_rows, "quality_level"),
        "review_status": _count_value_counts(ordered_rows, "review_status"),
        "label_origin": _count_value_counts(ordered_rows, "label_origin"),
        "license_status": _count_value_counts(ordered_rows, "license_status"),
        "task_labels": _count_list_values(ordered_rows, "task_labels"),
        "difficulty_tags": _count_list_values(ordered_rows, "difficulty_tags"),
        "annotation_issues": dict(sorted(issues_by_code.items())),
        "rejects": sorted(
            rejects,
            key=lambda item: (str(item.get("source_id") or ""), str(item.get("reason") or "")),
        ),
        "publication_eligible": publication_eligible,
        "files": {
            **MANIFEST_FILENAMES,
            "normalized_annotations": "processed/annotations/",
        },
    }
    write_json(output / MANIFEST_FILENAMES["report"], report)
    return {
        "ok": True,
        "output_dir": str(output),
        "dataset_digest": dataset_manifest["dataset_digest"],
        "sample_count": len(ordered_rows),
        "split_counts": split_manifest["sample_counts"],
        "duplicate_counts": duplicate_report["counts"],
        "reject_count": len(rejects),
        "publication_eligible": publication_eligible,
        "files": dict(MANIFEST_FILENAMES),
    }
