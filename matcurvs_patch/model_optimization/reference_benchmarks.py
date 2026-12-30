"""WP9.2 independent reference benchmarks with explicit evidence ceilings.

This module builds three deliberately non-interchangeable benchmark layers:

* Synthetic Ground Truth: labels come from the deterministic chart generator.
* External Reference: licensed numeric records support agreement only.
* Real-world Consistency: paper images require explicit per-image rights.

It never promotes a prediction or pseudo label into truth, never reuses the
historical Round 2 holdout, and never marks a benchmark as a formal G7 pass.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from typing import Any
import zipfile

import cv2
import numpy as np

from matcurvs_patch.data_governance.contracts import (
    SYNTHETIC_GENERATOR_VERSION,
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.data_governance.external_data_audit import iter_json_array_objects
from matcurvs_patch.data_governance.synthetic import (
    _render_chart,
    _sample_seed,
    _scenario_config,
)
from matcurvs_patch.model_optimization.scientific_validation import (
    numeric_recovery_metrics,
    panel_detection_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_ID = "wp9-independent-reference-v1"
BENCHMARK_VERSION = "1.0.0"
BENCHMARK_SCHEMA = "mat-ai/wp9-reference-benchmark-manifest/v1"
FREEZE_SCHEMA = "mat-ai/wp9-benchmark-freeze/v1"
SYNTHETIC_MANIFEST_SCHEMA = "mat-ai/wp9-synthetic-reference-manifest/v1"
EXTERNAL_MANIFEST_SCHEMA = "mat-ai/wp9-external-reference-manifest/v1"
REAL_WORLD_MANIFEST_SCHEMA = "mat-ai/wp9-real-world-consistency-manifest/v1"
SPLIT_MANIFEST_SCHEMA = "mat-ai/wp9-reference-split-manifest/v1"

DEFAULT_BENCHMARK_REL = Path("data/benchmarks") / BENCHMARK_ID
SPEC_REL = Path("configs/scientific_validation/independent_reference_benchmark.v1.json")
METRICS_REL = Path("configs/scientific_validation/reference_benchmark_metrics.v1.json")
SYNTHETIC_SAMPLE_SCHEMA_REL = Path(
    "configs/scientific_validation/reference_synthetic_sample.schema.v1.json"
)
EXTERNAL_SOURCE_SCHEMA_REL = Path(
    "configs/scientific_validation/reference_external_source.schema.v1.json"
)
CONSISTENCY_SAMPLE_SCHEMA_REL = Path(
    "configs/scientific_validation/reference_consistency_sample.schema.v1.json"
)
HUMAN_GOLD_PATHS = (
    "configs/scientific_validation/annotation_protocol.v1.json",
    "configs/scientific_validation/gold_dataset.v1.json",
    "configs/scientific_validation/metrics.v1.json",
    "configs/scientific_validation/tool_quality.schema.v1.json",
    "configs/scientific_validation/independent_reference_benchmark.v1.json",
    "configs/scientific_validation/reference_benchmark_metrics.v1.json",
    "configs/scientific_validation/reference_synthetic_sample.schema.v1.json",
    "configs/scientific_validation/reference_external_source.schema.v1.json",
    "configs/scientific_validation/reference_consistency_sample.schema.v1.json",
    "matcurvs_patch/model_optimization/reference_benchmarks.py",
    "matcurvs_patch/model_optimization/scientific_validation.py",
)


# Scenario families are assigned to exactly one split.  Scenario AND parameter
# family therefore cannot cross train/validation/test boundaries.
SYNTHETIC_SCENARIO_SPECS: tuple[dict[str, str], ...] = (
    {"scenario": "single_curve_linear", "family": "single_curve", "split": "train"},
    {"scenario": "multi_curve_linear", "family": "multi_curve", "split": "train"},
    {"scenario": "same_color_crossing", "family": "overlap_crossing", "split": "train"},
    {"scenario": "close_parallel_curves", "family": "overlap_crossing", "split": "train"},
    {"scenario": "semi_transparent_overlap", "family": "overlap_crossing", "split": "train"},
    {"scenario": "dashed_multicolor", "family": "style_and_scale", "split": "train"},
    {"scenario": "dotted_log_axis", "family": "style_and_scale", "split": "train"},
    {"scenario": "dark_background_thick_lines", "family": "appearance", "split": "train"},
    {"scenario": "low_resolution", "family": "appearance", "split": "train"},
    {"scenario": "long_occlusion", "family": "occlusion_breaks", "split": "validation"},
    {"scenario": "short_breaks", "family": "occlusion_breaks", "split": "validation"},
    {"scenario": "dense_legend", "family": "dense_legend_noise", "split": "validation"},
    {"scenario": "noisy_crowded", "family": "dense_legend_noise", "split": "validation"},
    {"scenario": "multi_panel", "family": "multi_panel_layout", "split": "test"},
    {"scenario": "anomalous_chart", "family": "malformed_chart", "split": "test"},
)

REFERENCE_SYNTHETIC_VARIANTS_PER_SCENARIO = 3
REFERENCE_SYNTHETIC_ROOT_SEED = 20_261_229
REFERENCE_SYNTHETIC_MIN_SCENARIOS = 15
REFERENCE_SYNTHETIC_MIN_SAMPLES = 45
REFERENCE_EXTERNAL_MIN_RECORDS = 24

STARRYDATA_CURVES_REL = Path(
    "data/external/staging/stage9_2_2/starrydata2/data-20261224/"
    "BatteryMaterials/BatteryMaterials_curves.csv.gz"
)
STARRYDATA_MANIFEST_REL = Path(
    "data/external/staging/stage9_2_2/starrydata2/data-20261224/"
    "BatteryMaterials/staging_manifest.json"
)
JARVIS_ARCHIVE_REL = Path(
    "data/external/raw/jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip"
)
MP_AUDIT_REL = Path("data/reports/stage9_2_3/materials_project_audit_report.json")
JARVIS_AUDIT_REL = Path("data/reports/stage9_2_3/jarvis_audit_report.json")
EXTERNAL_REGISTRY_REL = Path(
    "data/external/registry/stage9_2_3_external_dataset_registry.json"
)

EXTERNAL_FORBIDDEN_CLAIMS = sorted({
    "human_gold_accuracy",
    "image_mask_accuracy",
    "pixel_instance_accuracy",
    "legend_binding_accuracy_from_csv",
    "real_paper_generalization",
    "production_ready_accuracy",
})


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _root(value: str | Path | None) -> Path:
    return Path(value).expanduser().resolve() if value else PROJECT_ROOT


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _file_record(root: Path, relative: str | Path) -> dict[str, Any]:
    path = root / relative
    return {
        "path": _rel(path, root),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def _dir_counts(root: Path, relative: str) -> dict[str, Any]:
    directory = root / relative
    counts: Counter[str] = Counter()
    total = 0
    if directory.is_dir():
        for item in directory.rglob("*"):
            if not item.is_file():
                continue
            total += 1
            counts[item.suffix.lower() or "<no_suffix>"] += 1
    return {
        "path": relative,
        "exists": directory.is_dir(),
        "files": total,
        "by_extension": dict(sorted(counts.items())),
    }


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _float_list(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) < 2:
        return None
    output: list[float] = []
    for item in value:
        if not _finite(item):
            return None
        output.append(float(item))
    return output


def _binary_mask_pixels(path: Path) -> int | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return int((image > 0).sum())


def _load_contracts(root: Path) -> dict[str, Any]:
    payloads: dict[str, Any] = {}
    for key, relative in (
        ("spec", SPEC_REL),
        ("metrics", METRICS_REL),
        ("synthetic_sample_schema", SYNTHETIC_SAMPLE_SCHEMA_REL),
        ("external_source_schema", EXTERNAL_SOURCE_SCHEMA_REL),
        ("consistency_sample_schema", CONSISTENCY_SAMPLE_SCHEMA_REL),
    ):
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing WP9.2 contract: {relative}")
        payloads[key] = read_json(path)
    return payloads


def _validate_synthetic_structure(benchmark_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    samples: list[dict[str, Any]] = []
    sample_dir = benchmark_root / "synthetic" / "samples"
    for path in sorted(sample_dir.rglob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}:unreadable:{type(exc).__name__}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{path.name}:not_object")
            continue
        samples.append(record)
        required = (
            "sample_id", "generator_version", "random_seed", "image_hash",
            "curve_count", "instance_masks", "centerlines", "xy_pixel_coordinates",
            "axis_calibration_ground_truth", "legend_to_curve_mapping",
            "generation_parameters", "split", "applicability_scope",
            "historical_holdout_reused",
        )
        for field in required:
            if field not in record or record.get(field) in (None, "", {}):
                errors.append(f"{path.name}:missing:{field}")
        if not isinstance(record.get("legend_to_curve_mapping"), list):
            errors.append(f"{path.name}:legend_to_curve_mapping_not_list")
        if record.get("historical_holdout_reused") is not False:
            errors.append(f"{path.name}:historical_holdout_reused_not_false")
        image_path = benchmark_root / str(record.get("image_path") or "")
        if not image_path.is_file():
            errors.append(f"{path.name}:image_missing")
        elif sha256_file(image_path) != record.get("image_hash"):
            errors.append(f"{path.name}:image_hash_mismatch")
        if len(record.get("instance_masks") or []) != int(record.get("curve_count") or 0):
            errors.append(f"{path.name}:instance_mask_count_mismatch")
        if len(record.get("centerlines") or []) != int(record.get("curve_count") or 0):
            errors.append(f"{path.name}:centerline_count_mismatch")
        for mask in record.get("instance_masks") or []:
            mask_path = benchmark_root / str(mask.get("path") or "")
            if not mask_path.is_file():
                errors.append(f"{path.name}:mask_missing:{mask.get('curve_id')}")
            elif sha256_file(mask_path) != mask.get("sha256"):
                errors.append(f"{path.name}:mask_hash_mismatch:{mask.get('curve_id')}")

    scenario_to_splits: dict[str, set[str]] = defaultdict(set)
    family_to_splits: dict[str, set[str]] = defaultdict(set)
    parameter_to_splits: dict[str, set[str]] = defaultdict(set)
    for record in samples:
        split = str(record.get("split") or "")
        scenario_to_splits[str(record.get("scenario") or "")].add(split)
        family_to_splits[str(record.get("scenario_family") or "")].add(split)
        parameter_to_splits[str(record.get("parameter_family") or "")].add(split)
    for label, mapping in (
        ("scenario", scenario_to_splits),
        ("scenario_family", family_to_splits),
        ("parameter_family", parameter_to_splits),
    ):
        for value, splits in mapping.items():
            if len(splits) > 1:
                errors.append(f"{label}_crosses_splits:{value}:{sorted(splits)}")
    return {
        "ok": not errors,
        "errors": errors,
        "sample_count": len(samples),
        "scenario_count": len(scenario_to_splits),
        "scenario_family_count": len(family_to_splits),
        "parameter_family_count": len(parameter_to_splits),
        "scenario_to_splits": {key: sorted(value) for key, value in sorted(scenario_to_splits.items())},
        "scenario_family_to_splits": {key: sorted(value) for key, value in sorted(family_to_splits.items())},
    }


def _build_synthetic_layer(
    benchmark_root: Path,
    *,
    variants_per_scenario: int,
    root_seed: int,
) -> dict[str, Any]:
    synthetic_root = benchmark_root / "synthetic"
    synthetic_root.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    split_offsets = {"train": 0, "validation": 100_000, "test": 200_000}
    scenario_index = {
        spec["scenario"]: index for index, spec in enumerate(SYNTHETIC_SCENARIO_SPECS)
    }
    for spec in SYNTHETIC_SCENARIO_SPECS:
        scenario = spec["scenario"]
        family = spec["family"]
        split = spec["split"]
        for variant in range(1, variants_per_scenario + 1):
            sample_id = f"ref_syn_{split}_{scenario}_v{variant:02d}"
            parameter_family = f"{scenario}__parameter_set_v{variant:02d}"
            generation_seed = (
                int(root_seed)
                + split_offsets[split]
                + scenario_index[scenario] * 100
                + variant
            )
            rng = random.Random(_sample_seed(generation_seed, sample_id))
            config = _scenario_config(
                scenario,
                rng,
                width_override=None,
                height_override=None,
            )
            row, stats = _render_chart(
                sample_index=len(samples),
                sample_id=sample_id,
                shard_id=split,
                config=config,
                output_dir=synthetic_root,
                rng=rng,
                generation_seed=generation_seed,
            )
            annotation_path = synthetic_root / row["annotation_path"]
            annotation = read_json(annotation_path)
            image_path = synthetic_root / row["image_path"]
            curves = list(annotation.get("curves") or [])
            instance_masks: list[dict[str, Any]] = []
            centerlines: list[dict[str, Any]] = []
            xy_points: list[dict[str, Any]] = []
            for curve in curves:
                mask_rel = "synthetic/" + str(curve["mask_path"])
                center_rel = "synthetic/" + str(curve["centerline_path"])
                mask_path = benchmark_root / mask_rel
                center_path = benchmark_root / center_rel
                instance_masks.append({
                    "curve_id": curve["curve_id"],
                    "panel_id": curve.get("panel_id"),
                    "path": mask_rel,
                    "sha256": sha256_file(mask_path),
                    "bytes": mask_path.stat().st_size,
                    "pixel_count": _binary_mask_pixels(mask_path),
                })
                centerlines.append({
                    "curve_id": curve["curve_id"],
                    "panel_id": curve.get("panel_id"),
                    "path": center_rel,
                    "sha256": sha256_file(center_path),
                    "bytes": center_path.stat().st_size,
                    "pixel_count": _binary_mask_pixels(center_path),
                })
                xy_points.append({
                    "curve_id": curve["curve_id"],
                    "panel_id": curve.get("panel_id"),
                    "pixel_points": curve.get("pixel_points") or [],
                    "real_points": curve.get("real_points") or [],
                    "x_real_y_pixel_points": curve.get("x_real_y_pixel_points") or [],
                })

            axis = annotation.get("axis") or {}
            plot_axes = axis.get("plot_axes") if isinstance(axis.get("plot_axes"), list) else []
            if not plot_axes and axis.get("plot_boxes"):
                plot_axes = [{
                    "panel_id": f"panel_{index + 1}",
                    "box": box,
                } for index, box in enumerate(axis.get("plot_boxes") or [])]
            axis_ground_truth = []
            for item in plot_axes:
                if not isinstance(item, Mapping):
                    continue
                axis_ground_truth.append({
                    "panel_id": item.get("panel_id"),
                    "box": item.get("box"),
                    "x_axis_line": item.get("x_axis_line"),
                    "y_axis_line": item.get("y_axis_line"),
                    "x_ticks": item.get("x_ticks") or [],
                    "y_ticks": item.get("y_ticks") or [],
                    "x_range": item.get("x_range") or axis.get("axis_range"),
                    "y_range": item.get("y_range") or axis.get("axis_range"),
                    "x_scale": item.get("x_scale") or axis.get("x_scale"),
                    "y_scale": item.get("y_scale") or axis.get("y_scale"),
                    "mapping_ready": bool(axis.get("mapping_ready")),
                })
            generation_parameters = {
                **(annotation.get("generation_params") or {}),
                "benchmark_root_seed": int(root_seed),
                "scenario_family": family,
                "parameter_family": parameter_family,
                "scene_variant": int(variant),
                "config": config,
            }
            sample = {
                "schema_version": "mat-ai/wp9-synthetic-reference-sample/v1",
                "sample_id": sample_id,
                "benchmark_version": BENCHMARK_VERSION,
                "scenario": scenario,
                "scenario_family": family,
                "parameter_family": parameter_family,
                "split": split,
                "applicability_scope": (
                    f"deterministic_generator_domain:{family}:{scenario}"
                ),
                "generator_version": SYNTHETIC_GENERATOR_VERSION,
                "random_seed": int(annotation["generation_params"]["sample_seed"]),
                "image_path": "synthetic/" + row["image_path"],
                "image_hash": row["image_sha256"],
                "image_size": [int(row["image_width"]), int(row["image_height"])],
                "curve_count": int(row["curve_count"]),
                "instance_masks": instance_masks,
                "centerlines": centerlines,
                "xy_pixel_coordinates": xy_points,
                "axis_calibration_ground_truth": axis_ground_truth,
                "legend_to_curve_mapping": annotation.get("legend") or [],
                "generation_parameters": generation_parameters,
                "annotation_path": "synthetic/" + row["annotation_path"],
                "annotation_sha256": row["annotation_sha256"],
                "difficulty_tags": annotation.get("difficulty_tags") or [],
                "label_origin": "generator_truth",
                "historical_holdout_reused": False,
            }
            sample_path = synthetic_root / "samples" / split / f"{sample_id}.json"
            write_json(sample_path, sample)
            samples.append(sample)
            manifest_rows.append({
                "sample_id": sample_id,
                "scenario": scenario,
                "scenario_family": family,
                "parameter_family": parameter_family,
                "split": split,
                "sample_path": _rel(sample_path, benchmark_root),
                "sample_sha256": sha256_file(sample_path),
                "image_path": sample["image_path"],
                "image_hash": sample["image_hash"],
                "curve_count": sample["curve_count"],
                "difficulty_tags": sample["difficulty_tags"],
                "validation_stats": stats,
                "historical_holdout_reused": False,
            })

    scenario_to_split = {
        spec["scenario"]: spec["split"] for spec in SYNTHETIC_SCENARIO_SPECS
    }
    family_to_split = {
        spec["family"]: spec["split"] for spec in SYNTHETIC_SCENARIO_SPECS
    }
    parameter_to_split = {
        sample["parameter_family"]: sample["split"] for sample in samples
    }
    split_counts = Counter(sample["split"] for sample in samples)
    scenario_counts = Counter(sample["scenario"] for sample in samples)
    family_counts = Counter(sample["scenario_family"] for sample in samples)
    structure = _validate_synthetic_structure(benchmark_root)
    manifest = {
        "schema_version": SYNTHETIC_MANIFEST_SCHEMA,
        "benchmark_id": "wp9-synthetic-ground-truth-v1",
        "benchmark_version": BENCHMARK_VERSION,
        "truth_origin": "generator_truth",
        "status": "frozen" if structure["ok"] else "validation_failed",
        "generator_version": SYNTHETIC_GENERATOR_VERSION,
        "root_seed": int(root_seed),
        "variants_per_scenario": int(variants_per_scenario),
        "sample_count": len(samples),
        "curve_count": sum(sample["curve_count"] for sample in samples),
        "scenario_count": len(scenario_counts),
        "scenario_family_count": len(family_counts),
        "split_counts": dict(sorted(split_counts.items())),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "scenario_family_counts": dict(sorted(family_counts.items())),
        "scenario_to_split": scenario_to_split,
        "scenario_family_to_split": family_to_split,
        "parameter_family_to_split": parameter_to_split,
        "samples": manifest_rows,
        "validation": structure,
        "acceptance_thresholds": {
            "minimum_samples": REFERENCE_SYNTHETIC_MIN_SAMPLES,
            "minimum_scenarios": REFERENCE_SYNTHETIC_MIN_SCENARIOS,
            "required_splits": ["train", "validation", "test"],
            "cross_split_scenario_leakage": 0,
            "cross_split_family_leakage": 0,
        },
        "claims": {
            "allowed": ["synthetic_reference_accuracy", "relative_regression_measurement_on_frozen_generator"],
            "forbidden": ["human_gold_accuracy", "real_paper_generalization", "production_ready_accuracy"],
        },
        "historical_holdout_reused": False,
    }
    write_json(synthetic_root / "manifest.json", manifest)
    return manifest


def _sha_matches(path: Path, expected: str) -> bool:
    return path.is_file() and sha256_file(path) == str(expected)


def _select_starrydata_references(
    root: Path,
    *,
    limit: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = root / STARRYDATA_CURVES_REL
    manifest_path = root / STARRYDATA_MANIFEST_REL
    if not source.is_file() or not manifest_path.is_file():
        return [], {"status": "unavailable", "reason": "local_staging_file_missing"}
    staging = read_json(manifest_path)
    expected = (
        staging.get("derived_files", {}).get("curves", {}).get("sha256")
    )
    actual = sha256_file(source)
    if not expected or expected != actual:
        return [], {
            "status": "blocked_integrity",
            "expected_sha256": expected,
            "actual_sha256": actual,
        }
    records: list[dict[str, Any]] = []
    seen_dois: set[str] = set()
    seen_identities: set[tuple[str, str, str]] = set()
    scanned_rows = 0
    with gzip.open(source, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            scanned_rows += 1
            if len(records) >= limit:
                break
            sid = str(row.get("SID") or "").strip()
            doi = str(row.get("DOI") or "").strip()
            sample_id = str(row.get("sample_id") or "").strip()
            figure_id = str(row.get("figure_id") or "").strip()
            identity = (sid, sample_id, figure_id)
            if not sid or not doi or not sample_id or not figure_id:
                continue
            if identity in seen_identities or doi in seen_dois:
                continue
            try:
                x_values = [float(item) for item in json.loads(row.get("x") or "[]")]
                y_values = [float(item) for item in json.loads(row.get("y") or "[]")]
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if (
                len(x_values) != len(y_values)
                or len(x_values) < 8
                or len(x_values) > 256
                or not all(math.isfinite(item) for item in x_values + y_values)
            ):
                continue
            seen_identities.add(identity)
            seen_dois.add(doi)
            records.append({
                "schema_version": "mat-ai/wp9-external-numeric-reference/v1",
                "reference_id": f"starrydata2_curve_{len(records) + 1:04d}",
                "dataset_id": "starrydata2",
                "reference_kind": "numeric_curve",
                "source_file": STARRYDATA_CURVES_REL.as_posix(),
                "source_file_sha256": actual,
                "source_row_number": scanned_rows,
                "source_identity": {
                    "SID": sid,
                    "DOI": doi,
                    "sample_id": sample_id,
                    "figure_id": figure_id,
                },
                "citation": {
                    "doi": doi,
                    "dataset_paper_doi": staging.get("citations", {}).get("dataset_paper_doi"),
                    "staging_manifest": STARRYDATA_MANIFEST_REL.as_posix(),
                },
                "composition": row.get("composition"),
                "figure_name": row.get("figure_name"),
                "property_x": row.get("prop_x"),
                "property_y": row.get("prop_y"),
                "unit_x": row.get("unit_x"),
                "unit_y": row.get("unit_y"),
                "x_values": x_values,
                "y_values": y_values,
                "point_count": len(x_values),
                "allowed_claims": ["numeric_point_agreement", "unit_metadata_consistency"],
                "forbidden_claims": list(EXTERNAL_FORBIDDEN_CLAIMS),
                "pixel_truth_allowed": False,
                "image_mask_truth_allowed": False,
                "legend_binding_truth_allowed": False,
                "derived_reference_subset": True,
                "raw_source_copy": False,
                "historical_holdout_reused": False,
            })
    return records, {
        "status": "selected" if records else "blocked_no_valid_records",
        "source_sha256": actual,
        "staging_manifest_sha256": sha256_file(manifest_path),
        "scanned_rows": scanned_rows,
        "selected_records": len(records),
        "selection_policy": (
            "deterministic first unique DOI rows with 8-256 finite paired points; "
            "bounded derived numeric subset; no source images or annotations"
        ),
    }


def _select_jarvis_references(
    root: Path,
    *,
    limit: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    archive = root / JARVIS_ARCHIVE_REL
    if not archive.is_file():
        return [], {"status": "unavailable", "reason": "local_archive_missing"}
    archive_sha256 = sha256_file(archive)
    records: list[dict[str, Any]] = []
    member_name = ""
    scanned = 0
    with zipfile.ZipFile(archive) as bundle:
        names = [name for name in bundle.namelist() if name.endswith(".json")]
        if not names:
            return [], {"status": "blocked_no_json_member", "archive_sha256": archive_sha256}
        member_name = names[0]
        with bundle.open(member_name) as handle:
            for source in iter_json_array_objects(handle):
                scanned += 1
                if len(records) >= limit:
                    break
                jid = str(source.get("jid") or "").strip()
                formula = str(source.get("formula") or "").strip()
                values = {
                    "formation_energy_peratom": source.get("formation_energy_peratom"),
                    "optb88vdw_bandgap": source.get("optb88vdw_bandgap"),
                    "density": source.get("density"),
                }
                if not jid or not formula or not all(_finite(value) for value in values.values()):
                    continue
                records.append({
                    "schema_version": "mat-ai/wp9-external-numeric-reference/v1",
                    "reference_id": f"jarvis_property_{len(records) + 1:04d}",
                    "dataset_id": "jarvis",
                    "reference_kind": "numeric_property",
                    "source_file": JARVIS_ARCHIVE_REL.as_posix(),
                    "source_file_sha256": archive_sha256,
                    "archive_member": member_name,
                    "source_row_number": scanned,
                    "jid": jid,
                    "formula": formula,
                    "values": {key: float(value) for key, value in values.items()},
                    "units": {
                        "formation_energy_peratom": "eV/atom",
                        "optb88vdw_bandgap": "eV",
                        "density": "g/cm^3",
                    },
                    "excluded_fields": {
                        "ehull": "not included because unit semantics remain pending_review"
                    },
                    "citation": {
                        "dataset": "JARVIS-DFT 3D",
                        "figshare_doi": "10.6084/m9.figshare.6815699",
                        "reviewed_file": member_name,
                    },
                    "allowed_claims": ["numeric_property_agreement"],
                    "forbidden_claims": list(EXTERNAL_FORBIDDEN_CLAIMS),
                    "pixel_truth_allowed": False,
                    "image_mask_truth_allowed": False,
                    "legend_binding_truth_allowed": False,
                    "derived_reference_subset": True,
                    "raw_source_copy": False,
                    "historical_holdout_reused": False,
                })
    return records, {
        "status": "selected" if records else "blocked_no_valid_records",
        "archive_sha256": archive_sha256,
        "archive_member": member_name,
        "scanned_rows": scanned,
        "selected_records": len(records),
        "selection_policy": (
            "deterministic streamed selection with numeric formation energy, "
            "OptB88vdW band gap and density; ehull excluded"
        ),
    }


def _external_source_record(
    *,
    dataset_id: str,
    source_url: str,
    version: str,
    license_value: str,
    license_status: str,
    evaluation_allowed: str,
    redistribution: str,
    image_rights: str,
    has_original_images: bool,
    has_independent_human_labels: bool,
    local_files: list[dict[str, Any]],
    reference_records: list[str],
    allowed_claims: list[str],
    admission_status: str,
    notes: str,
    registry_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    registry_record = registry_record or {}
    evidence = []
    for item in registry_record.get("review_evidence") or []:
        if not isinstance(item, Mapping):
            continue
        evidence.append({
            "evidence_id": item.get("evidence_id"),
            "source_type": item.get("source_type"),
            "url": item.get("url"),
            "http_status": item.get("http_status"),
            "retrieved_at": item.get("retrieved_at"),
            "supports": item.get("supports") or [],
        })
    internal_use = {
        "materials_project": "pending_review",
        "jarvis": "allowed_with_conditions",
        "starrydata2": "allowed_with_conditions",
    }.get(dataset_id, "pending_review")
    return {
        "schema_version": "mat-ai/wp9-external-reference-source/v1",
        "dataset_id": dataset_id,
        "source_url": source_url,
        "version": version,
        "license": license_value,
        "license_status": license_status,
        "evaluation_allowed": evaluation_allowed,
        "training_allowed": registry_record.get("training_allowed"),
        "internal_use_allowed": internal_use,
        "download_allowed": registry_record.get("download_allowed"),
        "commercial_use": registry_record.get("commercial_use"),
        "redistribution": redistribution,
        "attribution": registry_record.get("attribution"),
        "access_method": registry_record.get("access_method"),
        "review_status": registry_record.get("review_status"),
        "review_evidence": evidence,
        "available_fields": registry_record.get("fields") or [],
        "image_rights": image_rights,
        "has_original_images": has_original_images,
        "has_independent_human_labels": has_independent_human_labels,
        "local_files": local_files,
        "reference_records": reference_records,
        "allowed_claims": allowed_claims,
        "forbidden_claims": (
            [] if admission_status == "blocked_license" else list(EXTERNAL_FORBIDDEN_CLAIMS)
        ),
        "admission_status": admission_status,
        "notes": notes,
        "historical_holdout_reused": False,
    }


def _build_external_layer(
    root: Path,
    benchmark_root: Path,
    *,
    records_per_source: int,
) -> dict[str, Any]:
    external_root = benchmark_root / "external"
    external_root.mkdir(parents=True, exist_ok=True)
    starry_records, starry_selection = _select_starrydata_references(
        root,
        limit=max(records_per_source, REFERENCE_EXTERNAL_MIN_RECORDS),
    )
    jarvis_records, jarvis_selection = _select_jarvis_references(
        root,
        limit=max(records_per_source, REFERENCE_EXTERNAL_MIN_RECORDS),
    )
    write_jsonl(external_root / "starrydata2_reference_records.jsonl", starry_records)
    write_jsonl(external_root / "jarvis_reference_records.jsonl", jarvis_records)
    registry_path = root / EXTERNAL_REGISTRY_REL
    registry_payload = read_json(registry_path) if registry_path.is_file() else {}
    registry_by_id = {
        str(item.get("dataset_id")): item
        for item in registry_payload.get("records") or []
        if isinstance(item, Mapping) and item.get("dataset_id")
    }

    starry_source = _external_source_record(
        dataset_id="starrydata2",
        source_url="https://github.com/starrydata/starrydata_datasets",
        version="data-20261224",
        license_value="CC-BY-4.0 for official metadata and curve CSV datasets",
        license_status="verified_cc_by_4_0",
        evaluation_allowed="allowed_with_conditions",
        redistribution="allowed_with_conditions_attribution_and_modification_notice",
        image_rights="pending_review: raw paper images and standalone annotations not included",
        has_original_images=False,
        has_independent_human_labels=False,
        local_files=[
            _file_record(root, STARRYDATA_CURVES_REL),
            _file_record(root, STARRYDATA_MANIFEST_REL),
        ],
        reference_records=[record["reference_id"] for record in starry_records],
        allowed_claims=["numeric_point_agreement", "unit_metadata_consistency"],
        admission_status=(
            "admitted_numeric_reference" if starry_records else "blocked_rights"
        ),
        notes=(
            "CSV numerical curves support agreement only. They are not image mask, "
            "pixel trajectory, legend binding or human Gold truth."
        ),
        registry_record=registry_by_id.get("starrydata2"),
    )
    jarvis_source = _external_source_record(
        dataset_id="jarvis",
        source_url="https://github.com/usnistgov/jarvis",
        version="JARVIS-DFT 3D jdft_3d-12-12-2022.json (Figshare 6815699)",
        license_value="CC-BY-4.0 for JARVIS-DFT 3D Figshare data",
        license_status="verified_cc_by_4_0",
        evaluation_allowed="allowed_with_conditions",
        redistribution="allowed_with_conditions_attribution",
        image_rights="not_applicable to JDFT-3D property table",
        has_original_images=False,
        has_independent_human_labels=False,
        local_files=[
            _file_record(root, JARVIS_ARCHIVE_REL),
            _file_record(root, JARVIS_AUDIT_REL),
        ],
        reference_records=[record["reference_id"] for record in jarvis_records],
        allowed_claims=["numeric_property_agreement"],
        admission_status=(
            "admitted_numeric_reference" if jarvis_records else "blocked_rights"
        ),
        notes=(
            "Only formation_energy_peratom, optb88vdw_bandgap and density are admitted. "
            "ehull remains excluded because its unit is pending_review."
        ),
        registry_record=registry_by_id.get("jarvis"),
    )
    mp_source = _external_source_record(
        dataset_id="materials_project",
        source_url="https://api.materialsproject.org/",
        version="API contract 0.88.5; product terms unresolved",
        license_value="Product-specific terms; general license not verified",
        license_status="pending_review",
        evaluation_allowed="pending_review",
        redistribution="pending_review",
        image_rights="not_applicable",
        has_original_images=False,
        has_independent_human_labels=False,
        local_files=[_file_record(root, MP_AUDIT_REL)],
        reference_records=[],
        allowed_claims=[],
        admission_status="blocked_license",
        notes=(
            "Metadata audit only. No Materials Project numeric record is admitted to "
            "the External Reference Benchmark while license and evaluation rights are pending."
        ),
        registry_record=registry_by_id.get("materials_project"),
    )
    source_records = [starry_source, jarvis_source, mp_source]
    write_json(external_root / "source_manifest.json", {
        "schema_version": "mat-ai/wp9-external-source-manifest/v1",
        "sources": source_records,
        "selection": {
            "starrydata2": starry_selection,
            "jarvis": jarvis_selection,
        },
        "unknown_or_pending_license_behavior": "fail_closed_metadata_only",
        "source_registry_ref": _file_record(root, EXTERNAL_REGISTRY_REL),
        "historical_holdout_reused": False,
    })
    manifest = {
        "schema_version": EXTERNAL_MANIFEST_SCHEMA,
        "benchmark_id": "wp9-external-numeric-reference-v1",
        "benchmark_version": BENCHMARK_VERSION,
        "status": "partially_materialized_numeric_agreement_only",
        "claim_ceiling": "agreement_only",
        "record_counts": {
            "starrydata2_numeric_curves": len(starry_records),
            "jarvis_numeric_properties": len(jarvis_records),
            "admitted_total": len(starry_records) + len(jarvis_records),
            "materials_project": 0,
        },
        "sources": {
            "starrydata2": {
                "admission_status": starry_source["admission_status"],
                "records": len(starry_records),
                "claims": ["numeric_point_agreement", "unit_metadata_consistency"],
            },
            "jarvis": {
                "admission_status": jarvis_source["admission_status"],
                "records": len(jarvis_records),
                "claims": ["numeric_property_agreement"],
            },
            "materials_project": {
                "admission_status": mp_source["admission_status"],
                "records": 0,
                "claims": [],
                "reason": "license_and_evaluation_rights_pending_review",
            },
        },
        "allowed_claims": ["agreement_against_external_numeric_reference"],
        "forbidden_claims": list(EXTERNAL_FORBIDDEN_CLAIMS),
        "starrydata2_csv_is_image_truth": False,
        "pixel_truth_materialized": False,
        "historical_holdout_reused": False,
    }
    write_json(external_root / "manifest.json", manifest)
    return manifest


def _build_real_world_layer(root: Path, benchmark_root: Path) -> dict[str, Any]:
    real_world_root = benchmark_root / "real_world"
    real_world_root.mkdir(parents=True, exist_ok=True)
    candidate_roots = [
        _dir_counts(root, "data/papers"),
        _dir_counts(root, "data/documents"),
    ]
    manifest = {
        "schema_version": REAL_WORLD_MANIFEST_SCHEMA,
        "benchmark_id": "wp9-real-world-consistency-v1",
        "benchmark_version": BENCHMARK_VERSION,
        "status": "blocked_not_materialized",
        "materialized": False,
        "sample_count": 0,
        "explicit_image_rights_count": 0,
        "candidate_source_inventory": candidate_roots,
        "blocking_reasons": [
            "no per-image explicit usage rights registry entry",
            "source PDFs and extracted images do not carry verified benchmark-use permission",
            "no independent numeric reference paired to the same image",
        ],
        "allowed_checks_once_authorized": [
            "output_stability",
            "curve_continuity",
            "axis_monotonicity",
            "unit_consistency",
            "text_table_csv_numeric_consistency",
            "failure_and_needs_review_rate",
            "evidence_citation_completeness",
        ],
        "claim_policy": {
            "with_independent_numeric_reference": "agreement",
            "without_independent_numeric_reference": "consistency_only",
            "heuristic_checks": "heuristic_only_not_accuracy",
        },
        "forbidden_claims": [
            "accuracy_without_independent_reference",
            "human_gold_accuracy",
            "production_ready_accuracy",
        ],
        "historical_holdout_reused": False,
    }
    write_json(real_world_root / "manifest.json", manifest)
    return manifest


def _write_manifest_schema(benchmark_root: Path) -> None:
    write_json(benchmark_root / "benchmark_manifest.schema.json", {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://mat-ai.local/schemas/wp9-reference-benchmark-manifest-v1.json",
        "title": "WP9 Independent Reference Benchmark Manifest",
        "type": "object",
        "required": [
            "schema_version", "benchmark_id", "benchmark_version", "status",
            "layers", "g7_policy", "acceptance_thresholds", "freeze_path",
            "historical_holdout_reused",
        ],
        "properties": {
            "schema_version": {"const": BENCHMARK_SCHEMA},
            "benchmark_id": {"const": BENCHMARK_ID},
            "benchmark_version": {"type": "string"},
            "status": {"type": "string"},
            "layers": {"type": "object"},
            "g7_policy": {"type": "object"},
            "acceptance_thresholds": {"type": "object"},
            "freeze_path": {"const": "freeze.json"},
            "historical_holdout_reused": {"const": False},
        },
    })


def _external_binding_paths() -> list[str]:
    return [
        SPEC_REL.as_posix(),
        METRICS_REL.as_posix(),
        SYNTHETIC_SAMPLE_SCHEMA_REL.as_posix(),
        EXTERNAL_SOURCE_SCHEMA_REL.as_posix(),
        CONSISTENCY_SAMPLE_SCHEMA_REL.as_posix(),
        "configs/scientific_validation/annotation_protocol.v1.json",
        "configs/scientific_validation/gold_dataset.v1.json",
        "configs/scientific_validation/metrics.v1.json",
        "matcurvs_patch/model_optimization/reference_benchmarks.py",
        "matcurvs_patch/model_optimization/scientific_validation.py",
        "scripts/build_wp9_reference_benchmark.py",
        "scripts/evaluate_reference_benchmark.py",
        "scripts/run_wp9_2_reference_and_connection_audit.py",
    ]


def _freeze_benchmark(root: Path, benchmark_root: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(benchmark_root.rglob("*")):
        if not path.is_file() or path.name == "freeze.json":
            continue
        files.append({
            "path": _rel(path, benchmark_root),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    bindings = []
    for relative in _external_binding_paths():
        path = root / relative
        if not path.is_file():
            continue
        bindings.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    root_digest = stable_sha256({"files": files, "external_bindings": bindings})
    freeze = {
        "schema_version": FREEZE_SCHEMA,
        "benchmark_id": BENCHMARK_ID,
        "benchmark_version": BENCHMARK_VERSION,
        "frozen_at": utc_now(),
        "algorithm": "sha256",
        "file_count": len(files),
        "files": files,
        "external_binding_count": len(bindings),
        "external_bindings": bindings,
        "root_digest": root_digest,
        "historical_holdout_reused": False,
        "note": (
            "freeze.json covers every other file in this benchmark directory. "
            "Its own SHA-256 is recorded by the audit manifest/evidence index."
        ),
    }
    write_json(benchmark_root / "freeze.json", freeze)
    return freeze


def build_reference_benchmark(
    project_root: str | Path | None = None,
    benchmark_root: str | Path | None = None,
    *,
    overwrite: bool = False,
    variants_per_scenario: int = REFERENCE_SYNTHETIC_VARIANTS_PER_SCENARIO,
    records_per_source: int = REFERENCE_EXTERNAL_MIN_RECORDS,
    root_seed: int = REFERENCE_SYNTHETIC_ROOT_SEED,
) -> dict[str, Any]:
    """Materialize a frozen three-layer benchmark without touching production assets."""
    root = _root(project_root)
    destination = Path(benchmark_root) if benchmark_root else root / DEFAULT_BENCHMARK_REL
    destination = destination if destination.is_absolute() else root / destination
    destination = destination.resolve()
    if variants_per_scenario < 1:
        raise ValueError("variants_per_scenario must be positive")
    if records_per_source < 1:
        raise ValueError("records_per_source must be positive")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"benchmark already exists: {destination}; pass overwrite=True to rebuild"
        )
    contracts = _load_contracts(root)
    for relative in HUMAN_GOLD_PATHS:
        if not (root / relative).is_file():
            raise FileNotFoundError(f"protected WP9 contract missing: {relative}")

    staging_root = destination.parent / f".{destination.name}.tmp-{random.randrange(1 << 30):08x}"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True)
    try:
        synthetic = _build_synthetic_layer(
            staging_root,
            variants_per_scenario=variants_per_scenario,
            root_seed=root_seed,
        )
        external = _build_external_layer(
            root,
            staging_root,
            records_per_source=records_per_source,
        )
        real_world = _build_real_world_layer(root, staging_root)
        _write_manifest_schema(staging_root)
        write_json(staging_root / "metrics_contract.json", {
            "source_path": METRICS_REL.as_posix(),
            "source_sha256": sha256_file(root / METRICS_REL),
            "contract": contracts["metrics"],
        })
        write_json(staging_root / "source_and_license.json", {
            "schema_version": "mat-ai/wp9-reference-source-license/v1",
            "human_gold_contracts_preserved": True,
            "human_gold_contract_refs": [
                _file_record(root, path) for path in HUMAN_GOLD_PATHS
            ],
            "synthetic": {
                "source": "deterministic_local_generator",
                "license": "project-generated synthetic data",
                "external_source_needed": False,
            },
            "external_sources": "external/source_manifest.json",
            "real_world_sources": "real_world/manifest.json",
            "historical_holdout_reused": False,
        })
        split_manifest = {
            "schema_version": SPLIT_MANIFEST_SCHEMA,
            "benchmark_id": BENCHMARK_ID,
            "benchmark_version": BENCHMARK_VERSION,
            "group_keys": ["scenario", "scenario_family", "parameter_family"],
            "synthetic": {
                "scenario_to_split": synthetic["scenario_to_split"],
                "scenario_family_to_split": synthetic["scenario_family_to_split"],
                "parameter_family_to_split": synthetic["parameter_family_to_split"],
                "split_counts": synthetic["split_counts"],
                "cross_split_leakage": {
                    "scenario": 0,
                    "scenario_family": 0,
                    "parameter_family": 0,
                },
            },
            "external_reference": {
                "split": "reference_only_not_training",
                "source_counts": external["record_counts"],
            },
            "real_world_consistency": {
                "split": "blocked_not_materialized",
                "sample_count": 0,
            },
            "historical_round2_holdout": {
                "reused": False,
                "allowed": False,
            },
        }
        write_json(staging_root / "split_manifest.json", split_manifest)
        thresholds = {
            "synthetic": {
                "minimum_samples": REFERENCE_SYNTHETIC_MIN_SAMPLES,
                "minimum_scenarios": REFERENCE_SYNTHETIC_MIN_SCENARIOS,
                "required_splits": ["train", "validation", "test"],
                "cross_split_scenario_leakage_max": 0,
                "cross_split_family_leakage_max": 0,
            },
            "external_reference": {
                "minimum_licensed_numeric_records": REFERENCE_EXTERNAL_MIN_RECORDS,
                "pending_license_sources_must_be_excluded": True,
            },
            "real_world_consistency": {
                "explicit_per_image_rights_required": True,
                "materialize_without_rights_allowed": False,
            },
        }
        layer_status = {
            "synthetic_ground_truth": {
                "status": "frozen_candidate_benchmark",
                "materialized": True,
                "samples": synthetic["sample_count"],
                "scenarios": synthetic["scenario_count"],
                "claim_ceiling": "accuracy_within_generated_domain",
                "real_paper_claim_allowed": False,
            },
            "external_reference": {
                "status": external["status"],
                "materialized": bool(external["record_counts"]["admitted_total"]),
                "records": external["record_counts"],
                "claim_ceiling": "agreement_only",
                "materials_project": "blocked_license",
            },
            "real_world_consistency": {
                "status": real_world["status"],
                "materialized": False,
                "samples": 0,
                "claim_ceiling": "consistency_or_heuristic_only_without_independent_numeric_reference",
            },
            "human_gold": {
                "status": "blocked_pending_double_human_annotation_and_rights",
                "materialized": False,
                "preserved_history": True,
            },
        }
        g7_policy = {
            "mode": "layered_admission",
            "g7_ready": False,
            "automatic_g7_pass": False,
            "requires_human_approval": True,
            "layer_states": {
                "synthetic_ground_truth": "eligible_for_scoped_benchmark_after_freeze",
                "external_reference": "eligible_only_for_licensed_numeric_agreement_records",
                "real_world_consistency": "blocked_until_explicit_image_rights_exist",
                "human_gold": "blocked_pending_double_human_annotation_and_custodian",
            },
            "note": (
                "Layered admission permits scoped benchmark work and relative checks; "
                "it does not convert synthetic or agreement results into human Gold accuracy "
                "and does not close G7."
            ),
        }
        manifest = {
            "schema_version": BENCHMARK_SCHEMA,
            "benchmark_id": BENCHMARK_ID,
            "benchmark_version": BENCHMARK_VERSION,
            "generated_at": utc_now(),
            "status": "frozen_candidate_reference_benchmark",
            "layers": layer_status,
            "acceptance_thresholds": thresholds,
            "g7_policy": g7_policy,
            "human_gold_preserved": True,
            "historical_round2_holdout_reused": False,
            "scientifically_verified": False,
            "release_ready": False,
            "wp9_complete": False,
            "freeze_path": "freeze.json",
            "historical_holdout_reused": False,
        }
        write_json(staging_root / "manifest.json", manifest)
        write_json(staging_root / "changelog.json", {
            "schema_version": "mat-ai/wp9-benchmark-changelog/v1",
            "benchmark_id": BENCHMARK_ID,
            "versions": [{
                "version": BENCHMARK_VERSION,
                "created_at": utc_now(),
                "change_type": "initial_frozen_candidate",
                "summary": (
                    "Initial three-layer independent reference benchmark: synthetic generator "
                    "ground truth, licensed numeric external references and blocked real-world "
                    "consistency layer."
                ),
                "historical_holdout_reused": False,
            }],
        })
        freeze = _freeze_benchmark(root, staging_root)
        freeze_sha = sha256_file(staging_root / "freeze.json")

        if destination.exists():
            if not overwrite:
                raise FileExistsError(destination)
            trash = destination.parent / f".{destination.name}.stale-{random.randrange(1 << 30):08x}"
            destination.replace(trash)
            try:
                staging_root.replace(destination)
            except Exception:
                trash.replace(destination)
                raise
            shutil.rmtree(trash)
        else:
            staging_root.replace(destination)
    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root)
        raise

    result = validate_frozen_benchmark(
        destination,
        project_root=root,
        expected_freeze_sha256=freeze_sha,
    )
    return {
        "ok": result["ok"],
        "benchmark_root": str(destination),
        "benchmark_id": BENCHMARK_ID,
        "benchmark_version": BENCHMARK_VERSION,
        "synthetic": {
            "samples": synthetic["sample_count"],
            "curves": synthetic["curve_count"],
            "scenarios": synthetic["scenario_count"],
            "scenario_families": synthetic["scenario_family_count"],
            "split_counts": synthetic["split_counts"],
        },
        "external": external["record_counts"],
        "real_world": {
            "status": real_world["status"],
            "materialized": False,
            "samples": 0,
        },
        "g7_ready": False,
        "scientifically_verified": False,
        "release_ready": False,
        "wp9_complete": False,
        "freeze_sha256": freeze_sha,
        "freeze_root_digest": freeze["root_digest"],
        "validation": result,
    }


def validate_frozen_benchmark(
    benchmark_root: str | Path,
    *,
    project_root: str | Path | None = None,
    expected_freeze_sha256: str | None = None,
) -> dict[str, Any]:
    root = _root(project_root)
    destination = Path(benchmark_root).expanduser().resolve()
    freeze_path = destination / "freeze.json"
    errors: list[str] = []
    if not freeze_path.is_file():
        return {"ok": False, "errors": ["freeze_missing"], "checked_files": 0}
    actual_freeze_sha = sha256_file(freeze_path)
    if expected_freeze_sha256 and actual_freeze_sha != expected_freeze_sha256:
        errors.append("freeze_sha256_mismatch")
    freeze = read_json(freeze_path)
    declared = {
        str(item["path"]): item
        for item in freeze.get("files") or []
        if isinstance(item, Mapping) and item.get("path")
    }
    actual_paths = {
        _rel(path, destination)
        for path in destination.rglob("*")
        if path.is_file() and path.name != "freeze.json"
    }
    for relative in sorted(declared):
        path = destination / relative
        if not path.is_file():
            errors.append(f"missing:{relative}")
            continue
        if sha256_file(path) != declared[relative].get("sha256"):
            errors.append(f"hash_mismatch:{relative}")
    for relative in sorted(actual_paths - set(declared)):
        errors.append(f"unexpected_file:{relative}")
    for binding in freeze.get("external_bindings") or []:
        relative = str(binding.get("path") or "")
        path = root / relative
        if not path.is_file():
            errors.append(f"external_binding_missing:{relative}")
        elif sha256_file(path) != binding.get("sha256"):
            errors.append(f"external_binding_hash_mismatch:{relative}")
    digest = stable_sha256({
        "files": freeze.get("files") or [],
        "external_bindings": freeze.get("external_bindings") or [],
    })
    if digest != freeze.get("root_digest"):
        errors.append("freeze_root_digest_mismatch")
    manifest_path = destination / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    if manifest.get("schema_version") != BENCHMARK_SCHEMA:
        errors.append("manifest_schema_invalid")
    if manifest.get("g7_policy", {}).get("g7_ready") is not False:
        errors.append("g7_ready_must_remain_false")
    if manifest.get("historical_round2_holdout_reused") is not False:
        errors.append("historical_round2_holdout_reused_must_be_false")
    if str(manifest.get("scientifically_verified")).lower() == "true":
        errors.append("scientifically_verified_must_remain_false")
    return {
        "ok": not errors,
        "errors": errors,
        "checked_files": len(declared),
        "external_bindings_checked": len(freeze.get("external_bindings") or []),
        "freeze_sha256": actual_freeze_sha,
        "freeze_root_digest": freeze.get("root_digest"),
        "historical_holdout_reused": freeze.get("historical_holdout_reused"),
    }


def load_synthetic_samples(benchmark_root: str | Path) -> list[dict[str, Any]]:
    destination = Path(benchmark_root).expanduser().resolve()
    return [
        read_json(path)
        for path in sorted((destination / "synthetic" / "samples").rglob("*.json"))
    ]


def load_external_reference_records(benchmark_root: str | Path) -> list[dict[str, Any]]:
    destination = Path(benchmark_root).expanduser().resolve()
    records: list[dict[str, Any]] = []
    for name in ("starrydata2_reference_records.jsonl", "jarvis_reference_records.jsonl"):
        records.extend(read_jsonl(destination / "external" / name))
    return records


def _prediction_rows(predictions: Sequence[Mapping[str, Any]] | str | Path | None) -> list[dict[str, Any]]:
    if predictions is None:
        return []
    if isinstance(predictions, (str, Path)):
        path = Path(predictions)
        return read_jsonl(path)
    return [dict(item) for item in predictions if isinstance(item, Mapping)]


def _status_bucket(row: Mapping[str, Any] | None) -> str:
    if row is None:
        return "missing"
    status = str(row.get("status") or "ok").strip().lower()
    if status in {"abstain", "abstained", "needs_review", "review"}:
        return "abstained"
    if status in {"error", "failed"}:
        return "error"
    return "answered"


def _reference_curve_count_metrics(
    truth: Sequence[int],
    rows: Sequence[Mapping[str, Any] | None],
) -> dict[str, Any]:
    total = len(truth)
    buckets = Counter(_status_bucket(row) for row in rows)
    answered = [
        (int(target), int(row["curve_count"]))
        for target, row in zip(truth, rows)
        if _status_bucket(row) == "answered" and row is not None and row.get("curve_count") is not None
    ]
    if len(answered) != buckets["answered"]:
        # A row marked ok without a count is missing, not zero and not correct.
        missing_count = buckets["answered"] - len(answered)
        buckets["missing"] += missing_count
        buckets["answered"] = len(answered)
    correct = sum(target == prediction for target, prediction in answered)
    errors = [abs(target - prediction) for target, prediction in answered]
    return {
        "denominator_total": total,
        "answered": len(answered),
        "missing_predictions": buckets["missing"],
        "abstained": buckets["abstained"],
        "errors": buckets["error"],
        "coverage": (len(answered) / total) if total else None,
        "missing_prediction_rate": (buckets["missing"] / total) if total else None,
        "abstention_rate": (buckets["abstained"] / total) if total else None,
        "exact_k_rate": (
            correct / total if total and answered else None
        ),
        "answered_exact_k_rate": (correct / len(answered)) if answered else None,
        "mean_abs_error": (sum(errors) / len(errors)) if errors else None,
        "overcount_rate": (
            sum(prediction > target for target, prediction in answered) / total
            if total and answered else None
        ),
        "undercount_rate": (
            sum(prediction < target for target, prediction in answered) / total
            if total and answered else None
        ),
        "rule": "missing, abstain and error are distinct and are never counted as correct",
    }


def _mask_iou(truth_path: Path, predicted_path: Path) -> float | None:
    truth = cv2.imread(str(truth_path), cv2.IMREAD_GRAYSCALE)
    predicted = cv2.imread(str(predicted_path), cv2.IMREAD_GRAYSCALE)
    if truth is None or predicted is None or truth.shape != predicted.shape:
        return None
    left = truth > 0
    right = predicted > 0
    union = int(np.logical_or(left, right).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(left, right).sum() / union)


def evaluate_synthetic_benchmark(
    benchmark_root: str | Path,
    predictions: Sequence[Mapping[str, Any]] | str | Path | None = None,
) -> dict[str, Any]:
    destination = Path(benchmark_root).expanduser().resolve()
    samples = load_synthetic_samples(destination)
    rows = _prediction_rows(predictions)
    by_id = {str(row.get("sample_id")): row for row in rows if row.get("sample_id")}
    aligned_rows: list[Mapping[str, Any] | None] = [by_id.get(sample["sample_id"]) for sample in samples]
    curve_count = _reference_curve_count_metrics(
        [int(sample["curve_count"]) for sample in samples],
        aligned_rows,
    )

    panel_tp = panel_fp = panel_fn = 0
    panel_iou_values: list[float] = []
    panel_samples = 0
    for sample, row in zip(samples, aligned_rows):
        if _status_bucket(row) != "answered" or not isinstance(row, Mapping):
            continue
        if "panels" not in row or row.get("panels") is None:
            continue
        truth_boxes = [
            item.get("box") for item in sample.get("axis_calibration_ground_truth") or []
            if isinstance(item, Mapping) and item.get("box")
        ]
        metrics = panel_detection_metrics(truth_boxes, row.get("panels") or [])
        panel_tp += int(metrics["true_positive"])
        panel_fp += int(metrics["false_positive"])
        panel_fn += int(metrics["false_negative"])
        if metrics.get("matched_iou") is not None:
            panel_iou_values.append(float(metrics["matched_iou"]))
        panel_samples += 1
    precision = panel_tp / (panel_tp + panel_fp) if panel_tp + panel_fp else None
    recall = panel_tp / (panel_tp + panel_fn) if panel_tp + panel_fn else None
    panel_metrics = {
        "evaluated_samples": panel_samples,
        "true_positive": panel_tp,
        "false_positive": panel_fp,
        "false_negative": panel_fn,
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall)
            else None
        ),
        "mean_matched_iou": (
            sum(panel_iou_values) / len(panel_iou_values)
            if panel_iou_values else None
        ),
        "missing_samples": len(samples) - panel_samples,
    }

    mask_ious: list[float] = []
    mask_evaluated = 0
    mask_missing = 0
    mask_abstained = 0
    for sample, row in zip(samples, aligned_rows):
        bucket = _status_bucket(row)
        if bucket == "abstained":
            mask_abstained += int(sample["curve_count"])
            continue
        if bucket != "answered" or not isinstance(row, Mapping):
            mask_missing += int(sample["curve_count"])
            continue
        predicted_masks = {
            str(item.get("curve_id")): item
            for item in row.get("curve_masks") or []
            if isinstance(item, Mapping) and item.get("curve_id")
        }
        for truth_mask in sample.get("instance_masks") or []:
            predicted = predicted_masks.get(str(truth_mask.get("curve_id")))
            predicted_path_raw = predicted.get("path") if predicted else None
            if not predicted_path_raw:
                mask_missing += 1
                continue
            predicted_path = Path(str(predicted_path_raw))
            if not predicted_path.is_absolute():
                predicted_path = destination / predicted_path
            iou = _mask_iou(destination / truth_mask["path"], predicted_path)
            if iou is None:
                mask_missing += 1
            else:
                mask_ious.append(iou)
                mask_evaluated += 1
    instance_metrics = {
        "mask_denominator_total": sum(int(sample["curve_count"]) for sample in samples),
        "mask_evaluated": mask_evaluated,
        "mask_missing": mask_missing,
        "mask_abstained": mask_abstained,
        "mean_matched_iou": sum(mask_ious) / len(mask_ious) if mask_ious else None,
        "pixel_iou_rule": "missing or abstained masks are excluded from IoU numerator and reported separately",
    }

    binding_correct = binding_wrong = binding_missing = binding_abstained = 0
    for sample, row in zip(samples, aligned_rows):
        truth_bindings = sample.get("legend_to_curve_mapping") or []
        bucket = _status_bucket(row)
        if bucket == "abstained":
            binding_abstained += len(truth_bindings)
            continue
        if bucket != "answered" or not isinstance(row, Mapping):
            binding_missing += len(truth_bindings)
            continue
        predicted = {
            str(item.get("curve_id")): item
            for item in row.get("legend_bindings") or []
            if isinstance(item, Mapping) and item.get("curve_id")
        }
        for truth in truth_bindings:
            curve_id = str(truth.get("curve_id"))
            prediction = predicted.get(curve_id)
            if prediction is None:
                binding_missing += 1
            elif str(prediction.get("label") or "") == str(truth.get("label") or ""):
                binding_correct += 1
            else:
                binding_wrong += 1
    binding_total = binding_correct + binding_wrong + binding_missing + binding_abstained
    legend_metrics = {
        "denominator_total": binding_total,
        "correct": binding_correct,
        "wrong": binding_wrong,
        "missing": binding_missing,
        "abstained": binding_abstained,
        "binding_accuracy": (
            binding_correct / binding_total
            if binding_total and (binding_correct + binding_wrong)
            else None
        ),
        "answered_exact_rate": (
            binding_correct / (binding_correct + binding_wrong)
            if (binding_correct + binding_wrong) else None
        ),
    }

    numeric_truth: list[float] = []
    numeric_predictions: list[float | None] = []
    numeric_curves_evaluated = 0
    numeric_curves_missing = 0
    for sample, row in zip(samples, aligned_rows):
        bucket = _status_bucket(row)
        predicted_curves = {
            str(item.get("curve_id")): item
            for item in row.get("numeric_curves") or []
            if isinstance(item, Mapping) and item.get("curve_id")
        } if bucket == "answered" and isinstance(row, Mapping) else {}
        for truth_curve in sample.get("xy_pixel_coordinates") or []:
            predicted_curve = predicted_curves.get(str(truth_curve.get("curve_id")))
            truth_points = truth_curve.get("real_points") or []
            if not predicted_curve:
                numeric_curves_missing += 1
                for truth_point in truth_points:
                    if len(truth_point) >= 2:
                        numeric_truth.append(float(truth_point[1]))
                        numeric_predictions.append(None)
                continue
            numeric_curves_evaluated += 1
            predicted_points = predicted_curve.get("real_points") or []
            for index, truth_point in enumerate(truth_points):
                if len(truth_point) < 2:
                    continue
                numeric_truth.append(float(truth_point[1]))
                value = None
                if index < len(predicted_points):
                    candidate = predicted_points[index]
                    if isinstance(candidate, Sequence) and len(candidate) >= 2 and _finite(candidate[1]):
                        value = float(candidate[1])
                numeric_predictions.append(value)
    numeric_metrics = numeric_recovery_metrics(numeric_truth, numeric_predictions, reference_range=100.0)
    numeric_metrics.update({
        "curves_evaluated": numeric_curves_evaluated,
        "curves_missing": numeric_curves_missing,
        "truth_points": len(numeric_truth),
    })

    result = {
        "schema_version": "mat-ai/wp9-synthetic-evaluation/v1",
        "layer": "synthetic_ground_truth",
        "claim_ceiling": "accuracy_within_generated_domain",
        "forbidden_claims_not_reported": [
            "human_gold_accuracy",
            "real_paper_generalization",
            "production_ready_accuracy",
        ],
        "prediction_rows": len(rows),
        "benchmark_samples": len(samples),
        "curve_count": curve_count,
        "panel_detection": panel_metrics,
        "instance_masks": instance_metrics,
        "legend_binding": legend_metrics,
        "numeric_recovery": numeric_metrics,
        "missing_prediction_policy": "null_when_no_answered_predictions_and_never_counted_as_correct",
        "historical_holdout_reused": False,
    }
    return result


def evaluate_external_benchmark(
    benchmark_root: str | Path,
    predictions: Sequence[Mapping[str, Any]] | str | Path | None = None,
) -> dict[str, Any]:
    destination = Path(benchmark_root).expanduser().resolve()
    reference = load_external_reference_records(destination)
    rows = _prediction_rows(predictions)
    by_id = {str(row.get("reference_id")): row for row in rows if row.get("reference_id")}
    counts = Counter()
    starry_errors: list[float] = []
    starry_evaluated_points = 0
    starry_missing_points = 0
    starry_out_of_domain = 0
    jarvis_errors: dict[str, list[float]] = defaultdict(list)
    jarvis_missing: Counter[str] = Counter()
    jarvis_evaluated = 0
    for record in reference:
        row = by_id.get(str(record["reference_id"]))
        bucket = _status_bucket(row)
        counts[bucket] += 1
        if record["reference_kind"] == "numeric_curve":
            truth_x = [float(value) for value in record.get("x_values") or []]
            if bucket != "answered" or not isinstance(row, Mapping):
                starry_missing_points += len(truth_x)
                continue
            predicted_x = _float_list(row.get("predicted_x"))
            predicted_y = _float_list(row.get("predicted_y"))
            truth_y = [float(value) for value in record.get("y_values") or []]
            if predicted_x is None or predicted_y is None:
                starry_missing_points += len(truth_x)
                continue
            if len(predicted_x) != len(truth_x) or len(predicted_y) != len(truth_y):
                starry_out_of_domain += 1
                starry_missing_points += len(truth_x)
                continue
            for truth, predicted in zip(truth_y, predicted_y):
                starry_errors.append(abs(predicted - truth))
            starry_evaluated_points += len(truth_x)
        elif record["reference_kind"] == "numeric_property":
            if bucket != "answered" or not isinstance(row, Mapping):
                for field in (record.get("values") or {}):
                    jarvis_missing[str(field)] += 1
                continue
            predicted_values = row.get("values") or {}
            if not isinstance(predicted_values, Mapping):
                for field in (record.get("values") or {}):
                    jarvis_missing[str(field)] += 1
                continue
            jarvis_evaluated += 1
            for field, truth in (record.get("values") or {}).items():
                predicted = predicted_values.get(field)
                if not _finite(predicted):
                    jarvis_missing[str(field)] += 1
                    continue
                jarvis_errors[str(field)].append(abs(float(predicted) - float(truth)))
    starry_total_truth_points = sum(
        len(record.get("x_values") or [])
        for record in reference
        if record.get("reference_kind") == "numeric_curve"
    )
    all_jarvis_fields = sorted({
        str(field)
        for record in reference
        if record.get("reference_kind") == "numeric_property"
        for field in (record.get("values") or {})
    })
    jarvis_field_metrics = {}
    for field in all_jarvis_fields:
        errors = jarvis_errors.get(field, [])
        jarvis_field_metrics[field] = {
            "evaluated": len(errors),
            "missing": jarvis_missing[field],
            "mae": sum(errors) / len(errors) if errors else None,
            "rmse": math.sqrt(sum(value * value for value in errors) / len(errors)) if errors else None,
        }
    if starry_errors:
        starry_mae = sum(starry_errors) / len(starry_errors)
        starry_rmse = math.sqrt(sum(value * value for value in starry_errors) / len(starry_errors))
        ordered = sorted(starry_errors)
        p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    else:
        starry_mae = starry_rmse = p95 = None
    starry_record_count = sum(
        1 for record in reference if record.get("reference_kind") == "numeric_curve"
    )
    starry_answered_records = sum(
        1
        for record in reference
        if record.get("reference_kind") == "numeric_curve"
        and _status_bucket(by_id.get(str(record["reference_id"]))) == "answered"
    )
    return {
        "schema_version": "mat-ai/wp9-external-evaluation/v1",
        "layer": "external_reference",
        "claim_ceiling": "agreement_only",
        "reference_records": len(reference),
        "prediction_status_counts": dict(sorted(counts.items())),
        "starrydata2_numeric_agreement": {
            "denominator_truth_points": starry_total_truth_points,
            "evaluated_points": starry_evaluated_points,
            "missing_points": starry_missing_points,
            "out_of_domain_records": starry_out_of_domain,
            "pointwise_mae": starry_mae,
            "pointwise_rmse": starry_rmse,
            "p95_abs_error": p95,
            "missing_reference_rate": (
                starry_missing_points / starry_total_truth_points
                if starry_total_truth_points else None
            ),
            "out_of_domain_rate": (
                starry_out_of_domain / starry_answered_records
                if starry_answered_records else None
            ),
            "reference_record_count": starry_record_count,
            "answered_record_count": starry_answered_records,
        },
        "jarvis_property_agreement": {
            "evaluated_records": jarvis_evaluated,
            "fields": jarvis_field_metrics,
        },
        "forbidden_claims_not_reported": list(EXTERNAL_FORBIDDEN_CLAIMS),
        "accuracy_claim_allowed": False,
        "historical_holdout_reused": False,
    }


def evaluate_consistency_reports(
    records: Sequence[Mapping[str, Any]],
    *,
    benchmark_root: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate real-world consistency checks while enforcing rights and claim ceilings."""
    allowed_checks = {
        "output_stability",
        "curve_continuity",
        "axis_monotonicity",
        "unit_consistency",
        "text_table_csv_numeric_consistency",
        "failure_and_needs_review_rate",
        "evidence_citation_completeness",
    }
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    rejected: list[str] = []
    for index, record in enumerate(records):
        if record.get("explicit_image_rights") is not True:
            rejected.append(f"records[{index}]:explicit_image_rights_not_true")
            continue
        claim = str(record.get("claim_ceiling") or "consistency_only")
        if claim not in {"agreement", "consistency_only", "heuristic_only"}:
            rejected.append(f"records[{index}]:claim_ceiling_invalid")
            continue
        checks = record.get("consistency_checks") or {}
        if isinstance(checks, list):
            checks = {str(key): True for key in checks}
        if not isinstance(checks, Mapping):
            rejected.append(f"records[{index}]:consistency_checks_invalid")
            continue
        for key, value in checks.items():
            name = str(key)
            if name not in allowed_checks:
                rejected.append(f"records[{index}]:unsupported_check:{name}")
                continue
            if value is None:
                counts[name]["missing"] += 1
            elif bool(value):
                counts[name]["pass"] += 1
            else:
                counts[name]["fail"] += 1
    metric_rates = {}
    for name, bucket in sorted(counts.items()):
        total = bucket["pass"] + bucket["fail"]
        metric_rates[name] = {
            "pass": bucket["pass"],
            "fail": bucket["fail"],
            "missing": bucket["missing"],
            "denominator_evaluated": total,
            "pass_rate": bucket["pass"] / total if total else None,
        }
    return {
        "schema_version": "mat-ai/wp9-consistency-evaluation/v1",
        "layer": "real_world_consistency",
        "claim_ceiling": "consistency_or_heuristic_only_without_independent_reference",
        "enforced_explicit_per_image_rights": True,
        "accepted_records": sum(
            sum(bucket.values()) > 0 for bucket in counts.values()
        ),
        "rejected_records": rejected,
        "checks": metric_rates,
        "accuracy_reported": False,
        "agreement_requires_independent_numeric_reference": True,
        "historical_holdout_reused": False,
    }


def assess_g7_readiness(
    benchmark_root: str | Path,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    root = _root(project_root)
    destination = Path(benchmark_root).expanduser().resolve()
    validation = validate_frozen_benchmark(destination, project_root=root)
    manifest = read_json(destination / "manifest.json")
    external = read_json(destination / "external" / "manifest.json")
    real_world = read_json(destination / "real_world" / "manifest.json")
    synthetic_ready = bool(
        validation["ok"]
        and manifest["layers"]["synthetic_ground_truth"]["materialized"]
        and manifest["layers"]["synthetic_ground_truth"]["samples"] >= REFERENCE_SYNTHETIC_MIN_SAMPLES
        and manifest["layers"]["synthetic_ground_truth"]["scenarios"] >= REFERENCE_SYNTHETIC_MIN_SCENARIOS
    )
    external_ready = bool(
        validation["ok"]
        and external["record_counts"]["admitted_total"] >= REFERENCE_EXTERNAL_MIN_RECORDS
        and external["sources"]["materials_project"]["records"] == 0
    )
    real_world_ready = bool(
        real_world.get("materialized") is True
        and real_world.get("explicit_image_rights_count", 0) > 0
    )
    return {
        "schema_version": "mat-ai/wp9-g7-readiness-assessment/v1",
        "g7_mode": "layered_admission",
        "g7_ready": False,
        "automatic_g7_pass": False,
        "requires_human_approval": True,
        "scientifically_verified": False,
        "release_ready": False,
        "layers": {
            "synthetic_ground_truth": {
                "ready_for_scoped_benchmark": synthetic_ready,
                "claim_ceiling": "accuracy_within_generated_domain",
            },
            "external_reference": {
                "ready_for_licensed_numeric_agreement": external_ready,
                "claim_ceiling": "agreement_only",
            },
            "real_world_consistency": {
                "ready_for_materialization": real_world_ready,
                "status": real_world.get("status"),
                "claim_ceiling": "consistency_or_heuristic_only",
            },
            "human_gold": {
                "ready": False,
                "blocking_reasons": [
                    "no per-image rights registry",
                    "no independent double-human annotation and arbitration",
                    "no sealed holdout custodian approval",
                ],
            },
        },
        "blocking_reasons_for_formal_g7": [
            "real-world per-image rights are not verified",
            "human Gold dataset remains unmaterialized",
            "independent external validation approval has not been granted",
            "synthetic/agreement/consistency benchmarks do not replace human Gold accuracy",
        ],
        "validation": validation,
    }


def summarize_benchmark(benchmark_root: str | Path) -> dict[str, Any]:
    destination = Path(benchmark_root).expanduser().resolve()
    return {
        "manifest": read_json(destination / "manifest.json"),
        "synthetic_manifest": read_json(destination / "synthetic" / "manifest.json"),
        "external_manifest": read_json(destination / "external" / "manifest.json"),
        "real_world_manifest": read_json(destination / "real_world" / "manifest.json"),
        "split_manifest": read_json(destination / "split_manifest.json"),
        "freeze_validation": validate_frozen_benchmark(destination),
        "g7_assessment": assess_g7_readiness(destination),
    }

