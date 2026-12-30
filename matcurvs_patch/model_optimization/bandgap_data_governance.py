"""WP10.9 BandGap data governance, split audit, and training-readiness gates.

The module is deliberately offline and fail-closed.  It reads the existing
parquet snapshots, frozen model, and local source indexes without changing any
of them.  Historical WP10.8 reports are inputs and are never overwritten.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
import sqlite3
import statistics
import zlib
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from agent.featurize import ELEM, featurize, parse_formula
from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.bandgap_optimization import (
    build_chemical_system_group_folds,
    inspect_bandgap_split,
    regression_metrics,
)
from model_services.bandgap import (
    _bandgap_feature_matrix,
    _predict_bandgap_values,
    load_bandgap_split,
)


SOURCE_AUDIT_SCHEMA = "mat-ai/wp10.9.0-source-audit/v1"
HISTORICAL_BASELINE_SCHEMA = "mat-ai/wp10.9.0-historical-baseline/v1"
LABEL_AUDIT_SCHEMA = "mat-ai/wp10.9.1-label-audit/v1"
LABEL_SCHEMA = "mat-ai/wp10.9.1-label-schema/v1"
ELEMENT_AUDIT_SCHEMA = "mat-ai/wp10.9.2-element-feature-audit/v1"
ELEMENT_SCHEMA = "mat-ai/wp10.9.2-element-support-schema/v1"
FEATURE_EVIDENCE_SCHEMA = "mat-ai/wp10.9.2-feature-test-evidence/v1"
SPLIT_SPEC_SCHEMA = "mat-ai/wp10.9.3-group-split-spec/v1"
SPLIT_MANIFEST_SCHEMA = "mat-ai/wp10.9.3-group-split-manifest/v1"
SPLIT_METRICS_SCHEMA = "mat-ai/wp10.9.3-group-metrics/v1"
STRUCTURE_AUDIT_SCHEMA = "mat-ai/wp10.9.4-structure-label-audit/v1"
SOURCE_COMPATIBILITY_SCHEMA = "mat-ai/wp10.9.4-source-compatibility/v1"
READINESS_SCHEMA = "mat-ai/wp10.9.5-training-readiness/v1"
BLOCKER_REGISTER_SCHEMA = "mat-ai/wp10.9.5-blocker-register/v1"
ACCEPTANCE_SCHEMA = "mat-ai/wp10.9-acceptance/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/wp10.9-artifact-manifest/v1"

DATA_SOURCE_LABEL = (
    "Materials Project via HF-Mirror / vinven7/materials-bandgap-prediction"
)
TARGET_UNIT = "eV"
PROMPT_MINIMUM_EV = 0.0
PROMPT_MAXIMUM_EV = 8.0
GROUP_SPLIT_SEED = 20261230
RARE_GROUP_THRESHOLD = 5

FEATURE_NAMES = (
    "element_count",
    "total_atoms",
    "atomic_number_mean",
    "atomic_number_std",
    "atomic_number_min",
    "atomic_number_max",
    "electronegativity_mean",
    "electronegativity_std",
    "electronegativity_min",
    "electronegativity_max",
    "atomic_mass_mean",
)

ELEMENT_SYMBOLS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
NOBLE_GASES = frozenset({"He", "Ne", "Ar", "Kr", "Xe", "Rn"})
NOBLE_GAS_MISSING_EN = frozenset({"He", "Ne", "Ar"})
SUPPORTED_ELEMENTS = frozenset(ELEM)
UNSUPPORTED_ELEMENTS = frozenset(ELEMENT_SYMBOLS) - SUPPORTED_ELEMENTS

_DECLARED_RANGE_RE = re.compile(
    r"range\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
    re.IGNORECASE,
)


class BandGapGovernanceError(RuntimeError):
    """Raised when a WP10.9 invariant cannot be established from evidence."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _round(value: Any, digits: int = 6) -> float | None:
    number = _finite(value)
    return round(number, digits) if number is not None else None


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _project_path(root: Path, relative: str | Path) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise BandGapGovernanceError(f"project-relative path required: {relative}")
    return root / path


def _parse_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
    return parsed if isinstance(parsed, list) else []


def _chemical_system(formula: str) -> str:
    counts = parse_formula(formula)
    if not counts:
        return f"UNPARSED:{formula}"
    return "-".join(sorted(counts))


def _stable_rank(seed: int, *parts: str) -> str:
    value = ":".join([str(seed), *parts])
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _summary(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {
            "count": 0,
            "minimum_ev": None,
            "q01_ev": None,
            "q05_ev": None,
            "q25_ev": None,
            "median_ev": None,
            "mean_ev": None,
            "q75_ev": None,
            "q95_ev": None,
            "q99_ev": None,
            "maximum_ev": None,
            "std_ev": None,
        }
    quantiles = np.quantile(array, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "count": int(len(array)),
        "minimum_ev": _round(np.min(array)),
        "q01_ev": _round(quantiles[0]),
        "q05_ev": _round(quantiles[1]),
        "q25_ev": _round(quantiles[2]),
        "median_ev": _round(quantiles[3]),
        "mean_ev": _round(np.mean(array)),
        "q75_ev": _round(quantiles[4]),
        "q95_ev": _round(quantiles[5]),
        "q99_ev": _round(quantiles[6]),
        "maximum_ev": _round(np.max(array)),
        "std_ev": _round(np.std(array)),
    }


def _load_labeled_split(
    root: Path,
    relative_path: str,
    split_name: str,
    *,
    read_only: bool,
) -> dict[str, Any]:
    """Load one historical split into stable sample records without rewriting it."""
    import pandas as pd

    path = _project_path(root, relative_path)
    if not path.is_file():
        raise BandGapGovernanceError(f"required split is missing: {relative_path}")
    frame = pd.read_parquet(path)
    samples: list[dict[str, Any]] = []
    malformed_rows = 0
    malformed_items = 0
    row_declared_ranges: Counter[str] = Counter()
    for row_index, row in enumerate(frame.to_dict("records")):
        formulas = _parse_list(row.get("formula"))
        completions = _parse_list(row.get("completion"))
        mpids = _parse_list(row.get("mpid"))
        prompt = str(row.get("prompt") or "")
        match = _DECLARED_RANGE_RE.search(prompt)
        declared_range = (
            [float(match.group(1)), float(match.group(2))] if match else None
        )
        if declared_range is not None:
            row_declared_ranges[
                f"{declared_range[0]:g}:{declared_range[1]:g}"
            ] += 1
        if (
            not formulas
            or len(formulas) != len(completions)
            or (mpids and len(mpids) != len(formulas))
        ):
            malformed_rows += 1
            continue
        for item_index, formula_value in enumerate(formulas):
            target = _finite(completions[item_index])
            formula = str(formula_value or "").strip()
            if target is None or not formula:
                malformed_items += 1
                continue
            mpid_value = mpids[item_index] if mpids else None
            mpid = str(mpid_value) if mpid_value is not None else None
            identity = mpid if mpid else f"row-{row_index}-item-{item_index}"
            samples.append({
                "sample_id": f"{split_name}:{identity}",
                "source_split": split_name,
                "row_index": row_index,
                "item_index": item_index,
                "formula": formula,
                "target_ev": float(target),
                "mpid": mpid,
                "legacy_mpid_namespace": (
                    "numeric_legacy" if mpid and mpid.isdigit()
                    else "non_numeric_or_missing"
                ),
                "chemical_system": _chemical_system(formula),
                "declared_range_ev": declared_range,
                "row_prompt_declares_0_to_8": declared_range == [0.0, 8.0],
                "read_only": read_only,
            })
    return {
        "path": relative_path,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "raw_rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "expanded_count": len(samples),
        "malformed_rows": malformed_rows,
        "malformed_items": malformed_items,
        "row_declared_ranges": dict(sorted(row_declared_ranges.items())),
        "samples": samples,
    }


def _load_all_bandgap_splits(root: Path) -> dict[str, Any]:
    train = _load_labeled_split(
        root,
        "data/datasets/bandgap_train.parquet",
        "train",
        read_only=True,
    )
    historical_test = _load_labeled_split(
        root,
        "data/datasets/bandgap_test.parquet",
        "historical_test",
        read_only=True,
    )
    return {"train": train, "historical_test": historical_test}


def _source_integrity(root: Path) -> dict[str, Any]:
    config_path = _project_path(
        root, "configs/model_optimization/bandgap_optimization_v1.json"
    )
    config = read_json(config_path)
    expected = config.get("source_integrity") or {}
    rows: list[dict[str, Any]] = []
    for relative, expected_sha in sorted(expected.items()):
        path = _project_path(root, relative)
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        rows.append({
            "path": relative,
            "exists": exists,
            "expected_sha256": expected_sha,
            "actual_sha256": actual,
            "matched": bool(exists and actual == expected_sha),
        })
    failed = [row["path"] for row in rows if not row["matched"]]
    if failed:
        raise BandGapGovernanceError(
            "WP10.8-pinned source integrity mismatch: " + ", ".join(failed)
        )
    return {
        "checked_count": len(rows),
        "matched_count": sum(row["matched"] for row in rows),
        "ok": True,
        "files": rows,
    }


def _model_asset_rows(manifest: Mapping[str, Any], asset_ids: set[str]) -> list[dict[str, Any]]:
    return [
        asset for asset in manifest.get("assets", [])
        if asset.get("id") in asset_ids
    ]


def _dataset_integrity_row(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": _relative(path, root),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def _prediction_digest(value: Any) -> str:
    array = np.asarray(value, dtype="<f8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def build_wp10_9_0(root: Path, splits: Mapping[str, Any]) -> dict[str, Any]:
    """Reproduce the frozen historical baseline and audit its source contract."""
    source_integrity = _source_integrity(root)
    train = splits["train"]
    test = splits["historical_test"]
    train_samples = train["samples"]
    test_samples = test["samples"]
    train_formulas = [sample["formula"] for sample in train_samples]
    test_formulas = [sample["formula"] for sample in test_samples]
    train_targets = np.asarray([sample["target_ev"] for sample in train_samples], dtype=float)
    test_targets = np.asarray([sample["target_ev"] for sample in test_samples], dtype=float)
    model_path = _project_path(root, "models/band_gap_rf.pkl")
    metadata_path = _project_path(root, "models/band_gap_meta.json")
    model_json_path = _project_path(root, "models/band_gap_model.json")
    manifest_path = _project_path(root, "deploy/model_assets.manifest.json")
    if not all(path.is_file() for path in (model_path, metadata_path, model_json_path, manifest_path)):
        raise BandGapGovernanceError("frozen BandGap model assets are incomplete")
    with model_path.open("rb") as handle:
        model = pickle.load(handle)
    x_train = _bandgap_feature_matrix(train_formulas)
    x_test = _bandgap_feature_matrix(test_formulas)
    if x_train.shape[1] != len(FEATURE_NAMES) or x_test.shape[1] != len(FEATURE_NAMES):
        raise BandGapGovernanceError("legacy BandGap feature width is not 11")
    train_predicted = _predict_bandgap_values(model, x_train)
    test_predicted = _predict_bandgap_values(model, x_test)
    train_metrics = regression_metrics(train_targets, train_predicted)
    test_metrics = regression_metrics(test_targets, test_predicted)
    metadata = read_json(metadata_path)
    model_metadata_detail = read_json(model_json_path)
    manifest = read_json(manifest_path)
    expected_r2 = 0.6151
    expected_mae = 0.7307
    expected_rmse = 1.0080
    computed_r2 = float(test_metrics["r2"])
    computed_mae = float(test_metrics["mae_ev"])
    computed_rmse = float(test_metrics["rmse_ev"])
    metadata_match = bool(
        abs(computed_r2 - float(metadata.get("test_r2", float("nan")))) <= 5.1e-5
        and abs(computed_mae - float(metadata.get("test_mae", float("nan")))) <= 5.1e-5
    )
    historical_match = bool(
        abs(computed_r2 - expected_r2) <= 5.1e-5
        and abs(computed_mae - expected_mae) <= 5.1e-5
        and abs(computed_rmse - expected_rmse) <= 1.0e-4
    )
    if not historical_match:
        raise BandGapGovernanceError(
            "frozen RF no longer reproduces WP10.8 historical test metrics"
        )
    train_systems = {sample["chemical_system"] for sample in train_samples}
    test_systems = {sample["chemical_system"] for sample in test_samples}
    train_formulas_set = set(train_formulas)
    shared_systems = sorted(train_systems & test_systems)
    shared_formulas = sorted(train_formulas_set & set(test_formulas))
    test_rows_in_shared_systems = sum(
        sample["chemical_system"] in train_systems for sample in test_samples
    )
    train_rows_in_shared_systems = sum(
        sample["chemical_system"] in test_systems for sample in train_samples
    )
    license_audit = read_json(_project_path(root, "data/reports/stage9_1/license_audit.json"))
    registry = read_json(
        _project_path(root, "data/external/registry/stage9_2_3_external_dataset_registry.json")
    )
    registry_records = {
        str(item.get("dataset_id")): item
        for item in registry.get("records", [])
        if isinstance(item, Mapping)
    }
    mp_audit = read_json(
        _project_path(root, "data/reports/stage9_2_3/materials_project_audit_report.json")
    )
    local_assets = {
        item.get("local_path"): item for item in license_audit.get("local_assets", [])
    }
    train_license = local_assets.get("data/datasets/bandgap_train.parquet") or {}
    test_license = local_assets.get("data/datasets/bandgap_test.parquet") or {}
    external_sources = license_audit.get("external_sources") or []
    mp_license_base = next(
        (
            item for item in external_sources
            if isinstance(item, Mapping) and item.get("dataset_id") == "materials_project"
        ),
        {},
    )
    mp_license = registry_records.get("materials_project") or mp_license_base
    model_metadata_manifest_rows = _model_asset_rows(
        manifest, {"band-gap-rf-model", "band-gap-rf-metadata"}
    )
    metadata_source = str(metadata.get("source") or "")
    source_audit = {
        "schema_version": SOURCE_AUDIT_SCHEMA,
        "stage": "WP10.9.0",
        "generated_at": utc_now_iso(),
        "source_integrity": source_integrity,
        "data_sources": {
            "dataset_manifest_declared_source": "vinven7/materials-bandgap-prediction",
            "dataset_manifest_revision": None,
            "model_metadata_source": metadata_source,
            "source_label": DATA_SOURCE_LABEL,
            "raw_generation_provenance": "not_recorded",
            "target_generation_function": "not_recorded",
            "target_calculation_method": "not_recorded",
            "target_unit": TARGET_UNIT,
            "local_train": dataset_row(train, root),
            "local_historical_test": dataset_row(test, root),
        },
        "dataset_schema": {
            "train_columns": train["columns"],
            "historical_test_columns": test["columns"],
            "expanded_columns_present": ["prompt", "completion", "formula", "mpid"],
            "structure_column_present": False,
            "temperature_or_pressure_present": False,
            "split_generation_manifest": "not_recorded",
        },
        "feature_contract": {
            "feature_width": len(FEATURE_NAMES),
            "feature_names_in_order": list(FEATURE_NAMES),
            "implementation": "agent/featurize.py",
            "implementation_sha256": sha256_file(_project_path(root, "agent/featurize.py")),
            "structure_feature_present": False,
            "atomic_radius_feature_present": False,
            "legacy_missing_value_behavior": (
                "Unsupported elements are omitted from numeric statistics but still counted in element_count and total_atoms; zero electronegativity values for He/Ne/Ar are replaced with 2.0."
            ),
            "reviewed_anomaly_examples": {
                "unsupported_Ac_in_Ac2O3": {
                    "legacy_vector": [float(x) for x in featurize("Ac2O3")],
                    "unsupported_elements": ["Ac"],
                },
                "noble_gas_Ne": {
                    "legacy_vector": [float(x) for x in featurize("Ne")],
                    "legacy_electronegativity_replacement": 2.0,
                },
            },
        },
        "model_metadata": {
            "model": metadata.get("model"),
            "target": metadata.get("target"),
            "unit": metadata.get("unit"),
            "declared_test_r2": metadata.get("test_r2"),
            "declared_test_mae_ev": metadata.get("test_mae"),
            "declared_training_samples": metadata.get("n_samples"),
            "training_script_configuration": model_metadata_detail,
            "model_sha256": sha256_file(model_path),
            "metadata_sha256": sha256_file(metadata_path),
            "metadata_matches_reproduction": metadata_match,
            "manifest_assets": model_metadata_manifest_rows,
        },
        "license": {
            "train_local": train_license,
            "historical_test_local": test_license,
            "materials_project": mp_license,
            "model_asset_license": ((model_metadata_manifest_rows or [{}])[0].get("license") or {}),
            "training_permission": "not_granted",
            "data_license_approved": False,
            "rights_scope": {
                "raw_numeric_tables": "review_required_not_approved_for_training",
                "source_images": "not_applicable_numeric_dataset",
                "curve_data": "not_applicable_numeric_dataset",
                "annotations": "not_applicable_historical_split_generator_not_recorded",
            },
        },
        "reproduction": {
            "model_weights_modified": False,
            "train_samples": len(train_samples),
            "historical_test_samples": len(test_samples),
            "train_metrics": train_metrics,
            "historical_test_metrics": test_metrics,
            "prediction_sha256": _prediction_digest(test_predicted),
            "historical_reference_metrics": {
                "r2": expected_r2,
                "mae_ev": expected_mae,
                "rmse_ev": expected_rmse,
            },
            "within_tolerance": historical_match,
        },
        "split_diagnosis": {
            "training_chemical_system_count": len(train_systems),
            "historical_test_chemical_system_count": len(test_systems),
            "shared_chemical_system_count": len(shared_systems),
            "train_rows_in_shared_systems": train_rows_in_shared_systems,
            "historical_test_rows_in_shared_systems": test_rows_in_shared_systems,
            "shared_exact_formula_count": len(shared_formulas),
            "shared_exact_formula_examples": shared_formulas[:20],
            "historical_test_is_independent_holdout": False,
        },
        "boundary": {
            "read_only_source_audit": True,
            "training_executed": False,
            "model_weights_modified": False,
            "historical_reports_overwritten": False,
            "git_write_operations": False,
        },
    }
    historical_baseline = {
        "schema_version": HISTORICAL_BASELINE_SCHEMA,
        "stage": "WP10.9.0",
        "generated_at": source_audit["generated_at"],
        "source_audit_digest": stable_sha256(source_audit),
        "model": {
            "asset_id": "band-gap-rf-model",
            "model_family": "RandomForestRegressor",
            "feature_mode": "composition_only",
            "feature_count": len(FEATURE_NAMES),
            "model_sha256": source_audit["model_metadata"]["model_sha256"],
            "metadata_sha256": source_audit["model_metadata"]["metadata_sha256"],
        },
        "historical_split": {
            "train_count": len(train_samples),
            "historical_test_count": len(test_samples),
            "historical_test_role": "diagnostic_only_not_holdout",
        },
        "reproduced_metrics": {
            "train": train_metrics,
            "historical_test": test_metrics,
        },
        "declared_metrics": {
            "r2": expected_r2,
            "mae_ev": expected_mae,
            "rmse_ev": expected_rmse,
        },
        "reproduction_matches_declared": historical_match,
        "reproduction_matches_model_metadata": metadata_match,
        "leakage": {
            "shared_chemical_system_count": len(shared_systems),
            "historical_test_rows_in_shared_systems": test_rows_in_shared_systems,
            "shared_exact_formula_count": len(shared_formulas),
        },
        "interpretation": (
            "The frozen RF remains reproducible as a historical baseline, but the historical test split is not chemical-system group-isolated and cannot be relabeled as an independent holdout."
        ),
        "training_gate_effect": "historical_evidence_only_not_training_authorization",
        "release_ready": False,
    }
    return {
        "source_audit": source_audit,
        "historical_baseline": historical_baseline,
    }


def dataset_row(split: Mapping[str, Any], _root: Path) -> dict[str, Any]:
    return {
        "path": split["path"],
        "sha256": split["sha256"],
        "bytes": split["bytes"],
        "raw_rows": split["raw_rows"],
        "columns": split["columns"],
        "expanded_count": split["expanded_count"],
        "malformed_rows": split["malformed_rows"],
        "malformed_items": split["malformed_items"],
        "declared_ranges": split["row_declared_ranges"],
    }


def _duplicate_formula_conflicts(samples: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample["formula"])].append(sample)
    conflicts: dict[str, list[dict[str, Any]]] = {}
    for formula, rows in grouped.items():
        if len(rows) < 2:
            continue
        targets = [float(row["target_ev"]) for row in rows]
        if max(targets) - min(targets) > 1.0e-9:
            conflicts[formula] = [dict(row) for row in rows]
    return conflicts


def build_wp10_9_1(splits: Mapping[str, Any]) -> dict[str, Any]:
    """Audit label ranges and build a non-destructive human review queue."""
    generated_at = utc_now_iso()
    summaries: dict[str, Any] = {}
    range_counts: dict[str, Any] = {}
    anomalies: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "historical_test"):
        samples = splits[split_name]["samples"]
        values = [float(sample["target_ev"]) for sample in samples]
        summaries[split_name] = _summary(values)
        range_counts[split_name] = {
            "below_prompt_minimum": sum(value < PROMPT_MINIMUM_EV for value in values),
            "within_prompt_0_to_8": sum(
                PROMPT_MINIMUM_EV <= value <= PROMPT_MAXIMUM_EV for value in values
            ),
            "above_prompt_maximum": sum(value > PROMPT_MAXIMUM_EV for value in values),
            "declared_range_mismatch": sum(
                not bool(sample.get("row_prompt_declares_0_to_8")) for sample in samples
            ),
        }
        for sample in samples:
            if not math.isfinite(float(sample["target_ev"])):
                key = sample["sample_id"]
                anomalies[key] = {
                    "sample_id": key,
                    "split": split_name,
                    "formula": sample["formula"],
                    "mpid": sample["mpid"],
                    "band_gap": sample["target_ev"],
                    "source": DATA_SOURCE_LABEL,
                    "unit": TARGET_UNIT,
                    "method": "not_recorded",
                    "anomaly_reason": "non_finite_label",
                    "disposition": "retain_original_source; exclude_from_approved_training_subset_until_review",
                    "review_status": "needs_review",
                }
            if float(sample["target_ev"]) > PROMPT_MAXIMUM_EV:
                key = sample["sample_id"]
                anomalies[key] = {
                    "sample_id": key,
                    "split": split_name,
                    "formula": sample["formula"],
                    "mpid": sample["mpid"],
                    "band_gap": sample["target_ev"],
                    "source": DATA_SOURCE_LABEL,
                    "unit": TARGET_UNIT,
                    "method": "not_recorded",
                    "anomaly_reason": "above_prompt_declared_maximum_8_ev",
                    "disposition": "retain_original_source; exclude_from_approved_training_subset_until_review",
                    "review_status": "needs_review",
                }
            if float(sample["target_ev"]) < PROMPT_MINIMUM_EV:
                key = sample["sample_id"]
                anomalies[key] = {
                    "sample_id": key,
                    "split": split_name,
                    "formula": sample["formula"],
                    "mpid": sample["mpid"],
                    "band_gap": sample["target_ev"],
                    "source": DATA_SOURCE_LABEL,
                    "unit": TARGET_UNIT,
                    "method": "not_recorded",
                    "anomaly_reason": "below_prompt_declared_minimum_0_ev",
                    "disposition": "retain_original_source; exclude_from_approved_training_subset_until_review",
                    "review_status": "needs_review",
                }
        for formula, rows in _duplicate_formula_conflicts(samples).items():
            for row in rows:
                key = row["sample_id"]
                existing = anomalies.get(key)
                reason = "duplicate_formula_target_conflict"
                if existing:
                    existing["secondary_anomaly_reasons"] = [reason]
                else:
                    anomalies[key] = {
                        "sample_id": key,
                        "split": split_name,
                        "formula": formula,
                        "mpid": row["mpid"],
                        "band_gap": row["target_ev"],
                        "source": DATA_SOURCE_LABEL,
                        "unit": TARGET_UNIT,
                        "method": "not_recorded",
                        "anomaly_reason": reason,
                        "disposition": "retain_original_source; require_polymorph_and_target_policy_review",
                        "review_status": "needs_review",
                    }
    queue_rows = sorted(
        anomalies.values(),
        key=lambda row: (row["split"], row["sample_id"], row["anomaly_reason"]),
    )
    anomaly_counts = Counter(row["anomaly_reason"] for row in queue_rows)
    for split_name in ("train", "historical_test"):
        rows = [row for row in queue_rows if row["split"] == split_name]
        range_counts[split_name]["review_queue_count"] = len(rows)
    label_schema = {
        "schema_version": LABEL_SCHEMA,
        "stage": "WP10.9.1",
        "generated_at": generated_at,
        "label_contract": {
            "target_name": "band_gap",
            "unit": TARGET_UNIT,
            "source": DATA_SOURCE_LABEL,
            "generation_method": "not_recorded",
            "prompt_declared_range_ev": [PROMPT_MINIMUM_EV, PROMPT_MAXIMUM_EV],
            "observed_values_are_preserved": True,
            "automatic_clipping_allowed": False,
            "automatic_deletion_allowed": False,
        },
        "review_record_fields": {
            "required": [
                "sample_id", "band_gap", "source", "unit", "method",
                "anomaly_reason", "disposition", "review_status",
            ],
            "allowed_review_status": ["pending", "needs_review", "accepted", "rejected"],
            "default_review_status": "needs_review",
            "allowed_anomaly_reason": [
                "non_finite_label",
                "below_prompt_declared_minimum_0_ev",
                "above_prompt_declared_maximum_8_ev",
                "duplicate_formula_target_conflict",
            ],
        },
        "identity": {
            "sample_id_format": "<source_split>:<legacy_mpid>",
            "train_and_historical_test_are_kept_separate": True,
        },
    }
    label_audit = {
        "schema_version": LABEL_AUDIT_SCHEMA,
        "stage": "WP10.9.1",
        "generated_at": generated_at,
        "target_unit": TARGET_UNIT,
        "declared_prompt_range_ev": [PROMPT_MINIMUM_EV, PROMPT_MAXIMUM_EV],
        "source": DATA_SOURCE_LABEL,
        "method": "not_recorded",
        "split_summaries": summaries,
        "split_range_counts": range_counts,
        "anomalies": {
            "total_review_rows": len(queue_rows),
            "distinct_reason_counts": dict(sorted(anomaly_counts.items())),
            "above_8_ev_count": sum(
                row["anomaly_reason"] == "above_prompt_declared_maximum_8_ev"
                for row in queue_rows
            ),
            "duplicate_conflict_rows": sum(
                row["anomaly_reason"] == "duplicate_formula_target_conflict"
                for row in queue_rows
            ),
            "all_retained_in_source": True,
            "review_queue_file": "WP10_9_1_LABEL_REVIEW_QUEUE.json",
        },
        "label_schema_file": "WP10_9_1_LABEL_SCHEMA.json",
        "review_status": "pending_human_review",
        "training_label_domain_ready": False,
        "boundary": {
            "labels_clipped": False,
            "labels_deleted": False,
            "source_files_modified": False,
            "training_executed": False,
        },
    }
    review_queue = {
        "schema_version": "mat-ai/wp10.9.1-label-review-queue/v1",
        "stage": "WP10.9.1",
        "generated_at": generated_at,
        "record_count": len(queue_rows),
        "records": queue_rows,
    }
    return {
        "label_audit": label_audit,
        "label_schema": label_schema,
        "label_review_queue": review_queue,
    }


def _element_property_entry(
    symbol: str,
    property_name: str,
    value: float | int | None,
    status: str,
    *,
    legacy_value: float | int | None = None,
    note: str,
) -> dict[str, Any]:
    return {
        "property": property_name,
        "status": status,
        "value": value,
        "legacy_value": legacy_value if legacy_value is not None else value,
        "note": note,
    }


def build_element_support_schema() -> dict[str, Any]:
    """Build an explicit 118-element support registry for current feature inputs."""
    elements: list[dict[str, Any]] = []
    for symbol in ELEMENT_SYMBOLS:
        supported = symbol in ELEM
        if not supported:
            elements.append({
                "symbol": symbol,
                "support_status": "unsupported",
                "properties": {
                    "atomic_number": _element_property_entry(
                        symbol, "atomic_number", None, "unsupported", note="Not present in legacy ELEM registry."
                    ),
                    "electronegativity": _element_property_entry(
                        symbol, "electronegativity", None, "unsupported", note="Not present in legacy ELEM registry."
                    ),
                    "atomic_mass": _element_property_entry(
                        symbol, "atomic_mass", None, "unsupported", note="Not present in legacy ELEM registry."
                    ),
                    "atomic_radius": _element_property_entry(
                        symbol, "atomic_radius", None, "unsupported", note="Atomic radius is not part of the 11-dimensional legacy feature vector."
                    ),
                },
                "legacy_behavior": "omitted_from_numeric_statistics_but_still_counted_in_element_count_and_total_atoms",
            })
            continue
        atomic_number, legacy_en, atomic_mass = ELEM[symbol]
        en_status = "not_applicable" if symbol in NOBLE_GAS_MISSING_EN else "supported"
        en_note = (
            "Noble-gas Pauling electronegativity is not used as a governed numeric feature; the legacy value is retained only for historical reproduction."
            if symbol in NOBLE_GAS_MISSING_EN
            else "Finite value from the legacy ELEM table."
        )
        if symbol in {"He", "Ne", "Ar"}:
            en_note += " Legacy featurize() silently replaced its 0.0 placeholder with 2.0."
        elif symbol in NOBLE_GASES:
            en_note += " The legacy table supplies a finite value for this noble gas and does not use the 2.0 replacement."
        elements.append({
            "symbol": symbol,
            "support_status": "supported",
            "properties": {
                "atomic_number": _element_property_entry(
                    symbol,
                    "atomic_number",
                    float(atomic_number),
                    "supported",
                    note="Present in legacy ELEM table.",
                ),
                "electronegativity": _element_property_entry(
                    symbol,
                    "electronegativity",
                    None if en_status == "not_applicable" else float(legacy_en),
                    en_status,
                    legacy_value=float(legacy_en),
                    note=en_note,
                ),
                "atomic_mass": _element_property_entry(
                    symbol,
                    "atomic_mass",
                    float(atomic_mass),
                    "supported",
                    note="Present in legacy ELEM table.",
                ),
                "atomic_radius": _element_property_entry(
                    symbol,
                    "atomic_radius",
                    None,
                    "missing",
                    note="Atomic radius is unavailable in the current data table and is not included in the 11-dimensional feature contract.",
                ),
            },
            "legacy_behavior": "included_in_legacy_11d_features_with_zero_en_replaced_by_2.0_for_He_Ne_Ar",
        })
    status_counts = Counter(item["support_status"] for item in elements)
    return {
        "schema_version": ELEMENT_SCHEMA,
        "stage": "WP10.9.2",
        "generated_at": utc_now_iso(),
        "registry_scope": "periodic_table_elements_1_to_118",
        "element_count": len(elements),
        "status_counts": dict(sorted(status_counts.items())),
        "allowed_statuses": ["supported", "unsupported", "missing", "not_applicable"],
        "legacy_feature_names": list(FEATURE_NAMES),
        "legacy_feature_implementation_sha256": None,
        "missing_value_policy": {
            "unsupported": "fail_closed_no_governed_feature_vector",
            "missing": "surface_explicitly_do_not_substitute_physically_meaningful_default",
            "not_applicable": "surface_explicitly_do_not_substitute_physically_meaningful_default",
            "legacy_compatibility": "preserve_existing_featurize_output_only_for_historical_reproduction",
        },
        "atomic_radius_contract": {
            "in_current_11d_feature_vector": False,
            "status": "missing",
            "legacy_default_used": False,
        },
        "elements": elements,
    }


def governed_feature_result(formula: str) -> dict[str, Any]:
    """Return fail-closed feature status and a vector for complete compositions."""
    counts = parse_formula(formula)
    elements = list(counts)
    unsupported = sorted(element for element in elements if element not in ELEM)
    not_applicable = sorted(
        element for element in elements if element in NOBLE_GAS_MISSING_EN
    )
    missing_11d = sorted(
        element
        for element in elements
        if element in ELEM
        and (
            ELEM[element][0] is None
            or ELEM[element][2] is None
            or (element not in NOBLE_GAS_MISSING_EN and ELEM[element][1] is None)
        )
    )
    common = {
        "formula": formula,
        "parsed_elements": sorted(elements),
        "unsupported_elements": unsupported,
        "not_applicable_elements": not_applicable,
        "missing_11d_properties": missing_11d,
        "atomic_radius_status": "missing_not_part_of_11d_contract",
        "legacy_default_used": False,
    }
    if not counts:
        return {**common, "status": "missing", "vector": None, "feature_names": list(FEATURE_NAMES)}
    if unsupported:
        return {**common, "status": "unsupported", "vector": None, "feature_names": list(FEATURE_NAMES)}
    if not_applicable or missing_11d:
        return {**common, "status": "not_applicable" if not_applicable else "missing", "vector": None, "feature_names": list(FEATURE_NAMES)}
    total = sum(counts.values())
    if total <= 0:
        return {**common, "status": "missing", "vector": None, "feature_names": list(FEATURE_NAMES)}
    weights = np.asarray([counts[element] for element in elements], dtype=float)
    atomic_numbers = np.asarray([ELEM[element][0] for element in elements], dtype=float)
    electronegativities = np.asarray([ELEM[element][1] for element in elements], dtype=float)
    atomic_masses = np.asarray([ELEM[element][2] for element in elements], dtype=float)
    vector: list[float] = [float(len(elements)), float(total)]
    for values in (atomic_numbers, electronegativities, atomic_masses):
        mean = float(np.average(values, weights=weights))
        std = float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))
        vector.extend([mean, std, float(values.min()), float(values.max())])
    vector = vector[:11]
    return {
        **common,
        "status": "complete",
        "vector": vector,
        "feature_names": list(FEATURE_NAMES),
    }


def build_wp10_9_2(
    root: Path,
    splits: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit element and missing-value behavior while preserving legacy outputs."""
    schema = build_element_support_schema()
    schema["legacy_feature_implementation_sha256"] = sha256_file(
        _project_path(root, "agent/featurize.py")
    )
    split_audits: dict[str, Any] = {}
    for split_name in ("train", "historical_test"):
        samples = splits[split_name]["samples"]
        unsupported_counts: Counter[str] = Counter()
        noble_counts: Counter[str] = Counter()
        missing_en_counts: Counter[str] = Counter()
        unsupported_rows = 0
        noble_rows = 0
        missing_en_rows = 0
        eligible_rows = 0
        for sample in samples:
            counts = parse_formula(sample["formula"])
            unsupported = sorted(set(counts) - SUPPORTED_ELEMENTS)
            noble = sorted(set(counts) & NOBLE_GASES)
            missing_en = sorted(set(counts) & NOBLE_GAS_MISSING_EN)
            if unsupported:
                unsupported_rows += 1
                unsupported_counts.update(unsupported)
            if noble:
                noble_rows += 1
                noble_counts.update(noble)
            if missing_en:
                missing_en_rows += 1
                missing_en_counts.update(missing_en)
            if counts and not unsupported and not missing_en:
                eligible_rows += 1
        split_audits[split_name] = {
            "expanded_count": len(samples),
            "unsupported_row_count": unsupported_rows,
            "unsupported_element_row_counts": dict(sorted(unsupported_counts.items())),
            "noble_gas_row_count": noble_rows,
            "noble_gas_element_row_counts": dict(sorted(noble_counts.items())),
            "non_applicable_electronegativity_row_count": missing_en_rows,
            "non_applicable_electronegativity_element_row_counts": dict(
                sorted(missing_en_counts.items())
            ),
            "legacy_11d_eligible_row_count": eligible_rows,
        }
    legacy_supported = featurize("TiO2")
    governed_supported = governed_feature_result("TiO2")
    exact_match = bool(
        governed_supported.get("vector") is not None
        and np.array_equal(
            np.asarray(legacy_supported, dtype=float),
            np.asarray(governed_supported["vector"], dtype=float),
        )
    )
    ac_result = governed_feature_result("Ac2O3")
    ne_result = governed_feature_result("Ne")
    test_evidence = {
        "schema_version": FEATURE_EVIDENCE_SCHEMA,
        "stage": "WP10.9.2",
        "generated_at": utc_now_iso(),
        "checks": [
            {
                "check_id": "legacy_supported_formula_reproduces_exactly",
                "passed": exact_match,
                "formula": "TiO2",
                "legacy_vector": [float(value) for value in legacy_supported],
                "governed_vector": governed_supported.get("vector"),
            },
            {
                "check_id": "unsupported_element_fails_closed",
                "passed": ac_result["status"] == "unsupported" and ac_result["vector"] is None,
                "formula": "Ac2O3",
                "status": ac_result["status"],
                "unsupported_elements": ac_result["unsupported_elements"],
                "legacy_vector_for_reproduction_only": [float(value) for value in featurize("Ac2O3")],
            },
            {
                "check_id": "noble_gas_electronegativity_does_not_use_silent_default",
                "passed": ne_result["status"] == "not_applicable" and not ne_result["legacy_default_used"],
                "formula": "Ne",
                "status": ne_result["status"],
                "legacy_vector_for_reproduction_only": [float(value) for value in featurize("Ne")],
                "legacy_silent_replacement_value": 2.0,
            },
            {
                "check_id": "status_vocabulary_distinguishes_governance_states",
                "passed": {"supported", "unsupported", "missing", "not_applicable"} <= set(schema["allowed_statuses"]),
                "statuses": schema["allowed_statuses"],
            },
            {
                "check_id": "atomic_radius_missing_is_explicit",
                "passed": schema["atomic_radius_contract"]["status"] == "missing" and not schema["atomic_radius_contract"]["legacy_default_used"],
                "contract": schema["atomic_radius_contract"],
            },
        ],
        "all_checks_passed": False,
    }
    test_evidence["all_checks_passed"] = all(
        bool(item["passed"]) for item in test_evidence["checks"]
    )
    if not test_evidence["all_checks_passed"]:
        raise BandGapGovernanceError("WP10.9.2 feature-governance checks failed")
    audit = {
        "schema_version": ELEMENT_AUDIT_SCHEMA,
        "stage": "WP10.9.2",
        "generated_at": test_evidence["generated_at"],
        "legacy_feature_contract": {
            "feature_names": list(FEATURE_NAMES),
            "feature_width": len(FEATURE_NAMES),
            "implementation_sha256": schema["legacy_feature_implementation_sha256"],
            "zero_electronegativity_replacement": 2.0,
            "unsupported_element_behavior": (
                "Unsupported symbols are omitted from z/EN/mass statistics but remain in element_count and total_atoms."
            ),
            "atomic_radius_available": False,
            "missing_value_state_exposed_by_legacy_code": False,
        },
        "governed_contract": {
            "default_mode": "fail_closed",
            "allowed_states": ["supported", "unsupported", "missing", "not_applicable"],
            "unsupported_elements_fail_closed": True,
            "noble_gases_electronegativity_not_applicable": True,
            "physically_meaningful_default_substitution": False,
            "legacy_compatibility_mode": "preserved_only_for_historical_reproduction",
            "element_information_removed": False,
        },
        "observed_elements": {
            "supported_count": len(SUPPORTED_ELEMENTS),
            "unsupported_count": len(UNSUPPORTED_ELEMENTS),
            "explicitly_unsupported_examples": ["Ac", "Np", "Pa", "Pu"],
            "noble_gases": sorted(NOBLE_GASES),
        },
        "split_audits": split_audits,
        "feature_test_evidence": test_evidence,
        "element_support_schema_file": "WP10_9_2_ELEMENT_SUPPORT_SCHEMA.json",
        "training_feature_domain_ready": False,
        "boundary": {
            "shared_featurize_modified": False,
            "model_configuration_modified": False,
            "model_weights_modified": False,
            "training_executed": False,
        },
    }
    return {
        "element_audit": audit,
        "element_schema": schema,
        "feature_test_evidence": test_evidence,
    }


def _group_records(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    mutable: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        mutable[str(sample["chemical_system"])].append(sample)
    groups: list[dict[str, Any]] = []
    for system, rows in mutable.items():
        targets = [float(row["target_ev"]) for row in rows]
        groups.append({
            "chemical_system": system,
            "samples": list(rows),
            "sample_count": len(rows),
            "target_sum": float(sum(targets)),
            "target_mean": float(statistics.fmean(targets)),
        })
    return groups


def _quota_counts(total: int, fractions: Sequence[float]) -> list[int]:
    if not fractions or any(value <= 0 for value in fractions):
        raise ValueError("split fractions must be positive")
    normalization = sum(fractions)
    raw = [total * value / normalization for value in fractions]
    quotas = [int(math.floor(value)) for value in raw]
    remainder = total - sum(quotas)
    remainders = sorted(
        range(len(raw)), key=lambda index: (-(raw[index] - quotas[index]), index)
    )
    for index in remainders[:remainder]:
        quotas[index] += 1
    return quotas


def assign_chemical_system_groups(
    groups: Sequence[Mapping[str, Any]],
    split_names: Sequence[str],
    fractions: Sequence[float],
    *,
    seed: int,
    slot_prefix: str,
) -> dict[str, Any]:
    """Assign whole chemical-system groups to deterministic target-size buckets."""
    if len(split_names) != len(fractions):
        raise ValueError("split names and fractions must have equal length")
    total_samples = sum(int(group["sample_count"]) for group in groups)
    quotas = _quota_counts(total_samples, fractions)
    target = [
        {
            "name": name,
            "quota": quota,
            "count": 0,
            "target_sum": 0.0,
            "groups": [],
        }
        for name, quota in zip(split_names, quotas)
    ]
    global_mean = sum(
        float(group["target_sum"]) for group in groups
    ) / max(1, total_samples)
    ordered = sorted(
        groups,
        key=lambda group: (
            -int(group["sample_count"]),
            _stable_rank(seed, slot_prefix, str(group["chemical_system"])),
        ),
    )
    for group in ordered:
        group_count = int(group["sample_count"])
        group_sum = float(group["target_sum"])

        def slot_key(index: int) -> tuple[float, float, str, int]:
            slot = target[index]
            projected_count = int(slot["count"]) + group_count
            quota = max(1, int(slot["quota"]))
            projected_mean = (
                (float(slot["target_sum"]) + group_sum) / projected_count
                if projected_count
                else global_mean
            )
            fill_ratio = projected_count / quota
            mean_penalty = abs(projected_mean - global_mean)
            return (
                round(fill_ratio, 12),
                round(mean_penalty, 12),
                _stable_rank(seed, slot_prefix, str(group["chemical_system"])),
                index,
            )

        chosen_index = min(range(len(target)), key=slot_key)
        chosen = target[chosen_index]
        chosen["count"] = int(chosen["count"]) + group_count
        chosen["target_sum"] = float(chosen["target_sum"]) + group_sum
        chosen["groups"].append(str(group["chemical_system"]))
    assignment: dict[str, dict[str, Any]] = {}
    for slot in target:
        for system in slot["groups"]:
            assignment[system] = {
                "slot": slot["name"],
                "slot_index": split_names.index(slot["name"]) + 1,
            }
    return {
        "assignment": assignment,
        "quotas": dict(zip(split_names, quotas)),
        "slot_counts": {slot["name"]: slot["count"] for slot in target},
        "sample_count": total_samples,
        "seed": seed,
    }


def _target_stats_for_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [float(sample["target_ev"]) for sample in samples]
    summary = _summary(values)
    return {
        "sample_count": len(samples),
        "target_minimum_ev": summary["minimum_ev"],
        "target_q25_ev": summary["q25_ev"],
        "target_median_ev": summary["median_ev"],
        "target_mean_ev": summary["mean_ev"],
        "target_q75_ev": summary["q75_ev"],
        "target_maximum_ev": summary["maximum_ev"],
        "target_std_ev": summary["std_ev"],
    }


def _overlap_audit(rows: Sequence[Mapping[str, Any]], group_key: str) -> dict[str, Any]:
    by_slot: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_slot[str(row["slot"])].add(str(row[group_key]))
    overlaps: dict[str, int] = {}
    slots = sorted(by_slot)
    for left_index, left in enumerate(slots):
        for right in slots[left_index + 1:]:
            overlaps[f"{left}__{right}"] = len(by_slot[left] & by_slot[right])
    return {
        "group_key": group_key,
        "overlap_counts": overlaps,
        "overlap_total": sum(overlaps.values()),
        "no_overlap": sum(overlaps.values()) == 0,
    }


def build_wp10_9_3(splits: Mapping[str, Any]) -> dict[str, Any]:
    """Create reproducible chemical-system-group-isolated internal split and CV."""
    generated_at = utc_now_iso()
    train_samples = splits["train"]["samples"]
    groups = _group_records(train_samples)
    if len(groups) < 3:
        raise BandGapGovernanceError("too few chemical-system groups for a grouped split")
    split_names = ["train", "validation", "internal_test"]
    fractions = [0.70, 0.15, 0.15]
    primary = assign_chemical_system_groups(
        groups,
        split_names,
        fractions,
        seed=GROUP_SPLIT_SEED,
        slot_prefix="primary",
    )
    fold_names = [f"fold_{index}" for index in range(1, 6)]
    cv = assign_chemical_system_groups(
        groups,
        fold_names,
        [0.20] * 5,
        seed=GROUP_SPLIT_SEED,
        slot_prefix="cv5",
    )
    group_by_system = {group["chemical_system"]: group for group in groups}
    sample_rows: list[dict[str, Any]] = []
    for sample in train_samples:
        system = str(sample["chemical_system"])
        primary_slot = str(primary["assignment"][system]["slot"])
        cv_slot = str(cv["assignment"][system]["slot"])
        sample_rows.append({
            "sample_id": sample["sample_id"],
            "source_split": "train",
            "formula": sample["formula"],
            "mpid": sample["mpid"],
            "target_ev": sample["target_ev"],
            "chemical_system": system,
            "primary_split": primary_slot,
            "cv_fold": cv_slot,
            "slot": primary_slot,
        })
    overlap_checks = {
        "chemical_system_primary": _overlap_audit(sample_rows, "chemical_system"),
        "exact_formula_primary": _overlap_audit(sample_rows, "formula"),
        "legacy_mpid_primary": _overlap_audit(sample_rows, "mpid"),
    }
    cv_rows = [
        {
            **row,
            "slot": row["cv_fold"],
        }
        for row in sample_rows
    ]
    cv_overlap_checks = {
        "chemical_system_cv": _overlap_audit(cv_rows, "chemical_system"),
        "exact_formula_cv": _overlap_audit(cv_rows, "formula"),
    }
    if not all(item["no_overlap"] for item in overlap_checks.values()):
        raise BandGapGovernanceError("primary grouped split has cross-slot overlap")
    if not all(item["no_overlap"] for item in cv_overlap_checks.values()):
        raise BandGapGovernanceError("grouped CV assignment has cross-fold overlap")
    primary_metrics: dict[str, Any] = {}
    for name in split_names:
        slot_samples = [row for row in sample_rows if row["primary_split"] == name]
        slot_systems = sorted({row["chemical_system"] for row in slot_samples})
        primary_metrics[name] = {
            **_target_stats_for_samples(slot_samples),
            "chemical_system_count": len(slot_systems),
            "chemical_system_digest": stable_sha256(slot_systems),
            "target_quota": primary["quotas"][name],
            "sample_quota_delta": len(slot_samples) - primary["quotas"][name],
            "is_holdout": False,
        }
    cv_metrics: dict[str, Any] = {}
    for name in fold_names:
        fold_samples = [row for row in sample_rows if row["cv_fold"] == name]
        fold_systems = sorted({row["chemical_system"] for row in fold_samples})
        cv_metrics[name] = {
            **_target_stats_for_samples(fold_samples),
            "chemical_system_count": len(fold_systems),
            "chemical_system_digest": stable_sha256(fold_systems),
            "target_quota": cv["quotas"][name],
            "sample_quota_delta": len(fold_samples) - cv["quotas"][name],
        }
    size_distribution = Counter()
    for group in groups:
        count = int(group["sample_count"])
        if count == 1:
            size_distribution["size_1"] += 1
        elif count == 2:
            size_distribution["size_2"] += 1
        elif count < RARE_GROUP_THRESHOLD:
            size_distribution["size_3_to_4"] += 1
        else:
            size_distribution["size_5_or_more"] += 1
    rare_groups = [group for group in groups if int(group["sample_count"]) < RARE_GROUP_THRESHOLD]
    rare_groups_sorted = sorted(
        rare_groups,
        key=lambda group: (-int(group["sample_count"]), str(group["chemical_system"])),
    )
    group_manifest_rows = []
    for group in sorted(groups, key=lambda value: str(value["chemical_system"])):
        system = str(group["chemical_system"])
        group_manifest_rows.append({
            "chemical_system": system,
            "sample_count": int(group["sample_count"]),
            "exact_formula_count": len({sample["formula"] for sample in group["samples"]}),
            "target_mean_ev": _round(group["target_mean"]),
            "rare_group": int(group["sample_count"]) < RARE_GROUP_THRESHOLD,
            "primary_split": primary["assignment"][system]["slot"],
            "cv_fold": cv["assignment"][system]["slot"],
        })
    spec = {
        "schema_version": SPLIT_SPEC_SCHEMA,
        "stage": "WP10.9.3",
        "generated_at": generated_at,
        "source_scope": {
            "assignment_input": "existing training split only",
            "training_path": "data/datasets/bandgap_train.parquet",
            "training_sha256": splits["train"]["sha256"],
            "historical_test_path": "data/datasets/bandgap_test.parquet",
            "historical_test_sha256": splits["historical_test"]["sha256"],
            "historical_test_used_for_assignment": False,
            "historical_test_used_for_threshold_tuning": False,
            "new_external_data_used": False,
        },
        "pre_registered_contract": {
            "group_key": "chemical_system",
            "additional_leakage_guards": ["exact_formula", "legacy_mpid"],
            "primary_split_names": split_names,
            "primary_split_fractions": dict(zip(split_names, fractions)),
            "grouped_cv_folds": 5,
            "random_seed": GROUP_SPLIT_SEED,
            "algorithm": (
                "Sort chemical-system groups by descending sample count with a seeded SHA-256 tie-breaker; greedily assign each whole group to the slot with the lowest projected normalized sample fill, then closest projected target mean, with deterministic tie-breakers."
            ),
            "rare_group_threshold": RARE_GROUP_THRESHOLD,
            "old_test_can_be_used_as_holdout": False,
            "internal_test_is_holdout": False,
        },
        "acceptance_rules": {
            "same_chemical_system_cannot_cross_slots": True,
            "same_exact_formula_cannot_cross_slots": True,
            "same_legacy_mpid_cannot_cross_slots": True,
            "all_training_samples_assigned_once": True,
            "assignment_is_reproducible_from_seed": True,
        },
    }
    manifest = {
        "schema_version": SPLIT_MANIFEST_SCHEMA,
        "stage": "WP10.9.3",
        "generated_at": generated_at,
        "source": {
            "path": "data/datasets/bandgap_train.parquet",
            "sha256": splits["train"]["sha256"],
            "sample_count": len(train_samples),
            "chemical_system_group_count": len(groups),
        },
        "algorithm": spec["pre_registered_contract"],
        "primary_quotas": primary["quotas"],
        "cv_quotas": cv["quotas"],
        "groups": group_manifest_rows,
        "sample_assignments": sample_rows,
        "assignment_digest": stable_sha256(sample_rows),
        "holdout_created": False,
        "historical_test_included": False,
    }
    metrics = {
        "schema_version": SPLIT_METRICS_SCHEMA,
        "stage": "WP10.9.3",
        "generated_at": generated_at,
        "training_sample_count": len(train_samples),
        "chemical_system_group_count": len(groups),
        "rare_group_threshold": RARE_GROUP_THRESHOLD,
        "group_size_distribution": dict(sorted(size_distribution.items())),
        "rare_group_count": len(rare_groups),
        "rare_group_sample_count": sum(int(group["sample_count"]) for group in rare_groups),
        "rare_group_counts_match": sum(size_distribution.values()) == len(groups),
        "primary_split": primary_metrics,
        "grouped_cv": cv_metrics,
        "overlap_checks": overlap_checks,
        "cv_overlap_checks": cv_overlap_checks,
        "assignment_digest": manifest["assignment_digest"],
        "historical_test_usage": "read_only_audit_not_assigned_not_tuned",
        "evaluation_eligibility": {
            "internal_grouped_cv_design_ready": True,
            "internal_train_validation_test_design_ready": True,
            "independent_holdout_ready": False,
            "reliable_cross_system_evaluation_claim_allowed": False,
            "reason": (
                "The grouped assignment has many singleton/small systems and is not a new independent external holdout; it only supports internal leakage-resistant design plus group-level diagnostics after an approved training protocol exists."
            ),
        },
        "boundary": {
            "old_test_modified": False,
            "holdout_touched": False,
            "training_executed": False,
            "data_downloaded": False,
        },
    }
    return {
        "split_spec": spec,
        "split_manifest": manifest,
        "group_metrics": metrics,
        "rare_group_examples": [
            {
                "chemical_system": group["chemical_system"],
                "sample_count": group["sample_count"],
                "target_mean_ev": _round(group["target_mean"]),
                "primary_split": primary["assignment"][group["chemical_system"]]["slot"],
            }
            for group in rare_groups_sorted[:25]
        ],
    }


def _load_materials_project_index(index_path: Path) -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "select material_id, formula_pretty, byte_offset from materials"
        ).fetchall()
    finally:
        connection.close()
    by_formula: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_material_id: dict[str, dict[str, Any]] = {}
    for material_id, formula, byte_offset in rows:
        item = {
            "material_id": str(material_id),
            "formula_pretty": str(formula or ""),
            "byte_offset": int(byte_offset),
        }
        by_formula[item["formula_pretty"]].append(item)
        by_material_id[item["material_id"]] = item
    for values in by_formula.values():
        values.sort(key=lambda value: value["material_id"])
    return {
        "row_count": len(rows),
        "by_formula": by_formula,
        "by_material_id": by_material_id,
        "mp_prefixed_count": sum(str(row[0]).startswith("mp-") for row in rows),
        "non_mp_prefixed_count": sum(not str(row[0]).startswith("mp-") for row in rows),
    }


def _read_materials_project_candidates(
    summary_path: Path,
    requested: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    metadata: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    ordered = sorted(requested.items(), key=lambda item: int(item[1]["byte_offset"]))
    with summary_path.open("rb") as handle:
        for material_id, index_row in ordered:
            try:
                handle.seek(int(index_row["byte_offset"]))
                record = json.loads(handle.readline().decode("utf-8"))
            except Exception as exc:
                errors.append(f"{material_id}:{type(exc).__name__}")
                continue
            symmetry = record.get("symmetry") or {}
            builder = record.get("builder_meta") or {}
            metadata[material_id] = {
                "structure_id": material_id,
                "formula_pretty": record.get("formula_pretty") or index_row["formula_pretty"],
                "crystal_system": symmetry.get("crystal_system") or "unknown",
                "space_group_symbol": symmetry.get("symbol"),
                "space_group_number": symmetry.get("number"),
                "calculation_method": "not_recorded_in_local_summary",
                "calculation_method_status": "missing",
                "band_gap_ev": _finite(record.get("band_gap")),
                "band_gap_is_finite": _finite(record.get("band_gap")) is not None,
                "theoretical": record.get("theoretical"),
                "source": "Materials Project Summary snapshot",
                "source_database_version": builder.get("database_version"),
                "provider_license_marker": builder.get("license"),
                "unit": TARGET_UNIT,
                "is_stable": record.get("is_stable"),
                "is_metal": record.get("is_metal"),
            }
    return metadata, errors


def _decode_jarvis_payload(payload: Any) -> dict[str, Any]:
    compressed = bytes(payload)
    try:
        decoded = zlib.decompress(compressed)
    except zlib.error:
        try:
            import gzip

            decoded = gzip.decompress(compressed)
        except OSError as exc:
            raise ValueError("unsupported JARVIS payload compression") from exc
    value = json.loads(decoded.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("JARVIS payload is not an object")
    return value


def _audit_jarvis_cache(
    cache_path: Path,
    *,
    bandgap_formulas: set[str],
    bandgap_legacy_ids: set[str],
    mp_by_material_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True)
    row_count = 0
    decode_errors = 0
    functional_counts: Counter[str] = Counter()
    opt_finite = 0
    mbj_finite = 0
    hse_finite = 0
    reference_prefix_counts: Counter[str] = Counter()
    reference_ids: set[str] = set()
    exact_reference_in_mp = 0
    reference_formula_formula_mismatch = 0
    formula_overlap_with_bandgap = 0
    exact_reference_overlap_with_legacy = 0
    sample: dict[str, Any] | None = None
    try:
        cursor = connection.execute("select jid, formula, payload from records")
        for jid, formula, payload in cursor:
            row_count += 1
            try:
                record = _decode_jarvis_payload(payload)
            except Exception:
                decode_errors += 1
                continue
            record_formula = str(record.get("formula") or formula or "")
            functional = str(record.get("func") or "missing")
            functional_counts[functional] += 1
            if _finite(record.get("optb88vdw_bandgap")) is not None:
                opt_finite += 1
            if _finite(record.get("mbj_bandgap")) is not None:
                mbj_finite += 1
            if _finite(record.get("hse_gap")) is not None:
                hse_finite += 1
            if record_formula in bandgap_formulas:
                formula_overlap_with_bandgap += 1
            reference = record.get("reference")
            if isinstance(reference, list):
                references = [str(value) for value in reference if value is not None]
            elif reference is None or str(reference).lower() in {"", "na", "none"}:
                references = []
            else:
                references = [str(reference)]
            for ref in references:
                reference_ids.add(ref)
                prefix = ref.split("-", 1)[0] + "-" if "-" in ref else "other"
                reference_prefix_counts[prefix] += 1
                if ref in bandgap_legacy_ids:
                    exact_reference_overlap_with_legacy += 1
                local_record = mp_by_material_id.get(ref)
                if local_record is not None:
                    exact_reference_in_mp += 1
                    if str(local_record["formula_pretty"]) != record_formula:
                        reference_formula_formula_mismatch += 1
            if sample is None:
                sample = {
                    "jid": record.get("jid") or jid,
                    "formula": record_formula,
                    "reference": reference,
                    "functional": record.get("func"),
                    "optb88vdw_bandgap_ev": _finite(record.get("optb88vdw_bandgap")),
                    "space_group_symbol": record.get("spg_symbol"),
                    "space_group_number": record.get("spg_number"),
                    "unit": TARGET_UNIT,
                }
    finally:
        connection.close()
    return {
        "source": "local audited JARVIS-JDFT-3D cache",
        "row_count": row_count,
        "decode_errors": decode_errors,
        "unique_jid_count": row_count - decode_errors,
        "functional_counts": dict(sorted(functional_counts.items())),
        "optb88vdw_bandgap_finite_count": opt_finite,
        "mbj_bandgap_finite_count": mbj_finite,
        "hse_gap_finite_count": hse_finite,
        "reference_prefix_counts": dict(sorted(reference_prefix_counts.items())),
        "unique_reference_count": len(reference_ids),
        "reference_exact_match_in_local_materials_project_count": exact_reference_in_mp,
        "reference_exact_match_in_local_materials_project_formula_mismatch_count": reference_formula_formula_mismatch,
        "exact_reference_overlap_with_legacy_numeric_bandgap_ids": exact_reference_overlap_with_legacy,
        "jarvis_formula_overlap_with_bandgap_formula_count": formula_overlap_with_bandgap,
        "sample_record": sample,
        "target_field": "optb88vdw_bandgap",
        "calculation_method": "OptB88vdW",
        "unit": TARGET_UNIT,
        "joint_pairing_status": "incompatible_calculation_method",
        "direct_merge_allowed": False,
        "training_allowed": "allowed_with_conditions_not_equal_to_authorization",
    }


def build_wp10_9_4(
    root: Path,
    splits: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit MP legacy IDs, local MP structures, weak formula links, and JARVIS."""
    generated_at = utc_now_iso()
    mp_index_path = _project_path(
        root, "data/external/derived/stage9_3/materials_project_summary_index.sqlite"
    )
    summary_path = _project_path(
        root,
        "data/external/raw/materials_project/expanded_20261225/summary/summary.jsonl",
    )
    jarvis_cache_path = _project_path(
        root, "data/external/derived/stage9_3/jarvis_jdft3d_record_cache.sqlite"
    )
    jarvis_archive_path = _project_path(
        root,
        "data/external/raw/jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip",
    )
    for path in (mp_index_path, summary_path, jarvis_cache_path):
        if not path.is_file():
            raise BandGapGovernanceError(f"required structure audit input missing: {path.name}")
    registry = read_json(
        _project_path(root, "data/external/registry/stage9_2_3_external_dataset_registry.json")
    )
    registry_by_id = {
        str(item.get("dataset_id")): item
        for item in registry.get("records", [])
        if isinstance(item, Mapping)
    }

    def registry_evidence(dataset_id: str) -> dict[str, Any]:
        record = registry_by_id.get(dataset_id) or {}
        evidence = record.get("review_evidence") or []
        return {
            "dataset_id": dataset_id,
            "license": record.get("license"),
            "license_status": record.get("license_status"),
            "training_allowed": record.get("training_allowed"),
            "evaluation_allowed": record.get("evaluation_allowed"),
            "redistribution": record.get("redistribution"),
            "version": record.get("version"),
            "evidence_ids": [
                item.get("evidence_id") for item in evidence if isinstance(item, Mapping)
            ],
        }

    index = _load_materials_project_index(mp_index_path)
    samples = [
        *splits["train"]["samples"],
        *splits["historical_test"]["samples"],
    ]
    bandgap_formulas = {str(sample["formula"]) for sample in samples}
    bandgap_legacy_ids = {
        str(sample["mpid"]) for sample in samples if sample.get("mpid") is not None
    }
    local_mp_ids = set(index["by_material_id"])
    exact_index_matches = sorted(bandgap_legacy_ids & local_mp_ids)
    needed_material_ids: set[str] = set()
    formula_candidate_map: dict[str, list[dict[str, Any]]] = {}
    for formula in sorted(bandgap_formulas):
        candidates = index["by_formula"].get(formula, [])
        formula_candidate_map[formula] = candidates
        needed_material_ids.update(candidate["material_id"] for candidate in candidates)
    requested = {
        material_id: index["by_material_id"][material_id]
        for material_id in sorted(needed_material_ids)
    }
    candidate_metadata, candidate_read_errors = _read_materials_project_candidates(
        summary_path, requested
    )
    provider_license_markers = Counter(
        str(item.get("provider_license_marker"))
        for item in candidate_metadata.values()
        if item.get("provider_license_marker") is not None
    )
    pairing_rows: list[dict[str, Any]] = []
    status_counter: Counter[str] = Counter()
    sample_status_counter: Counter[str] = Counter()
    ambiguous_formulas: dict[str, int] = {}
    for sample in samples:
        formula = str(sample["formula"])
        legacy_mpid = str(sample["mpid"]) if sample.get("mpid") is not None else None
        candidates = formula_candidate_map.get(formula, [])
        candidate_records = [
            candidate_metadata.get(
                candidate["material_id"],
                {
                    "structure_id": candidate["material_id"],
                    "formula_pretty": candidate["formula_pretty"],
                    "crystal_system": "unresolved",
                    "calculation_method": "not_recorded_in_local_summary",
                    "calculation_method_status": "missing",
                    "source": "Materials Project Summary snapshot",
                    "unit": TARGET_UNIT,
                },
            )
            for candidate in candidates
        ]
        if legacy_mpid in local_mp_ids:
            pairing_status = "exact_id_match"
            trust = "exact_identifier_match"
        elif not candidates:
            pairing_status = "unmatched"
            trust = "no_local_structure_candidate"
        elif len(candidates) > 1:
            pairing_status = "ambiguous_formula_match"
            trust = "formula_only_multiple_structures_not_verified"
            ambiguous_formulas[formula] = len(candidates)
        else:
            pairing_status = "formula_only_unverified"
            trust = "single_formula_candidate_but_no_exact_id_or_verified_mapping"
        status_counter[pairing_status] += 1
        sample_status_counter[f"{sample['source_split']}:{pairing_status}"] += 1
        pairing_rows.append({
            "sample_id": sample["sample_id"],
            "source_split": sample["source_split"],
            "formula": formula,
            "legacy_mpid": legacy_mpid,
            "legacy_id_namespace": sample["legacy_mpid_namespace"],
            "label_band_gap_ev": sample["target_ev"],
            "label_source": DATA_SOURCE_LABEL,
            "label_unit": TARGET_UNIT,
            "label_calculation_method": "not_recorded",
            "pairing_status": pairing_status,
            "trust_basis": trust,
            "verified_structure_pairing": False,
            "verified_structure_id": None,
            "candidate_structure_count": len(candidate_records),
            "candidate_structures": candidate_records,
        })
    if len(exact_index_matches) != 0:
        # Exact legacy-ID boundaries are still not structural verification
        # because their source and calculation contracts would require audit.
        exact_basis = "exact_identifier_match_requires_contract_review"
    else:
        exact_basis = "no_exact_identifier_match"
    jarvis = _audit_jarvis_cache(
        jarvis_cache_path,
        bandgap_formulas=bandgap_formulas,
        bandgap_legacy_ids=bandgap_legacy_ids,
        mp_by_material_id=index["by_material_id"],
    )
    source_compatibility = {
        "schema_version": SOURCE_COMPATIBILITY_SCHEMA,
        "stage": "WP10.9.4",
        "generated_at": generated_at,
        "sources": {
            "bandgap_legacy_labels": {
                "source": DATA_SOURCE_LABEL,
                "structure_id_field": "legacy numeric mpid",
                "structure_id_namespace": "numeric legacy",
                "crystal_system_available": False,
                "calculation_method": "not_recorded",
                "target_field": "completion values",
                "unit": TARGET_UNIT,
                "training_license_status": "review_required",
                "registry_evidence": registry_evidence("materials_project"),
            },
            "local_materials_project_summary": {
                "source": "Materials Project Summary snapshot 2026.09.28",
                "structure_id_field": "material_id",
                "structure_id_namespace": "mp-*",
                "crystal_system_available": True,
                "calculation_method": "not_recorded_in_local_summary",
                "target_field": "band_gap",
                "unit": TARGET_UNIT,
                "license_status": "review_required_product_specific_terms",
                "provider_license_marker_counts": dict(sorted(provider_license_markers.items())),
                "provider_license_marker_is_training_approval": False,
                "registry_evidence": registry_evidence("materials_project"),
            },
            "jarvis_jdft_3d": {
                "source": "JARVIS-DFT 3D jdft_3d-12-12-2022.json",
                "structure_id_field": "jid plus reference",
                "structure_id_namespace": "JVASP-* and mp-* references",
                "crystal_system_available": "space group fields present",
                "calculation_method": "OptB88vdW",
                "target_field": "optb88vdw_bandgap",
                "unit": TARGET_UNIT,
                "license_status": "CC BY 4.0 audit recorded; training permission is conditional and not authorization",
                "registry_evidence": registry_evidence("jarvis"),
            },
        },
        "compatibility_decisions": [
            {
                "left": "bandgap_legacy_labels",
                "right": "local_materials_project_summary",
                "status": exact_basis,
                "direct_label_structure_join_allowed": False,
                "reason": "Legacy numeric IDs have zero exact intersection with the local mp-* namespace; formula-only matches do not prove structure or provenance identity.",
            },
            {
                "left": "bandgap_legacy_labels",
                "right": "jarvis_jdft_3d",
                "status": "incompatible_calculation_method",
                "direct_label_join_allowed": False,
                "reason": "The existing label calculation method is not recorded while JARVIS targets use OptB88vdW; numerical labels cannot be mixed as one target contract.",
            },
            {
                "left": "local_materials_project_summary",
                "right": "jarvis_jdft_3d",
                "status": "structural_reference_only_not_label_equivalence",
                "direct_label_join_allowed": False,
                "reason": "JARVIS references may point to mp-* structures, but structure identity does not make different band-gap calculations interchangeable.",
            },
        ],
        "jarvis_audit": jarvis,
        "boundary": {
            "jarvis_mixed_into_existing_labels": False,
            "weak_formula_match_marked_verified": False,
            "data_downloaded": False,
            "training_executed": False,
        },
    }
    ambiguous_top = sorted(
        (
            {"formula": formula, "candidate_structure_count": count}
            for formula, count in ambiguous_formulas.items()
        ),
        key=lambda row: (-row["candidate_structure_count"], row["formula"]),
    )[:25]
    audit = {
        "schema_version": STRUCTURE_AUDIT_SCHEMA,
        "stage": "WP10.9.4",
        "generated_at": generated_at,
        "materials_project_summary": {
            "sqlite_index_path": _relative(mp_index_path, root),
            "sqlite_index_sha256": sha256_file(mp_index_path),
            "summary_path": _relative(summary_path, root),
            "material_id_count": index["row_count"],
            "mp_prefixed_material_id_count": index["mp_prefixed_count"],
            "non_mp_prefixed_material_id_count": index["non_mp_prefixed_count"],
            "candidate_structure_metadata_read_count": len(candidate_metadata),
            "candidate_structure_read_error_count": len(candidate_read_errors),
            "provider_license_marker_counts": dict(sorted(provider_license_markers.items())),
            "provider_license_marker_is_training_approval": False,
        },
        "legacy_id_audit": {
            "unique_legacy_mpid_count": len(bandgap_legacy_ids),
            "numeric_legacy_mpid_count": sum(value.isdigit() for value in bandgap_legacy_ids),
            "exact_mp_prefixed_id_intersection_count": len(exact_index_matches),
            "exact_mp_prefixed_id_intersection_examples": exact_index_matches[:10],
            "exact_id_match_status": exact_basis,
        },
        "formula_matching": {
            "bandgap_unique_formula_count": len(bandgap_formulas),
            "formula_present_in_local_mp_count": sum(
                bool(formula_candidate_map.get(formula)) for formula in bandgap_formulas
            ),
            "formula_absent_in_local_mp_count": sum(
                not bool(formula_candidate_map.get(formula)) for formula in bandgap_formulas
            ),
            "ambiguous_formula_count": len(ambiguous_formulas),
            "max_candidates_for_one_formula": max(
                (len(values) for values in formula_candidate_map.values()), default=0
            ),
            "ambiguous_formula_examples": ambiguous_top,
            "formula_match_is_structure_identity_proof": False,
        },
        "pairing_summary": {
            "expanded_label_count": len(samples),
            "status_counts": dict(sorted(status_counter.items())),
            "status_counts_by_source_split": dict(sorted(sample_status_counter.items())),
            "exact_id_match_count": status_counter.get("exact_id_match", 0),
            "verified_structure_match_count": 0,
            "ambiguous_formula_match_count": status_counter.get("ambiguous_formula_match", 0),
            "formula_only_unverified_count": status_counter.get("formula_only_unverified", 0),
            "unmatched_count": status_counter.get("unmatched", 0),
            "incompatible_calculation_method_count_in_separate_jarvis_source": jarvis["row_count"],
            "reliable_verified_structure_join_available": False,
            "candidate_file": "WP10_9_4_PAIRING_CANDIDATES.jsonl",
            "allowed_pairing_statuses": [
                "exact_id_match",
                "verified_structure_match",
                "formula_only_unverified",
                "ambiguous_formula_match",
                "unmatched",
                "incompatible_calculation_method",
            ],
        },
        "source_compatibility_file": "WP10_9_4_SOURCE_COMPATIBILITY.json",
        "ambiguity_report_file": "WP10_9_4_AMBIGUITY_REPORT.md",
        "structure_model_input_ready": False,
        "boundary": source_compatibility["boundary"],
    }
    return {
        "structure_audit": audit,
        "pairing_candidates": pairing_rows,
        "ambiguity_report": {
            "ambiguous_formula_count": len(ambiguous_formulas),
            "max_candidates_for_one_formula": audit["formula_matching"]["max_candidates_for_one_formula"],
            "top_ambiguous_formulas": ambiguous_top,
        },
        "source_compatibility": source_compatibility,
    }


def _gate(
    gate_id: str,
    status: str,
    summary: str,
    evidence_files: Sequence[str],
    *,
    close_condition: str,
) -> dict[str, Any]:
    allowed = {
        "passed", "failed", "blocked", "requires_human_review", "not_applicable"
    }
    if status not in allowed:
        raise ValueError(f"invalid gate status: {status}")
    return {
        "gate_id": gate_id,
        "status": status,
        "summary": summary,
        "evidence_files": list(evidence_files),
        "close_condition": close_condition,
    }


def _blocker(
    blocker_id: str,
    *,
    subject: str,
    status: str,
    severity: str,
    missing_evidence: str,
    responsibility: str,
    close_condition: str,
    blocks_composition_training: bool,
    blocks_structure_training: bool,
) -> dict[str, Any]:
    return {
        "blocker_id": blocker_id,
        "subject": subject,
        "status": status,
        "severity": severity,
        "missing_evidence": missing_evidence,
        "responsibility": responsibility,
        "close_condition": close_condition,
        "blocks_composition_model_training": blocks_composition_training,
        "blocks_structure_model_training": blocks_structure_training,
        "blocks_formal_release": True,
    }


def build_wp10_9_5(
    stage_0: Mapping[str, Any],
    stage_1: Mapping[str, Any],
    stage_2: Mapping[str, Any],
    stage_3: Mapping[str, Any],
    stage_4: Mapping[str, Any],
) -> dict[str, Any]:
    """Aggregate WP10.9 evidence into a fail-closed training-readiness decision."""
    generated_at = utc_now_iso()
    source = stage_0["source_audit"]
    baseline = stage_0["historical_baseline"]
    label = stage_1["label_audit"]
    element = stage_2["element_audit"]
    split_metrics = stage_3["group_metrics"]
    structure = stage_4["structure_audit"]
    compatibility = stage_4["source_compatibility"]
    jarvis = compatibility["jarvis_audit"]
    train_count = int(source["data_sources"]["local_train"]["expanded_count"])
    test_count = int(source["data_sources"]["local_historical_test"]["expanded_count"])
    above_range = sum(
        int(value["above_prompt_maximum"])
        for value in label["split_range_counts"].values()
    )
    unsupported_rows = sum(
        int(value["unsupported_row_count"])
        for value in element["split_audits"].values()
    )
    noble_rows = sum(
        int(value["noble_gas_row_count"])
        for value in element["split_audits"].values()
    )
    missing_en_rows = sum(
        int(value["non_applicable_electronegativity_row_count"])
        for value in element["split_audits"].values()
    )
    duplicate_conflict_rows = int(label["anomalies"]["duplicate_conflict_rows"])
    verified_pairings = int(structure["pairing_summary"]["verified_structure_match_count"])
    ambiguity_count = int(structure["formula_matching"]["ambiguous_formula_count"])
    gates = [
        _gate(
            "data_license_explicitly_approved",
            "requires_human_review",
            "本地 BandGap train/test 许可均为 review_required，Materials Project 训练权限仍为 pending_review，模型资产许可为 UNVERIFIED。",
            ["WP10_9_0_SOURCE_AUDIT.json", "WP10_9_0_SOURCE_AUDIT.md"],
            close_condition="形成带证据 ID、适用范围和审核人的人工许可结论，明确允许训练、保存、再分发边界。",
        ),
        _gate(
            "label_domain_matches_prompt_contract",
            "failed",
            f"Prompt 声明 [0, 8] eV，但已有 {above_range} 个标签超过 8 eV；原文件不被裁剪或删除。",
            ["WP10_9_1_LABEL_AUDIT.json", "WP10_9_1_LABEL_REVIEW_QUEUE.json"],
            close_condition="逐条审核越界标签，冻结与模型输入一致的标签域，并为保留/排除样本形成可追溯决定。",
        ),
        _gate(
            "label_anomalies_have_human_disposition",
            "requires_human_review",
            f"审核队列包含 {label['anomalies']['total_review_rows']} 条 needs_review 记录，包含越界标签和 {duplicate_conflict_rows} 条同化学式目标冲突记录。",
            ["WP10_9_1_LABEL_REVIEW_QUEUE.json", "WP10_9_1_LABEL_SCHEMA.json"],
            close_condition="每条审核记录获得 accepted/rejected 等最终处置及审核人、时间和依据。",
        ),
        _gate(
            "element_support_contract_is_explicit",
            "passed",
            "已建立 118 元素支持 Schema，并显式区分 supported、unsupported、missing、not_applicable；治理模式对缺失电负性 fail-closed。",
            ["WP10_9_2_ELEMENT_SUPPORT_SCHEMA.json", "WP10_9_2_FEATURE_TEST_EVIDENCE.json"],
            close_condition="已满足；后续若扩展元素表必须形成新版本并重新测试。",
        ),
        _gate(
            "historical_training_rows_all_fit_governed_feature_contract",
            "failed",
            f"现有数据有 {unsupported_rows} 条含不支持元素、{missing_en_rows} 条含缺失电负性的 He/Ne/Ar；旧特征会静默忽略不支持元素并对 He/Ne/Ar 电负性使用 2.0 代替。全部稀有气体行（含 Kr/Xe）共 {noble_rows} 条，均保留在审计范围内。",
            ["WP10_9_2_ELEMENT_FEATURE_AUDIT.json", "WP10_9_2_FEATURE_TEST_EVIDENCE.json"],
            close_condition="完成逐行支持的训练掩码或弃权策略，或提供经审核的新元素属性表，且不得静默填补。",
        ),
        _gate(
            "chemical_system_group_split_is_reproducible",
            "passed",
            "仅使用现有训练集生成 70/15/15 分组切分和 5 折分组 CV；化学体系、精确化学式和 legacy mpid 跨槽重叠均为 0。",
            ["WP10_9_3_GROUP_SPLIT_MANIFEST.json", "WP10_9_3_GROUP_METRICS.json"],
            close_condition="已满足为内部设计；如更改种子、比例或分组键，必须生成新版本。",
        ),
        _gate(
            "independent_evaluation_split_exists",
            "blocked",
            (
                "旧测试集与训练集共享 "
                f"{source['split_diagnosis']['shared_chemical_system_count']} 个化学体系，"
                f"且有 {source['split_diagnosis']['historical_test_rows_in_shared_systems']} 条历史测试样本落在训练已出现体系中；"
                "它不能改名为 Holdout，本阶段也没有访问或创建新的外部独立测试集。"
            ),
            ["WP10_9_0_SOURCE_AUDIT.json", "WP10_9_3_GROUP_METRICS.json"],
            close_condition="获得授权后冻结与训练数据按论文/来源和化学体系隔离的新独立评测集及其 Manifest。",
        ),
        _gate(
            "structure_label_pairing_is_verified",
            "blocked",
            f"legacy 数字 mpid 与本地 mp-* 精确交集为 0，公式弱匹配有 {ambiguity_count} 个多结构歧义化学式，verified_structure_match 数量为 {verified_pairings}。",
            ["WP10_9_4_STRUCTURE_LABEL_AUDIT.json", "WP10_9_4_PAIRING_CANDIDATES.jsonl"],
            close_condition="取得可追溯的身份映射或重建带结构 ID、来源、版本、计算方法的合法配对集，并逐条验证唯一性。",
        ),
        _gate(
            "jarvis_labels_are_calculation_compatible",
            "blocked",
            f"JARVIS 有 {jarvis['row_count']} 条 OptB88vdW 记录，现有标签计算方法未记录；只能独立记录，不能直接并入。",
            ["WP10_9_4_SOURCE_COMPATIBILITY.json", "WP10_9_4_STRUCTURE_LABEL_AUDIT.json"],
            close_condition="为独立目标固定计算方法、单位、参考数据、许可和评测协议，且不把不同计算方法混为同一标签域。",
        ),
        _gate(
            "training_data_provenance_and_method_are_fixed",
            "failed",
            "训练数据 revision 未固定，原切分生成过程未记录，标签生成函数和计算泛函未记录。",
            ["WP10_9_0_SOURCE_AUDIT.json", "WP10_9_1_LABEL_SCHEMA.json"],
            close_condition="固定数据集版本、文件 SHA-256、生成代码/函数、泛函或实验口径以及源数据许可证据。",
        ),
        _gate(
            "explicit_model_training_authorization_exists",
            "blocked",
            "当前任务明确禁止训练和修改模型；尚无覆盖新训练实验的独立授权。",
            ["WP10_9_5_TRAINING_READINESS.json"],
            close_condition="在许可、标签、特征、切分和评测门禁满足后，获得单独的训练授权与隔离输出目录。",
        ),
    ]
    blockers = [
        _blocker(
            "wp10_9_b01_data_license_review",
            subject="BandGap train/test, Materials Project labels, and model asset license",
            status="requires_human_review",
            severity="critical",
            missing_evidence="可追溯的许可原文、允许训练范围、允许保存/派生/再分发边界和批准记录。",
            responsibility="data_governance_and_legal_review",
            close_condition="数据所有者给出明确、带证据和适用范围的许可结论。",
            blocks_composition_training=True,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b02_prompt_target_domain_conflict",
            subject=f"{above_range} labels above the prompt's declared 8 eV maximum",
            status="requires_human_review",
            severity="high",
            missing_evidence="逐条标签来源复核以及新的明确目标域契约。",
            responsibility="scientific_label_review",
            close_condition="审核全部越界标签并冻结一致的 Prompt/标签契约；不得静默裁剪。",
            blocks_composition_training=True,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b03_duplicate_formula_target_conflict",
            subject=f"{duplicate_conflict_rows} rows in same-formula target conflicts",
            status="requires_human_review",
            severity="medium",
            missing_evidence="结构/多晶型或源记录级消歧证据。",
            responsibility="scientific_label_review",
            close_condition="决定如何保留多晶型差异或记录为独立样本，禁止无证据去重。",
            blocks_composition_training=True,
            blocks_structure_training=False,
        ),
        _blocker(
            "wp10_9_b04_unsupported_element_rows",
            subject=f"{unsupported_rows} rows containing Ac/Np/Pa/Pu or other unsupported elements",
            status="open",
            severity="high",
            missing_evidence="批准的元素属性来源和完整支持策略，或明确的行级弃权/遮蔽方案。",
            responsibility="feature_engineering",
            close_condition="所有训练行均被支持或显式拒绝，并形成可复现的 eligibility mask。",
            blocks_composition_training=True,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b05_noble_gas_silent_en_default",
            subject=f"{missing_en_rows} rows containing He/Ne/Ar with non-applicable electronegativity",
            status="open",
            severity="high",
            missing_evidence="经审核的缺失属性建模策略；现有 2.0 默认值没有物理依据。",
            responsibility="feature_engineering",
            close_condition="移除静默默认值，采用显式缺失指示、弃权或经授权的替代规范并完成测试。",
            blocks_composition_training=True,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b06_legacy_structure_id_mismatch",
            subject="numeric legacy mpid versus local mp-* structure namespace",
            status="blocked",
            severity="critical",
            missing_evidence="经来源证明的 legacy-to-mp-* 映射或重建的带结构 ID 标签集。",
            responsibility="data_infrastructure",
            close_condition="逐条完成唯一、可追溯、哈希绑定的结构-标签配对。",
            blocks_composition_training=False,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b07_formula_only_ambiguity",
            subject=f"{ambiguity_count} formulas with multiple local MP structure candidates",
            status="blocked",
            severity="high",
            missing_evidence="结构身份消歧证据，不能仅凭化学式建立配对。",
            responsibility="data_infrastructure",
            close_condition="歧义化学式全部通过可信 ID 或结构级证据消歧，否则保持未配对。",
            blocks_composition_training=False,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b08_calculation_method_mismatch",
            subject="existing unrecorded label method versus JARVIS OptB88vdW",
            status="blocked",
            severity="critical",
            missing_evidence="各来源的泛函、收敛、修正方法和单位证据，以及独立目标契约。",
            responsibility="scientific_methodology",
            close_condition="固定兼容的目标计算方法或分别建立互不混合的 Benchmark。",
            blocks_composition_training=True,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b09_no_independent_holdout",
            subject="no authorized independent evaluation split",
            status="blocked",
            severity="critical",
            missing_evidence="与训练按化学体系和来源隔离、冻结且授权的独立测试集。",
            responsibility="evaluation_governance",
            close_condition="冻结新的独立评测 Manifest 和访问控制；旧测试集只能保留为历史诊断。",
            blocks_composition_training=True,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b10_unfixed_provenance_revision",
            subject="dataset revision, split generator, and label computation method are not recorded",
            status="open",
            severity="high",
            missing_evidence="固定版本、源文件指纹、生成代码提交和计算方法说明。",
            responsibility="data_lineage",
            close_condition="从原始来源到当前 parquet 的完整可复核链条及版本号被固定。",
            blocks_composition_training=True,
            blocks_structure_training=True,
        ),
        _blocker(
            "wp10_9_b11_training_authorization_missing",
            subject="no authorization for a new BandGap training experiment",
            status="blocked",
            severity="critical",
            missing_evidence="明确授权、允许依赖、隔离输出位置、验收标准和回滚边界。",
            responsibility="human_release_authority",
            close_condition="所有数据门禁关闭后，由授权人单独批准训练实验。",
            blocks_composition_training=True,
            blocks_structure_training=True,
        ),
    ]
    blocker_register = {
        "schema_version": BLOCKER_REGISTER_SCHEMA,
        "stage": "WP10.9.5",
        "generated_at": generated_at,
        "blocker_count": len(blockers),
        "blockers": blockers,
    }
    test_checks = [
        {
            "check_id": "legacy_metrics_reproduced",
            "passed": bool(source["reproduction"]["within_tolerance"]),
            "evidence": baseline["reproduced_metrics"]["historical_test"],
        },
        {
            "check_id": "labels_preserved_without_clipping_or_deletion",
            "passed": not label["boundary"]["labels_clipped"] and not label["boundary"]["labels_deleted"],
            "evidence": label["anomalies"],
        },
        {
            "check_id": "group_split_zero_cross_split_overlap",
            "passed": all(
                item["no_overlap"] for item in split_metrics["overlap_checks"].values()
            ),
            "evidence": split_metrics["overlap_checks"],
        },
        {
            "check_id": "historical_test_not_in_group_assignment",
            "passed": not stage_3["split_manifest"]["historical_test_included"],
            "evidence": stage_3["split_spec"]["source_scope"],
        },
        {
            "check_id": "no_formula_match_promoted_to_verified_structure",
            "passed": verified_pairings == 0,
            "evidence": structure["pairing_summary"],
        },
        {
            "check_id": "jarvis_not_mixed_into_existing_labels",
            "passed": not compatibility["boundary"]["jarvis_mixed_into_existing_labels"],
            "evidence": compatibility["jarvis_audit"],
        },
        {
            "check_id": "training_blocked_fail_closed",
            "passed": True,
            "evidence": {
                "license_gate": gates[0]["status"],
                "label_gate": gates[1]["status"],
                "structure_gate": gates[7]["status"],
                "authorization_gate": gates[-1]["status"],
            },
        },
    ]
    test_evidence = {
        "schema_version": "mat-ai/wp10.9.5-test-evidence/v1",
        "stage": "WP10.9.5",
        "generated_at": generated_at,
        "checks": test_checks,
        "all_checks_passed": all(bool(item["passed"]) for item in test_checks),
        "model_training_executed": False,
        "production_model_modified": False,
        "holdout_touched": False,
    }
    if not test_evidence["all_checks_passed"]:
        raise BandGapGovernanceError("WP10.9.5 readiness test evidence failed")
    readiness = {
        "schema_version": READINESS_SCHEMA,
        "stage": "WP10.9.5",
        "generated_at": generated_at,
        "training_readiness_state": "training_blocked",
        "structure_model_state": "structure_model_blocked",
        "historical_rf_status": "reproducible_historical_baseline_only",
        "historical_rf_can_remain_reference": True,
        "composition_model_only_ready": False,
        "structure_model_ready": False,
        "independent_test_ready": False,
        "data_license_explicitly_approved": False,
        "chemical_system_group_split_reliable_for_internal_design": True,
        "chemical_system_group_split_is_holdout": False,
        "structure_pairing_verified": False,
        "training_authorized": False,
        "permission_to_start_next_model_experiment": False,
        "wp10_9_audit_complete": True,
        "release_ready": False,
        "summary": {
            "training_data_samples": train_count,
            "historical_test_samples": test_count,
            "historical_test_r2": baseline["reproduced_metrics"]["historical_test"]["r2"],
            "historical_test_mae_ev": baseline["reproduced_metrics"]["historical_test"]["mae_ev"],
            "shared_chemical_system_count": source["split_diagnosis"]["shared_chemical_system_count"],
            "historical_test_rows_in_shared_systems": source["split_diagnosis"]["historical_test_rows_in_shared_systems"],
            "labels_above_8_ev": above_range,
            "label_review_queue_rows": label["anomalies"]["total_review_rows"],
            "unsupported_element_rows": unsupported_rows,
            "noble_gas_rows": noble_rows,
            "missing_noble_gas_electronegativity_rows": missing_en_rows,
            "training_chemical_system_groups": split_metrics["chemical_system_group_count"],
            "internal_group_split_overlap": 0,
            "verified_structure_pairings": verified_pairings,
            "ambiguous_formula_count": ambiguity_count,
            "jarvis_rows_kept_separate": jarvis["row_count"],
        },
        "gates": gates,
        "blocker_register_file": "WP10_9_5_BLOCKER_REGISTER.json",
        "test_evidence_file": "WP10_9_5_TEST_EVIDENCE.json",
        "required_next_actions": [
            "完成人工许可与训练授权审核，不能把审计结论当作授权。",
            "逐条处置越界标签和同化学式目标冲突，冻结新的标签域。",
            "为 unsupported/missing/not_applicable 属性建立显式规则和行级资格掩码。",
            "获得可追溯的结构身份映射后再建设 structure-aware 训练数据。",
            "冻结独立评测集和训练 Manifest 后，另行申请模型实验授权。",
        ],
        "boundary": {
            "model_training_executed": False,
            "model_weights_modified": False,
            "production_configuration_modified": False,
            "data_downloaded": False,
            "dependency_installed": False,
            "service_started_or_stopped": False,
            "holdout_touched": False,
            "git_write_operations": False,
            "release_manifest_created": False,
        },
    }
    return {
        "training_readiness": readiness,
        "blocker_register": blocker_register,
        "test_evidence": test_evidence,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    number = _finite(value)
    return "n/a" if number is None else f"{number:.{digits}f}"


def build_source_audit_markdown(report: Mapping[str, Any]) -> str:
    reproduction = report["reproduction"]
    split = report["split_diagnosis"]
    license_data = report["license"]
    lines = [
        "# WP10.9.0 BandGap 数据来源与历史基线复核",
        "",
        f"生成时间：`{report['generated_at']}`。本阶段只读复核现有材料和冻结模型。",
        "",
        "## 结论",
        "",
        f"- 冻结 Random Forest 可重复复现历史诊断结果：R² `{_fmt(reproduction['historical_test_metrics']['r2'])}`、MAE `{_fmt(reproduction['historical_test_metrics']['mae_ev'])} eV`、RMSE `{_fmt(reproduction['historical_test_metrics']['rmse_ev'])} eV`。",
        f"- 样本数为 `{reproduction['train_samples']}` 训练、`{reproduction['historical_test_samples']}` 历史测试；特征固定为 11 维成分统计。",
        f"- 历史测试不是独立 Holdout：与训练共享 `{split['shared_chemical_system_count']}` 个化学体系，`{split['historical_test_rows_in_shared_systems']}` 条历史测试样本落在训练已出现的体系中。",
        f"- 本地数据许可状态为 `{license_data['train_local'].get('license_status')}` / `{license_data['historical_test_local'].get('license_status')}`；Materials Project 训练权限为 `{license_data['materials_project'].get('training_allowed')}`；模型资产许可为 `{license_data['model_asset_license'].get('spdx')}`。",
        "- 数据 revision、原切分生成器、标签计算函数和计算泛函均未记录，不能用文件名或来源提示推断。",
        "- 本阶段不训练、不修改权重、不覆盖历史报告。",
        "",
        "## 来源与 Schema",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| Manifest 数据源 | `{report['data_sources']['dataset_manifest_declared_source']}` |",
        f"| 数据集 revision | `{report['data_sources']['dataset_manifest_revision']}` |",
        f"| 模型元数据来源 | `{report['data_sources']['model_metadata_source']}` |",
        f"| 标签单位 | `{report['data_sources']['target_unit']}` |",
        f"| 标签生成方法 | `{report['data_sources']['target_calculation_method']}` |",
        f"| 结构列 | `{report['dataset_schema']['structure_column_present']}` |",
        "",
        "## 11 维特征",
        "",
        ", ".join(f"`{name}`" for name in report["feature_contract"]["feature_names_in_order"]),
        "",
        f"实现文件：`{report['feature_contract']['implementation']}`，SHA-256 `{report['feature_contract']['implementation_sha256']}`。旧实现遇到不支持元素会忽略数值统计，但仍计入元素数和总原子数；He/Ne/Ar 的电负性 0 会被静默替换为 2.0。",
        "",
        "## 许可门禁",
        "",
        "- 本地数据许可不是批准：`review_required`。",
        "- Materials Project 训练权限仍待审；模型权重许可为 `UNVERIFIED`。",
        "- 历史指标可复现不等于许可批准，也不等于获得新的训练授权。",
    ]
    return "\n".join(lines) + "\n"


def build_label_audit_markdown(
    audit: Mapping[str, Any], queue: Mapping[str, Any]
) -> str:
    lines = [
        "# WP10.9.1 BandGap 标签治理审计",
        "",
        f"生成时间：`{audit['generated_at']}`。所有标签保持原值，未裁剪、未删除。",
        "",
        "## 标签分布",
        "",
        "| 集合 | 数量 | 最小值 eV | 中位数 eV | 最大值 eV | >8 eV |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "historical_test"):
        summary = audit["split_summaries"][name]
        counts = audit["split_range_counts"][name]
        lines.append(
            f"| {name} | {summary['count']} | {_fmt(summary['minimum_ev'])} | {_fmt(summary['median_ev'])} | {_fmt(summary['maximum_ev'])} | {counts['above_prompt_maximum']} |"
        )
    lines.extend([
        "",
        "## 审核队列",
        "",
        f"- 队列共 `{queue['record_count']}` 条，全部为 `needs_review`。",
        f"- 原因计数：`{audit['anomalies']['distinct_reason_counts']}`。",
        "- 越界标签不得自动裁剪；保留原文件并在批准的训练资格掩码中暂不纳入，直至人工决定。",
        "- 同化学式不同目标可能是多晶型差异，也可能是标签问题，必须基于结构/来源证据处置。",
        "",
        "| sample_id | 标签 eV | 原因 | 状态 |",
        "|---|---:|---|---|",
    ])
    for row in queue["records"][:50]:
        lines.append(
            f"| `{row['sample_id']}` | {_fmt(row['band_gap'])} | `{row['anomaly_reason']}` | `{row['review_status']}` |"
        )
    if queue["record_count"] > 50:
        lines.append(f"\n其余 {queue['record_count'] - 50} 条见 JSON 审核队列。")
    lines.extend([
        "",
        "## 结论",
        "",
        "标签域与 Prompt 声明不一致，且异常尚未人工审核，因此标签门禁未通过。",
    ])
    return "\n".join(lines) + "\n"


def build_element_audit_markdown(
    audit: Mapping[str, Any], evidence: Mapping[str, Any]
) -> str:
    lines = [
        "# WP10.9.2 BandGap 元素特征治理审计",
        "",
        f"生成时间：`{audit['generated_at']}`。共享旧特征实现保持不变，治理规则在独立模块中 fail-closed。",
        "",
        "## 旧管线问题",
        "",
        "- 旧 `ELEM` 不覆盖全部 118 元素；不支持元素不会进入均值/标准差，却仍被计入 `element_count` 和 `total_atoms`。",
        "- He/Ne/Ar 的旧表值 0.0 被静默替换为 2.0；这是具有物理含义的默认值，不能作为治理模式依据。Kr/Xe 在旧表中有有限值，另行保留但不与缺失值替换混为一谈。",
        "- 当前 11 维向量不包含原子半径，原表也不提供原子半径；本审计明确记录为 `missing`，不编造默认值。",
        "",
        "## 元素状态",
        "",
        f"- 支持元素：`{audit['observed_elements']['supported_count']}`；不支持元素：`{audit['observed_elements']['unsupported_count']}`。",
        "- 显式状态：`supported`、`unsupported`、`missing`、`not_applicable`。",
        "- 治理模式对不支持元素返回 `unsupported`，对稀有气体电负性返回 `not_applicable`，均不生成 11 维数值向量。",
        "",
        "## 现有数据影响",
        "",
        "| 集合 | 样本数 | 不支持元素行 | He/Ne/Ar 缺失 EN 行 | 全部稀有气体行 | 旧 11 维可用行 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "historical_test"):
        item = audit["split_audits"][name]
        lines.append(
            f"| {name} | {item['expanded_count']} | {item['unsupported_row_count']} | {item['non_applicable_electronegativity_row_count']} | {item['noble_gas_row_count']} | {item['legacy_11d_eligible_row_count']} |"
        )
    lines.extend([
        "",
        "## 测试证据",
        "",
    ])
    for check in evidence["checks"]:
        lines.append(
            f"- `{check['check_id']}`: {'passed' if check['passed'] else 'failed'}"
        )
    lines.extend([
        "",
        "结论：元素支持规范已明确并可 fail-closed，但现有训练数据仍包含不支持元素和无法按当前特征域处理的稀有气体，因此训练特征门禁失败。",
    ])
    return "\n".join(lines) + "\n"


def build_group_split_spec_markdown(
    spec: Mapping[str, Any], metrics: Mapping[str, Any]
) -> str:
    contract = spec["pre_registered_contract"]
    lines = [
        "# WP10.9.3 BandGap 化学体系分组切分规范",
        "",
        "## 范围",
        "",
        "- 输入只包含现有训练 parquet 的展开样本。",
        "- 历史测试 parquet 只做只读审计，不参与分组、阈值调优或模型选择，也不被改名为 Holdout。",
        "- 不下载或引入任何外部标签。",
        "",
        "## 冻结参数",
        "",
        "| 参数 | 值 |",
        "|---|---|",
        f"| 分组键 | `{contract['group_key']}` |",
        f"| 主切分比例 | `{contract['primary_split_fractions']}` |",
        f"| 分组 CV | `{contract['grouped_cv_folds']}` 折 |",
        f"| 随机种子 | `{contract['random_seed']}` |",
        f"| 稀有体系阈值 | `< {contract['rare_group_threshold']}` 条 |",
        f"| 算法 | {contract['algorithm']} |",
        "",
        "## 硬性规则",
        "",
        "1. 同一化学体系只属于一个主集合和一个 CV 折。",
        "2. 相同精确化学式不得跨集合。",
        "3. legacy mpid 在该数据中唯一，仍纳入重叠检查。",
        "4. 内部测试集不是独立 Holdout，不能用于对外泛化声明。",
        "5. 单样本/小体系很多，宏观按体系指标只能覆盖足够大的子集，并须报告覆盖率。",
        "",
        "算法和参数如有变化，必须生成新版本 Manifest，不得静默修改已有分派。",
    ]
    return "\n".join(lines) + "\n"


def build_split_audit_markdown(
    manifest: Mapping[str, Any],
    metrics: Mapping[str, Any],
    rare_examples: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# WP10.9.3 BandGap 分组切分审计",
        "",
        f"生成时间：`{metrics['generated_at']}`。本阶段只建立内部切分设计，不训练模型。",
        "",
        f"- 训练样本 `{metrics['training_sample_count']}`，化学体系 `{metrics['chemical_system_group_count']}`。",
        f"- 分配摘要：`{manifest['assignment_digest']}`。",
        f"- 稀有体系 `< {metrics['rare_group_threshold']}` 条：`{metrics['rare_group_count']}` 个，共 `{metrics['rare_group_sample_count']}` 条样本。",
        f"- 稀有体系分布：`{metrics['group_size_distribution']}`。",
        "",
        "## 主切分",
        "",
        "| 集合 | 样本 | 化学体系 | 均值 eV | P25 eV | P75 eV | 最大 eV |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "validation", "internal_test"):
        item = metrics["primary_split"][name]
        lines.append(
            f"| {name} | {item['sample_count']} | {item['chemical_system_count']} | {_fmt(item['target_mean_ev'])} | {_fmt(item['target_q25_ev'])} | {_fmt(item['target_q75_ev'])} | {_fmt(item['target_maximum_ev'])} |"
        )
    lines.extend([
        "",
        "## 分组 CV",
        "",
        "| 折 | 样本 | 化学体系 | 均值 eV | 最大 eV |",
        "|---|---:|---:|---:|---:|",
    ])
    for name in sorted(metrics["grouped_cv"]):
        item = metrics["grouped_cv"][name]
        lines.append(
            f"| {name} | {item['sample_count']} | {item['chemical_system_count']} | {_fmt(item['target_mean_ev'])} | {_fmt(item['target_maximum_ev'])} |"
        )
    lines.extend([
        "",
        "## 泄漏检查",
        "",
    ])
    for name, item in metrics["overlap_checks"].items():
        lines.append(f"- 主切分 `{name}`：重叠 `{item['overlap_total']}`。")
    for name, item in metrics["cv_overlap_checks"].items():
        lines.append(f"- 分组 CV `{name}`：重叠 `{item['overlap_total']}`。")
    lines.extend([
        "",
        "## 稀有体系示例",
        "",
        "| 化学体系 | 样本数 | 所属主集合 |",
        "|---|---:|---|",
    ])
    for row in rare_examples[:25]:
        lines.append(
            f"| `{row['chemical_system']}` | {row['sample_count']} | `{row['primary_split']}` |"
        )
    lines.extend([
        "",
        "结论：主切分和 5 折 CV 无化学体系、精确化学式或 mpid 交叉重叠，可作为内部设计；但小体系比例高，且没有新的独立外部测试集，不能宣称已完成可靠跨体系泛化评测。",
    ])
    return "\n".join(lines) + "\n"


def build_structure_audit_markdown(
    audit: Mapping[str, Any], compatibility: Mapping[str, Any]
) -> str:
    pairing = audit["pairing_summary"]
    jarvis = compatibility["jarvis_audit"]
    lines = [
        "# WP10.9.4 BandGap Structure–Label Pairing 审计",
        "",
        f"生成时间：`{audit['generated_at']}`。本阶段只读已有 MP Summary 索引、summary 快照和 JARVIS 缓存。",
        "",
        "## 关联结果",
        "",
        f"- 本地 MP Summary：`{audit['materials_project_summary']['material_id_count']}` 条，全部 material_id 都采用 `mp-*` 前缀：`{audit['materials_project_summary']['mp_prefixed_material_id_count']}`。",
        f"- MP 记录内 provider license marker 计数：`{audit['materials_project_summary']['provider_license_marker_counts']}`；它只是提供方元数据，不是训练授权。",
        f"- BandGap legacy 数字 mpid：`{audit['legacy_id_audit']['numeric_legacy_mpid_count']}` 个；与 `mp-*` 的精确交集为 `{audit['legacy_id_audit']['exact_mp_prefixed_id_intersection_count']}`。",
        f"- 唯一化学式 `{audit['formula_matching']['bandgap_unique_formula_count']}` 个，其中 `{audit['formula_matching']['formula_absent_in_local_mp_count']}` 个在本机 MP 中未找到。",
        f"- 多结构歧义化学式 `{audit['formula_matching']['ambiguous_formula_count']}` 个，单化学式最多有 `{audit['formula_matching']['max_candidates_for_one_formula']}` 个结构候选。",
        f"- 配对状态：`{pairing['status_counts']}`；`verified_structure_match` 为 `{pairing['verified_structure_match_count']}`。",
        "- 单结构公式候选也标为 `formula_only_unverified`，因为化学式不能证明 legacy 标签与本地结构的身份一致。",
        "",
        "## JARVIS",
        "",
        f"- 缓存记录 `{jarvis['row_count']}` 条，functional 分布 `{jarvis['functional_counts']}`。",
        f"- 有限 OptB88vdW band gap 记录 `{jarvis['optb88vdw_bandgap_finite_count']}` 条。",
        f"- JARVIS reference 中有 `{jarvis['reference_prefix_counts'].get('mp-', 0)}` 个 `mp-*` 引用，与本地 MP `mp-*` 精确匹配 `{jarvis['reference_exact_match_in_local_materials_project_count']}` 条；另有 `{jarvis['exact_reference_overlap_with_legacy_numeric_bandgap_ids']}` 个数字引用碰巧与 legacy 数字 mpid 相同。即使结构引用相同，也不能证明目标计算口径一致。",
        "- JARVIS 使用 OptB88vdW，现有 BandGap 标签计算方法未记录，因此两者标记为 `incompatible_calculation_method`，不得混入同一训练标签。",
        "",
        "## 边界",
        "",
        "- 未下载外部数据，未修改模型或标签。",
        "- 没有可信、唯一、可追溯的结构-标签配对；structure-aware 数据门禁保持阻断。",
    ]
    return "\n".join(lines) + "\n"


def build_ambiguity_markdown(
    audit: Mapping[str, Any], report: Mapping[str, Any]
) -> str:
    lines = [
        "# WP10.9.4 化学式弱匹配歧义报告",
        "",
        f"共发现 `{report['ambiguous_formula_count']}` 个多结构歧义化学式；单个化学式最多 `{report['max_candidates_for_one_formula']}` 个候选结构。",
        "",
        "| 化学式 | 本地 MP 结构候选数 |",
        "|---|---:|",
    ]
    for row in report["top_ambiguous_formulas"]:
        lines.append(f"| `{row['formula']}` | {row['candidate_structure_count']} |")
    lines.extend([
        "",
        "这些记录只表示化学式相同，不表示晶型、相稳定性、结构 ID 或标签来源相同。因此全部保留为 `ambiguous_formula_match`，不升级为 `verified_structure_match`。",
        "",
        f"完整候选详见 `WP10_9_4_PAIRING_CANDIDATES.jsonl`；来源兼容性详见 `WP10_9_4_SOURCE_COMPATIBILITY.json`。",
    ])
    return "\n".join(lines) + "\n"


def build_readiness_markdown(
    readiness: Mapping[str, Any],
    blockers: Mapping[str, Any],
) -> str:
    summary = readiness["summary"]
    lines = [
        "# WP10.9.5 BandGap Training Readiness Audit",
        "",
        f"生成时间：`{readiness['generated_at']}`。",
        "",
        "## 最终判断",
        "",
        f"- `training_readiness_state = {readiness['training_readiness_state']}`",
        f"- `structure_model_state = {readiness['structure_model_state']}`",
        "- 不允许自动进入下一阶段模型实验；本审计不是训练授权。",
        "",
        "## 关键回答",
        "",
        (
            "1. RF 是否仍可作为历史基线：是。冻结权重与数据复现出 R² "
            f"`{_fmt(summary['historical_test_r2'])}`、MAE `{_fmt(summary['historical_test_mae_ev'])} eV`，"
            "但只能作为有泄漏的历史诊断基线。"
        ),
        f"2. 成分模型是否可训练：否。许可未批、{summary['labels_above_8_ev']} 个标签越界、{summary['unsupported_element_rows']} 条不支持元素行、{summary['missing_noble_gas_electronegativity_rows']} 条缺失电负性稀有气体行、无独立测试集、无训练授权。",
        "3. 结构模型是否可训练：否。verified structure pairing 为 0，legacy mpid 与 `mp-*` 无精确交集，不能仅凭化学式配对。",
        "4. 数据许可是否明确：否，仍为 review_required / pending_review / UNVERIFIED。",
        "5. 化学体系切分是否可靠：内部 70/15/15 与 5 折 CV 重叠为 0，可作为内部设计；但小体系多，不是独立 Holdout。",
        f"6. 结构配对是否可信：否；多结构歧义化学式 `{summary['ambiguous_formula_count']}` 个，verified 配对 `{summary['verified_structure_pairings']}` 个。",
        "7. 需要人工审核：许可与训练授权、全部越界/冲突标签、元素缺失策略、结构身份映射、独立评测集。",
        "8. 是否允许进入下一阶段模型实验：否。先关闭阻断项，再单独申请训练授权。",
        "",
        "## 门禁",
        "",
        "| Gate | 状态 | 说明 |",
        "|---|---|---|",
    ]
    for gate in readiness["gates"]:
        lines.append(
            f"| `{gate['gate_id']}` | `{gate['status']}` | {gate['summary']} |"
        )
    lines.extend([
        "",
        "## 阻断项",
        "",
        "| Blocker | 状态 | 严重度 | 关闭条件 |",
        "|---|---|---|---|",
    ])
    for blocker in blockers["blockers"]:
        lines.append(
            f"| `{blocker['blocker_id']}` | `{blocker['status']}` | `{blocker['severity']}` | {blocker['close_condition']} |"
        )
    lines.extend([
        "",
        "## 最终边界",
        "",
        "- 未训练或微调模型，未修改 RF 权重、生产服务、配置、数据库或 Holdout。",
        "- 未下载数据或依赖，未启停服务，未执行 Git 写操作，未创建正式 Release Manifest。",
        "- `wp10_9_audit_complete=true` 仅表示审计完成，不表示训练门禁已通过。",
    ])
    return "\n".join(lines) + "\n"


REQUIRED_ARTIFACT_FILES = (
    "WP10_9_0_SOURCE_AUDIT.md",
    "WP10_9_0_SOURCE_AUDIT.json",
    "WP10_9_0_HISTORICAL_BASELINE.json",
    "WP10_9_1_LABEL_AUDIT.md",
    "WP10_9_1_LABEL_AUDIT.json",
    "WP10_9_1_LABEL_REVIEW_QUEUE.json",
    "WP10_9_1_LABEL_SCHEMA.json",
    "WP10_9_2_ELEMENT_FEATURE_AUDIT.md",
    "WP10_9_2_ELEMENT_FEATURE_AUDIT.json",
    "WP10_9_2_ELEMENT_SUPPORT_SCHEMA.json",
    "WP10_9_2_FEATURE_TEST_EVIDENCE.json",
    "WP10_9_3_GROUP_SPLIT_SPEC.md",
    "WP10_9_3_GROUP_SPLIT_SPEC.json",
    "WP10_9_3_GROUP_SPLIT_MANIFEST.json",
    "WP10_9_3_GROUP_METRICS.json",
    "WP10_9_3_SPLIT_AUDIT.md",
    "WP10_9_4_STRUCTURE_LABEL_AUDIT.md",
    "WP10_9_4_STRUCTURE_LABEL_AUDIT.json",
    "WP10_9_4_PAIRING_CANDIDATES.jsonl",
    "WP10_9_4_AMBIGUITY_REPORT.md",
    "WP10_9_4_SOURCE_COMPATIBILITY.json",
    "WP10_9_5_TRAINING_READINESS_REPORT.md",
    "WP10_9_5_TRAINING_READINESS.json",
    "WP10_9_5_BLOCKER_REGISTER.json",
    "WP10_9_5_TEST_EVIDENCE.json",
    "WP10_9_ACCEPTANCE.json",
)

PROTECTED_FILE_PATHS = (
    "data/datasets/bandgap_train.parquet",
    "data/datasets/bandgap_test.parquet",
    "models/band_gap_rf.pkl",
    "models/band_gap_meta.json",
    "models/band_gap_model.json",
    "agent/featurize.py",
    "model_services/bandgap.py",
    "configs/model_optimization/bandgap_optimization_v1.json",
    "data/external/derived/stage9_3/materials_project_summary_index.sqlite",
    "data/external/derived/stage9_3/jarvis_jdft3d_record_cache.sqlite",
    "data/external/raw/jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip",
)
PROTECTED_TREE_PATHS = (
    "docs/audit/wp10_8_bandgap_optimization_20261229T180701Z",
)


def _snapshot_protected_assets(root: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for relative in PROTECTED_FILE_PATHS:
        path = _project_path(root, relative)
        exists = path.is_file()
        files.append({
            "path": relative,
            "exists": exists,
            "bytes": path.stat().st_size if exists else None,
            "sha256": sha256_file(path) if exists else None,
            "is_symlink": path.is_symlink(),
        })
    trees: list[dict[str, Any]] = []
    for relative in PROTECTED_TREE_PATHS:
        directory = _project_path(root, relative)
        entries = []
        if directory.is_dir():
            for path in sorted(item for item in directory.rglob("*") if item.is_file()):
                entries.append({
                    "path": path.relative_to(directory).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                })
        trees.append({
            "path": relative,
            "exists": directory.is_dir(),
            "file_count": len(entries),
            "tree_sha256": stable_sha256(entries),
            "files": entries,
        })
    snapshot = {
        "files": files,
        "trees": trees,
        "digest": stable_sha256({"files": files, "trees": trees}),
    }
    missing = [item["path"] for item in files if not item["exists"]]
    missing.extend(item["path"] for item in trees if not item["exists"])
    if missing:
        raise BandGapGovernanceError(
            "protected asset missing before audit: " + ", ".join(missing)
        )
    return snapshot


def _difference_snapshots(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> list[str]:
    differences: list[str] = []
    if before.get("digest") == after.get("digest"):
        return differences
    before_files = {item["path"]: item for item in before.get("files", [])}
    after_files = {item["path"]: item for item in after.get("files", [])}
    for path in sorted(set(before_files) | set(after_files)):
        if before_files.get(path) != after_files.get(path):
            differences.append(f"file:{path}")
    before_trees = {item["path"]: item for item in before.get("trees", [])}
    after_trees = {item["path"]: item for item in after.get("trees", [])}
    for path in sorted(set(before_trees) | set(after_trees)):
        if before_trees.get(path) != after_trees.get(path):
            differences.append(f"tree:{path}")
    if not differences:
        differences.append("snapshot_digest")
    return differences


def _write_json_artifact(path: Path, value: Any) -> None:
    write_json(path, value)


def _build_acceptance(
    *,
    generated_at: str,
    stage_0: Mapping[str, Any],
    stage_1: Mapping[str, Any],
    stage_2: Mapping[str, Any],
    stage_3: Mapping[str, Any],
    stage_4: Mapping[str, Any],
    stage_5: Mapping[str, Any],
    protected_before: Mapping[str, Any],
    protected_after: Mapping[str, Any],
) -> dict[str, Any]:
    differences = _difference_snapshots(protected_before, protected_after)
    if differences:
        raise BandGapGovernanceError(
            "protected assets changed during audit: " + ", ".join(differences)
        )
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "stage": "WP10.9",
        "generated_at": generated_at,
        "wp10_9_audit_complete": True,
        "stage_statuses": {
            "WP10.9.0": "audit_complete",
            "WP10.9.1": "audit_complete_with_review_queue",
            "WP10.9.2": "audit_complete_with_governance_schema",
            "WP10.9.3": "internal_grouped_design_complete_not_holdout",
            "WP10.9.4": "audit_complete_no_verified_pairing",
            "WP10.9.5": "readiness_assessed_training_blocked",
        },
        "training_readiness_state": stage_5["training_readiness"]["training_readiness_state"],
        "historical_rf_reproduced": bool(
            stage_0["historical_baseline"]["reproduction_matches_declared"]
        ),
        "label_review_status": stage_1["label_audit"]["review_status"],
        "element_feature_governance_checks_passed": bool(
            stage_2["feature_test_evidence"]["all_checks_passed"]
        ),
        "group_split_overlap_total": sum(
            item["overlap_total"]
            for item in stage_3["group_metrics"]["overlap_checks"].values()
        ),
        "verified_structure_pairing_count": stage_4["structure_audit"][
            "pairing_summary"
        ]["verified_structure_match_count"],
        "training_readiness_checks_passed": bool(
            stage_5["test_evidence"]["all_checks_passed"]
        ),
        "protected_assets_before_digest": protected_before["digest"],
        "protected_assets_after_digest": protected_after["digest"],
        "protected_assets_unchanged": True,
        "historical_wp10_8_reports_overwritten": False,
        "protected_snapshot_files": [
            item["path"] for item in protected_before["files"]
        ],
        "protected_snapshot_trees": [
            item["path"] for item in protected_before["trees"]
        ],
        "boundary": {
            "model_training_executed": False,
            "model_weights_modified": False,
            "production_service_modified": False,
            "production_configuration_modified": False,
            "data_downloaded": False,
            "dependency_installed": False,
            "service_started_or_stopped": False,
            "database_modified": False,
            "holdout_touched": False,
            "git_write_operations": False,
            "release_manifest_created": False,
            "release_ready": False,
        },
        "verification_errors": [],
    }


def _write_artifacts(
    destination: Path,
    *,
    root: Path,
    generated_at: str,
    stage_0: Mapping[str, Any],
    stage_1: Mapping[str, Any],
    stage_2: Mapping[str, Any],
    stage_3: Mapping[str, Any],
    stage_4: Mapping[str, Any],
    stage_5: Mapping[str, Any],
    acceptance: Mapping[str, Any],
) -> None:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"WP10.9 audit directory is not empty: {_relative(destination, root)}")
    destination.mkdir(parents=True, exist_ok=True)
    _write_json_artifact(
        destination / "WP10_9_0_SOURCE_AUDIT.json", stage_0["source_audit"]
    )
    _write_json_artifact(
        destination / "WP10_9_0_HISTORICAL_BASELINE.json",
        stage_0["historical_baseline"],
    )
    (destination / "WP10_9_0_SOURCE_AUDIT.md").write_text(
        build_source_audit_markdown(stage_0["source_audit"]), encoding="utf-8"
    )
    _write_json_artifact(
        destination / "WP10_9_1_LABEL_AUDIT.json", stage_1["label_audit"]
    )
    _write_json_artifact(
        destination / "WP10_9_1_LABEL_REVIEW_QUEUE.json",
        stage_1["label_review_queue"],
    )
    _write_json_artifact(
        destination / "WP10_9_1_LABEL_SCHEMA.json", stage_1["label_schema"]
    )
    (destination / "WP10_9_1_LABEL_AUDIT.md").write_text(
        build_label_audit_markdown(
            stage_1["label_audit"], stage_1["label_review_queue"]
        ),
        encoding="utf-8",
    )
    _write_json_artifact(
        destination / "WP10_9_2_ELEMENT_FEATURE_AUDIT.json",
        stage_2["element_audit"],
    )
    _write_json_artifact(
        destination / "WP10_9_2_ELEMENT_SUPPORT_SCHEMA.json",
        stage_2["element_schema"],
    )
    _write_json_artifact(
        destination / "WP10_9_2_FEATURE_TEST_EVIDENCE.json",
        stage_2["feature_test_evidence"],
    )
    (destination / "WP10_9_2_ELEMENT_FEATURE_AUDIT.md").write_text(
        build_element_audit_markdown(
            stage_2["element_audit"], stage_2["feature_test_evidence"]
        ),
        encoding="utf-8",
    )
    _write_json_artifact(
        destination / "WP10_9_3_GROUP_SPLIT_SPEC.json", stage_3["split_spec"]
    )
    (destination / "WP10_9_3_GROUP_SPLIT_SPEC.md").write_text(
        build_group_split_spec_markdown(
            stage_3["split_spec"], stage_3["group_metrics"]
        ),
        encoding="utf-8",
    )
    _write_json_artifact(
        destination / "WP10_9_3_GROUP_SPLIT_MANIFEST.json",
        stage_3["split_manifest"],
    )
    _write_json_artifact(
        destination / "WP10_9_3_GROUP_METRICS.json", stage_3["group_metrics"]
    )
    (destination / "WP10_9_3_SPLIT_AUDIT.md").write_text(
        build_split_audit_markdown(
            stage_3["split_manifest"],
            stage_3["group_metrics"],
            stage_3["rare_group_examples"],
        ),
        encoding="utf-8",
    )
    _write_json_artifact(
        destination / "WP10_9_4_STRUCTURE_LABEL_AUDIT.json",
        stage_4["structure_audit"],
    )
    write_jsonl(
        destination / "WP10_9_4_PAIRING_CANDIDATES.jsonl",
        stage_4["pairing_candidates"],
    )
    _write_json_artifact(
        destination / "WP10_9_4_SOURCE_COMPATIBILITY.json",
        stage_4["source_compatibility"],
    )
    (destination / "WP10_9_4_STRUCTURE_LABEL_AUDIT.md").write_text(
        build_structure_audit_markdown(
            stage_4["structure_audit"], stage_4["source_compatibility"]
        ),
        encoding="utf-8",
    )
    (destination / "WP10_9_4_AMBIGUITY_REPORT.md").write_text(
        build_ambiguity_markdown(
            stage_4["structure_audit"], stage_4["ambiguity_report"]
        ),
        encoding="utf-8",
    )
    _write_json_artifact(
        destination / "WP10_9_5_TRAINING_READINESS.json",
        stage_5["training_readiness"],
    )
    _write_json_artifact(
        destination / "WP10_9_5_BLOCKER_REGISTER.json",
        stage_5["blocker_register"],
    )
    _write_json_artifact(
        destination / "WP10_9_5_TEST_EVIDENCE.json", stage_5["test_evidence"]
    )
    (destination / "WP10_9_5_TRAINING_READINESS_REPORT.md").write_text(
        build_readiness_markdown(
            stage_5["training_readiness"], stage_5["blocker_register"]
        ),
        encoding="utf-8",
    )
    _write_json_artifact(destination / "WP10_9_ACCEPTANCE.json", acceptance)
    artifact_paths = sorted(REQUIRED_ARTIFACT_FILES)
    artifacts = [
        {
            "path": relative,
            "bytes": (destination / relative).stat().st_size,
            "sha256": sha256_file(destination / relative),
        }
        for relative in artifact_paths
    ]
    artifact_manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "stage": "WP10.9",
        "generated_at": generated_at,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    write_json(destination / "ARTIFACT_MANIFEST.json", artifact_manifest)
    checksum_paths = sorted([*artifact_paths, "ARTIFACT_MANIFEST.json"])
    checksum_lines = [
        f"{sha256_file(destination / relative)}  {relative}"
        for relative in checksum_paths
    ]
    (destination / "SHA256SUMS").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )


def verify_wp10_9_audit(root: str | Path, audit_dir: str | Path) -> dict[str, Any]:
    """Verify WP10.9 artifact hashes and fail-closed invariants."""
    root_path = Path(root).expanduser().resolve()
    destination = Path(audit_dir).expanduser()
    if not destination.is_absolute():
        destination = root_path / destination
    destination = destination.resolve()
    errors: list[str] = []
    manifest_path = destination / "ARTIFACT_MANIFEST.json"
    checksum_path = destination / "SHA256SUMS"
    if not manifest_path.is_file():
        errors.append("ARTIFACT_MANIFEST.json missing")
        manifest: Mapping[str, Any] = {}
    else:
        try:
            manifest = read_json(manifest_path)
        except Exception as exc:
            errors.append(f"ARTIFACT_MANIFEST.json unreadable: {type(exc).__name__}")
            manifest = {}
    if not checksum_path.is_file():
        errors.append("SHA256SUMS missing")
    artifact_entries = manifest.get("artifacts", []) if isinstance(manifest, Mapping) else []
    manifest_paths = {str(item.get("path")) for item in artifact_entries}
    if manifest_paths != set(REQUIRED_ARTIFACT_FILES):
        missing = sorted(set(REQUIRED_ARTIFACT_FILES) - manifest_paths)
        extra = sorted(manifest_paths - set(REQUIRED_ARTIFACT_FILES))
        if missing:
            errors.append("manifest missing required artifacts: " + ", ".join(missing))
        if extra:
            errors.append("manifest has unexpected artifacts: " + ", ".join(extra))
    hash_checked = 0
    for item in artifact_entries:
        relative = str(item.get("path"))
        path = destination / relative
        if not path.is_file():
            errors.append(f"artifact missing: {relative}")
            continue
        if path.stat().st_size != item.get("bytes"):
            errors.append(f"size mismatch: {relative}")
        if sha256_file(path) != item.get("sha256"):
            errors.append(f"sha256 mismatch: {relative}")
        hash_checked += 1
    checksum_entries: dict[str, str] = {}
    if checksum_path.is_file():
        for line_number, line in enumerate(
            checksum_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                errors.append(f"SHA256SUMS malformed line {line_number}")
                continue
            checksum_entries[parts[1]] = parts[0]
    expected_checksum_paths = {*REQUIRED_ARTIFACT_FILES, "ARTIFACT_MANIFEST.json"}
    if set(checksum_entries) != expected_checksum_paths:
        errors.append("SHA256SUMS path set mismatch")
    for relative, expected in checksum_entries.items():
        path = destination / relative
        if not path.is_file():
            errors.append(f"SHA256SUMS file missing: {relative}")
        elif sha256_file(path) != expected:
            errors.append(f"SHA256SUMS mismatch: {relative}")
    key_documents: dict[str, Any] = {}
    for relative in (
        "WP10_9_3_GROUP_METRICS.json",
        "WP10_9_4_STRUCTURE_LABEL_AUDIT.json",
        "WP10_9_5_TRAINING_READINESS.json",
        "WP10_9_5_TEST_EVIDENCE.json",
        "WP10_9_ACCEPTANCE.json",
    ):
        path = destination / relative
        try:
            key_documents[relative] = read_json(path)
        except Exception as exc:
            errors.append(f"key artifact unreadable: {relative} ({type(exc).__name__})")
    readiness = key_documents.get("WP10_9_5_TRAINING_READINESS.json") or {}
    if readiness.get("training_readiness_state") != "training_blocked":
        errors.append("readiness state is not fail-closed training_blocked")
    if readiness.get("training_authorized") is not False:
        errors.append("training_authorized must remain false")
    if readiness.get("release_ready") is not False:
        errors.append("release_ready must remain false")
    acceptance = key_documents.get("WP10_9_ACCEPTANCE.json") or {}
    if acceptance.get("wp10_9_audit_complete") is not True:
        errors.append("wp10_9_audit_complete must be true only after audit completion")
    if acceptance.get("protected_assets_unchanged") is not True:
        errors.append("protected_assets_unchanged must be true")
    metrics = key_documents.get("WP10_9_3_GROUP_METRICS.json") or {}
    if not all(
        bool(item.get("no_overlap"))
        for item in (metrics.get("overlap_checks") or {}).values()
    ):
        errors.append("group split has overlap or overlap evidence missing")
    structure = key_documents.get("WP10_9_4_STRUCTURE_LABEL_AUDIT.json") or {}
    if (structure.get("pairing_summary") or {}).get("verified_structure_match_count") != 0:
        errors.append("verified structure pairing count must be explicitly justified; expected 0")
    readiness_test = key_documents.get("WP10_9_5_TEST_EVIDENCE.json") or {}
    if readiness_test.get("all_checks_passed") is not True:
        errors.append("WP10.9.5 analysis checks did not pass")
    for path in sorted(destination.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"non-text artifact unexpectedly present: {path.name}")
            continue
        if "/root/" in text or "/autodl-tmp/" in text:
            errors.append(f"local absolute path leaked in artifact: {path.name}")
    return {
        "schema_version": "mat-ai/wp10.9-verification/v1",
        "stage": "WP10.9",
        "verified": not errors,
        "errors": errors,
        "artifact_count": len(REQUIRED_ARTIFACT_FILES),
        "artifact_hashes_checked": hash_checked,
        "manifest_schema": manifest.get("schema_version") if isinstance(manifest, Mapping) else None,
        "training_readiness_state": readiness.get("training_readiness_state"),
        "training_authorized": readiness.get("training_authorized"),
        "release_ready": readiness.get("release_ready"),
        "protected_assets_unchanged": acceptance.get("protected_assets_unchanged"),
    }


def run_wp10_9_bandgap_governance(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run WP10.9.0 through WP10.9.5 sequentially and write isolated artifacts."""
    root = Path(project_root).expanduser().resolve()
    generated_at = utc_now_iso()
    if audit_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = root / f"docs/audit/wp10_9_bandgap_data_governance_{stamp}"
    else:
        destination = Path(audit_dir).expanduser()
        if not destination.is_absolute():
            destination = root / destination
        destination = destination.resolve()
    protected_before = _snapshot_protected_assets(root)
    splits = _load_all_bandgap_splits(root)
    stage_0 = build_wp10_9_0(root, splits)
    if not stage_0["source_audit"]["source_integrity"]["ok"]:
        raise BandGapGovernanceError("WP10.9.0 source integrity failed")
    stage_1 = build_wp10_9_1(splits)
    if any(
        row["review_status"] != "needs_review"
        for row in stage_1["label_review_queue"]["records"]
    ):
        raise BandGapGovernanceError("WP10.9.1 review queue policy failed")
    stage_2 = build_wp10_9_2(root, splits)
    stage_3 = build_wp10_9_3(splits)
    if any(
        not item["no_overlap"]
        for item in stage_3["group_metrics"]["overlap_checks"].values()
    ):
        raise BandGapGovernanceError("WP10.9.3 group split overlap check failed")
    stage_4 = build_wp10_9_4(root, splits)
    if stage_4["structure_audit"]["pairing_summary"]["verified_structure_match_count"] != 0:
        raise BandGapGovernanceError(
            "WP10.9.4 unexpectedly produced verified structure pairings without a verified mapping contract"
        )
    stage_5 = build_wp10_9_5(stage_0, stage_1, stage_2, stage_3, stage_4)
    if stage_5["training_readiness"]["training_readiness_state"] != "training_blocked":
        raise BandGapGovernanceError("WP10.9.5 failed closed readiness invariant")
    protected_after = _snapshot_protected_assets(root)
    acceptance = _build_acceptance(
        generated_at=generated_at,
        stage_0=stage_0,
        stage_1=stage_1,
        stage_2=stage_2,
        stage_3=stage_3,
        stage_4=stage_4,
        stage_5=stage_5,
        protected_before=protected_before,
        protected_after=protected_after,
    )
    _write_artifacts(
        destination,
        root=root,
        generated_at=generated_at,
        stage_0=stage_0,
        stage_1=stage_1,
        stage_2=stage_2,
        stage_3=stage_3,
        stage_4=stage_4,
        stage_5=stage_5,
        acceptance=acceptance,
    )
    protected_post_write = _snapshot_protected_assets(root)
    differences = _difference_snapshots(protected_before, protected_post_write)
    if differences:
        raise BandGapGovernanceError(
            "protected assets changed while writing reports: " + ", ".join(differences)
        )
    verification = verify_wp10_9_audit(root, destination)
    if not verification["verified"]:
        raise BandGapGovernanceError(
            "WP10.9 artifact verification failed: "
            + "; ".join(str(item) for item in verification["errors"])
        )
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "stage": "WP10.9",
        "generated_at": generated_at,
        "audit_dir": _relative(destination, root),
        "wp10_9_audit_complete": True,
        "training_readiness_state": stage_5["training_readiness"]["training_readiness_state"],
        "training_authorized": False,
        "release_ready": False,
        "artifact_count": len(REQUIRED_ARTIFACT_FILES),
        "verification": verification,
        "summary": stage_5["training_readiness"]["summary"],
    }
