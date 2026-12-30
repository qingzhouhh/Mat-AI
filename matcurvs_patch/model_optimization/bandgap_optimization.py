"""WP10.8 BandGap model audit and optimization feasibility assessment."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import pickle
import re
import sqlite3
import warnings
import zipfile
from typing import Any

import numpy as np

from agent.featurize import ELEM, featurize, parse_formula
from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from model_services.bandgap import (
    BANDGAP_TRAINING_CONFIG,
    _bandgap_feature_matrix,
    _predict_bandgap_values,
    load_bandgap_split,
)


SCHEMA_VERSION = "mat-ai/wp10.8-bandgap-optimization/v1"
ACCEPTANCE_SCHEMA_VERSION = "mat-ai/wp10.8-acceptance/v1"
SOURCE_AUDIT_SCHEMA_VERSION = "mat-ai/wp10.8-source-audit/v1"
CONFIG_RELATIVE_PATH = "configs/model_optimization/bandgap_optimization_v1.json"
RESULT_FILENAME = "WP10_8_BANDGAP_OPTIMIZATION.json"
ACCEPTANCE_FILENAME = "WP10_8_ACCEPTANCE.json"
SOURCE_AUDIT_FILENAME = "WP10_8_SOURCE_AUDIT.json"
GROUP_METRICS_FILENAME = "WP10_8_GROUP_METRICS.jsonl"
TOP_ERRORS_FILENAME = "WP10_8_TOP_ERRORS.jsonl"
REPORT_FILENAME = "WP10_8_BANDGAP_REPORT.md"
DATA_GAPS_FILENAME = "WP10_8_DATA_GAPS.md"
ARTIFACT_MANIFEST_FILENAME = "ARTIFACT_MANIFEST.json"
SHA256SUMS_FILENAME = "SHA256SUMS"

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

_HALOGENS = frozenset({"F", "Cl", "Br", "I"})
_CHALCOGENS = frozenset({"S", "Se", "Te"})
_PNICTOGENS = frozenset({"N", "P", "As", "Sb", "Bi"})
_DECLARED_RANGE_RE = re.compile(
    r"range\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
    re.IGNORECASE,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rounded(value: Any, digits: int = 6) -> float | None:
    number = _finite(value)
    return round(number, digits) if number is not None else None


def _contains_local_absolute_path(value: Any) -> bool:
    if isinstance(value, str):
        return (
            value.startswith("/root/")
            or value.startswith("/autodl-tmp/")
            or value.startswith("/home/")
            or "/autodl-tmp/" in value
        )
    if isinstance(value, Mapping):
        return any(
            _contains_local_absolute_path(key)
            or _contains_local_absolute_path(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_local_absolute_path(item) for item in value)
    return False


def _project_path(root: Path, relative: str | Path) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ModelOptimizationError(
            "invalid_project_relative_path",
            f"project paths must stay inside the project: {relative}",
        )
    return root / path


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _resolved_outside_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return False
    except ValueError:
        return True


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


def load_bandgap_optimization_contract(
    project_root: str | Path,
    *,
    config_path: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    path = (
        Path(config_path).expanduser().resolve()
        if config_path
        else _project_path(root, CONFIG_RELATIVE_PATH)
    )
    if not path.is_file():
        raise ModelOptimizationError(
            "wp10_8_config_missing",
            f"WP10.8 config not found: {_relative_path(path, root)}",
        )
    config = read_json(path)
    if not isinstance(config, dict):
        raise ModelOptimizationError(
            "wp10_8_config_invalid",
            "WP10.8 config must be a JSON object",
        )
    if config.get("schema_version") != "mat-ai/wp10.8-bandgap-optimization-config/v1":
        raise ModelOptimizationError(
            "wp10_8_config_schema_mismatch",
            "unexpected WP10.8 config schema",
        )
    if config.get("stage") != "WP10.8":
        raise ModelOptimizationError(
            "wp10_8_config_stage_mismatch",
            "WP10.8 config stage must be WP10.8",
        )
    if not isinstance(config.get("source_integrity"), dict):
        raise ModelOptimizationError(
            "wp10_8_source_integrity_missing",
            "source_integrity must be an object",
        )
    boundaries = config.get("claim_boundaries")
    if not isinstance(boundaries, dict) or any(value is not False for value in boundaries.values()):
        raise ModelOptimizationError(
            "wp10_8_claim_boundaries_invalid",
            "all WP10.8 claim boundaries must fail closed as false",
        )
    return path, config


def verify_source_integrity(
    project_root: str | Path,
    source_integrity: Mapping[str, str],
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    for relative, expected in sorted(source_integrity.items()):
        path = _project_path(root, relative)
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        rows.append({
            "path": Path(relative).as_posix(),
            "exists": exists,
            "bytes": path.stat().st_size if exists else None,
            "expected_sha256": str(expected),
            "actual_sha256": actual,
            "matched": bool(exists and actual == str(expected)),
            "is_symlink": path.is_symlink(),
        })
    return {
        "ok": bool(rows) and all(row["matched"] for row in rows),
        "checked_count": len(rows),
        "matched_count": sum(1 for row in rows if row["matched"]),
        "files": rows,
    }


def _composition_descriptor(formula: str) -> dict[str, Any]:
    counts = parse_formula(formula)
    unsupported = sorted(set(counts) - set(ELEM))
    zero_electronegativity = sorted(
        element
        for element in counts
        if element in ELEM and ELEM[element][1] <= 0.0
    )
    try:
        from pymatgen.core import Composition

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            composition = Composition(formula)
            elements = sorted(str(element) for element in composition.elements)
            reduced_formula = str(composition.reduced_formula)
        parse_error = None
        chemical_system = "-".join(elements)
    except Exception as exc:  # pragma: no cover - fail-closed data path
        elements = sorted(counts)
        reduced_formula = None
        chemical_system = None
        parse_error = type(exc).__name__
    return {
        "formula": formula,
        "elements": elements,
        "element_set": tuple(elements),
        "element_count": len(elements),
        "reduced_formula": reduced_formula,
        "chemical_system": chemical_system,
        "unsupported_elements": tuple(unsupported),
        "zero_electronegativity_elements": tuple(zero_electronegativity),
        "composition_parse_error": parse_error,
    }


def _target_summary(targets: np.ndarray) -> dict[str, Any]:
    if not len(targets):
        return {
            "count": 0,
            "minimum_ev": None,
            "median_ev": None,
            "mean_ev": None,
            "maximum_ev": None,
        }
    return {
        "count": int(len(targets)),
        "minimum_ev": _rounded(np.min(targets)),
        "median_ev": _rounded(np.median(targets)),
        "mean_ev": _rounded(np.mean(targets)),
        "maximum_ev": _rounded(np.max(targets)),
    }


def inspect_bandgap_split(path: str | Path, project_root: str | Path) -> dict[str, Any]:
    """Read one local split without modifying it and return both summary and samples."""
    import pandas as pd

    root = Path(project_root).expanduser().resolve()
    split_path = Path(path).expanduser().resolve()
    loaded = load_bandgap_split(split_path)
    frame = pd.read_parquet(split_path)
    csv_columns = [str(column) for column in frame.columns]
    formulas = list(loaded["formulas"])
    mpids = list(loaded["mpids"])
    targets = np.asarray(loaded["targets"], dtype=float)
    descriptors = [_composition_descriptor(formula) for formula in formulas]

    declared_ranges: Counter[tuple[float, float]] = Counter()
    rows_without_declared_range = 0
    targets_outside_declared_range = 0
    malformed_completion_rows = 0
    for row in frame.to_dict("records"):
        match = _DECLARED_RANGE_RE.search(str(row.get("prompt") or ""))
        if not match:
            rows_without_declared_range += 1
            continue
        lower, upper = float(match.group(1)), float(match.group(2))
        declared_ranges[(lower, upper)] += 1
        completions = _parse_list(row.get("completion"))
        if not completions:
            malformed_completion_rows += 1
            continue
        for value in completions:
            number = _finite(value)
            if number is None:
                malformed_completion_rows += 1
                continue
            if number < lower or number > upper:
                targets_outside_declared_range += 1

    formula_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for formula, mpid, target in zip(formulas, mpids, targets):
        formula_groups[formula].append({
            "mpid": str(mpid) if mpid is not None else None,
            "target_ev": _rounded(target),
        })
    duplicate_formula_groups = [
        {"formula": formula, "rows": values}
        for formula, values in sorted(formula_groups.items())
        if len(values) > 1
    ]
    duplicate_target_spreads = [
        max(item["target_ev"] for item in group["rows"])
        - min(item["target_ev"] for item in group["rows"])
        for group in duplicate_formula_groups
        if all(item["target_ev"] is not None for item in group["rows"])
    ]
    samples = [
        {
            "formula": formula,
            "mpid": str(mpid) if mpid is not None else None,
            "target_ev": float(target),
            **descriptor,
        }
        for formula, mpid, target, descriptor in zip(
            formulas, mpids, targets, descriptors
        )
    ]
    unsupported_examples = [
        {
            "formula": sample["formula"],
            "mpid": sample["mpid"],
            "elements": list(sample["unsupported_elements"]),
        }
        for sample in samples
        if sample["unsupported_elements"]
    ]
    zero_en_examples = [
        {
            "formula": sample["formula"],
            "mpid": sample["mpid"],
            "elements": list(sample["zero_electronegativity_elements"]),
        }
        for sample in samples
        if sample["zero_electronegativity_elements"]
    ]
    summary = {
        "path": _relative_path(split_path, root),
        "sha256": sha256_file(split_path),
        "bytes": split_path.stat().st_size,
        "raw_rows": int(len(frame)),
        "columns": csv_columns,
        "expanded_count": int(len(formulas)),
        "unique_mpid_count": len(set(mpids)),
        "duplicate_mpid_count": len(mpids) - len(set(mpids)),
        "unique_exact_formula_count": len(set(formulas)),
        "unique_reduced_formula_count": len({
            sample["reduced_formula"]
            for sample in samples
            if sample["reduced_formula"] is not None
        }),
        "unique_chemical_system_count": len({
            sample["chemical_system"]
            for sample in samples
            if sample["chemical_system"] is not None
        }),
        "composition_parse_error_count": sum(
            bool(sample["composition_parse_error"]) for sample in samples
        ),
        "duplicate_formula_group_count": len(duplicate_formula_groups),
        "duplicate_formula_extra_rows": sum(
            len(group["rows"]) - 1 for group in duplicate_formula_groups
        ),
        "duplicate_formula_max_target_spread_ev": _rounded(
            max(duplicate_target_spreads) if duplicate_target_spreads else 0.0
        ),
        "duplicate_formula_examples": duplicate_formula_groups[:10],
        "target_summary": _target_summary(targets),
        "prompt_target_declaration": {
            "declared_ranges": [
                {
                    "minimum_ev": lower,
                    "maximum_ev": upper,
                    "raw_row_count": count,
                }
                for (lower, upper), count in sorted(declared_ranges.items())
            ],
            "rows_without_declared_range": rows_without_declared_range,
            "malformed_completion_rows": malformed_completion_rows,
            "expanded_targets_outside_declared_range": targets_outside_declared_range,
        },
        "element_support": {
            "unsupported_element_row_count": len(unsupported_examples),
            "unsupported_elements": sorted({
                element
                for sample in samples
                for element in sample["unsupported_elements"]
            }),
            "unsupported_examples": unsupported_examples[:20],
            "zero_electronegativity_row_count": len(zero_en_examples),
            "zero_electronegativity_elements": sorted({
                element
                for sample in samples
                for element in sample["zero_electronegativity_elements"]
            }),
            "zero_electronegativity_examples": zero_en_examples[:20],
        },
        "issues": list(loaded["issues"]),
    }
    return {"summary": summary, "samples": samples, "targets": targets}


def _counter_overlap(left: Iterable[Any], right: Iterable[Any]) -> dict[str, Any]:
    left_counter = Counter(item for item in left if item is not None)
    right_counter = Counter(item for item in right if item is not None)
    shared = sorted(set(left_counter) & set(right_counter), key=str)
    return {
        "left_unique_count": len(left_counter),
        "right_unique_count": len(right_counter),
        "shared_unique_count": len(shared),
        "left_rows_in_shared_groups": sum(left_counter[item] for item in shared),
        "right_rows_in_shared_groups": sum(right_counter[item] for item in shared),
        "shared_keys": shared,
        "left_counter": left_counter,
        "right_counter": right_counter,
    }


def audit_train_test_leakage(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
) -> dict[str, Any]:
    train_samples = train["samples"]
    test_samples = test["samples"]
    train_keys = {
        "mpid": [sample["mpid"] for sample in train_samples],
        "exact_formula": [sample["formula"] for sample in train_samples],
        "reduced_formula": [
            sample["reduced_formula"] for sample in train_samples
        ],
        "chemical_system": [
            sample["chemical_system"] for sample in train_samples
        ],
        "element_set": [
            sample["element_set"] for sample in train_samples
        ],
    }
    test_keys = {
        "mpid": [sample["mpid"] for sample in test_samples],
        "exact_formula": [sample["formula"] for sample in test_samples],
        "reduced_formula": [
            sample["reduced_formula"] for sample in test_samples
        ],
        "chemical_system": [
            sample["chemical_system"] for sample in test_samples
        ],
        "element_set": [
            sample["element_set"] for sample in test_samples
        ],
    }
    overlaps: dict[str, Any] = {}
    for key in train_keys:
        result = _counter_overlap(train_keys[key], test_keys[key])
        shared = result.pop("shared_keys")
        left_counter = result.pop("left_counter")
        right_counter = result.pop("right_counter")
        examples = sorted(
            shared,
            key=lambda item: (-right_counter[item], -left_counter[item], str(item)),
        )[:10]
        result["overlap_fraction_of_test"] = _rounded(
            result["right_rows_in_shared_groups"] / len(test_samples)
            if test_samples
            else None
        )
        result["examples"] = [
            {
                "key": list(item) if isinstance(item, tuple) else item,
                "train_row_count": left_counter[item],
                "test_row_count": right_counter[item],
            }
            for item in examples
        ]
        overlaps[key] = result

    exact_pair_examples: list[dict[str, Any]] = []
    train_by_formula: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in train_samples:
        train_by_formula[sample["formula"]].append(sample)
    for sample in test_samples:
        if sample["formula"] not in train_by_formula:
            continue
        exact_pair_examples.append({
            "formula": sample["formula"],
            "train_rows": [
                {
                    "mpid": item["mpid"],
                    "target_ev": _rounded(item["target_ev"]),
                }
                for item in train_by_formula[sample["formula"]]
            ],
            "test_row": {
                "mpid": sample["mpid"],
                "target_ev": _rounded(sample["target_ev"]),
            },
        })

    leakage_free = all(
        overlaps[key]["shared_unique_count"] == 0
        for key in ("mpid", "exact_formula", "reduced_formula", "chemical_system")
    )
    return {
        "overlap_counts": {
            key: {
                "shared_unique_count": value["shared_unique_count"],
                "train_rows_in_shared_groups": value["left_rows_in_shared_groups"],
                "test_rows_in_shared_groups": value["right_rows_in_shared_groups"],
                "overlap_fraction_of_test": value["overlap_fraction_of_test"],
            }
            for key, value in overlaps.items()
        },
        "overlap_details": overlaps,
        "exact_formula_overlap_examples": exact_pair_examples[:10],
        "leakage_free": bool(leakage_free),
        "group_isolated_split": bool(
            overlaps["chemical_system"]["shared_unique_count"] == 0
        ),
        "interpretation": (
            "The existing test split is a diagnostic split, not a chemical-system-group-isolated test. "
            "Any claim about unseen-composition generalization must use a new frozen grouped split."
        ),
    }


def build_chemical_system_group_folds(
    systems: Sequence[str | None],
    targets: Sequence[float],
    *,
    n_folds: int = 5,
) -> dict[str, Any]:
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if len(systems) != len(targets):
        raise ValueError("systems and targets must have the same length")
    if any(not isinstance(system, str) or not system for system in systems):
        raise ValueError("every sample must have a non-empty chemical system")
    groups: dict[str, list[float]] = defaultdict(list)
    for system, target in zip(systems, targets):
        groups[str(system)].append(float(target))
    if len(groups) < n_folds:
        raise ValueError("fewer chemical-system groups than folds")

    bins: list[dict[str, Any]] = [
        {"groups": [], "count": 0, "sum": 0.0}
        for _ in range(n_folds)
    ]
    global_mean = float(np.mean(np.asarray(targets, dtype=float)))
    ordered_groups = sorted(groups, key=lambda group: (-len(groups[group]), group))
    for group in ordered_groups:
        values = np.asarray(groups[group], dtype=float)
        group_sum = float(np.sum(values))
        best_index = min(
            range(n_folds),
            key=lambda index: (
                bins[index]["count"],
                abs(
                    (bins[index]["sum"] + group_sum)
                    / max(1, bins[index]["count"] + len(values))
                    - global_mean
                ),
                index,
            ),
        )
        bins[best_index]["groups"].append(group)
        bins[best_index]["count"] += len(values)
        bins[best_index]["sum"] += group_sum

    folds = []
    seen_groups: set[str] = set()
    for index, item in enumerate(bins, start=1):
        overlap = seen_groups & set(item["groups"])
        if overlap:
            raise AssertionError("chemical-system group crossed folds")
        seen_groups.update(item["groups"])
        values = np.asarray(
            [target for group in item["groups"] for target in groups[group]],
            dtype=float,
        )
        folds.append({
            "fold": index,
            "chemical_system_count": len(item["groups"]),
            "sample_count": int(len(values)),
            "target_mean_ev": _rounded(np.mean(values)) if len(values) else None,
            "target_minimum_ev": _rounded(np.min(values)) if len(values) else None,
            "target_maximum_ev": _rounded(np.max(values)) if len(values) else None,
            "target_std_ev": _rounded(np.std(values)) if len(values) else None,
            "group_digest": stable_sha256(sorted(item["groups"])),
        })
    return {
        "group_key": "chemical_system",
        "n_folds": n_folds,
        "chemical_system_count": len(groups),
        "sample_count": len(systems),
        "group_overlap_across_folds": len(systems) - sum(
            len(groups[group]) for group in seen_groups
        ),
        "assignment_digest": stable_sha256([
            (fold["fold"], fold["group_digest"]) for fold in folds
        ]),
        "folds": folds,
    }


def regression_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, Any]:
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    if len(y_true) != len(y_pred):
        raise ValueError("actual and predicted lengths differ")
    if not len(y_true):
        return {
            "n": 0,
            "r2": None,
            "r2_status": "no_samples",
            "mae_ev": None,
            "rmse_ev": None,
            "median_absolute_error_ev": None,
            "p90_absolute_error_ev": None,
            "bias_ev": None,
        }
    errors = np.abs(y_pred - y_true)
    variance = float(np.var(y_true))
    if len(y_true) >= 2 and variance <= 1e-12:
        r2 = None
        r2_status = "constant_target"
    elif len(y_true) < 5:
        r2 = None
        r2_status = "insufficient_samples"
    else:
        r2 = float(1.0 - np.sum((y_pred - y_true) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        r2_status = "available"
    return {
        "n": int(len(y_true)),
        "r2": _rounded(r2),
        "r2_status": r2_status,
        "mae_ev": _rounded(np.mean(errors)),
        "rmse_ev": _rounded(np.sqrt(np.mean((y_pred - y_true) ** 2))),
        "median_absolute_error_ev": _rounded(np.median(errors)),
        "p90_absolute_error_ev": _rounded(np.quantile(errors, 0.90)),
        "bias_ev": _rounded(np.mean(y_pred - y_true)),
        "actual_mean_ev": _rounded(np.mean(y_true)),
        "predicted_mean_ev": _rounded(np.mean(y_pred)),
    }


def material_category_names(elements: Iterable[str]) -> list[str]:
    element_set = set(elements)
    categories: list[str] = []
    if "O" in element_set:
        categories.append("oxide_or_oxyanion")
    if element_set & _HALOGENS:
        categories.append("halide_containing")
    if element_set & _CHALCOGENS:
        categories.append("chalcogenide_nonoxide")
    if element_set & _PNICTOGENS:
        categories.append("pnictogen_containing")
    if "C" in element_set:
        categories.append("carbon_containing")
    common_anions = {"O", "C"} | _HALOGENS | _CHALCOGENS | _PNICTOGENS
    if not element_set & common_anions:
        categories.append("no_common_anion")
    return categories


def _subset_metrics(
    samples: Sequence[Mapping[str, Any]],
    actual: np.ndarray,
    predicted: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    return regression_metrics(actual[mask], predicted[mask])


def evaluate_frozen_model_groups(
    *,
    test_samples: Sequence[Mapping[str, Any]],
    actual: np.ndarray,
    predicted: np.ndarray,
    train_systems: set[str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    evaluation_config = config["evaluation_contract"]
    systems = np.asarray([
        sample["chemical_system"] or "__unparsed__"
        for sample in test_samples
    ])
    seen_mask = np.asarray([system in train_systems for system in systems])
    unsupported_mask = np.asarray([
        bool(sample["unsupported_elements"]) for sample in test_samples
    ])
    supported_mask = ~unsupported_mask
    subsets: dict[str, dict[str, Any]] = {
        "seen_chemical_system": _subset_metrics(
            test_samples, actual, predicted, seen_mask
        ),
        "unseen_chemical_system": _subset_metrics(
            test_samples, actual, predicted, ~seen_mask
        ),
        "without_unsupported_elements": _subset_metrics(
            test_samples, actual, predicted, supported_mask
        ),
        "with_unsupported_elements": _subset_metrics(
            test_samples, actual, predicted, unsupported_mask
        ),
    }

    target_bins = []
    for item in evaluation_config["target_bins"]:
        lower = item["minimum_exclusive"]
        upper = item["maximum_inclusive"]
        mask = np.ones(len(actual), dtype=bool)
        if lower is not None:
            mask &= actual > float(lower)
        if upper is not None:
            mask &= actual <= float(upper)
        target_bins.append({
            "group_id": item["id"],
            **regression_metrics(actual[mask], predicted[mask]),
        })

    element_counts = np.asarray([
        int(sample["element_count"]) for sample in test_samples
    ])
    by_element_count = [
        {
            "group_id": str(count),
            **regression_metrics(
                actual[element_counts == count],
                predicted[element_counts == count],
            ),
        }
        for count in sorted(set(element_counts.tolist()))
        if int(np.sum(element_counts == count)) >= 5
    ]

    by_category_map: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(test_samples):
        for category in material_category_names(sample["elements"]):
            by_category_map[category].append(index)
    by_category = [
        {
            "group_id": category,
            **regression_metrics(actual[indices], predicted[indices]),
        }
        for category, indices in sorted(by_category_map.items())
    ]

    minimum_element_rows = int(evaluation_config["minimum_element_group_rows"])
    by_element_map: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(test_samples):
        for element in sample["elements"]:
            by_element_map[element].append(index)
    by_element = sorted(
        [
            {
                "group_id": element,
                **regression_metrics(actual[indices], predicted[indices]),
            }
            for element, indices in by_element_map.items()
            if len(indices) >= minimum_element_rows
        ],
        key=lambda item: (-float(item["mae_ev"]), item["group_id"]),
    )

    minimum_system_group = int(
        evaluation_config["minimum_chemical_system_group_size"]
    )
    by_system_map: dict[str, list[int]] = defaultdict(list)
    for index, system in enumerate(systems):
        by_system_map[str(system)].append(index)
    by_chemical_system = sorted(
        [
            {
                "group_id": system,
                **regression_metrics(actual[indices], predicted[indices]),
            }
            for system, indices in by_system_map.items()
            if len(indices) >= minimum_system_group
        ],
        key=lambda item: (-float(item["mae_ev"]), item["group_id"]),
    )
    rows_in_reported_system_groups = sum(
        item["n"] for item in by_chemical_system
    )
    coverage = (
        rows_in_reported_system_groups / len(test_samples)
        if test_samples
        else 0.0
    )
    enough_for_macro_claim = bool(
        coverage
        >= float(
            evaluation_config[
                "minimum_group_coverage_fraction_for_macro_claim"
            ]
        )
    )

    errors = np.abs(predicted - actual)
    top_error_count = int(evaluation_config["top_error_count"])
    top_indices = sorted(
        range(len(test_samples)),
        key=lambda index: (-float(errors[index]), test_samples[index]["formula"]),
    )[:top_error_count]
    top_errors = [
        {
            "rank": rank,
            "formula": test_samples[index]["formula"],
            "mpid": test_samples[index]["mpid"],
            "chemical_system": test_samples[index]["chemical_system"],
            "actual_ev": _rounded(actual[index]),
            "predicted_ev": _rounded(predicted[index]),
            "absolute_error_ev": _rounded(errors[index]),
            "unsupported_elements": list(
                test_samples[index]["unsupported_elements"]
            ),
        }
        for rank, index in enumerate(top_indices, start=1)
    ]
    return {
        "subsets": subsets,
        "target_bins": target_bins,
        "by_element_count": by_element_count,
        "by_material_category": by_category,
        "by_element_minimum_rows": by_element,
        "by_chemical_system_minimum_group": by_chemical_system,
        "chemical_system_group_coverage": {
            "test_chemical_system_count": len(by_system_map),
            "minimum_group_size": minimum_system_group,
            "reported_group_count": len(by_chemical_system),
            "rows_in_reported_groups": rows_in_reported_system_groups,
            "fraction_of_test_rows": _rounded(coverage),
            "macro_group_claim_allowed": enough_for_macro_claim,
            "note": (
                "Test chemical systems are sparse; per-group metrics with fewer than the minimum size are omitted and cannot support a macro-average claim."
            ),
        },
        "top_errors": top_errors,
    }


def _manifest_asset(manifest: Mapping[str, Any], asset_id: str) -> dict[str, Any] | None:
    for asset in manifest.get("assets") or []:
        if asset.get("id") == asset_id:
            return dict(asset)
    return None


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _license_record_by_path(audit: Mapping[str, Any], relative: str) -> dict[str, Any] | None:
    for item in audit.get("local_assets") or []:
        if str(item.get("local_path")) == relative:
            return dict(item)
    return None


def _registry_record(registry: Mapping[str, Any], dataset_id: str) -> dict[str, Any]:
    for item in registry.get("records") or []:
        if item.get("dataset_id") == dataset_id:
            return dict(item)
    raise ModelOptimizationError(
        "external_dataset_record_missing",
        f"external dataset registry has no record for {dataset_id}",
    )


def _first_jarvis_record(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        member = archive.infolist()[0]
        member_count = len(archive.namelist())
        with archive.open(member) as handle:
            text = handle.read(4 * 1024 * 1024).decode("utf-8")
    start = text.find("{")
    if start < 0:
        raise ValueError("JSON object start not found")
    record, _ = json.JSONDecoder().raw_decode(text, start)
    reference = str(record.get("reference") or "")
    return {
        "archive_member_count": member_count,
        "decoded_record_count": 1,
        "sample_record_only": True,
        "sample_field_count": len(record),
        "sample_has_atoms": isinstance(record.get("atoms"), dict),
        "sample_optb88vdw_bandgap_finite": _finite(record.get("optb88vdw_bandgap")) is not None,
        "sample_reference_present": bool(reference),
        "sample_reference_prefix": reference.split("-", 1)[0] + "-" if "-" in reference else None,
    }


def _sqlite_formula_mapping(
    index_path: Path,
    bandgap_formulas: set[str],
    bandgap_mpids: set[str],
) -> dict[str, Any]:
    uri = f"{index_path.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        total_rows = int(
            connection.execute("select count(*) from materials").fetchone()[0]
        )
        material_ids = {
            str(row[0])
            for row in connection.execute("select material_id from materials")
        }
        formula_counts = {
            str(formula): int(count)
            for formula, count in connection.execute(
                "select formula_pretty, count(*) from materials group by formula_pretty"
            )
        }
    finally:
        connection.close()
    matched = {
        formula: formula_counts[formula]
        for formula in bandgap_formulas
        if formula in formula_counts
    }
    ambiguous = {formula: count for formula, count in matched.items() if count > 1}
    exact_id_matches = sorted(bandgap_mpids & material_ids)
    return {
        "mp_index_row_count": total_rows,
        "mp_prefixed_material_id_count": sum(
            material_id.startswith("mp-") for material_id in material_ids
        ),
        "non_mp_prefixed_material_id_count": sum(
            not material_id.startswith("mp-") for material_id in material_ids
        ),
        "bandgap_unique_formula_count": len(bandgap_formulas),
        "bandgap_formula_found_in_mp_count": len(matched),
        "bandgap_formula_not_found_count": len(bandgap_formulas) - len(matched),
        "single_candidate_formula_count": sum(count == 1 for count in matched.values()),
        "ambiguous_formula_count": len(ambiguous),
        "candidate_mp_record_count": sum(matched.values()),
        "maximum_candidates_for_one_formula": max(matched.values()) if matched else 0,
        "bandgap_unique_mpid_count": len(bandgap_mpids),
        "numeric_legacy_mpid_count": sum(mpid.isdigit() for mpid in bandgap_mpids),
        "exact_mpid_intersection_count": len(exact_id_matches),
        "exact_mpid_intersection_examples": exact_id_matches[:10],
        "formula_link_is_identity_proof": False,
        "reliable_structure_join_available": False,
        "joining_blocker": (
            "The existing BandGap split uses numeric legacy mpids while the local MP Summary uses mp-* ids; formula-only matching is ambiguous for many formulas."
        ),
    }


def _evaluate_model(
    root: Path,
    config: Mapping[str, Any],
    train_inspection: Mapping[str, Any],
    test_inspection: Mapping[str, Any],
) -> dict[str, Any]:
    paths = config["paths"]
    model_path = _project_path(root, paths["model"])
    metadata_path = _project_path(root, paths["model_metadata"])
    manifest = read_json(_project_path(root, paths["model_manifest"]))
    metadata = read_json(metadata_path)
    x_train = _bandgap_feature_matrix([
        sample["formula"] for sample in train_inspection["samples"]
    ])
    x_test = _bandgap_feature_matrix([
        sample["formula"] for sample in test_inspection["samples"]
    ])
    with model_path.open("rb") as handle:
        model = pickle.load(handle)
    if getattr(model, "n_features_in_", None) != x_test.shape[1]:
        raise ModelOptimizationError(
            "bandgap_model_feature_dimension_mismatch",
            "saved BandGap model expects a different feature width",
        )
    train_actual = np.asarray(train_inspection["targets"], dtype=float)
    test_actual = np.asarray(test_inspection["targets"], dtype=float)
    train_predicted = _predict_bandgap_values(model, x_train)
    test_predicted = _predict_bandgap_values(model, x_test)
    train_metrics = regression_metrics(train_actual, train_predicted)
    test_metrics = regression_metrics(test_actual, test_predicted)
    declared_r2 = _finite(metadata.get("test_r2"))
    declared_mae = _finite(metadata.get("test_mae"))
    metadata_match = bool(
        declared_r2 is not None
        and declared_mae is not None
        and test_metrics["r2"] is not None
        and test_metrics["mae_ev"] is not None
        and abs(declared_r2 - test_metrics["r2"]) <= 5.1e-5
        and abs(declared_mae - test_metrics["mae_ev"]) <= 5.1e-5
    )
    asset = _manifest_asset(manifest, config["model_asset"]["asset_id"]) or {}
    metadata_asset = _manifest_asset(
        manifest, config["model_asset"]["metadata_asset_id"]
    ) or {}
    model_sha = sha256_file(model_path)
    metadata_sha = sha256_file(metadata_path)
    feature_importances = getattr(model, "feature_importances_", None)
    if feature_importances is not None and len(feature_importances) == len(FEATURE_NAMES):
        importance_rows = sorted(
            [
                {"feature": name, "importance": _rounded(value)}
                for name, value in zip(FEATURE_NAMES, feature_importances)
            ],
            key=lambda item: (-float(item["importance"]), item["feature"]),
        )
    else:
        importance_rows = []
    train_systems = {
        sample["chemical_system"]
        for sample in train_inspection["samples"]
        if sample["chemical_system"] is not None
    }
    groups = evaluate_frozen_model_groups(
        test_samples=test_inspection["samples"],
        actual=test_actual,
        predicted=test_predicted,
        train_systems=train_systems,
        config=config,
    )
    return {
        "asset_audit": {
            "model_path": _relative_path(model_path, root),
            "model_sha256": model_sha,
            "model_bytes": model_path.stat().st_size,
            "model_is_symlink": model_path.is_symlink(),
            "model_target_outside_project": _resolved_outside_root(model_path, root),
            "manifest_expected_sha256": asset.get("sha256"),
            "manifest_model_hash_match": asset.get("sha256") == model_sha,
            "metadata_path": _relative_path(metadata_path, root),
            "metadata_sha256": metadata_sha,
            "metadata_is_symlink": metadata_path.is_symlink(),
            "metadata_target_outside_project": _resolved_outside_root(metadata_path, root),
            "manifest_expected_metadata_sha256": metadata_asset.get("sha256"),
            "manifest_metadata_hash_match": metadata_asset.get("sha256") == metadata_sha,
            "manifest_license": (asset.get("license") or {}).get("spdx"),
            "manifest_training_dataset": (asset.get("source") or {}).get("training_dataset"),
        },
        "metadata": metadata,
        "model_class": type(model).__name__,
        "actual_parameters": {
            "n_estimators": getattr(model, "n_estimators", None),
            "max_depth": getattr(model, "max_depth", None),
            "min_samples_leaf": getattr(model, "min_samples_leaf", None),
            "random_state": getattr(model, "random_state", None),
            "n_jobs": getattr(model, "n_jobs", None),
            "n_features_in": getattr(model, "n_features_in_", None),
        },
        "expected_parameters": dict(BANDGAP_TRAINING_CONFIG),
        "parameter_config_match": all(
            getattr(model, key, None) == value
            for key, value in BANDGAP_TRAINING_CONFIG.items()
        ),
        "feature_schema": {
            "feature_count": int(x_test.shape[1]),
            "features": list(FEATURE_NAMES),
            "train_shape": list(x_train.shape),
            "test_shape": list(x_test.shape),
            "nonfinite_train_values": int(np.sum(~np.isfinite(x_train))),
            "nonfinite_test_values": int(np.sum(~np.isfinite(x_test))),
            "zero_feature_train_rows": int(np.sum(np.all(x_train == 0.0, axis=1))),
            "zero_feature_test_rows": int(np.sum(np.all(x_test == 0.0, axis=1))),
            "structure_features_present": False,
            "unknown_elements_are_explicitly_rejected": False,
            "feature_importances": importance_rows,
        },
        "metrics": {
            "train": train_metrics,
            "test": test_metrics,
            "metadata_reported": {
                "test_r2": declared_r2,
                "test_mae_ev": declared_mae,
            },
            "metadata_match": metadata_match,
            "prediction_digest": stable_sha256(_rounded_list(test_predicted)),
            "role": "read_only_diagnostic_on_existing_test_split",
            "is_new_holdout": False,
        },
        "test_groups": groups,
        "uncertainty": {
            "status": "unavailable",
            "reason": "The frozen RF wrapper has no calibrated sample-level interval; test-set metrics must not be reported as per-sample confidence.",
        },
    }


def _rounded_list(values: Iterable[Any]) -> list[float]:
    return [round(float(value), 6) for value in values]


def _license_audit(
    root: Path,
    config: Mapping[str, Any],
    model_evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    paths = config["paths"]
    local_audit = read_json(_project_path(root, paths["local_license_audit"]))
    registry = read_json(_project_path(root, paths["external_registry"]))
    train_record = _license_record_by_path(local_audit, paths["train_data"]) or {}
    test_record = _license_record_by_path(local_audit, paths["test_data"]) or {}
    mp_record = _registry_record(registry, "materials_project")
    jarvis_record = _registry_record(registry, "jarvis")
    model_license = (model_evaluation["asset_audit"].get("manifest_license") or "UNVERIFIED")

    def compact_source(record: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "dataset_id": record.get("dataset_id"),
            "source_url": record.get("source_url"),
            "version": record.get("version"),
            "license": record.get("license"),
            "license_status": record.get("license_status"),
            "license_verified": record.get("license_verified"),
            "commercial_use": record.get("commercial_use"),
            "redistribution": record.get("redistribution"),
            "training_allowed": record.get("training_allowed"),
            "evaluation_allowed": record.get("evaluation_allowed"),
            "review_status": record.get("review_status"),
            "ingestion_status": record.get("ingestion_status"),
        }

    local_rows = [
        {
            "path": paths["train_data"],
            "license_status": train_record.get("license_status"),
            "redistribution": train_record.get("redistribution"),
            "source_hint": train_record.get("source_hint"),
        },
        {
            "path": paths["test_data"],
            "license_status": test_record.get("license_status"),
            "redistribution": test_record.get("redistribution"),
            "source_hint": test_record.get("source_hint"),
        },
    ]
    local_ready = all(
        row["license_status"] not in {None, "review_required", "unknown", "pending_review"}
        for row in local_rows
    )
    model_license_ready = bool(model_license and model_license != "UNVERIFIED")
    return {
        "local_datasets": local_rows,
        "external_sources": {
            "materials_project": compact_source(mp_record),
            "jarvis": compact_source(jarvis_record),
        },
        "model_asset_license": {
            "spdx": model_license,
            "verified": model_license_ready,
        },
        "source_provenance": {
            "manifest_training_dataset": (
                model_evaluation["asset_audit"].get("manifest_training_dataset")
            ),
            "manifest_training_dataset_revision": None,
            "metadata_source": model_evaluation["metadata"].get("source"),
            "existing_split_generator_provenance": "not_recorded",
            "target_method_or_functional": "not_recorded",
        },
        "gates": {
            "local_dataset_license_ready_for_training": local_ready,
            "materials_project_training_ready": mp_record.get("training_allowed") == "allowed",
            "materials_project_formal_evaluation_ready": mp_record.get("evaluation_allowed") == "allowed",
            "jarvis_training_permission": jarvis_record.get("training_allowed"),
            "jarvis_training_ready_for_this_split": False,
            "model_license_ready_for_production": model_license_ready,
            "training_gate_ready": False,
            "formal_evaluation_gate_ready": False,
            "reason": (
                "Existing train/test files are marked review_required, the Materials Project training permission is pending, the trained model license is UNVERIFIED, and JARVIS cannot be joined reliably to the existing numeric legacy mpids."
            ),
        },
    }


def _structure_awareness_audit(
    root: Path,
    config: Mapping[str, Any],
    train_inspection: Mapping[str, Any],
    test_inspection: Mapping[str, Any],
) -> dict[str, Any]:
    paths = config["paths"]
    mp_audit = read_json(_project_path(root, paths["materials_project_audit"]))
    jarvis_audit = read_json(_project_path(root, paths["jarvis_audit"]))
    index_path = _project_path(root, paths["materials_project_index"])
    archive_path = _project_path(root, paths["jarvis_archive"])
    bandgap_formulas = {
        sample["formula"]
        for split in (train_inspection, test_inspection)
        for sample in split["samples"]
    }
    bandgap_mpids = {
        sample["mpid"]
        for split in (train_inspection, test_inspection)
        for sample in split["samples"]
        if sample["mpid"]
    }
    formula_mapping = _sqlite_formula_mapping(
        index_path, bandgap_formulas, bandgap_mpids
    )
    summary_snapshot = mp_audit.get("summary_snapshot") or {}
    mp_rows = int(summary_snapshot.get("rows") or 0)
    mp_structure_rows = int(
        (summary_snapshot.get("required_field_presence") or {}).get("structure") or 0
    )
    mp_band_gap_finite = int(
        ((summary_snapshot.get("numeric_fields") or {}).get("band_gap") or {}).get("finite_number") or 0
    )
    mp_band_gap_null = int(
        ((summary_snapshot.get("numeric_fields") or {}).get("band_gap") or {}).get("null") or 0
    )
    jarvis_rows = int((jarvis_audit.get("records") or {}).get("rows") or 0)
    jarvis_presence = (jarvis_audit.get("field_quality") or {}).get("required_presence") or {}
    jarvis_numeric = (jarvis_audit.get("field_quality") or {}).get("numeric_fields") or {}
    try:
        jarvis_sample = _first_jarvis_record(archive_path)
    except Exception as exc:
        jarvis_sample = {
            "sample_record_only": True,
            "decode_error_type": type(exc).__name__,
        }
    current_columns = sorted(set(
        train_inspection["summary"]["columns"]
        + test_inspection["summary"]["columns"]
    ))
    return {
        "existing_feature_columns": current_columns,
        "existing_files_contain_structure": "structure" in current_columns,
        "materials_project_summary": {
            "database_version": (
                ((summary_snapshot.get("categorical_fields") or {}).get("builder_meta.database_version") or {})
            ),
            "row_count": mp_rows,
            "structure_present_count": mp_structure_rows,
            "all_rows_have_structure": bool(mp_rows and mp_rows == mp_structure_rows),
            "finite_band_gap_count": mp_band_gap_finite,
            "null_band_gap_count": mp_band_gap_null,
        },
        "formula_only_link_audit": formula_mapping,
        "jarvis_reviewed_source": {
            "archive": paths["jarvis_archive"],
            "reviewed_rows": jarvis_rows,
            "required_atoms_count": int(jarvis_presence.get("atoms") or 0),
            "optb88vdw_bandgap_finite_count": int(
                (jarvis_numeric.get("optb88vdw_bandgap") or {}).get("finite_number") or 0
            ),
            "mbj_bandgap_finite_count": int(
                (jarvis_numeric.get("mbj_bandgap") or {}).get("finite_number") or 0
            ),
            "functional": "OptB88vdW",
            "sample_decode": jarvis_sample,
            "reference_namespace": "mp-* in reviewed schema sample",
            "target_semantics_match_existing_split": "unknown_not_assumed",
        },
        "composition_only_model": {
            "confirmed": True,
            "feature_count": 11,
            "structure_feature_available": False,
        },
        "structure_aware_model": {
            "feasible_with_current_split": False,
            "reliable_structure_join_available": False,
            "reason_codes": [
                "existing_split_has_no_structure_columns",
                "legacy_numeric_mpid_not_present_in_local_mp_summary",
                "formula_only_mapping_is_ambiguous_for_3774_formulas",
                "jarvis_reference_namespace_and_target_method_do_not_form_a_verified_join",
            ],
            "independent_jarvis_structure_dataset_available": bool(
                jarvis_rows and int(jarvis_presence.get("atoms") or 0) == jarvis_rows
            ),
            "independent_jarvis_use_requires": [
                "explicit training authorization",
                "fixed OptB88vdW target contract",
                "chemical-system-group-isolated split",
                "attribution and license conditions recorded in the dataset manifest",
            ],
        },
    }


def _candidate_model_matrix(
    config: Mapping[str, Any],
    license_audit: Mapping[str, Any],
    structure_audit: Mapping[str, Any],
    leakage_audit: Mapping[str, Any],
    model_evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    modules = sorted({
        module
        for candidate in config["candidate_models"]
        for module in candidate.get("required_modules", [])
    })
    availability = {module: _module_available(module) for module in modules}
    rows = []
    for candidate in config["candidate_models"]:
        required = list(candidate.get("required_modules") or [])
        missing = [module for module in required if not availability.get(module)]
        structure_required = bool(candidate.get("structure_required"))
        structure_ready = bool(
            not structure_required
            or structure_audit["structure_aware_model"]["reliable_structure_join_available"]
        )
        reasons: list[str] = []
        if missing:
            reasons.append("missing_dependency:" + ",".join(missing))
        if not license_audit["gates"]["training_gate_ready"]:
            reasons.append("license_review_required")
        if not leakage_audit["group_isolated_split"]:
            reasons.append("existing_split_not_chemical_system_group_isolated")
        if structure_required and not structure_ready:
            reasons.append("no_reliable_structure_join")
        if not config["scope"]["training_authorized"]:
            reasons.append("training_not_authorized")
        is_frozen_baseline = candidate["role"] == "frozen_baseline_only"
        rows.append({
            "candidate_id": candidate["candidate_id"],
            "family": candidate.get("family"),
            "feature_mode": candidate.get("feature_mode"),
            "required_modules": required,
            "missing_modules": missing,
            "structure_required": structure_required,
            "status": (
                "available_frozen_baseline"
                if is_frozen_baseline and not missing and model_evaluation["metrics"]["metadata_match"]
                else "blocked"
            ),
            "training_executed": False,
            "fair_comparison_ready": False,
            "training_gate_ready": False,
            "blocked_reasons": [] if is_frozen_baseline else reasons,
            "note": (
                "Existing frozen composition-only RF baseline; inference audited read-only."
                if is_frozen_baseline
                else "Candidate was not trained or scored; missing dependencies, data rights, leakage, or structure linkage block a fair comparison."
            ),
        })
    return {
        "environment_module_availability": availability,
        "candidates": rows,
        "candidate_comparison_executed": False,
        "candidate_selected": None,
        "recommended_comparison_order": [
            "先冻结有许可且按化学体系隔离的数据集，再用完全相同的输入比较 composition-only RF 与 XGBoost。",
            "结构感知模型必须使用同一批结构-标签配对数据比较 CGCNN 与 MEGNet，不能与没有结构输入的模型直接比分数。",
        ],
    }


def _flatten_group_metrics(groups: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group_id, metrics in (groups.get("subsets") or {}).items():
        rows.append({"group_type": "test_subset", "group_id": group_id, **metrics})
    for group_type, key in (
        ("target_bin", "target_bins"),
        ("element_count", "by_element_count"),
        ("material_category", "by_material_category"),
        ("element_support", "by_element_minimum_rows"),
        ("chemical_system", "by_chemical_system_minimum_group"),
    ):
        for item in groups.get(key) or []:
            rows.append({"group_type": group_type, **item})
    return rows


def _fmt(value: Any, digits: int = 4) -> str:
    number = _finite(value)
    return "—" if number is None else f"{number:.{digits}f}"


def _metric_line(label: str, metrics: Mapping[str, Any]) -> str:
    return (
        f"| {label} | {metrics.get('n', 0)} | {_fmt(metrics.get('r2'))} | "
        f"{_fmt(metrics.get('mae_ev'))} | {_fmt(metrics.get('rmse_ev'))} | "
        f"{_fmt(metrics.get('bias_ev'))} |"
    )


def _build_report_markdown(report: Mapping[str, Any]) -> str:
    data = report["data_lineage"]
    leakage = report["leakage_audit"]
    model = report["frozen_model"]
    groups = model["test_groups"]
    license_audit = report["license_audit"]
    structure = report["structure_awareness"]
    candidates = report["candidate_models"]
    decision = report["training_decision"]
    lines = [
        "# WP10.8 BandGap 模型优化审计报告",
        "",
        f"生成时间：`{report['generated_at']}`。本阶段只读审计现有 BandGap 数据、模型与候选方案，使用已有测试集做诊断复评；不训练新模型、不改权重、不启动服务、不下载依赖或数据，也不执行 Git 写操作。",
        "",
        "## 结论",
        "",
        f"- 现有模型是成分特征 Random Forest；训练/测试样本数为 `{data['train']['expanded_count']}` / `{data['test']['expanded_count']}`，测试诊断指标为 R² `{_fmt(model['metrics']['test']['r2'])}`、MAE `{_fmt(model['metrics']['test']['mae_ev'])} eV`、RMSE `{_fmt(model['metrics']['test']['rmse_ev'])} eV`，与模型元数据一致：`{str(model['metrics']['metadata_match']).lower()}`。",
        f"- 现有切分不是化学体系隔离切分：测试集有 `{leakage['overlap_counts']['chemical_system']['test_rows_in_shared_groups']}` / `{data['test']['expanded_count']}` 条样本所在的化学体系也出现在训练集；另有 `{leakage['overlap_counts']['exact_formula']['shared_unique_count']}` 个完全相同的化学式跨集合出现。",
        f"- 模型没有晶体结构特征；本地 MP Summary 虽有 `{structure['materials_project_summary']['row_count']}` 条结构和 `{structure['materials_project_summary']['finite_band_gap_count']}` 条有限带隙，但现有切分的数字 legacy `mpid` 无法与本地 `mp-*` 标识精确关联，公式匹配又有 `{structure['formula_only_link_audit']['ambiguous_formula_count']}` 个歧义化学式。",
        f"- 数据许可仍为 `{license_audit['local_datasets'][0]['license_status']}`，模型资产许可为 `{license_audit['model_asset_license']['spdx']}`；本阶段不训练新模型。",
        f"- 候选模型矩阵没有执行公平训练比较；XGBoost、LightGBM 与 PyTorch Geometric 依赖未安装，CGCNN/MEGNet 还缺少可靠结构关联。",
        f"- 决定：`{decision['decision']}`。`model_improvement_verified=false`、`model_promotion_allowed=false`、`release_ready=false`、`wp10_9_started=false`。",
        "",
        "## 数据谱系与许可",
        "",
        "| 项目 | 训练集 | 测试集 |",
        "|---|---:|---:|",
        f"| 展开样本 | {data['train']['expanded_count']} | {data['test']['expanded_count']} |",
        f"| 原始行 | {data['train']['raw_rows']} | {data['test']['raw_rows']} |",
        f"| 唯一 mpid | {data['train']['unique_mpid_count']} | {data['test']['unique_mpid_count']} |",
        f"| 唯一化学式 | {data['train']['unique_exact_formula_count']} | {data['test']['unique_exact_formula_count']} |",
        f"| 化学体系数 | {data['train']['unique_chemical_system_count']} | {data['test']['unique_chemical_system_count']} |",
        f"| 带隙范围 (eV) | {_fmt(data['train']['target_summary']['minimum_ev'], 2)}–{_fmt(data['train']['target_summary']['maximum_ev'], 2)} | {_fmt(data['test']['target_summary']['minimum_ev'], 2)}–{_fmt(data['test']['target_summary']['maximum_ev'], 2)} |",
        "",
        f"- Prompt 声明范围与真实标签不一致：训练/测试分别有 `{data['train']['prompt_target_declaration']['expanded_targets_outside_declared_range']}` / `{data['test']['prompt_target_declaration']['expanded_targets_outside_declared_range']}` 个目标超出声明的 `[0, 8]`。",
        f"- 不支持的模型元素：训练 `{data['train']['element_support']['unsupported_element_row_count']}` 条、测试 `{data['test']['element_support']['unsupported_element_row_count']}` 条；涉及 `{', '.join(data['train']['element_support']['unsupported_elements'])}`。这些元素会参与元素数/总原子数，却不参与统计量计算，现有特征管线没有显式拒绝。",
        f"- 数据来源标签：`{license_audit['source_provenance']['metadata_source']}`；Manifest 训练数据为 `{license_audit['source_provenance']['manifest_training_dataset']}`，但没有固定数据集 revision。",
        "- 本地 train/test 许可记录均为 `review_required`，Materials Project 训练权限为 `pending_review`，模型许可为 `UNVERIFIED`。本轮只读诊断不改变这些状态。",
        "",
        "## 训练/测试泄漏与分组评测",
        "",
        "| 键 | 共享唯一键 | 测试集受影响行 | 占测试集 |",
        "|---|---:|---:|---:|",
    ]
    for key in ("mpid", "exact_formula", "reduced_formula", "chemical_system", "element_set"):
        item = leakage["overlap_counts"][key]
        lines.append(
            f"| {key} | {item['shared_unique_count']} | {item['test_rows_in_shared_groups']} | {_fmt(item['overlap_fraction_of_test'])} |"
        )
    lines.extend([
        "",
    ])
    overlap_examples = leakage.get("exact_formula_overlap_examples") or []
    if overlap_examples:
        example = overlap_examples[0]
        train_targets = ", ".join(
            f"{item.get('target_ev')} eV" for item in example.get("train_rows") or []
        )
        test_target = (example.get("test_row") or {}).get("target_ev")
        lines.append(
            f"- 完全重复化学式样例：`{example.get('formula')}` 在训练集为 `{train_targets}`，在测试集为 `{test_target} eV`；两个不同旧 `mpid` 不能仅按化学式当成同一材料。"
        )
    lines.extend([
        f"- 训练集有 `{data['train']['duplicate_formula_group_count']}` 组重复化学式，组内最大目标差异 `{_fmt(data['train']['duplicate_formula_max_target_spread_ev'], 2)} eV`；测试集没有重复化学式。",
        f"- 已为训练集生成 `{report['grouped_evaluation_design']['planned_group_cv']['n_folds']}` 折 `chemical_system` 分组方案，折间不共享化学体系；本轮不据此训练，因为数据许可和训练授权未满足。",
        f"- 测试集化学体系很稀疏：共 `{groups['chemical_system_group_coverage']['test_chemical_system_count']}` 个体系，达到最小样本数 `{groups['chemical_system_group_coverage']['minimum_group_size']}` 的只有 `{groups['chemical_system_group_coverage']['reported_group_count']}` 个，覆盖 `{_fmt(groups['chemical_system_group_coverage']['fraction_of_test_rows'])}` 的测试行；不能据此声称宏观化学体系平均误差。",
        "",
        "## 冻结 Random Forest 只读诊断",
        "",
        "| 集合/分组 | N | R² | MAE (eV) | RMSE (eV) | Bias (eV) |",
        "|---|---:|---:|---:|---:|---:|",
        _metric_line("训练集（诊断）", model["metrics"]["train"]),
        _metric_line("已有测试集（诊断）", model["metrics"]["test"]),
    ])
    for key, label in (
        ("seen_chemical_system", "测试：训练中已出现化学体系"),
        ("unseen_chemical_system", "测试：训练中未出现化学体系"),
        ("without_unsupported_elements", "测试：元素均受支持"),
        ("with_unsupported_elements", "测试：含不支持的 Ac/Np/Pa/Pu"),
    ):
        lines.append(_metric_line(label, groups["subsets"][key]))
    lines.extend([
        "",
        "目标区间和材料类别的完整分组指标见 `WP10_8_GROUP_METRICS.jsonl`。模型没有校准的样本级置信区间；这里的分组误差是旧测试集诊断，不是新的独立 Holdout。",
        "",
        "## Composition-only 与 Structure-aware",
        "",
        f"- 现有特征只有 `{model['feature_schema']['feature_count']}` 维元素统计量，没有晶格、原子坐标、配位或图结构信息。",
        f"- 本地 MP Summary（版本 `2026.09.28`）有 `{structure['materials_project_summary']['row_count']}` 条结构和 `{structure['materials_project_summary']['finite_band_gap_count']}` 条有限带隙；但本地索引的 `{structure['formula_only_link_audit']['mp_prefixed_material_id_count']}` 个材料 ID 全部为 `mp-*`，现有切分 `{structure['formula_only_link_audit']['bandgap_unique_mpid_count']}` 个唯一 mpid 中 `{structure['formula_only_link_audit']['numeric_legacy_mpid_count']}` 个为数字 legacy id，精确交集为 `{structure['formula_only_link_audit']['exact_mpid_intersection_count']}`。",
        f"- 即使允许按化学式做弱匹配，`{structure['formula_only_link_audit']['bandgap_unique_formula_count']}` 个化学式中有 `{structure['formula_only_link_audit']['bandgap_formula_found_in_mp_count']}` 个能找到 MP 记录，但 `{structure['formula_only_link_audit']['ambiguous_formula_count']}` 个对应多个 MP 材料，最大 `{structure['formula_only_link_audit']['maximum_candidates_for_one_formula']}` 个候选，不能证明是同一种晶型或同一结构。",
        f"- JARVIS 已审查的 DFT-3D 数据有 `{structure['jarvis_reviewed_source']['reviewed_rows']}` 条，结构字段完整，OptB88vdW 带隙均有限；但它是独立结构和 OptB88vdW 目标，不能直接与现有来源/泛函未固定的切分拼接，也没有已验证的 legacy `mpid` 映射。",
        "- 因此本轮不训练 CGCNN 或 MEGNet；结构感知训练需要先建立可审计的结构-标签配对数据集，而不是只换模型架构。",
        "",
        "## 候选模型可行性",
        "",
        "| 候选 | 特征 | 缺失依赖 | 状态 | 阻断原因 |",
        "|---|---|---|---|---|",
    ])
    for item in candidates["candidates"]:
        missing = ", ".join(item["missing_modules"]) or "—"
        reasons = ", ".join(item["blocked_reasons"]) or "无；仅作冻结基线审计"
        lines.append(
            f"| `{item['candidate_id']}` | {item['feature_mode']} | {missing} | {item['status']} | {reasons} |"
        )
    lines.extend([
        "",
        "## 是否训练新模型",
        "",
        f"决定为 `{decision['decision']}`，本轮 `new_model_trained=false`、`candidate_model_comparison_executed=false`。理由：",
        "",
    ])
    for reason in decision["reasons"]:
        lines.append(f"- `{reason}`")
    lines.extend([
        "",
        "解除训练门禁至少需要：",
        "",
    ])
    for prerequisite in decision["required_prerequisites"]:
        lines.append(f"- {prerequisite}")
    lines.extend([
        "",
        "## 边界",
        "",
        "- 本报告中的指标只描述现有冻结 RF 在已有切分上的行为，不是新的独立 Holdout，也不证明科学准确率。",
        "- 未修改模型权重、训练/测试 parquet、生产配置、数据库或 MatCurvs Holdout。",
        "- 未安装依赖、未下载数据或模型、未启动服务、未执行 Git 写操作。",
        "- 本阶段不自动进入 WP10.9，不创建正式 Release Manifest，不将 `release_ready` 设为 true。",
        "",
    ])
    return "\n".join(lines)


def _build_data_gaps_markdown(report: Mapping[str, Any]) -> str:
    decision = report["training_decision"]
    license_audit = report["license_audit"]
    structure = report["structure_awareness"]
    lines = [
        "# WP10.8 BandGap 数据与验证缺口",
        "",
        "## 1. 许可和版本不足",
        "",
        "- 本地 BandGap train/test 的许可状态仍是 `review_required`；Materials Project 的训练权限仍是 `pending_review`；模型资产许可为 `UNVERIFIED`。",
        f"- 模型记录的训练数据集为 `{license_audit['source_provenance']['manifest_training_dataset']}`，但没有固定上游 revision、原始 MP 数据库版本、字段抽取脚本指纹或分 split 脚本证据。",
        "- 在许可与版本约束确认前，不得把本地数据重新用于训练、发布模型或扩大使用范围。",
        "",
        "## 2. 现有测试集不是独立分组集",
        "",
        f"- 现有测试集与训练集共享 `{report['leakage_audit']['overlap_counts']['chemical_system']['shared_unique_count']}` 个化学体系；测试集中共享体系的行数为 `{report['leakage_audit']['overlap_counts']['chemical_system']['test_rows_in_shared_groups']}`。",
        f"- 有 `{report['leakage_audit']['overlap_counts']['exact_formula']['shared_unique_count']}` 个完全相同的化学式跨集合出现；不同旧 `mpid` 的标签可能不同。",
        "- 需要重新冻结一个按化学体系隔离的 Train/Validation/Test 或分组 CV 方案，并记录生成脚本、随机种子和哈希；不能复用历史 Holdout 或调参。",
        "",
        "## 3. 结构感知数据缺口",
        "",
        f"- 当前 BandGap 切分列只有 `{', '.join(structure['existing_feature_columns'])}`，没有结构对象；不能据此训练 CGCNN/MEGNet。",
        f"- 本地 MP Summary 有 `{structure['materials_project_summary']['row_count']}` 条结构，但现有 legacy `mpid` 与当前 `mp-*` ID 精确交集为 `{structure['formula_only_link_audit']['exact_mpid_intersection_count']}`；公式匹配有 `{structure['formula_only_link_audit']['ambiguous_formula_count']}` 个歧义化学式。仅凭化学式匹配不能证明晶体结构或标签身份一致。",
        "- 需要建立可审计的结构-标签配对表，记录材料 ID、数据库版本、结构哈希、目标字段、DFT 泛函、去重键和来源许可；或者在一个许可明确的独立数据源（例如已审查的 JARVIS-DFT 3D）上重新建立训练目标，不能把不同泛函标签混在一起。",
        "",
        "## 4. 数据和特征质量缺口",
        "",
        "- Prompt 声称带隙在 `[0, 8]`，但真实训练/测试标签分别有超出范围的值，包括高值异常样本；需要确认数据清洗规则和异常值处理。",
        "- 训练/测试含不支持的 `Ac/Np/Pa/Pu` 元素；当前 `featurize()` 将其计入原子数/元素数，却在元素统计量中忽略，且对 He/Ne/Ar 的电负性 0 值静默替换为 2.0。应改为显式支持表、缺失标记或拒绝/弃权，不应静默生成特征。",
        "- 同一化学式可对应多个 `mpid` 和不同带隙；需要明确晶型和多态材料的目标聚合规则，避免把化学式层面的重复误当成同一标签。",
        "",
        "## 5. 候选比较缺口",
        "",
        f"- 当前环境缺少：{', '.join(name for name, ok in report['candidate_models']['environment_module_availability'].items() if not ok) or '无'}；本轮没有安装依赖。",
        "- XGBoost、LightGBM 等 composition-only 候选需要在同一许可、同一化学体系切分和同一目标域下比较；CGCNN/MEGNet 还需要同一批结构配对数据，不能与无结构的旧模型直接比分数。",
        "- 候选训练前必须先设定可接受的误差门槛、分组最坏误差/覆盖率、校准和弃权规则；不能只因 R² 或 MAE 略有变化就晋级。",
        "",
        "## 6. 当前决定",
        "",
        f"- `{decision['decision']}`；`training_executed=false`、`model_promotion_allowed=false`、`release_ready=false`、`wp10_9_started=false`。",
        "",
    ]
    return "\n".join(lines)


def _write_artifacts(
    destination: Path,
    *,
    report: dict[str, Any],
    source_audit: Mapping[str, Any],
    acceptance: dict[str, Any],
    group_rows: Sequence[Mapping[str, Any]],
    top_errors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if destination.exists():
        unexpected = sorted(path.name for path in destination.iterdir())
        if unexpected:
            raise FileExistsError(
                f"WP10.8 audit directory is not empty: {destination}"
            )
    destination.mkdir(parents=True, exist_ok=True)
    report = dict(report)
    report["content_digest"] = stable_sha256({
        key: value
        for key, value in report.items()
        if key != "content_digest"
    })
    write_json(destination / RESULT_FILENAME, report)
    write_json(destination / SOURCE_AUDIT_FILENAME, source_audit)
    write_jsonl(destination / GROUP_METRICS_FILENAME, group_rows)
    write_jsonl(destination / TOP_ERRORS_FILENAME, top_errors)
    acceptance = dict(acceptance)
    acceptance["bandgap_optimization_content_digest"] = report["content_digest"]
    acceptance["verification_errors"] = []
    write_json(destination / ACCEPTANCE_FILENAME, acceptance)
    (destination / REPORT_FILENAME).write_text(
        _build_report_markdown(report),
        encoding="utf-8",
    )
    (destination / DATA_GAPS_FILENAME).write_text(
        _build_data_gaps_markdown(report),
        encoding="utf-8",
    )
    artifact_paths = [
        RESULT_FILENAME,
        SOURCE_AUDIT_FILENAME,
        GROUP_METRICS_FILENAME,
        TOP_ERRORS_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
        DATA_GAPS_FILENAME,
    ]
    manifest = {
        "schema_version": "mat-ai/wp10.8-artifact-manifest/v1",
        "stage": "WP10.8",
        "generated_at": utc_now_iso(),
        "artifacts": [
            {
                "path": relative,
                "bytes": (destination / relative).stat().st_size,
                "sha256": sha256_file(destination / relative),
            }
            for relative in artifact_paths
        ],
    }
    write_json(destination / ARTIFACT_MANIFEST_FILENAME, manifest)
    checksum_lines = [
        f"{sha256_file(destination / relative)}  {relative}"
        for relative in sorted([*artifact_paths, ARTIFACT_MANIFEST_FILENAME])
    ]
    (destination / SHA256SUMS_FILENAME).write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    return report


def run_wp10_8_bandgap_optimization(
    project_root: str | Path,
    audit_dir: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    _, config = load_bandgap_optimization_contract(root, config_path=config_path)
    source_integrity = verify_source_integrity(root, config["source_integrity"])
    if not source_integrity["ok"]:
        raise ModelOptimizationError(
            "wp10_8_source_integrity_failed",
            "one or more pinned WP10.8 source files changed or are missing",
        )
    paths = config["paths"]
    generated_at = utc_now_iso()
    train_inspection = inspect_bandgap_split(
        _project_path(root, paths["train_data"]), root
    )
    test_inspection = inspect_bandgap_split(
        _project_path(root, paths["test_data"]), root
    )
    leakage = audit_train_test_leakage(train_inspection, test_inspection)
    group_folds = build_chemical_system_group_folds(
        [sample["chemical_system"] for sample in train_inspection["samples"]],
        train_inspection["targets"],
        n_folds=int(config["evaluation_contract"]["chemical_system_group_cv_folds"]),
    )
    model_evaluation = _evaluate_model(
        root, config, train_inspection, test_inspection
    )
    license_audit = _license_audit(root, config, model_evaluation)
    structure_audit = _structure_awareness_audit(
        root, config, train_inspection, test_inspection
    )
    candidate_models = _candidate_model_matrix(
        config,
        license_audit,
        structure_audit,
        leakage,
        model_evaluation,
    )
    group_rows = _flatten_group_metrics(model_evaluation["test_groups"])
    top_errors = model_evaluation["test_groups"]["top_errors"]
    target_outside = (
        train_inspection["summary"]["prompt_target_declaration"][
            "expanded_targets_outside_declared_range"
        ]
        + test_inspection["summary"]["prompt_target_declaration"][
            "expanded_targets_outside_declared_range"
        ]
    )
    unsupported_rows = (
        train_inspection["summary"]["element_support"]["unsupported_element_row_count"]
        + test_inspection["summary"]["element_support"]["unsupported_element_row_count"]
    )
    decision_reasons = [
        "local_train_test_license_review_required",
        "materials_project_training_permission_pending_review",
        "trained_model_license_unverified",
        "existing_test_split_has_chemical_system_overlap",
        "exact_formula_overlap_present",
        "no_reliable_structure_join_for_existing_split",
        "candidate_comparison_dependencies_not_installed",
        "declared_target_range_conflict",
        "unsupported_element_features_present",
        "training_authorization_not_granted",
    ]
    training_decision = {
        "decision": "defer_training_until_data_governance_and_group_split_ready",
        "new_model_trained": False,
        "candidate_model_comparison_executed": False,
        "model_selected_for_promotion": None,
        "model_improvement_verified": False,
        "model_promotion_allowed": False,
        "reasons": decision_reasons,
        "required_prerequisites": [
            "确认本地 train/test 与 Materials Project/HF-Mirror 的训练和再分发权限，并记录准确的数据集 revision 与目标计算口径。",
            "冻结新的数据 Manifest，并按化学体系划分；不得有精确化学式、约化化学式或化学体系重叠，也不得在缺少已验证映射时使用 legacy 数字 mpid。",
            "处理目标域冲突：Prompt 声明范围、高于范围的异常记录、同化学式多晶型处理，以及 Ac/Np/Pa/Pu 等不支持元素。",
            "若训练结构感知模型，先从有许可的结构来源建立可复核的结构-标签配对表，记录结构哈希和 DFT 泛函语义。",
            "取得明确训练授权后，只在批准隔离环境中安装缺失依赖；继续保留现有生产 RF，不得覆盖。",
            "晋级前同时检查总体指标、化学体系分组指标、校准与弃权规则，并冻结独立评测协议。",
        ],
    }
    boundary = dict(config["claim_boundaries"])
    boundary.update({
        "production_model_modified": False,
        "training_executed": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "service_started_or_stopped": False,
        "historical_holdout_reused": False,
        "production_configuration_modified": False,
        "git_write_operations": False,
    })
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": "WP10.8",
        "generated_at": generated_at,
        "scope": {
            "objective": config["scope"]["objective"],
            "evaluation_role": config["scope"]["evaluation_role"],
            "is_new_holdout": False,
            "training_executed": False,
            "model_weights_modified": False,
        },
        "source_integrity": source_integrity,
        "data_lineage": {
            "train": train_inspection["summary"],
            "test": test_inspection["summary"],
            "provenance": {
                "manifest_training_dataset": model_evaluation["asset_audit"][
                    "manifest_training_dataset"
                ],
                "manifest_training_dataset_revision": None,
                "metadata_source": model_evaluation["metadata"].get("source"),
                "legacy_mpid_namespace": "numeric strings; no exact overlap with local MP mp-* index",
            },
        },
        "leakage_audit": leakage,
        "grouped_evaluation_design": {
            "group_key": "chemical_system",
            "planned_group_cv": group_folds,
            "execution_status": "planned_not_executed_due_license_and_training_gate",
            "note": "The fold assignment covers the existing train set only as a future design; no model was fitted on it.",
        },
        "frozen_model": model_evaluation,
        "license_audit": license_audit,
        "structure_awareness": structure_audit,
        "candidate_models": candidate_models,
        "training_decision": training_decision,
        "controls": {
            "source_integrity_verified": source_integrity["ok"],
            "frozen_model_metadata_match": model_evaluation["metrics"]["metadata_match"],
            "chemical_system_overlap_detected": not leakage["group_isolated_split"],
            "structure_join_fail_closed": not structure_audit["structure_aware_model"][
                "reliable_structure_join_available"
            ],
            "license_fail_closed": not license_audit["gates"]["training_gate_ready"],
            "training_not_started": True,
            "candidate_comparison_not_claimed": True,
            "target_range_conflict_count": target_outside,
            "unsupported_element_row_count": unsupported_rows,
        },
        "boundary": boundary,
        "artifact_scope": {
            "existing_test_used_as_diagnostic": True,
            "new_holdout_created": False,
            "model_weights_modified": False,
            "training_data_modified": False,
            "service_modified": False,
        },
    }
    source_audit = {
        "schema_version": SOURCE_AUDIT_SCHEMA_VERSION,
        "stage": "WP10.8",
        "generated_at": generated_at,
        "source_integrity": source_integrity,
        "data_lineage": report["data_lineage"],
        "license_audit": license_audit,
        "structure_awareness": structure_audit,
    }
    complete = bool(
        source_integrity["ok"]
        and model_evaluation["metrics"]["metadata_match"]
        and not training_decision["new_model_trained"]
        and not boundary["model_promotion_allowed"]
    )
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA_VERSION,
        "stage": "WP10.8",
        "generated_at": generated_at,
        "wp10_8_bandgap_optimization_complete": complete,
        "data_lineage_and_license_audited": True,
        "train_test_leakage_audited": True,
        "chemical_system_group_design_created": True,
        "frozen_model_diagnostic_executed": True,
        "structure_awareness_assessed": True,
        "candidate_feasibility_assessed": True,
        "training_decision_made": True,
        "new_model_trained": False,
        "training_executed": False,
        "candidate_model_comparison_executed": False,
        "model_improvement_verified": False,
        "model_promotion_allowed": False,
        "scientific_validation_complete": False,
        "new_holdout_created": False,
        "historical_holdout_reused": False,
        "production_model_modified": False,
        "production_configuration_modified": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "service_started_or_stopped": False,
        "git_write_operations": False,
        "release_ready": False,
        "wp10_9_started": False,
        "bandgap_optimization_content_digest": stable_sha256(report),
        "verification_errors": [],
    }
    _write_artifacts(
        destination,
        report=report,
        source_audit=source_audit,
        acceptance=acceptance,
        group_rows=group_rows,
        top_errors=top_errors,
    )
    return {
        "audit_dir": str(destination),
        "wp10_8_bandgap_optimization_complete": complete,
        "decision": training_decision["decision"],
        "model_improvement_verified": False,
        "model_promotion_allowed": False,
        "training_executed": False,
        "wp10_9_started": False,
        "ok": complete,
    }


def verify_wp10_8_bandgap_optimization(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    errors: list[str] = []
    checked_artifacts = 0
    try:
        _, config = load_bandgap_optimization_contract(root)
        current_integrity = verify_source_integrity(
            root, config["source_integrity"]
        )
        if not current_integrity["ok"]:
            errors.append("current_source_integrity_failed")
    except Exception as exc:
        config = None
        current_integrity = None
        errors.append(f"wp10_8_contract_or_source_check_failed:{type(exc).__name__}")
    expected_files = [
        RESULT_FILENAME,
        SOURCE_AUDIT_FILENAME,
        GROUP_METRICS_FILENAME,
        TOP_ERRORS_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
        DATA_GAPS_FILENAME,
        ARTIFACT_MANIFEST_FILENAME,
        SHA256SUMS_FILENAME,
    ]
    for name in expected_files:
        if not (destination / name).is_file():
            errors.append(f"artifact_missing:{name}")
    result_path = destination / RESULT_FILENAME
    if result_path.is_file():
        checked_artifacts += 1
        report = read_json(result_path)
        if report.get("schema_version") != SCHEMA_VERSION:
            errors.append("result_schema_mismatch")
        if report.get("stage") != "WP10.8":
            errors.append("result_stage_mismatch")
        digest = report.get("content_digest")
        computed = stable_sha256({
            key: value for key, value in report.items() if key != "content_digest"
        })
        if digest != computed:
            errors.append("result_content_digest_mismatch")
        if _contains_local_absolute_path(report):
            errors.append("result_contains_local_absolute_path")
        for path in (
            "boundary.model_promotion_allowed",
            "boundary.scientific_validation_complete",
            "boundary.release_ready",
            "boundary.wp10_9_started",
            "boundary.training_executed",
            "training_decision.new_model_trained",
            "candidate_models.candidate_comparison_executed",
        ):
            value: Any = report
            for part in path.split("."):
                value = value.get(part) if isinstance(value, Mapping) else None
            if value is not False:
                errors.append(f"must_remain_false:{path}")
        if not report.get("source_integrity", {}).get("ok"):
            errors.append("source_integrity_not_verified")
        elif current_integrity is not None and report.get("source_integrity") != current_integrity:
            errors.append("reported_source_integrity_differs_from_current_workspace")
    acceptance_path = destination / ACCEPTANCE_FILENAME
    if acceptance_path.is_file():
        checked_artifacts += 1
        acceptance = read_json(acceptance_path)
        if acceptance.get("schema_version") != ACCEPTANCE_SCHEMA_VERSION:
            errors.append("acceptance_schema_mismatch")
        if acceptance.get("wp10_8_bandgap_optimization_complete") is not True:
            errors.append("wp10_8_complete_must_be_true")
        for field in (
            "new_model_trained",
            "training_executed",
            "candidate_model_comparison_executed",
            "model_improvement_verified",
            "model_promotion_allowed",
            "scientific_validation_complete",
            "new_holdout_created",
            "historical_holdout_reused",
            "production_model_modified",
            "production_configuration_modified",
            "external_download_executed",
            "dependency_install_executed",
            "service_started_or_stopped",
            "git_write_operations",
            "release_ready",
            "wp10_9_started",
        ):
            if acceptance.get(field) is not False:
                errors.append(f"acceptance_must_remain_false:{field}")
        if result_path.is_file():
            report = read_json(result_path)
            if acceptance.get("bandgap_optimization_content_digest") != report.get("content_digest"):
                errors.append("acceptance_content_digest_mismatch")
    manifest_path = destination / ARTIFACT_MANIFEST_FILENAME
    if manifest_path.is_file():
        checked_artifacts += 1
        manifest = read_json(manifest_path)
        for item in manifest.get("artifacts") or []:
            target = destination / str(item.get("path"))
            if not target.is_file():
                errors.append(f"manifest_artifact_missing:{item.get('path')}")
                continue
            if sha256_file(target) != item.get("sha256"):
                errors.append(f"manifest_artifact_sha256_mismatch:{item.get('path')}")
    checksum_path = destination / SHA256SUMS_FILENAME
    if checksum_path.is_file():
        checked_artifacts += 1
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, relative = line.split("  ", 1)
            target = destination / relative
            if not target.is_file() or sha256_file(target) != digest:
                errors.append(f"sha256sums_mismatch:{relative}")
    for name in (REPORT_FILENAME, DATA_GAPS_FILENAME):
        path = destination / name
        if path.is_file() and _contains_local_absolute_path(path.read_text(encoding="utf-8")):
            errors.append(f"text_artifact_contains_local_absolute_path:{name}")
    for name in (SOURCE_AUDIT_FILENAME, GROUP_METRICS_FILENAME, TOP_ERRORS_FILENAME):
        path = destination / name
        if not path.is_file():
            continue
        if name.endswith(".jsonl"):
            values = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            values = [read_json(path)]
        if _contains_local_absolute_path(values):
            errors.append(f"json_artifact_contains_local_absolute_path:{name}")
    checked_artifacts += sum(
        1 for name in (GROUP_METRICS_FILENAME, TOP_ERRORS_FILENAME)
        if (destination / name).is_file()
    )
    return {
        "ok": not errors,
        "errors": errors,
        "checked_artifacts": checked_artifacts,
        "result_sha256": sha256_file(result_path) if result_path.is_file() else None,
    }


def audit_dir_name() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"wp10_8_bandgap_optimization_{stamp}"


def write_wp10_8_bandgap_optimization(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = (
        Path(audit_dir).expanduser().resolve()
        if audit_dir
        else root / "docs" / "audit" / audit_dir_name()
    )
    result = run_wp10_8_bandgap_optimization(
        root,
        destination,
        config_path=config_path,
    )
    verification = verify_wp10_8_bandgap_optimization(root, destination)
    result.update({
        "verification": verification,
        "ok": bool(result.get("ok") and verification.get("ok")),
    })
    return result
