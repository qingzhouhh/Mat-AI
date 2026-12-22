#!/usr/bin/env python3
"""Generate quality-gated L2 pseudo-labels for curve training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MATCURVS_SRC))

from matcurvs_patch.plottracer_adapter import extract_with_plottracer  # noqa: E402
from matcurvs_patch.lite_engine import detect_plot_area  # noqa: E402

AXIS_CHECKPOINT = Path("/root/autodl-tmp/local-llama/models/axisLine.pt")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _image_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=dict),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_manifest(path: Path, results: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    ordered = sorted(results, key=lambda row: row["panel_id"])
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in ordered
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _split_for_paper(paper_sha: str, seed: int, val_fraction: float = 0.15) -> str:
    digest = hashlib.sha256(f"{seed}:{paper_sha}".encode()).digest()
    value = int.from_bytes(digest[:4], "big") / 2**32
    return "val" if value < val_fraction else "train"


def _curve_range(curve: dict) -> dict:
    points = np.asarray(curve.get("real_points", []), dtype=float)
    if len(points) < 2:
        return {"n_points": len(points), "x_min": 0, "x_max": 0, "y_min": 0, "y_max": 0}
    return {
        "n_points": len(points),
        "x_min": float(points[:, 0].min()),
        "x_max": float(points[:, 0].max()),
        "y_min": float(points[:, 1].min()),
        "y_max": float(points[:, 1].max()),
    }


def _relative_error(predicted: dict, target: dict) -> float:
    errors = []
    for axis in ("x_min", "x_max", "y_min", "y_max"):
        scale = max(abs(float(target[axis])), abs(float(predicted[axis])), 1e-6)
        errors.append(abs(float(predicted[axis]) - float(target[axis])) / scale)
    return float(np.mean(errors))


def _range_match(predicted: list[dict], target: list[dict]) -> tuple[float, list[str]]:
    if not predicted or not target:
        return float("inf"), []
    predicted_ranges = [_curve_range(curve) for curve in predicted]
    cost = np.asarray([
        [_relative_error(candidate, expected) for expected in target]
        for candidate in predicted_ranges
    ])
    rows, columns = linear_sum_assignment(cost)
    labels = [str(target[column].get("label", column + 1)) for _, column in zip(rows, columns)]
    return float(cost[rows, columns].mean()), labels


def _ink_ratio(image: np.ndarray, curves: list[dict]) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hits = []
    height, width = gray.shape
    for curve in curves:
        for x, y in curve.get("pixel_points", []):
            xi = min(width - 1, max(0, int(round(float(x)))))
            yi = min(height - 1, max(0, int(round(float(y)))))
            patch_gray = gray[max(0, yi - 1): yi + 2, max(0, xi - 1): xi + 2]
            patch_sat = hsv[max(0, yi - 1): yi + 2, max(0, xi - 1): xi + 2, 1]
            hits.append(bool(patch_gray.min() < 235 or patch_sat.max() > 35))
    return float(np.mean(hits)) if hits else 0.0


def _continuity(curves: list[dict]) -> tuple[float, float]:
    monotonic = []
    jumps = []
    for curve in curves:
        points = np.asarray(curve.get("real_points", []), dtype=float)
        if len(points) < 3:
            monotonic.append(0.0)
            continue
        dx = np.diff(points[:, 0])
        monotonic.append(float(np.mean(dx >= -1e-9)))
        span = max(float(points[:, 1].max() - points[:, 1].min()), 1e-6)
        jumps.append(float(np.max(np.abs(np.diff(points[:, 1]))) / span))
    return (
        float(np.mean(monotonic)) if monotonic else 0.0,
        float(np.max(jumps)) if jumps else 1.0,
    )


def _normalized_calibration(image_path: Path) -> tuple[list[list[float]], list[list[float]]]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(str(image_path))
    height = image.shape[0]
    try:
        from matdeplot.detectors import detect_axes

        axes = detect_axes(image_path, AXIS_CHECKPOINT, confidence=0.3)
        box = axes.plot_box
        if box is None:
            raise RuntimeError("no plot box")
        x1, y1, x2, y2 = box.x1, box.y1, box.x2, box.y2
    except Exception:
        x1, y1, x2, y2 = detect_plot_area(image)
    return (
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [
            [float(x1), float(height - y2)],
            [float(x2), float(height - y2)],
            [float(x1), float(height - y1)],
        ],
    )


def _process_panel(
    row: dict,
    target_curves: list[dict],
    l2_root: Path,
    output_root: Path,
    seed: int,
    timeout: int,
    engine: str,
    foreground_checkpoint: Path,
    foreground_threshold: float,
) -> dict:
    panel_id = row["panel_id"]
    image_path = l2_root / "images" / row["image_filename"]
    base = {
        "panel_id": panel_id,
        "source_paper_sha": row["source_paper_sha"],
        "chart_family": row["chart_family"],
        "expected_curves": int(row["n_curves"]),
        "image_path": str(image_path),
        "split": row.get(
            "_safe_split",
            _split_for_paper(row["source_paper_sha"], seed),
        ),
    }
    if not image_path.is_file():
        return {**base, "grade": "C", "reasons": ["image_missing"]}
    try:
        if engine == "foreground":
            from matcurvs_patch.foreground_engine import extract as foreground_extract

            extracted = foreground_extract(
                str(image_path),
                checkpoint=str(foreground_checkpoint),
                n_curves=int(row["n_curves"]),
                threshold=float(foreground_threshold),
                spatial_weight=1.0,
                separation_mode="adaptive",
            )
            x0, y0, x1, y1 = extracted["metadata"]["plot_area"]
            for curve in extracted["curves"]:
                curve["real_points"] = [
                    [
                        (float(x) - x0) / max(1.0, x1 - x0),
                        1.0 - (float(y) - y0) / max(1.0, y1 - y0),
                    ]
                    for x, y in curve.get("pixel_points", [])
                ]
                curve["coordinate_space"] = "normalized_manual"
        else:
            reference_points, locations = _normalized_calibration(image_path)
            extracted = extract_with_plottracer(
                str(image_path),
                n_curves=int(row["n_curves"]),
                timeout=timeout,
                reference_points=reference_points,
                locations=locations,
            )
    except Exception as exc:
        reason = (
            "plottracer_timeout"
            if exc.__class__.__name__ == "TimeoutExpired"
            else f"{type(exc).__name__}: {str(exc)[-500:]}"
        )
        return {
            **base,
            "grade": "C",
            "reasons": [reason],
        }
    curves = extracted["curves"]
    matched_labels = [str(curve.get("label", index + 1)) for index, curve in enumerate(curves)]
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    ink = _ink_ratio(image, curves) if image is not None else 0.0
    monotonic, max_jump = _continuity(curves)
    exact_count = len(curves) == int(row["n_curves"])
    reasons = []
    if not exact_count:
        reasons.append(f"count:{len(curves)}/{row['n_curves']}")
    if ink < 0.55:
        reasons.append(f"ink_ratio:{ink:.3f}")
    if monotonic < 0.75:
        reasons.append(f"x_monotonic:{monotonic:.3f}")
    if max_jump > 0.75:
        reasons.append(f"max_y_jump:{max_jump:.3f}")
    if not reasons:
        grade = "A"
    elif curves and ink >= 0.40:
        grade = "B"
        if not reasons:
            reasons.append("union_only")
    else:
        grade = "C"
    for curve, label in zip(curves, matched_labels):
        curve["label"] = label
    label_payload = {
        **base,
        "grade": grade,
        "reasons": reasons,
        "count_recovered": len(curves),
        "range_error": None,
        "ink_ratio": ink,
        "x_monotonic": monotonic,
        "max_y_jump": max_jump,
        "curves": curves,
        "coordinate_space": "normalized_manual",
        "real_coordinates_available": False,
        "extraction_engine": engine,
        "extraction_metadata": extracted.get("metadata", {}),
    }
    label_path = output_root / "labels" / f"{panel_id}.json"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(json.dumps(label_payload, ensure_ascii=False, indent=2))
    return {
        **base,
        "grade": grade,
        "reasons": reasons,
        "count_recovered": len(curves),
        "range_error": None,
        "ink_ratio": ink,
        "x_monotonic": monotonic,
        "max_y_jump": max_jump,
        "label_file": str(label_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l2-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l2"
    ))
    parser.add_argument("--l1-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--families", default="XRD,XPS,Raman,EIS")
    parser.add_argument("--per-family", type=int, default=16)
    parser.add_argument(
        "--all-panels",
        action="store_true",
        help="mine every eligible panel in the selected families",
    )
    parser.add_argument(
        "--max-panels",
        type=int,
        default=0,
        help="optional hard cap after family filtering; 0 means no cap",
    )
    parser.add_argument(
        "--exclude-image-dir",
        type=Path,
        action="append",
        default=[],
        help="exclude matching images, content hashes, and their paper closure",
    )
    parser.add_argument(
        "--exclude-paper-closure",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--subset-manifest",
        type=Path,
        help="JSONL candidate manifest, e.g. l2_safe_candidates_v1.jsonl",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=75)
    parser.add_argument(
        "--engine",
        choices=["plottracer", "foreground"],
        default="plottracer",
    )
    parser.add_argument(
        "--foreground-checkpoint",
        type=Path,
        default=ROOT
        / "training_runs/l1_foreground_20261210/"
        "mask2foremer_l1_q12_d3_h256_best.pt",
    )
    parser.add_argument("--foreground-threshold", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = _load_jsonl(args.l2_root / "metadata.jsonl")
    curve_rows = _load_jsonl(args.l2_root / "metadata_curves.jsonl")
    curves_by_panel = defaultdict(list)
    for curve in curve_rows:
        curves_by_panel[curve["panel_id"]].append(curve)
    l1_stems = {
        path.stem
        for path in (args.l1_root / "annotations").glob("*.json")
    }
    l1_l2_rows = [
        row for row in metadata
        if row["panel_stem"] in l1_stems
    ]
    l1_articles = {
        row["source_paper_sha"] for row in l1_l2_rows
    }
    subset_splits: dict[str, str] = {}
    if args.subset_manifest:
        subset_rows = _load_jsonl(args.subset_manifest)
        subset_splits = {
            str(row["panel_id"]): str(row["split"])
            for row in subset_rows
        }
    excluded_names = set()
    excluded_stems = set()
    excluded_content_hashes = set()
    for image_dir in args.exclude_image_dir:
        if not image_dir.is_dir():
            raise FileNotFoundError(image_dir)
        for path in image_dir.iterdir():
            if not path.is_file():
                continue
            excluded_names.add(path.name)
            excluded_stems.add(path.stem)
            excluded_content_hashes.add(_image_sha(path))
    excluded_panels = []
    for row in metadata:
        image_path = args.l2_root / "images" / row["image_filename"]
        if (
            row["image_filename"] in excluded_names
            or row["panel_stem"] in excluded_stems
            or (
                image_path.is_file()
                and _image_sha(image_path) in excluded_content_hashes
            )
        ):
            excluded_panels.append(row)
    excluded_panel_ids = {row["panel_id"] for row in excluded_panels}
    excluded_papers = (
        {row["source_paper_sha"] for row in excluded_panels}
        if args.exclude_paper_closure
        else set()
    )
    metadata_families = sorted({row["chart_family"] for row in metadata})
    families = (
        metadata_families
        if args.families.strip().lower() == "all"
        else [value.strip() for value in args.families.split(",") if value.strip()]
    )
    unknown_families = sorted(set(families) - set(metadata_families))
    if unknown_families:
        raise ValueError(f"unknown families: {unknown_families}")
    rng = random.Random(args.seed)
    candidates_by_family = {}
    for family in families:
        candidates = [
            row for row in metadata
            if row["chart_family"] == family
            and (
                not subset_splits
                or row["panel_id"] in subset_splits
            )
            and row["source_paper_sha"] not in l1_articles
            and row["source_paper_sha"] not in excluded_papers
            and row["panel_id"] not in excluded_panel_ids
            and curves_by_panel.get(row["panel_id"])
            and row["n_curves"] >= 1
        ]
        rng.shuffle(candidates)
        for row in candidates:
            if subset_splits:
                row["_safe_split"] = subset_splits[row["panel_id"]]
        candidates_by_family[family] = candidates
    if args.all_panels:
        selected = [
            row
            for family in families
            for row in candidates_by_family[family]
        ]
    else:
        selected = [
            row
            for family in families
            for row in candidates_by_family[family][: max(0, args.per_family)]
        ]
    eligible_total = len(selected)
    if args.max_panels > 0:
        selected = selected[: args.max_panels]
    previous_results = []
    manifest = args.output / "manifest.jsonl"
    if args.resume and manifest.is_file():
        previous_results = _load_jsonl(manifest)
    result_by_panel = {
        row["panel_id"]: row for row in previous_results
    }
    processed = set(result_by_panel)
    selected = [row for row in selected if row["panel_id"] not in processed]
    selection_payload = {
        "mode": "all-panels" if args.all_panels else "per-family",
        "families": families,
        "eligible_total": eligible_total,
        "selected_for_this_run": len(selected),
        "already_complete": len(processed),
        "max_panels": int(args.max_panels),
        "l1_excluded_articles": len(l1_articles),
        "l1_panels_matched_in_l2": len(l1_l2_rows),
        "subset_manifest": str(args.subset_manifest) if args.subset_manifest else None,
        "subset_panels": len(subset_splits),
        "test_image_files": len(excluded_names),
        "test_panels_matched": len(excluded_panels),
        "test_papers_excluded": len(excluded_papers),
        "paper_closure": bool(args.exclude_paper_closure),
        "engine": args.engine,
    }
    _write_json_atomic(args.output / "selection.json", selection_payload)
    print(json.dumps(selection_payload, ensure_ascii=False), flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(
                _process_panel,
                row,
                curves_by_panel[row["panel_id"]],
                args.l2_root,
                args.output,
                args.seed,
                args.timeout,
                args.engine,
                args.foreground_checkpoint,
                args.foreground_threshold,
            )
            for row in selected
        ]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            result_by_panel[result["panel_id"]] = result
            _write_manifest(manifest, list(result_by_panel.values()))
            print(json.dumps({
                "index": index,
                "total": len(futures),
                "panel_id": result["panel_id"][:24],
                "family": result["chart_family"],
                "grade": result["grade"],
                "reason": result.get("reasons", [])[:2],
            }), flush=True)
    results = sorted(result_by_panel.values(), key=lambda row: row["panel_id"])
    _write_manifest(manifest, results)
    summary = {
        "selected": len(results),
        "processed_this_run": len(selected),
        "grades": Counter(row["grade"] for row in results),
        "by_family": {
            family: Counter(row["grade"] for row in results if row["chart_family"] == family)
            for family in families
        },
        "splits": Counter(row["split"] for row in results),
        "manifest": str(manifest),
        "selection": selection_payload,
    }
    _write_json_atomic(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, default=dict, indent=2))


if __name__ == "__main__":
    main()
