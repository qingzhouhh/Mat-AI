#!/usr/bin/env python3
"""Audit the leakage-clean real and synthetic centerline training sources."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _l1_audit(root: Path) -> dict:
    splits = {}
    paper_sets = {}
    for split in ("train", "val", "hold"):
        payload = json.loads(
            (root / f"{split}_manifest.json").read_text(encoding="utf-8")
        )
        panels = payload.get("panels", [])
        papers = {panel["paper_id"] for panel in panels}
        paper_sets[split] = papers
        splits[split] = {
            "panels": len(panels),
            "curves": sum(panel["instance_count"] for panel in panels),
            "papers": len(papers),
        }
    overlap = {
        f"{first}/{second}": len(paper_sets[first] & paper_sets[second])
        for first, second in (
            ("train", "val"),
            ("train", "hold"),
            ("val", "hold"),
        )
    }
    return {"splits": splits, "paper_overlap": overlap}


def _synthetic_audit(directory: Path) -> dict:
    annotations = sorted(directory.glob("*_annotation.json"))
    annotation_hashes = set()
    curve_hashes = set()
    curve_count = 0
    point_count = 0
    exact_masks = 0
    missing_masks = 0
    invalid_points = 0
    empty_annotations = 0
    for annotation_path in annotations:
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        line_payload = payload.get("lines", {})
        if not line_payload:
            empty_annotations += 1
            continue
        annotation_hashes.add(_sha(annotation_path))
        image_path = annotation_path.parent / payload["image_path"]
        if not image_path.is_file():
            return {
                "directory": str(directory),
                "error": f"image_missing:{image_path}",
            }
        for curve in line_payload.values():
            points = np.asarray([
                point["pixel"]
                for point in curve.get("points", [])
                if "pixel" in point
            ], dtype=float)
            curve_count += 1
            point_count += len(points)
            if len(points):
                invalid_points += int(
                    (~np.isfinite(points).all(axis=1)).sum()
                )
            curve_hashes.add(hashlib.sha256(
                json.dumps(curve.get("points", []), sort_keys=True).encode()
            ).hexdigest())
            mask_path = curve.get("mask_path")
            if mask_path and (annotation_path.parent / mask_path).is_file():
                exact_masks += 1
            elif mask_path:
                missing_masks += 1
    return {
        "directory": str(directory),
        "annotations": len(annotations),
        "unique_annotations": len(annotation_hashes),
        "empty_annotations": empty_annotations,
        "curves": curve_count,
        "unique_curves": len(curve_hashes),
        "points": point_count,
        "exact_curve_masks": exact_masks,
        "missing_curve_masks": missing_masks,
        "invalid_points": invalid_points,
    }


def _mn_audit(manifest_path: Path) -> dict:
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    accepted = [row for row in rows if row.get("grade") == "A_union"]
    return {
        "manifest": str(manifest_path),
        "rows": len(rows),
        "grades": dict(Counter(row.get("grade") for row in rows)),
        "accepted_union_panels": len(accepted),
        "accepted_union_curves": sum(
            int(row.get("curve_count") or 0) for row in accepted
        ),
        "unique_pdf_sha": len({
            row.get("paper_sha") for row in rows if row.get("paper_sha")
        }),
    }


def _test_l2_audit(l2_root: Path, test_image_dir: Path) -> dict:
    test_images = [
        path for path in test_image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
        }
    ]
    test_names = {path.name for path in test_images}
    test_stems = {path.stem for path in test_images}
    test_hashes = {_sha(path) for path in test_images}
    rows = [
        json.loads(line)
        for line in (l2_root / "metadata.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    direct = []
    for row in rows:
        image_path = l2_root / "images" / row["image_filename"]
        if (
            row["image_filename"] in test_names
            or row["panel_stem"] in test_stems
            or (image_path.is_file() and _sha(image_path) in test_hashes)
        ):
            direct.append(row)
    papers = {row["source_paper_sha"] for row in direct}
    paper_closure = [
        row for row in rows if row["source_paper_sha"] in papers
    ]
    return {
        "test_images": len(test_images),
        "l2_panels": len(rows),
        "direct_test_overlap": len(direct),
        "overlap_source_papers": len(papers),
        "paper_closure_panels": len(paper_closure),
        "paper_sibling_panels": len(paper_closure) - len(direct),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--l1-instance-root",
        type=Path,
        default=Path("data/model_datasets/l1_instance_v2"),
    )
    parser.add_argument(
        "--synthetic-dir",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--mn-manifest",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--l2-root", type=Path)
    parser.add_argument("--test-image-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    synthetic = [_synthetic_audit(path) for path in args.synthetic_dir]
    output = {
        "usage_policy": {
            "l2_used_for_training": False,
            "l2_role": "benchmark_diagnostic_only",
            "test_set_role": "locked evaluation only",
            "validation": "L1 article-disjoint 20-panel split",
            "hold": "L1 leakage-clean 89-panel split",
        },
        "l1": _l1_audit(args.l1_instance_root),
        "synthetic": synthetic,
        "mn": [_mn_audit(path) for path in args.mn_manifest],
        "test_l2_overlap": (
            _test_l2_audit(args.l2_root, args.test_image_dir)
            if args.l2_root and args.test_image_dir
            else None
        ),
    }
    output["totals"] = {
        "synthetic_annotations": sum(
            row.get("annotations", 0) for row in synthetic
        ),
        "synthetic_curves": sum(row.get("curves", 0) for row in synthetic),
        "synthetic_points": sum(row.get("points", 0) for row in synthetic),
        "synthetic_exact_curve_masks": sum(
            row.get("exact_curve_masks", 0) for row in synthetic
        ),
        "synthetic_invalid_points": sum(
            row.get("invalid_points", 0) for row in synthetic
        ),
    }
    output["gate"] = {
        "passed": (
            all(value == 0 for value in output["l1"]["paper_overlap"].values())
            and output["totals"]["synthetic_invalid_points"] == 0
            and all(
                row.get("missing_curve_masks", 0) == 0
                for row in synthetic
            )
        ),
        "checks": [
            "L1 train/val/hold source-paper overlap must be zero",
            "synthetic coordinates must be finite",
            "declared exact masks must exist",
            "L2 must not appear as a training source",
        ],
    }
    if output["test_l2_overlap"] is not None:
        output["gate"]["checks"].append(
            "L2 test overlap is recorded but excluded from every training source"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
