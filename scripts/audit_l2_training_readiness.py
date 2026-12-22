#!/usr/bin/env python3
"""Audit leakage-safe L2 uses and write an optional candidate manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paper_split(paper_sha: str, seed: int, val_fraction: float) -> str:
    digest = hashlib.sha256(f"{seed}:{paper_sha}".encode()).digest()
    fraction = int.from_bytes(digest[:4], "big") / 2**32
    return "val" if fraction < val_fraction else "train"


def _closure(
    panels: list[dict],
    selected: list[dict],
) -> tuple[set[str], list[dict]]:
    papers = {panel["source_paper_sha"] for panel in selected}
    closure = [
        panel for panel in panels
        if panel["source_paper_sha"] in papers
    ]
    return papers, closure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            "/root/autodl-tmp/matcurvs/datasets/matcurvs"
        ),
    )
    parser.add_argument(
        "--l1-split",
        type=Path,
        default=Path(
            "/root/autodl-tmp/mat-ai/projects/material-agent/"
            "training_runs/l1_foreground_20261210/split.json"
        ),
    )
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path)
    args = parser.parse_args()

    l2_root = args.dataset_root / "train" / "l2"
    panels = _load_jsonl(l2_root / "metadata.jsonl")
    curves = _load_jsonl(l2_root / "metadata_curves.jsonl")
    by_stem = {panel["panel_stem"]: panel for panel in panels}
    by_panel_id = {panel["panel_id"]: panel for panel in panels}

    test_dir = args.dataset_root / "test" / "images"
    test_images = [
        path for path in test_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]
    test_stems = {path.stem for path in test_images}
    test_hashes = {_sha256(path) for path in test_images}
    direct_test = []
    direct_content_matches = []
    for panel in panels:
        image_path = l2_root / "images" / panel["image_filename"]
        content_match = (
            image_path.is_file()
            and _sha256(image_path) in test_hashes
        )
        if content_match:
            direct_content_matches.append(panel)
        if (
            panel["panel_stem"] in test_stems
            or content_match
        ):
            direct_test.append(panel)

    hold_stems = {
        line.strip()
        for line in (
            args.dataset_root / "train" / "l1" / "leakage_clean_hold.txt"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    direct_hold = [
        by_stem[stem] for stem in hold_stems if stem in by_stem
    ]
    l1_split = json.loads(args.l1_split.read_text(encoding="utf-8"))
    direct_val = [
        by_stem[str(stem)]
        for stem in l1_split.get("val", [])
        if str(stem) in by_stem
    ]
    direct_train = [
        by_stem[str(stem)]
        for stem in l1_split.get("train", [])
        if str(stem) in by_stem
    ]

    test_papers, test_closure = _closure(panels, direct_test)
    hold_papers, hold_closure = _closure(panels, direct_hold)
    val_papers, val_closure = _closure(panels, direct_val)
    excluded_papers = test_papers | hold_papers | val_papers
    excluded_ids = {
        panel["panel_id"]
        for panel in panels
        if panel["source_paper_sha"] in excluded_papers
    }
    safe_panels = [
        panel for panel in panels
        if panel["panel_id"] not in excluded_ids
    ]
    safe_ids = {panel["panel_id"] for panel in safe_panels}
    safe_curves = [
        curve for curve in curves if curve["panel_id"] in safe_ids
    ]
    split_counts = Counter(
        _paper_split(
            panel["source_paper_sha"],
            args.seed,
            args.val_fraction,
        )
        for panel in safe_panels
    )
    split_papers = {
        split: len({
            panel["source_paper_sha"]
            for panel in safe_panels
            if _paper_split(
                panel["source_paper_sha"],
                args.seed,
                args.val_fraction,
            ) == split
        })
        for split in ("train", "val")
    }

    qa = {}
    for name in ("mr_set_scaled.jsonl", "mr_set_rigorous.jsonl"):
        rows = _load_jsonl(l2_root / "matcurvs_reasoning" / name)
        safe_rows = [
            row for row in rows
            if row.get("panel_id") in safe_ids
        ]
        qa[name] = {
            "all_questions": len(rows),
            "all_panels": len({row["panel_id"] for row in rows}),
            "leakage_safe_questions": len(safe_rows),
            "leakage_safe_panels": len({
                row["panel_id"] for row in safe_rows
            }),
        }

    curve_fields = sorted({
        field for curve in curves for field in curve
    })
    panel_fields = sorted({
        field for panel in panels for field in panel
    })
    report = {
        "dataset": {
            "panels": len(panels),
            "curves": len(curves),
            "papers": len({
                panel["source_paper_sha"] for panel in panels
            }),
            "panel_fields": panel_fields,
            "curve_fields": curve_fields,
            "family_counts": dict(Counter(
                panel["chart_family"] for panel in panels
            )),
        },
        "test_exclusion": {
            "test_images": len(test_images),
            "direct_stem_matches": len(direct_test),
            "direct_content_sha_matches": len(direct_content_matches),
            "source_papers": len(test_papers),
            "paper_closure_panels": len(test_closure),
            "sibling_panels": len(test_closure) - len(direct_test),
            "closure_curves": sum(
                panel["n_curves"] for panel in test_closure
            ),
        },
        "l1_guard_exclusion": {
            "hold": {
                "direct_matches": len(direct_hold),
                "source_papers": len(hold_papers),
                "closure_panels": len(hold_closure),
            },
            "validation": {
                "direct_matches": len(direct_val),
                "source_papers": len(val_papers),
                "closure_panels": len(val_closure),
            },
            "training_overlap_informational": {
                "direct_matches": len(direct_train),
            },
        },
        "safe_pool": {
            "panels": len(safe_panels),
            "curves": len(safe_curves),
            "papers": len({
                panel["source_paper_sha"] for panel in safe_panels
            }),
            "family_counts": dict(Counter(
                panel["chart_family"] for panel in safe_panels
            )),
            "paper_disjoint_proposed_split": {
                "seed": args.seed,
                "val_fraction": args.val_fraction,
                "panels": dict(split_counts),
                "papers": split_papers,
            },
        },
        "label_capability": {
            "panel_curve_count": True,
            "chart_family": True,
            "curve_range_summary": True,
            "full_curve_points_in_local_release": any(
                field in curve_fields
                for field in ("points", "real_points", "pixel_points", "x", "y")
            ),
            "pixel_polyline_gt": False,
            "per_curve_mask_gt": False,
            "axis_tick_gt": False,
            "reasoning_answers": qa,
        },
        "allowed_uses": [
            "curve-count weak supervision",
            "chart-family classification",
            "pseudo-label mining after paper-closure exclusion",
            "separately reported real-coordinate and numerical-QA evaluation",
        ],
        "blocked_uses": [
            "direct foreground or instance segmentation from summary metadata",
            "direct centerline or polyline supervision",
            "mixing L2 into locked L1 hold or project-test claims",
        ],
        "decision": (
            "L2 can support weak supervision or pseudo-label mining after "
            "excluding the test/hold/validation paper closures. The local "
            "release cannot directly train pixel, instance, centerline or "
            "calibration heads because full curve sequences and masks are "
            "absent."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.candidate_manifest:
        rows = []
        for panel in sorted(safe_panels, key=lambda item: item["panel_id"]):
            split = _paper_split(
                panel["source_paper_sha"],
                args.seed,
                args.val_fraction,
            )
            rows.append({
                "panel_id": panel["panel_id"],
                "source_paper_sha": panel["source_paper_sha"],
                "image_filename": panel["image_filename"],
                "chart_family": panel["chart_family"],
                "n_curves": panel["n_curves"],
                "split": split,
            })
        args.candidate_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.candidate_manifest.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False) + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )
    print(json.dumps({
        "safe_panels": len(safe_panels),
        "safe_curves": len(safe_curves),
        "safe_papers": report["safe_pool"]["papers"],
        "family_counts": report["safe_pool"]["family_counts"],
        "paper_disjoint_split": report["safe_pool"][
            "paper_disjoint_proposed_split"
        ],
        "full_curve_points_in_local_release": report["label_capability"][
            "full_curve_points_in_local_release"
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
