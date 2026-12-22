#!/usr/bin/env python3
"""Combine dual-order VLM judgments with a deterministic instance quality guard."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


BASELINE_ORDER = ("plottracer", "axis_rescue", "adaptive")


def _rows(path: Path, key: str = "results", run: int | None = None):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get(key)
    if rows is None and run is not None:
        rows = payload["runs"][run]["results"]
    return {
        str(row["image_id"]): row
        for row in rows or []
        if row.get("image_id") and "lr05" in row and not row.get("error")
    }


def _manifest_rows(path: Path):
    return {
        str(row["image_id"]): row
        for row in json.loads(path.read_text(encoding="utf-8")).get(
            "rows", []
        )
    }


def _judgments(path: Path):
    return {
        str(row["image_id"]): row
        for row in json.loads(path.read_text(encoding="utf-8")).get(
            "rows", []
        )
    }


def _baseline(maps: dict, image_id: str):
    for role in BASELINE_ORDER:
        row = maps[role].get(image_id)
        if row is not None:
            return role, row
    return None, None


def _route(
    maps: dict,
    evidence: dict,
    confidence_min: float,
    small_bbox_max: float,
    instance_foreground_min: float,
):
    rows = []
    counts = {role: 0 for role in (*BASELINE_ORDER, "instance")}
    for image_id in sorted({
        image_id
        for candidate in maps.values()
        for image_id in candidate
    }):
        role, baseline = _baseline(maps, image_id)
        if baseline is None:
            continue
        selected_role = role
        selected = baseline
        decision = "no_instance_candidate"
        if image_id in evidence:
            item = evidence[image_id]
            first = item["instance_first_judgment"]
            second = item["plottracer_first_judgment"]
            quality = item["manifest_row"]["plottracer_self_quality"]
            inference = item["manifest_row"]["instance_inference_features"]
            confidence = min(
                float(first.get("confidence", 0.0)),
                float(second.get("confidence", 0.0)),
            )
            guard = (
                float(quality.get("bounding_fraction", 0.0))
                < small_bbox_max
                or float(inference.get("foreground_fraction", 0.0))
                >= instance_foreground_min
            )
            both_instance = (
                item["instance_first_candidate"] == "instance"
                and item["plottracer_first_candidate"] == "instance"
            )
            if both_instance and confidence >= confidence_min and guard:
                selected_role = "instance"
                selected = maps["instance"][image_id]
                decision = "instance"
            elif not both_instance:
                decision = "vlm_disagrees_across_order"
            elif confidence < confidence_min:
                decision = "low_confidence"
            else:
                decision = "quality_guard_reject"
        counts[selected_role] += 1
        rows.append({
            "image_id": image_id,
            "baseline_candidate": role,
            "selected_candidate": selected_role,
            "decision": decision,
            "n_gt": int(selected.get("n_gt", 0)),
            "lr05": float(selected.get("lr05", 0.0)),
            "lr06": float(selected.get("lr06", 0.0)),
            "lr07": float(selected.get("lr07", 0.0)),
        })
    curves = sum(row["n_gt"] for row in rows)
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("lr05", "lr06", "lr07")
    }
    metrics.update({"panels": len(rows), "curves": curves})
    for key in ("lr05", "lr06", "lr07"):
        metrics[f"curve_weighted_{key}"] = float(
            sum(row[key] * row["n_gt"] for row in rows)
            / max(1, curves)
        )
    return {
        "selected_counts": counts,
        "metrics": metrics,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plottracer", type=Path)
    parser.add_argument("--axis-rescue", type=Path)
    parser.add_argument("--adaptive", type=Path)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument(
        "--instfirst-manifest",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--instfirst-summary",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--ptfirst-manifest",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--ptfirst-summary",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--confidence-min", type=float, default=0.90)
    parser.add_argument("--small-bbox-max", type=float, default=0.20)
    parser.add_argument("--instance-foreground-min", type=float, default=0.075)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (
        len(args.instfirst_manifest)
        == len(args.instfirst_summary)
        == len(args.ptfirst_manifest)
        == len(args.ptfirst_summary)
    ):
        raise ValueError("Evidence paths must be supplied in matching groups")

    maps = {
        "plottracer": _rows(args.plottracer) if args.plottracer else {},
        "axis_rescue": (
            _rows(args.axis_rescue) if args.axis_rescue else {}
        ),
        "adaptive": (
            _rows(args.adaptive, run=0) if args.adaptive else {}
        ),
        "instance": _rows(args.instance, key="panel_rows"),
    }
    evidence = {}
    for inst_manifest, inst_summary, pt_manifest, pt_summary in zip(
        args.instfirst_manifest,
        args.instfirst_summary,
        args.ptfirst_manifest,
        args.ptfirst_summary,
    ):
        manifest_rows = _manifest_rows(inst_manifest)
        inst_rows = _judgments(inst_summary)
        pt_rows = _judgments(pt_summary)
        for image_id in (
            set(manifest_rows) & set(inst_rows) & set(pt_rows)
        ):
            evidence[image_id] = {
                "manifest_row": manifest_rows[image_id],
                "instance_first_judgment": inst_rows[image_id]["judgment"],
                "instance_first_candidate": inst_rows[image_id][
                    "judged_candidate"
                ],
                "plottracer_first_judgment": pt_rows[image_id]["judgment"],
                "plottracer_first_candidate": pt_rows[image_id][
                    "judged_candidate"
                ],
            }

    production = _route(
        maps,
        {},
        args.confidence_min,
        args.small_bbox_max,
        args.instance_foreground_min,
    )
    router = _route(
        maps,
        evidence,
        args.confidence_min,
        args.small_bbox_max,
        args.instance_foreground_min,
    )
    gains = {
        key: router["metrics"][key] - production["metrics"][key]
        for key in (
            "lr05",
            "lr06",
            "lr07",
            "curve_weighted_lr05",
            "curve_weighted_lr06",
            "curve_weighted_lr07",
        )
    }
    promoted = (
        gains["lr05"] > 0
        and gains["curve_weighted_lr05"] >= 0
    )
    output = {
        "strategy": "dual-order VLM AND + intrinsic quality guard",
        "evidence_panels": len(evidence),
        "confidence_min": args.confidence_min,
        "small_bbox_max": args.small_bbox_max,
        "instance_foreground_min": args.instance_foreground_min,
        "production": production,
        "router": router,
        "gain_over_production": gains,
        "promotion_gate": {
            "passed": promoted,
            "requires_positive_panel_lr05": True,
            "requires_nonnegative_curve_weighted_lr05": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "evidence_panels": len(evidence),
        "production": production["metrics"],
        "production_counts": production["selected_counts"],
        "router": router["metrics"],
        "router_counts": router["selected_counts"],
        "gain_over_production": gains,
        "promotion_gate": output["promotion_gate"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
